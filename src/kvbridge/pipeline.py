"""Pipeline: runs the 3-step extract/plan/compute sequence over a chosen
model per step, reusing or adapting KV caches at every hand-off where that's
possible, and falling back to a cold prefill wherever it isn't.

Every step goes through the same three-way decision:
  1. Same model as the previous step, and the previous step's cache is a
     genuine token-prefix of this step's prompt -> reuse it (skip prefill
     for those tokens).
  2. Different model than the previous step -> ask the KVAdapter to project
     the previous cache into this model's shape, run a degradation check
     against a cold-prefill baseline, and use the adapted cache only if it
     passes.
  3. Neither applies (first step, prefix mismatch, adapter unavailable, or
     degradation check failed) -> cold prefill.
"""
from __future__ import annotations

import copy
import time
from typing import Any

import torch
import torch.nn.functional as F

from .adapters import KVAdapter, build_adapter
from .cache_utils import StepCache, crop_cache_to_len, new_tokens_view
from .config import load_config, set_global_seed
from .logging_utils import PipelineLog, StepLog
from .model_handle import ModelHandle
from .prompting import STEP_NAMES, parse_predicted_answer, step_prompt


_CALIBRATION_POOL = [
    "The train left the station at nine in the morning and arrived by noon.",
    "A recipe calls for two cups of flour, one egg, and a pinch of salt.",
    "The committee will review the proposal before the end of the month.",
    "She planted twelve rows of tomatoes along the back fence.",
    "The library closes early on Sundays during the winter months.",
    "He counted the coins twice before putting them back in the jar.",
    "The bridge was built in 1932 and renovated fifty years later.",
    "Three friends split the bill evenly after dinner at the cafe.",
    "The warehouse stores pallets of goods before they ship overseas.",
    "A gentle breeze moved through the orchard as the sun went down.",
    "The teacher assigned twenty problems for homework over the weekend.",
    "Rainfall this year has been higher than the previous three years combined.",
]


class Pipeline:
    def __init__(self, models: dict[str, ModelHandle], config: dict[str, Any] | None = None):
        if not models:
            raise ValueError("Pipeline requires at least one model")
        self.models = models
        self.config = load_config(config)
        set_global_seed(self.config["seed"])
        self._adapter: KVAdapter = build_adapter(self.config["adapter"])

   
    def run(self, task_input: str, step_assignment: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        if len(step_assignment) != len(STEP_NAMES):
            raise ValueError(f"step_assignment must have {len(STEP_NAMES)} entries")
        for name in step_assignment:
            if name not in self.models:
                raise KeyError(f"unknown model '{name}' in step_assignment")

        question = task_input
        prior_outputs: list[str] = []
        prior_cache: StepCache | None = None
        pipeline_log = PipelineLog()

        for step_idx, step_name in enumerate(STEP_NAMES):
            model_name = step_assignment[step_idx]
            handle = self.models[model_name]
            prompt_text = step_prompt(question, prior_outputs)
            prompt_ids: list[int] = handle.tokenizer(prompt_text, return_tensors="pt").input_ids[0].tolist()

            working_cache, step_meta = self._resolve_context_cache(
                step_name, model_name, handle, prompt_ids, prior_cache
            )

            prefill_out_cache, prefill_tokens, prefill_latency_s = self._prefill(
                handle, prompt_ids, working_cache
            )
            gen_ids, gen_text, decode_latency_s = self._decode(
                handle, prefill_out_cache, prompt_ids, self.config["max_new_tokens"][step_name]
            )

            prior_outputs.append(gen_text)
            prior_cache = StepCache(
                model_name=model_name, token_ids=prompt_ids + gen_ids, cache=prefill_out_cache
            )

            pipeline_log.steps.append(
                StepLog(
                    step_name=step_name,
                    model_name=model_name,
                    prompt_tokens_total=len(prompt_ids),
                    cache_hit_tokens=step_meta["cache_hit_tokens"],
                    prefill_tokens=prefill_tokens,
                    generated_tokens=len(gen_ids),
                    prefill_latency_s=prefill_latency_s,
                    decode_latency_s=decode_latency_s,
                    cross_model_adapter_fired=step_meta["adapter_fired"],
                    adapter_overhead_s=step_meta["adapter_overhead_s"],
                    fallback_triggered=step_meta["fallback_triggered"],
                    fallback_reason=step_meta["fallback_reason"],
                )
            )

        final_text = prior_outputs[-1]
        result = {
            "final_output": final_text,
            "predicted_answer": parse_predicted_answer(final_text),
            "step_outputs": dict(zip(STEP_NAMES, prior_outputs)),
        }
        return result, pipeline_log.to_dict()

    
    def _resolve_context_cache(
        self,
        step_name: str,
        model_name: str,
        handle: ModelHandle,
        prompt_ids: list[int],
        prior_cache: StepCache | None,
    ) -> tuple[StepCache | None, dict[str, Any]]:
        meta = {
            "cache_hit_tokens": 0,
            "adapter_fired": False,
            "adapter_overhead_s": 0.0,
            "fallback_triggered": False,
            "fallback_reason": None,
        }
        if prior_cache is None:
            return None, meta  

        if self.config.get("disable_cache"):
            
            
            return None, meta

        if prior_cache.model_name == model_name:
            n_reuse, valid = new_tokens_view(prompt_ids, prior_cache)
            if valid:
                meta["cache_hit_tokens"] = n_reuse
                cropped = prior_cache.clone()
                if n_reuse < cropped.num_tokens:
                    
                    crop_cache_to_len(cropped.cache, n_reuse)
                    cropped.token_ids = cropped.token_ids[:n_reuse]
                return cropped, meta
            
            meta["fallback_triggered"] = True
            meta["fallback_reason"] = "cached prefix did not match new prompt"
            return None, meta

       
        source_handle = self.models[prior_cache.model_name]
        if not self._adapter.is_fitted(source_handle, handle):
            self._fit_adapter(source_handle, handle)

        t0 = time.perf_counter()
        try:
            adapted_dyncache = self._adapter.adapt(prior_cache, source_handle.arch, handle.arch)
        except Exception as exc:  
            meta["adapter_overhead_s"] = time.perf_counter() - t0
            meta["fallback_triggered"] = True
            meta["fallback_reason"] = f"adapter raised: {exc}"
            return None, meta
        meta["adapter_overhead_s"] = time.perf_counter() - t0
       
        meta["adapter_fired"] = True

        adapted_len = prior_cache.num_tokens
        k = self.config["degradation_check_tokens"]
        if adapted_len < 1 or adapted_len + 1 + k > len(prompt_ids):
            
            meta["fallback_triggered"] = True
            meta["fallback_reason"] = "insufficient tokens to run degradation check"
            return None, meta

        passed, detail = self._degradation_check(handle, prompt_ids, adapted_dyncache, adapted_len, k)
        if not passed:
            meta["fallback_triggered"] = True
            meta["fallback_reason"] = detail
            return None, meta

        meta["cache_hit_tokens"] = adapted_len
        adapted_cache = StepCache(model_name=model_name, token_ids=prompt_ids[:adapted_len], cache=adapted_dyncache)
        return adapted_cache, meta

    def _fit_adapter(self, source: ModelHandle, target: ModelHandle) -> None:
        n = self.config["adapter_calibration_samples"]
        texts = [_CALIBRATION_POOL[i % len(_CALIBRATION_POOL)] for i in range(n)]
        self._adapter.fit(source, target, texts, self.config)

    def _degradation_check(
        self,
        handle: ModelHandle,
        prompt_ids: list[int],
        adapted_cache,
        adapted_len: int,
        k: int,
    ) -> tuple[bool, str]:
        """Compares, on the *actual* next k tokens of this step's own prompt
        (no lookahead into not-yet-generated content needed), the
        teacher-forced loss of predicting them from the adapted cache vs.
        from a true cold prefill of the same target-tokenized prefix. If the
        adapted cache is a poor stand-in, its loss will be visibly higher.
        """
        targets = torch.tensor(prompt_ids[adapted_len + 1 : adapted_len + 1 + k])

        with torch.no_grad():
            cold_ids = torch.tensor([prompt_ids[: adapted_len + 1 + k]])
            cold_logits = handle.model(input_ids=cold_ids, use_cache=False).logits[0, adapted_len : adapted_len + k, :]

            cache_clone = copy.deepcopy(adapted_cache)
            new_ids = torch.tensor([prompt_ids[adapted_len : adapted_len + 1 + k]])
            cache_position = torch.arange(adapted_len, adapted_len + 1 + k)
            adapted_out = handle.model(
                input_ids=new_ids, past_key_values=cache_clone, use_cache=True, cache_position=cache_position
            )
            adapted_logits = adapted_out.logits[0, :k, :]

        cold_nll = F.cross_entropy(cold_logits, targets).item()
        adapted_nll = F.cross_entropy(adapted_logits, targets).item()
        rel_increase = (adapted_nll - cold_nll) / max(cold_nll, 1e-6)

        threshold = self.config["degradation_threshold"]
        if rel_increase <= threshold:
            return True, ""
        return False, (
            f"relative perplexity increase {rel_increase:.3f} exceeded "
            f"threshold {threshold:.3f} (cold_nll={cold_nll:.3f}, adapted_nll={adapted_nll:.3f})"
        )

   
    def _prefill(
        self, handle: ModelHandle, prompt_ids: list[int], working_cache: StepCache | None
    ) -> tuple[Any, int, float]:
        t0 = time.perf_counter()
        with torch.no_grad():
            if working_cache is not None:
                suffix = prompt_ids[working_cache.num_tokens :]
                cache_position = torch.arange(working_cache.num_tokens, working_cache.num_tokens + len(suffix))
                out = handle.model(
                    input_ids=torch.tensor([suffix]),
                    past_key_values=working_cache.cache,
                    use_cache=True,
                    cache_position=cache_position,
                )
                out_cache = out.past_key_values
                prefill_tokens = len(suffix)
            else:
                out = handle.model(input_ids=torch.tensor([prompt_ids]), use_cache=True)
                out_cache = out.past_key_values
                prefill_tokens = len(prompt_ids)
        latency = time.perf_counter() - t0
        self._last_logits = out.logits[0, -1, :]
        return out_cache, prefill_tokens, latency

    def _decode(
        self, handle: ModelHandle, cache, prompt_ids: list[int], max_new_tokens: int
    ) -> tuple[list[int], str, float]:
        generated: list[int] = []
        next_logits = self._last_logits
        cur_len = cache.get_seq_length()
        eos_id = handle.tokenizer.eos_token_id

        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                next_id = int(torch.argmax(next_logits).item())
                if eos_id is not None and next_id == eos_id:
                    break
                generated.append(next_id)
                out = handle.model(
                    input_ids=torch.tensor([[next_id]]),
                    past_key_values=cache,
                    use_cache=True,
                    cache_position=torch.tensor([cur_len]),
                )
                next_logits = out.logits[0, -1, :]
                cur_len += 1
        latency = time.perf_counter() - t0
        text = handle.tokenizer.decode(generated, skip_special_tokens=True)
        return generated, text, latency
