"""evaluate(): runs a Pipeline over a dataset under several step_assignments
and produces the per-setting accuracy / latency / cache-hit-rate report,
including a no-cache baseline so the caching speedup is visible.
"""
from __future__ import annotations

import copy
from typing import Any, Iterable

from .pipeline import Pipeline
from .prompting import exact_match, parse_gold_answer


def _setting_key(step_assignment: list[str]) -> str:
    return "->".join(step_assignment)


def _run_setting(pipeline: Pipeline, dataset: list[dict[str, Any]], step_assignment: list[str]) -> dict[str, Any]:
    n = 0
    n_correct = 0
    total_prefill_s = 0.0
    total_decode_s = 0.0
    total_adapter_s = 0.0
    total_prompt_tokens = 0
    total_cache_hit_tokens = 0
    n_steps = 0
    n_fallbacks = 0
    n_adapter_fires = 0

    for example in dataset:
        result, logs = pipeline.run(example["question"], step_assignment)
        gold = parse_gold_answer(example["answer"])
        n += 1
        if exact_match(result["predicted_answer"], gold):
            n_correct += 1
        for step in logs["steps"]:
            n_steps += 1
            total_prefill_s += step["prefill_latency_s"]
            total_decode_s += step["decode_latency_s"]
            total_adapter_s += step["adapter_overhead_s"]
            total_prompt_tokens += step["prompt_tokens_total"]
            total_cache_hit_tokens += step["cache_hit_tokens"]
            n_fallbacks += int(step["fallback_triggered"])
            n_adapter_fires += int(step["cross_model_adapter_fired"])

    return {
        "step_assignment": step_assignment,
        "n_examples": n,
        "accuracy": n_correct / n if n else 0.0,
        "avg_prefill_latency_s": total_prefill_s / n_steps if n_steps else 0.0,
        "avg_decode_latency_s": total_decode_s / n_steps if n_steps else 0.0,
        "avg_adapter_overhead_s": total_adapter_s / n_steps if n_steps else 0.0,
        "total_latency_s": total_prefill_s + total_decode_s + total_adapter_s,
        "cache_hit_rate": total_cache_hit_tokens / total_prompt_tokens if total_prompt_tokens else 0.0,
        "fallback_rate": n_fallbacks / n_steps if n_steps else 0.0,
        "cross_model_adapter_fire_count": n_adapter_fires,
    }


def evaluate(
    pipeline: Pipeline,
    dataset: Iterable[dict[str, Any]],
    step_assignments: list[list[str]],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Runs `pipeline` over `dataset` under every assignment in
    `step_assignments`, plus a no-cache baseline (same assignments, caching
    and adaptation forced off) for latency comparison. `config`, if given,
    only overrides eval-time behavior (e.g. a different `eval_subset_size`);
    the pipeline's own cache/adapter config is left untouched except for the
    baseline run, which force-disables caching.
    """
    dataset = list(dataset)
    if config and "eval_subset_size" in config:
        dataset = dataset[: config["eval_subset_size"]]

    baseline_config = copy.deepcopy(pipeline.config)
    baseline_config["disable_cache"] = True
    baseline_pipeline = Pipeline(pipeline.models, baseline_config)

    settings_report: dict[str, Any] = {}
    for step_assignment in step_assignments:
        key = _setting_key(step_assignment)
        cached_result = _run_setting(pipeline, dataset, step_assignment)
        baseline_result = _run_setting(baseline_pipeline, dataset, step_assignment)
        cached_result["no_cache_baseline"] = {
            "avg_prefill_latency_s": baseline_result["avg_prefill_latency_s"],
            "avg_decode_latency_s": baseline_result["avg_decode_latency_s"],
            "total_latency_s": baseline_result["total_latency_s"],
            "accuracy": baseline_result["accuracy"],
        }
        denom = cached_result["total_latency_s"]
        cached_result["speedup_vs_no_cache"] = (
            baseline_result["total_latency_s"] / denom if denom > 0 else float("nan")
        )
        settings_report[key] = cached_result

    return {"n_examples": len(dataset), "config": pipeline.config, "settings": settings_report}
