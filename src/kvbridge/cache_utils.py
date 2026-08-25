"""Cache bookkeeping shared by same-model reuse and cross-model adaptation.

Key design point (see README "Correctness of reuse"): HF's `generate()`
decides how many leading tokens of `input_ids` to skip based purely on
`past_key_values`'s *length* -- it has no way to know whether those cached
positions actually correspond to the same tokens as the new prompt's prefix.
If you hand it a cache from the wrong context, it will silently compute
attention as if the new suffix followed the cached prefix, giving you
confidently wrong output. KVBridge never trusts length alone: every reuse
decision is gated on an explicit token-id prefix comparison here.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from transformers import DynamicCache


@dataclass
class StepCache:
    """A KV cache paired with the exact token ids it was built from, and
    which model produced it. `token_ids` is the ground truth used for the
    prefix-match check -- never the cache's tensor shape/length alone."""

    model_name: str
    token_ids: list[int]
    cache: DynamicCache

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    def clone(self) -> "StepCache":
        """Deep-copies the underlying tensors so downstream mutation (e.g.
        `crop`, or `generate()` extending the cache in place) never corrupts
        a cache that might be reused for another pipeline run or setting."""
        return StepCache(
            model_name=self.model_name,
            token_ids=list(self.token_ids),
            cache=copy.deepcopy(self.cache),
        )


def longest_common_prefix_len(a: list[int], b: list[int]) -> int:
    """Length of the longest shared prefix of two token-id sequences."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def crop_cache_to_len(cache: DynamicCache, target_len: int) -> DynamicCache:
    """Truncate every layer's cache to the first `target_len` tokens, in
    place, and return it. Uses the non-deprecated negative-crop form."""
    current_len = cache.get_seq_length()
    if target_len == current_len:
        return cache
    if target_len > current_len:
        raise ValueError(f"cannot grow a cache via crop ({current_len} -> {target_len})")
    cache.crop(-(current_len - target_len))
    return cache


def cache_from_layer_tensors(
    keys_per_layer: list[torch.Tensor], values_per_layer: list[torch.Tensor]
) -> DynamicCache:
    """Build a fresh DynamicCache from a list of per-layer (key, value)
    tensors, each shaped [batch, num_kv_heads, seq_len, head_dim]. This is
    how the adapter materializes a target-shaped cache: it never touches
    HF internals beyond the public `.update()` method."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(zip(keys_per_layer, values_per_layer)):
        cache.update(k, v, layer_idx)
    return cache


def new_tokens_view(prompt_token_ids: list[int], prior: StepCache | None) -> tuple[int, bool]:
    """Given the new prompt's full token ids and an optional prior StepCache
    (already confirmed to be from the *same* model), returns
    (num_reusable_prefix_tokens, is_valid_prefix).

    Reuse is *partial*, not all-or-nothing: `prior.token_ids` covers the
    prior step's prompt *and* its generated output, but the generated text,
    once folded back into the next step's prompt and re-tokenized as a
    string, does not always reproduce the exact same trailing token ids it
    was originally generated as (a real BPE boundary-merge effect -- see
    README "Limitations"). So instead of requiring the entire prior cache to
    reappear verbatim, we reuse however much of it genuinely does match --
    typically everything up through the question/instruction text, even
    when the freshly-generated tail doesn't round-trip -- and cold-prefill
    only the unmatched remainder. is_valid is False only when nothing at all
    is reusable or the "prefix" would be the whole new prompt (nothing left
    to prefill).
    """
    if prior is None:
        return 0, False
    n = longest_common_prefix_len(prior.token_ids, prompt_token_ids)
    is_valid = n > 0 and n < len(prompt_token_ids)
    return (n if is_valid else 0), is_valid
