import torch

from kvbridge import Pipeline, load_config
from kvbridge.cache_utils import longest_common_prefix_len, new_tokens_view, StepCache


def test_longest_common_prefix_len():
    assert longest_common_prefix_len([1, 2, 3], [1, 2, 3, 4]) == 3
    assert longest_common_prefix_len([1, 2, 3], [1, 2, 9]) == 2
    assert longest_common_prefix_len([], [1, 2]) == 0


def test_new_tokens_view_partial_prefix_match():
    """Reuse is partial, not all-or-nothing: if only the first 2 of 3 prior
    tokens still match, those 2 tokens' KV are still valid and reusable --
    there is no reason to discard them just because the prompt diverged
    after that point. (This matters in practice because generated text,
    once folded into the next prompt and re-tokenized, doesn't always
    reproduce its own original token ids at the tail -- see
    cache_utils.new_tokens_view's docstring.)"""
    prior = StepCache(model_name="m", token_ids=[1, 2, 3], cache=None)
    n, valid = new_tokens_view([1, 2, 9, 4], prior)
    assert valid
    assert n == 2


def test_new_tokens_view_rejects_when_nothing_matches():
    prior = StepCache(model_name="m", token_ids=[1, 2, 3], cache=None)
    n, valid = new_tokens_view([9, 8, 7, 6], prior)
    assert not valid
    assert n == 0


def test_new_tokens_view_accepts_extension():
    prior = StepCache(model_name="m", token_ids=[1, 2, 3], cache=None)
    n, valid = new_tokens_view([1, 2, 3, 4, 5], prior)
    assert valid
    assert n == 3


def test_same_model_pipeline_reports_nonzero_cache_hit(tiny_models):
    cfg = load_config({"max_new_tokens": {"extract": 4, "plan": 4, "compute": 4}})
    pipeline = Pipeline(tiny_models, cfg)
    _, logs = pipeline.run(
        "Natalia sold 48 clips. She sold half as many in May. How many total?",
        ["model_1", "model_1", "model_1"],
    )
    steps = logs["steps"]
    assert steps[0]["cache_hit_tokens"] == 0  
    assert steps[1]["cache_hit_tokens"] > 0
    assert steps[2]["cache_hit_tokens"] > 0
    
    prior_total = steps[0]["prompt_tokens_total"] + steps[0]["generated_tokens"]
    assert 0 < steps[1]["cache_hit_tokens"] <= prior_total
    assert steps[1]["cache_hit_tokens"] + steps[1]["prefill_tokens"] == steps[1]["prompt_tokens_total"]


def test_incremental_prefill_matches_cold_prefill_numerically(tiny_models):
    """The actual correctness property KVBridge depends on: continuing from
    a cached prefix must produce identical logits to a full recompute."""
    handle = tiny_models["model_1"]
    full_ids = handle.tokenizer("the quick brown fox jumps over the lazy dog", return_tensors="pt").input_ids
    prefix_len = full_ids.shape[1] // 2
    prefix_ids, suffix_ids = full_ids[:, :prefix_len], full_ids[:, prefix_len:]

    with torch.no_grad():
        prefix_out = handle.model(input_ids=prefix_ids, use_cache=True)
        cache_position = torch.arange(prefix_len, full_ids.shape[1])
        incremental_out = handle.model(
            input_ids=suffix_ids, past_key_values=prefix_out.past_key_values,
            use_cache=True, cache_position=cache_position,
        )
        cold_out = handle.model(input_ids=full_ids, use_cache=True)

    assert torch.allclose(
        incremental_out.logits, cold_out.logits[:, prefix_len:, :], atol=1e-4
    )
