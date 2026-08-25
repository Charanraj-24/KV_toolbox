from kvbridge import Pipeline, load_config


def test_cross_model_fallback_is_exercised(tiny_models):
    """degradation_threshold=-1 makes the check impossible to pass (no real
    relative-perplexity delta can be <= -1), so every cross-model hand-off
    must fall back to a cold prefill. This proves the fallback path works
    without relying on it happening to trigger 'naturally'."""
    cfg = load_config(
        {
            "max_new_tokens": {"extract": 4, "plan": 4, "compute": 4},
            "degradation_threshold": -1.0,
        }
    )
    pipeline = Pipeline(tiny_models, cfg)
    _, logs = pipeline.run(
        "Betty needs money for a wallet that costs one hundred dollars.",
        ["model_1", "model_2", "model_3"],
    )
    handoff_steps = logs["steps"][1:]  
    assert all(s["fallback_triggered"] for s in handoff_steps)
    
    assert all(s["cross_model_adapter_fired"] for s in handoff_steps)
    assert all(s["cache_hit_tokens"] == 0 for s in handoff_steps)  
    assert all(s["fallback_reason"] for s in handoff_steps)


def test_cross_model_adapter_fires_with_lenient_threshold(tiny_models):
    """Sanity check for the other direction: a very lenient threshold should
    let the adapter fire (assuming there's enough context for the check)."""
    cfg = load_config(
        {
            "max_new_tokens": {"extract": 4, "plan": 4, "compute": 4},
            "degradation_threshold": 100.0,
        }
    )
    pipeline = Pipeline(tiny_models, cfg)
    _, logs = pipeline.run(
        "Betty needs money for a wallet that costs one hundred dollars.",
        ["model_1", "model_2", "model_3"],
    )
    handoff_steps = logs["steps"][1:]
    assert any(s["cross_model_adapter_fired"] for s in handoff_steps)
