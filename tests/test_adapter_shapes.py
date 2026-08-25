import torch

from kvbridge import LinearKVAdapter, depth_proportional_layer_map, load_config
from kvbridge.cache_utils import StepCache


def test_depth_proportional_layer_map_endpoints_and_monotonic():
    m = depth_proportional_layer_map(num_source_layers=7, num_target_layers=3)
    assert len(m) == 3
    assert m[0] == 0                
    assert m[-1] == 6               
    assert m == sorted(m)           


def test_depth_proportional_layer_map_single_target_layer():
    assert depth_proportional_layer_map(num_source_layers=5, num_target_layers=1) == [0]


def test_adapter_output_matches_target_shape(tiny_models):
    source, target = tiny_models["model_1"], tiny_models["model_3"]
    cfg = load_config({"adapter_calibration_samples": 4})
    adapter = LinearKVAdapter()
    calibration_texts = [
        "the quick brown fox jumps over the lazy dog",
        "twelve apples were shared evenly among four friends",
        "the recipe calls for flour sugar and a pinch of salt",
        "step one step two step three final answer number",
    ]
    adapter.fit(source, target, calibration_texts, cfg)
    assert adapter.is_fitted(source, target)

    src_ids = source.tokenizer("she sold clips to friends and saved half the money", return_tensors="pt").input_ids
    with torch.no_grad():
        src_out = source.model(input_ids=src_ids, use_cache=True)
    source_cache = StepCache(model_name="model_1", token_ids=src_ids[0].tolist(), cache=src_out.past_key_values)

    target_cache = adapter.adapt(source_cache, source.arch, target.arch)

    assert len(target_cache.layers) == target.arch.num_hidden_layers
    seq_len = src_ids.shape[1]
    for layer in target_cache.layers:
        assert layer.keys.shape == (1, target.arch.num_key_value_heads, seq_len, target.arch.head_dim)
        assert layer.values.shape == (1, target.arch.num_key_value_heads, seq_len, target.arch.head_dim)


def test_adapt_before_fit_raises(tiny_models):
    source, target = tiny_models["model_2"], tiny_models["model_1"]
    adapter = LinearKVAdapter()
    src_ids = source.tokenizer("a train left the station", return_tensors="pt").input_ids
    with torch.no_grad():
        src_out = source.model(input_ids=src_ids, use_cache=True)
    source_cache = StepCache(model_name="model_2", token_ids=src_ids[0].tolist(), cache=src_out.past_key_values)
    try:
        adapter.adapt(source_cache, source.arch, target.arch)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
