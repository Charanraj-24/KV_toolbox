from kvbridge import Pipeline, evaluate, load_config, load_gsm8k

ALL_FOUR_SETTINGS = [
    ["model_1", "model_1", "model_1"],
    ["model_2", "model_2", "model_2"],
    ["model_3", "model_3", "model_3"],
    ["model_1", "model_2", "model_3"],
]


def test_pipeline_run_produces_final_answer_and_full_logs(tiny_models):
    cfg = load_config({"max_new_tokens": {"extract": 4, "plan": 4, "compute": 4}})
    pipeline = Pipeline(tiny_models, cfg)
    result, logs = pipeline.run(
        "James writes a 3-page letter to 2 friends twice a week.", ["model_1", "model_2", "model_3"]
    )
    assert set(result.keys()) == {"final_output", "predicted_answer", "step_outputs"}
    assert set(result["step_outputs"].keys()) == {"extract", "plan", "compute"}
    assert len(logs["steps"]) == 3
    for step in logs["steps"]:
        assert step["prefill_latency_s"] >= 0
        assert step["decode_latency_s"] >= 0


def test_evaluate_runs_all_settings_and_reports_required_fields(tiny_models):
    cfg = load_config(
        {
            "max_new_tokens": {"extract": 3, "plan": 3, "compute": 3},
            "eval_subset_size": 2,
            "adapter_calibration_samples": 4,
        }
    )
    pipeline = Pipeline(tiny_models, cfg)
    dataset = load_gsm8k(2, seed=0)

    report = evaluate(pipeline, dataset, ALL_FOUR_SETTINGS, cfg)

    assert report["n_examples"] == 2
    assert set(report["settings"].keys()) == {
        "model_1->model_1->model_1",
        "model_2->model_2->model_2",
        "model_3->model_3->model_3",
        "model_1->model_2->model_3",
    }
    for key, setting_report in report["settings"].items():
        for field in (
            "accuracy", "avg_prefill_latency_s", "avg_decode_latency_s",
            "cache_hit_rate", "fallback_rate", "no_cache_baseline", "speedup_vs_no_cache",
        ):
            assert field in setting_report, f"missing {field} in {key}"
        assert "avg_prefill_latency_s" in setting_report["no_cache_baseline"]

    
    assert report["settings"]["model_1->model_2->model_3"]["cross_model_adapter_fire_count"] >= 0


def test_evaluate_respects_eval_subset_size(tiny_models):
    """config['eval_subset_size'] must actually truncate the dataset, not
    just be accepted and ignored."""
    from kvbridge import BUNDLED_GSM8K_SAMPLE

    cfg = load_config({"max_new_tokens": {"extract": 3, "plan": 3, "compute": 3}})
    pipeline = Pipeline(tiny_models, cfg)
    report = evaluate(
        pipeline,
        BUNDLED_GSM8K_SAMPLE,  
        [["model_1", "model_1", "model_1"]],
        config={"eval_subset_size": 2},
    )
    assert report["n_examples"] == 2
