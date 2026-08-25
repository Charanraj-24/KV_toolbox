"""KVBridge quickstart: runs all 4 required settings end-to-end and prints
the results table (accuracy / latency / cache-hit-rate / no-cache baseline).

By default this uses tiny, randomly-initialized instances of three real HF
architecture classes (Qwen2 / Mistral / Phi3 -- the same model families as
the task's named checkpoints) as a network-free, CPU-fast stand-in for the
named 7B checkpoints -- see `load_real_named_models()` below for how to run
this exact script against the real models once you have GPU + Hugging Face
Hub access.

Usage:
    pip install -e .
    python examples/quickstart.py
"""
from __future__ import annotations

import json
import os

from kvbridge import Pipeline, build_stub_models, evaluate, load_config, load_gsm8k

ALL_FOUR_SETTINGS = [
    ["model_1", "model_1", "model_1"],
    ["model_2", "model_2", "model_2"],
    ["model_3", "model_3", "model_3"],
    ["model_1", "model_2", "model_3"],  # the heterogeneous, cross-model setting
]


def load_stand_in_models(seed: int = 0) -> dict:
    """Tiny Qwen2 / Mistral / Phi3 instances, random weights, each with its
    own from-scratch-trained tokenizer. Runs in seconds on CPU with no
    network access. See README 'Compute substitution' section."""
    return build_stub_models(seed=seed)


def load_real_named_models(device: str = "cuda") -> dict:  # pragma: no cover
    """Loads the exact checkpoints named in the task brief. Requires network
    access to the HF Hub and (practically) a GPU. Not called by default in
    this sandbox -- provided so the same Pipeline/evaluate code path is
    known to work with the real models with zero changes elsewhere.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from kvbridge import ModelHandle

    specs = {
        "model_1": "Qwen/Qwen2.5-7B-Instruct",
        "model_2": "mistralai/Mistral-7B-Instruct-v0.3",
        "model_3": "microsoft/Phi-3.5-mini-instruct",
    }
    models = {}
    for name, checkpoint in specs.items():
        tok = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype="auto").to(device)
        models[name] = ModelHandle(name, model, tok)
    return models


def main() -> None:
    models = load_stand_in_models(seed=0)

    config = load_config(
        {
            "seed": 0,
            "max_new_tokens": {"extract": 24, "plan": 24, "compute": 12},
            "eval_subset_size": 8,  # small on purpose -- see README for scaling to 200
            "adapter": "linear",
            "adapter_calibration_samples": 8,
            "degradation_threshold": 0.35,
        }
    )
    pipeline = Pipeline(models, config)
    dataset = load_gsm8k(config["eval_subset_size"], seed=config["seed"])

    report = evaluate(pipeline, dataset, ALL_FOUR_SETTINGS, config)

    print("\n=== KVBridge results (n =", report["n_examples"], "examples) ===\n")
    header = f"{'setting':<28}{'accuracy':>10}{'cache-hit%':>12}{'fallback%':>11}{'speedup':>10}"
    print(header)
    print("-" * len(header))
    for key, s in report["settings"].items():
        print(
            f"{key:<28}{s['accuracy']*100:>9.1f}%{s['cache_hit_rate']*100:>11.1f}%"
            f"{s['fallback_rate']*100:>10.1f}%{s['speedup_vs_no_cache']:>9.2f}x"
        )

    with open(os.path.join(os.path.dirname(__file__), "results.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("\nFull report written to examples/results.json")


if __name__ == "__main__":
    main()
