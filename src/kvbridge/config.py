"""Config schema and defaults for KVBridge.

Everything that affects *behavior* (which adapter to use, when to fall back,
how much calibration data to use, the RNG seed, the device) lives in a plain
dict so it can be serialized to JSON, diffed, and logged alongside results.
`load_config` fills in defaults and validates types; it never silently
invents a *behavioral* default for something safety-relevant (e.g. the
degradation threshold) without it being visible in the returned dict.
"""
from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np

DEFAULT_CONFIG: dict[str, Any] = {
   
    "seed": 0,
    "device": "cpu",

    
    "verify_prefix_before_reuse": True,

    
    "adapter": "linear",              
    "adapter_calibration_samples": 8, 
    "adapter_ridge_lambda": 1e-2,     
    "adapter_calibration_fractions": [0.0, 0.25, 0.5, 0.75, 1.0],
    
    
    
    "degradation_check_tokens": 4,
    "degradation_threshold": 0.35,    

   
    "max_new_tokens": {"extract": 32, "plan": 32, "compute": 16},
    "do_sample": False,

    
    "eval_subset_size": 20,

    
    "disable_cache": False,
}


def load_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge user overrides onto DEFAULT_CONFIG (shallow-merge on top level,
    but dict-valued keys like max_new_tokens are merged one level deep)."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = {**cfg[k], **v}
            else:
                cfg[k] = v
    _validate(cfg)
    return cfg


def _validate(cfg: dict[str, Any]) -> None:
    assert isinstance(cfg["seed"], int)
    assert isinstance(cfg["degradation_threshold"], (int, float)), (
        "degradation_threshold must be numeric (negative values are allowed "
        "and useful for tests: they force every adapted cache to fail the "
        "degradation check, since no real relative-perplexity change can be "
        "negative enough to satisfy them)"
    )
    assert cfg["adapter_calibration_samples"] >= 2, (
        "need >=2 calibration samples to fit+validate a linear map"
    )
    assert cfg["device"] in ("cpu", "cuda")


def set_global_seed(seed: int) -> None:
    """Best-effort determinism across python/numpy/torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  
        pass
