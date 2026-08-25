"""Cross-model KV cache adapters.

This is the "open research question" part of the task. There is no
established technique for mapping one model's KV cache into a differently
shaped model's cache, so KVAdapter is a small, explicit interface with one
concrete, honestly-limited implementation: a per-layer linear projection.

Design summary (see README for the full write-up):

1. Layer mapping. Source and target have different depths. We map each
   target layer to a source layer by *relative depth*:
       source_layer(l) = round(l * (L_src - 1) / (L_tgt - 1))
   The assumption -- unproven, stated explicitly -- is that layers at
   similar relative depth in two decoder-only transformers of the same
   modality play roughly analogous roles (early = local/syntactic,
   late = task-specific), so projecting "layer at 80% depth" to
   "layer at 80% depth" is more likely to preserve useful structure than,
   say, always mapping to the last few layers or the first few layers.

2. Per-layer linear projection. For each mapped (source_layer, target_layer)
   pair, we fit a separate affine map for K and for V:
       target_vec = W @ source_vec + b
   where source_vec / target_vec are the *flattened* per-token
   (num_kv_heads * head_dim) vectors (flattened, because num_kv_heads and
   head_dim individually differ across models -- only the flattened width
   is architecture-specific, and even that differs, hence a projection
   rather than a reshape).

3. Calibration. W, b are fit by closed-form ridge regression on paired
   (source_vec, target_vec) samples collected by running *both* models on
   a small set of calibration texts. Because the two models use different
   tokenizers, we cannot align samples token-for-token; we align by
   *fractional sequence position* instead (e.g. the token at 50% of the
   source's sequence is paired with the token at 50% of the target's
   sequence). This is a coarse proxy for "the same content" and is one of
   the most fragile assumptions in the whole design -- see README
   limitations.
"""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch

from .cache_utils import StepCache, cache_from_layer_tensors
from .model_handle import ArchInfo, ModelHandle


def depth_proportional_layer_map(num_source_layers: int, num_target_layers: int) -> list[int]:
    """For each target layer index, return the source layer index at the
    same relative depth. See module docstring for the justification."""
    if num_target_layers == 1:
        return [0]
    mapping = []
    for l in range(num_target_layers):
        s = round(l * (num_source_layers - 1) / (num_target_layers - 1))
        mapping.append(int(s))
    return mapping


class KVAdapter(ABC):
    """Interface every cross-model adapter implements."""

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        source: ModelHandle,
        target: ModelHandle,
        calibration_texts: list[str],
        config: dict[str, Any],
    ) -> None:
        """Calibrate the adapter for a specific (source, target) model pair."""

    @abstractmethod
    def adapt(
        self,
        source_cache: StepCache,
        source_config: ArchInfo,
        target_config: ArchInfo,
    ) -> Any:
        """Map a source-shaped cache into a target-shaped `DynamicCache`.

        Must have been `fit()` for this exact (source_config, target_config)
        pair first (checked by key, not identity, so re-fitting isn't
        required across separate pipeline runs on the same model pair).
        """


@dataclass
class _LayerWeights:
    w_k: torch.Tensor  
    w_v: torch.Tensor


class LinearKVAdapter(KVAdapter):
    name = "linear"

    def __init__(self) -> None:
        self._fitted: dict[tuple[str, str], dict[int, _LayerWeights]] = {}
        self._layer_maps: dict[tuple[str, str], list[int]] = {}

    def _pair_key(self, source: ModelHandle | ArchInfo, target: ModelHandle | ArchInfo) -> tuple[str, str]:
        def sig(x):
            arch = x.arch if isinstance(x, ModelHandle) else x
            return f"{arch.num_hidden_layers}-{arch.num_key_value_heads}-{arch.head_dim}"

        return (sig(source), sig(target))

    
    def fit(
        self,
        source: ModelHandle,
        target: ModelHandle,
        calibration_texts: list[str],
        config: dict[str, Any],
    ) -> None:
        key = self._pair_key(source, target)
        layer_map = depth_proportional_layer_map(
            source.arch.num_hidden_layers, target.arch.num_hidden_layers
        )
        self._layer_maps[key] = layer_map
        fractions = config["adapter_calibration_fractions"]
        ridge_lambda = config["adapter_ridge_lambda"]

        
        collected_k: dict[int, list[list[torch.Tensor]]] = {l: [[], []] for l in range(target.arch.num_hidden_layers)}
        collected_v: dict[int, list[list[torch.Tensor]]] = {l: [[], []] for l in range(target.arch.num_hidden_layers)}

        with torch.no_grad():
            for text in calibration_texts:
                src_ids = source.tokenizer(text, return_tensors="pt").input_ids
                tgt_ids = target.tokenizer(text, return_tensors="pt").input_ids
                src_out = source.model(input_ids=src_ids, use_cache=True)
                tgt_out = target.model(input_ids=tgt_ids, use_cache=True)
                src_cache, tgt_cache = src_out.past_key_values, tgt_out.past_key_values
                src_len, tgt_len = src_ids.shape[1], tgt_ids.shape[1]
                if src_len < 2 or tgt_len < 2:
                    continue

                for l, s in enumerate(layer_map):
                    src_k = _flatten_heads(src_cache.layers[s].keys)   
                    src_v = _flatten_heads(src_cache.layers[s].values)
                    tgt_k = _flatten_heads(tgt_cache.layers[l].keys)   
                    tgt_v = _flatten_heads(tgt_cache.layers[l].values)

                    for frac in fractions:
                        i_src = round(frac * (src_len - 1))
                        i_tgt = round(frac * (tgt_len - 1))
                        collected_k[l][0].append(src_k[i_src])
                        collected_k[l][1].append(tgt_k[i_tgt])
                        collected_v[l][0].append(src_v[i_src])
                        collected_v[l][1].append(tgt_v[i_tgt])

        weights: dict[int, _LayerWeights] = {}
        for l in range(target.arch.num_hidden_layers):
            w_k = _ridge_fit(collected_k[l][0], collected_k[l][1], ridge_lambda)
            w_v = _ridge_fit(collected_v[l][0], collected_v[l][1], ridge_lambda)
            weights[l] = _LayerWeights(w_k=w_k, w_v=w_v)
        self._fitted[key] = weights

    def is_fitted(self, source: ModelHandle | ArchInfo, target: ModelHandle | ArchInfo) -> bool:
        return self._pair_key(source, target) in self._fitted

   
    def adapt(
        self,
        source_cache: StepCache,
        source_config: ArchInfo,
        target_config: ArchInfo,
    ) -> Any:
        key = self._pair_key(source_config, target_config)
        if key not in self._fitted:
            raise RuntimeError(
                "LinearKVAdapter.adapt() called before fit() for this model pair"
            )
        layer_map = self._layer_maps[key]
        weights = self._fitted[key]

        keys_out, values_out = [], []
        for l in range(target_config.num_hidden_layers):
            s = layer_map[l]
            src_k = source_cache.cache.layers[s].keys    
            src_v = source_cache.cache.layers[s].values
            seq_len = src_k.shape[2]

            flat_k = _flatten_heads(src_k)  
            flat_v = _flatten_heads(src_v)

            tgt_flat_k = _apply_affine(flat_k, weights[l].w_k)  
            tgt_flat_v = _apply_affine(flat_v, weights[l].w_v)

            keys_out.append(_unflatten_heads(tgt_flat_k, target_config.num_key_value_heads, target_config.head_dim))
            values_out.append(_unflatten_heads(tgt_flat_v, target_config.num_key_value_heads, target_config.head_dim))

        return cache_from_layer_tensors(keys_out, values_out)


ADAPTER_REGISTRY: dict[str, type[KVAdapter]] = {
    "linear": LinearKVAdapter,
}


def build_adapter(name: str) -> KVAdapter:
    if name not in ADAPTER_REGISTRY:
        raise ValueError(f"unknown adapter '{name}', options: {list(ADAPTER_REGISTRY)}")
    return ADAPTER_REGISTRY[name]()




def _flatten_heads(x: torch.Tensor) -> torch.Tensor:
    """[1, num_heads, seq_len, head_dim] -> [seq_len, num_heads*head_dim]."""
    _, num_heads, seq_len, head_dim = x.shape
    return x[0].permute(1, 0, 2).reshape(seq_len, num_heads * head_dim)


def _unflatten_heads(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """[seq_len, num_heads*head_dim] -> [1, num_heads, seq_len, head_dim]."""
    seq_len = x.shape[0]
    return x.reshape(seq_len, num_heads, head_dim).permute(1, 0, 2).unsqueeze(0)


def _ridge_fit(src_vecs: list[torch.Tensor], tgt_vecs: list[torch.Tensor], ridge_lambda: float) -> torch.Tensor:
    """Closed-form ridge regression for target = [source; 1] @ W.
    Returns W of shape [src_width + 1, tgt_width]."""
    X = torch.stack(src_vecs).float()  
    Y = torch.stack(tgt_vecs).float()  
    ones = torch.ones(X.shape[0], 1)
    X_aug = torch.cat([X, ones], dim=-1)  
    d = X_aug.shape[1]
    XtX = X_aug.T @ X_aug + ridge_lambda * torch.eye(d)
    XtY = X_aug.T @ Y
    W = torch.linalg.solve(XtX, XtY)  
    return W


def _apply_affine(flat: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    ones = torch.ones(flat.shape[0], 1)
    aug = torch.cat([flat.float(), ones], dim=-1)
    return (aug @ w).to(flat.dtype)
