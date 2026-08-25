"""ModelHandle: bundles a HF model + tokenizer with the small set of
architecture facts that determine the shape of its KV cache.

This is deliberately *not* a wrapper that hides the underlying HF objects --
`ModelHandle.model` and `.tokenizer` are the real `PreTrainedModel` /
`PreTrainedTokenizerBase` instances, so anything HF-native still works.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ArchInfo:
    """The facts about a model's architecture that determine KV cache shape.

    Note num_attention_heads (query heads) is *not* part of the cache shape --
    under grouped-query attention (Qwen2/Mistral/Phi3 all use GQA) only
    num_key_value_heads keys/values are actually cached; queries are never
    cached. This distinction matters for the cross-model adapter: it only
    ever has to reshape (num_key_value_heads, head_dim), never the query
    head count.
    """

    num_hidden_layers: int
    num_key_value_heads: int
    num_attention_heads: int
    head_dim: int
    hidden_size: int

    @property
    def kv_width(self) -> int:
        """Flattened per-token K (or V) vector width: num_kv_heads * head_dim."""
        return self.num_key_value_heads * self.head_dim


def arch_info_from_hf_config(hf_config: Any) -> ArchInfo:
    num_heads = hf_config.num_attention_heads
    num_kv_heads = getattr(hf_config, "num_key_value_heads", None) or num_heads
    head_dim = getattr(hf_config, "head_dim", None) or (hf_config.hidden_size // num_heads)
    return ArchInfo(
        num_hidden_layers=hf_config.num_hidden_layers,
        num_key_value_heads=num_kv_heads,
        num_attention_heads=num_heads,
        head_dim=head_dim,
        hidden_size=hf_config.hidden_size,
    )


@dataclass
class ModelHandle:
    name: str
    model: Any
    tokenizer: Any
    arch: ArchInfo = field(init=False)

    def __post_init__(self) -> None:
        self.arch = arch_info_from_hf_config(self.model.config)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
           
            self.tokenizer.pad_token = self.tokenizer.eos_token
