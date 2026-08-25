"""Tiny stand-in models for the three named checkpoints.

This sandbox has no network path to huggingface.co and no GPU, so the real
`Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`, and
`microsoft/Phi-3.5-mini-instruct` checkpoints cannot be downloaded or run
here. Per the task's explicit substitution clause ("You may substitute
different models if compute requires it, as long as they remain
architecturally distinct... and you document the swap"), this module builds
tiny, *randomly initialized* instances of the actual `transformers` model
classes those checkpoints use:

    model_1  <-> Qwen2ForCausalLM   (stand-in for Qwen2.5-7B-Instruct)
    model_2  <-> MistralForCausalLM (stand-in for Mistral-7B-Instruct-v0.3)
    model_3  <-> Phi3ForCausalLM    (stand-in for Phi-3.5-mini-instruct)

These are the real architecture implementations -- same attention code,
same GQA handling, same RoPE -- just with hidden_size/num_layers/vocab_size
shrunk so a forward pass takes milliseconds on CPU. Swapping in the real
checkpoints means replacing `build_stub_models()` with
`AutoModelForCausalLM.from_pretrained(...)` / `AutoTokenizer.from_pretrained(...)`
calls; nothing else in `kvbridge` (cache_utils, adapters, pipeline) depends
on model size, only on the `ArchInfo` derived from `model.config`.

Each stand-in also gets its OWN tokenizer, trained from scratch (real BPE
training via the `tokenizers` library, not faked) on a shared text corpus,
with a different target vocabulary size per model. This reproduces -- for
real, not just architecturally -- the "different tokenizer" difficulty the
task calls out: token boundaries genuinely differ between the three models,
which is exactly why the cross-model adapter has to align calibration
samples by fractional sequence position instead of by token index
(see adapters.py).
"""

from __future__ import annotations

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    MistralConfig,
    MistralForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from .config import set_global_seed
from .data import BUNDLED_GSM8K_SAMPLE
from .model_handle import ModelHandle
from .prompting import STEP_NAMES, step_prompt

SPECIAL_TOKENS = ["<unk>", "<pad>", "<s>", "</s>"]


def _training_corpus() -> list[str]:
    """Text used to train the stand-in tokenizers. Deliberately the same
    corpus the pipeline will actually see (GSM8K questions/answers plus the
    fixed step-instruction templates), so the tiny vocabularies aren't
    hopelessly out-of-domain for the toy end-to-end run."""
    lines: list[str] = []
    for ex in BUNDLED_GSM8K_SAMPLE:
        lines.append(ex["question"])
        lines.append(ex["answer"])
        
        outputs: list[str] = []
        for name in STEP_NAMES:
            lines.append(step_prompt(ex["question"], outputs))
            outputs.append(ex["answer"][:40])
    return lines


def _train_tokenizer(vocab_size: int, seed: int) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    )
   
    del seed
    tok.train_from_iterator(_training_corpus(), trainer=trainer)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
    )
    return fast


def build_stub_models(seed: int = 0) -> dict[str, ModelHandle]:
    """Build the 3 tiny stand-in ModelHandles used by the examples/tests."""
    set_global_seed(seed)

    tok1 = _train_tokenizer(vocab_size=320, seed=seed)
    tok2 = _train_tokenizer(vocab_size=420, seed=seed)
    tok3 = _train_tokenizer(vocab_size=260, seed=seed)

    set_global_seed(seed)
    cfg1 = Qwen2Config(
        vocab_size=len(tok1),
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=6,
        num_key_value_heads=2,  
        max_position_embeddings=512,
        pad_token_id=tok1.pad_token_id,
        bos_token_id=tok1.bos_token_id,
        eos_token_id=tok1.eos_token_id,
    )
    model1 = Qwen2ForCausalLM(cfg1)

    set_global_seed(seed + 1)
    cfg2 = MistralConfig(
        vocab_size=len(tok2),
        hidden_size=48,
        intermediate_size=80,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_key_value_heads=4,  
        max_position_embeddings=512,
        pad_token_id=tok2.pad_token_id,
        bos_token_id=tok2.bos_token_id,
        eos_token_id=tok2.eos_token_id,
    )
    model2 = MistralForCausalLM(cfg2)

    set_global_seed(seed + 2)
    cfg3 = Phi3Config(
        vocab_size=len(tok3),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,  
        max_position_embeddings=512,
        pad_token_id=tok3.pad_token_id,
        bos_token_id=tok3.bos_token_id,
        eos_token_id=tok3.eos_token_id,
    )
    model3 = Phi3ForCausalLM(cfg3)

    return {
        "model_1": ModelHandle(name="model_1", model=model1, tokenizer=tok1),
        "model_2": ModelHandle(name="model_2", model=model2, tokenizer=tok2),
        "model_3": ModelHandle(name="model_3", model=model3, tokenizer=tok3),
    }
