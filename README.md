# KVBridge

KVBridge is a toolbox for multi-step, multi-agent LLM pipelines where each
step's prompt is the previous context plus a little new text (extract →
plan → compute, etc.). It does two things:

1. **Same-model reuse.** When consecutive steps share a model, it never
   recomputes attention over prefix tokens it has already cached.
2. **Cross-model adaptation.** When consecutive steps switch models, it
   *transfers* the previous step's KV cache into the new model's shape
   (a per-layer linear projection, calibrated on a small held-out sample)
   instead of cold-prefilling from scratch — and it verifies the transfer
   against a real cold-prefill baseline before trusting it, falling back to
   a cold prefill if the transfer looks unsafe.

Cross-model KV transfer is **not a solved problem**. Section
["The KV adapter"](#the-kv-adapter-design-write-up) below states the method's
assumptions plainly and reports, honestly, where it degrades.

## A note on compute (read this first)

The task names three specific 7B checkpoints (`Qwen/Qwen2.5-7B-Instruct`,
`mistralai/Mistral-7B-Instruct-v0.3`, `microsoft/Phi-3.5-mini-instruct`).
This was built in a sandbox with **no GPU and no network path to
huggingface.co**, so those checkpoints cannot be downloaded or run here.
Per the task's own substitution clause, `kvbridge.stub_models` builds tiny,
*randomly initialized* instances of the actual `transformers` classes those
checkpoints use — `Qwen2ForCausalLM`, `MistralForCausalLM`, `Phi3ForCausalLM`
— with hidden sizes/layer counts shrunk so a forward pass takes
milliseconds on CPU, each with its **own from-scratch-trained BPE
tokenizer** (real tokenizer training via the `tokenizers` library, not
faked). This reproduces, for real, the two things that make cross-model
transfer hard: different depth/head/hidden-size shapes *and* different
token boundaries for the same text — it just does so at a scale this sandbox
can run.

Nothing in `cache_utils.py`, `adapters.py`, `pipeline.py`, or `eval.py`
depends on model size — only on `ArchInfo` derived from `model.config`. To
run against the real named checkpoints on your own GPU box:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from kvbridge import ModelHandle, Pipeline, evaluate, load_config, load_gsm8k

specs = {
    "model_1": "Qwen/Qwen2.5-7B-Instruct",
    "model_2": "mistralai/Mistral-7B-Instruct-v0.3",
    "model_3": "microsoft/Phi-3.5-mini-instruct",
}
models = {
    name: ModelHandle(
        name,
        AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype="auto").to("cuda"),
        AutoTokenizer.from_pretrained(ckpt),
    )
    for name, ckpt in specs.items()
}
pipeline = Pipeline(models, load_config({"eval_subset_size": 200}))
dataset = load_gsm8k(200)  # needs `pip install datasets` + Hub access
```

(`examples/quickstart.py` has this exact snippet in `load_real_named_models()`.)
The real GSM8K test split is likewise unreachable here; `load_gsm8k()`
tries `datasets.load_dataset("gsm8k", "main")` first and falls back to a
small bundled, hand-written sample in GSM8K's exact format
(`data.BUNDLED_GSM8K_SAMPLE`) with a printed notice when it does.

Because the stand-in models have **random weights**, their generated text is
linguistically meaningless and GSM8K accuracy is expected to be ~0% for all
four settings — that's not a caching bug, it's what an untrained language
model produces. The results table below is a real measurement of the
**caching/adaptation mechanics** (cache-hit rate, fallback rate, latency),
which is architecture-driven and transfers directly to the real checkpoints;
it is not a measurement of task quality, which requires real trained
weights.

## Install

```bash
pip install -e .
# optional, only needed to pull the real GSM8K split:
pip install -e ".[hub]"
```

## Usage

```python
from kvbridge import Pipeline, evaluate, build_stub_models, load_config, load_gsm8k

models = build_stub_models(seed=0)              # or your own {"model_1": ModelHandle(...), ...}
config = load_config({"seed": 0, "eval_subset_size": 8})
pipeline = Pipeline(models, config)

result, logs = pipeline.run(
    "Natalia sold clips to 48 of her friends in April, and then she sold "
    "half as many clips in May. How many clips did Natalia sell altogether "
    "in April and May?",
    ["model_1", "model_2", "model_3"],
)
print(result["final_output"], result["predicted_answer"])
print(logs["steps"][1]["cache_hit_tokens"], logs["steps"][1]["cross_model_adapter_fired"])

dataset = load_gsm8k(8, seed=0)
report = evaluate(
    pipeline,
    dataset,
    [
        ["model_1", "model_1", "model_1"],
        ["model_2", "model_2", "model_2"],
        ["model_3", "model_3", "model_3"],
        ["model_1", "model_2", "model_3"],
    ],
    config,
)
```

Run the full quickstart (all 4 settings, prints + writes `results.json`):

```bash
python examples/quickstart.py
```

## Architecture

```
src/kvbridge/
├── model_handle.py   # ModelHandle (model+tokenizer) and ArchInfo (the KV-cache-shape facts)
├── cache_utils.py     # StepCache, token-prefix verification, crop/build DynamicCache helpers
├── adapters.py         # KVAdapter interface + LinearKVAdapter (the cross-model method)
├── config.py             # DEFAULT_CONFIG, load_config(), set_global_seed()
├── logging_utils.py       # StepLog / PipelineLog -> the `logs` dict in the public API
├── pipeline.py              # Pipeline: the same-model/cross-model/cold-prefill decision + generation
├── eval.py                    # evaluate(): runs every setting + a no-cache baseline, aggregates
├── data.py                      # bundled GSM8K-format sample + real-GSM8K loader
├── prompting.py                   # the 3-step prompt template + answer parsing/scoring
└── stub_models.py                   # tiny Qwen2/Mistral/Phi3 stand-ins (see note above)
```

Every pipeline step goes through the same three-way decision
(`Pipeline._resolve_context_cache`):

1. **Same model as the previous step**, and the previous step's cache is a
   genuine token prefix of this step's new prompt → reuse it, cold-prefill
   only the unmatched remainder.
2. **Different model** → ask `KVAdapter.adapt()` to project the previous
   cache into this model's shape, verify it against a real cold-prefill
   baseline, and use it only if verification passes.
3. **Neither applies** (first step, nothing matches, adapter unavailable,
   verification failed) → cold prefill.

### Why reuse is checked at the token level, not the character/length level

`generate()`-style APIs will happily accept *any* `past_key_values` of the
right shape and treat it as a valid continuation — they have no way to know
whether the cached positions actually correspond to the same tokens as the
new prompt's prefix. `cache_utils.new_tokens_view()` always verifies the
*token ids* match, and **the match is partial, not all-or-nothing**: if only
some leading tokens of the prior cache still match the new prompt, those
tokens' KV entries are still valid and are reused; only the point of
divergence onward gets cold-prefilled. This matters concretely here because
of a genuine BPE effect: a step's generated output, once decoded to a string
and folded into the next step's prompt, does not always re-tokenize to the
exact same trailing token ids it was originally generated as (whitespace and
merge-boundary effects at the joint). Requiring an exact full-cache match
would silently throw away the (usually large) reusable prefix — the fixed
question/instruction text — every single time. `tests/test_cache_reuse.py`
covers both the partial-match and the correctness property this all rests
on: an incremental forward pass from a cached prefix produces numerically
identical logits to a full cold recompute
(`test_incremental_prefill_matches_cold_prefill_numerically`).

## The KV adapter (design write-up)

There is no established technique for this in the literature — the task
brief says so explicitly — so this is a proposal, not a citation.
`LinearKVAdapter` (in `adapters.py`) has two design decisions.

### 1. Layer mapping: relative depth

Source and target models have different depths (`num_hidden_layers`).
Each target layer `l` is mapped to the source layer at the same
**relative depth**:

```
source_layer(l) = round(l * (L_src - 1) / (L_tgt - 1))
```

**Assumption, stated plainly:** layers at similar relative depth in two
decoder-only transformers of the same modality play roughly analogous
representational roles (early layers more local/syntactic, late layers more
task-specific/semantic) — so projecting "the layer at 80% depth" onto
"the layer at 80% depth" is more likely to preserve useful structure than an
arbitrary or fixed mapping (e.g. always the last few layers, or a purely
index-based `l -> l`, which breaks as soon as depths differ).

This is a *reasonable prior*, not a proven one. It is almost certainly wrong
in detail — depth alone says nothing about what a specific layer of a
specific model actually specializes in — but it is a defensible default in
the complete absence of any other signal, it degrades gracefully (nearby
layers are unlikely to be wildly different in role), and it's cheap and
deterministic to compute. `tests/test_adapter_shapes.py` checks it's at
least self-consistent: endpoints map to endpoints, and the mapping is
monotonic in depth.

### 2. Per-layer linear projection, calibrated by fractional position

For each mapped `(source_layer, target_layer)` pair, and separately for K
and for V, a single affine map is fit:

```
target_vec = W @ [source_vec; 1]
```

where `source_vec` / `target_vec` are each token's **flattened**
`(num_kv_heads * head_dim)` vector. Flattening is necessary — `num_kv_heads`
and `head_dim` individually differ across models (and both differ under
grouped-query attention, which all three named checkpoints use), so there is
no shape-preserving reshape between them, only a learned projection between
the two flattened widths.

**Calibration.** `W` is fit by closed-form ridge regression
(`(XᵀX + λI)⁻¹XᵀY`) on paired `(source_vec, target_vec)` samples, collected
by running *both* models on a small pool of calibration texts
(`adapter_calibration_samples`, default 8) and reading off each model's KV
at the mapped layer. The two models use *different tokenizers*, so their
token sequences for the same text have different lengths and there is no
token-for-token correspondence — sample pairs are instead aligned by
**fractional sequence position** (`adapter_calibration_fractions`, default
`[0.0, 0.25, 0.5, 0.75, 1.0]`): the token at 50% of the source's sequence is
paired with the token at 50% of the target's sequence, on the premise that
both are "at roughly the same point in roughly the same content." This is
one of the most fragile assumptions in the whole design (see below).

The fitted `LinearKVAdapter` is cached per `(source_config, target_config)`
pair inside a `Pipeline`, so calibration cost is paid once per model pair,
not once per pipeline run.

### 3. Fallback: verify before trusting

Even a well-calibrated linear map is not guaranteed to preserve what the
target model needs to generate correctly, so KVBridge never installs an
adapted cache unverified. `Pipeline._degradation_check` teacher-forces a
handful of the step's own *real, upcoming* tokens (`degradation_check_tokens`,
default 4) through both (a) the adapted cache and (b) a true cold prefill of
the same prefix on the target model, and compares next-token cross-entropy
against the true next tokens. If the adapted cache's loss is more than
`degradation_threshold` (default 0.35, i.e. 35%) worse, relatively, than the
cold-prefill loss, the adapted cache is discarded and a real cold prefill is
used instead — logged as `fallback_triggered=True` with the measured
numbers in `fallback_reason`. Both branches of this check consume tokens the
pipeline needs prefilled anyway, so verifying isn't pure overhead even when
it passes.

`tests/test_fallback.py` forces both directions: `degradation_threshold=-1.0`
makes the check impossible to pass (proving the fallback path actually
works, not just that it exists in the code), and a very lenient threshold
lets the adapter fire.

### Honest limitations and failure modes

- **The fractional-position calibration pairing is a coarse proxy for "the
  same content."** It assumes the two models' representations at matching
  relative *positions* are matching relative *content* — true only loosely,
  and not at all for texts whose informational density varies a lot across
  the sequence (e.g. a long preamble followed by a short, dense payload).
  A production system would do better by calibrating on texts chosen so
  that position and content structure roughly line up, or by using a
  content-based (not position-based) alignment such as embedding similarity.
- **A linear map has no guarantee of being expressive enough.** Two
  independently-trained models have no reason to share a linear relationship
  between their representation spaces at any layer; a linear projection is
  the simplest thing that could possibly work, not a principled claim that
  it will. Nonlinear adapters (a small MLP) or ones that condition on
  position/content are natural next steps and use the exact same interface.
- **The depth-proportional layer mapping is a prior, not a measurement.**
  It doesn't know, and can't know without probing, whether "layer at 80%
  depth" actually means the same thing across two architecturally different
  models with different attention/FFN designs and different training data.
- **Calibration and verification both cost real compute.** The verification
  step in particular requires a full cold-prefill forward pass on the target
  model as its reference — for very short hand-offs (few new tokens) this
  overhead can be a meaningful fraction of the savings the adapter is trying
  to buy, which is why the code refuses to run the check at all when there
  isn't enough headroom (`"insufficient tokens to run degradation check"`),
  preferring an honest cold prefill over an unverifiable gamble.
- **This does not, and cannot, solve the underlying problem that two
  models' KV caches encode different, independently-learned
  representations.** Nothing here claims to "translate" meaning between
  models in a principled way. It's a best-effort, empirically-verified
  shortcut with an explicit, working safety net — never a silent
  best-effort substitute for cross-model semantic equivalence.
- **Tokenizer mismatches cut both ways.** Even the same-model reuse path
  needs the token-prefix check (see above) because generated text doesn't
  always retokenize identically; across models the tokenizers are entirely
  different vocabularies, so the "content" being aligned by the calibration
  step is only ever approximately the same information, never the same
  tokens.

## Results

`python examples/quickstart.py`, 8 examples (the bundled stand-in sample,
cycled), tiny Qwen2/Mistral/Phi3 stand-ins, seed 0. Full report (including
per-step latency breakdown) is written to `examples/results.json`.

| setting | accuracy | cache-hit rate | fallback rate | adapter fires | speedup vs. no-cache |
|---|---|---|---|---|---|
| model_1 → model_1 → model_1 | 0.0% | 52.9% | 0.0% | — | 1.02x |
| model_2 → model_2 → model_2 | 0.0% | 58.9% | 0.0% | — | 1.03x |
| model_3 → model_3 → model_3 | 0.0% | 52.0% | 0.0% | — | 1.04x |
| model_1 → model_2 → model_3 | 0.0% | 54.9% | 0.0% | 16 / 16 | 1.03x |

Reading this honestly:

- **Accuracy is 0% everywhere, as expected** (see the compute note above) —
  the stand-in models have random weights and cannot solve arithmetic word
  problems. This column will become meaningful the moment real trained
  checkpoints are substituted in; nothing about the caching/adaptation code
  changes.
- **Cache-hit rate (~52-59%) and a 100% cross-model adapter success rate
  with zero fallbacks** are real, meaningful measurements of the caching
  mechanics — they show the same-model reuse and cross-model transfer paths
  are both actually firing on every qualifying hand-off, not just present in
  the code. `tests/test_fallback.py` separately proves the fallback path
  itself works (by forcing it with an impossible threshold), since the
  quickstart run alone doesn't naturally exercise it.
- **Speedup is modest (~1.02-1.04x) specifically because these are tiny toy
  models.** A forward pass over a 3-6 layer, 32-48 hidden-size model takes
  a fraction of a millisecond; at that scale, fixed Python/PyTorch
  call overhead (dispatch, autograd bookkeeping even under `no_grad`, tensor
  allocation) dominates wall-clock time far more than the attention FLOPs
  actually saved by skipping prefill. On the real 7B checkpoints, where
  prefill cost scales with both sequence length and hidden size/layer count,
  the *same relative cache-hit rate* should translate into a much larger
  wall-clock win, because the FLOPs saved (not fixed call overhead) would
  dominate. This is a real, expected limitation of measuring speedup on
  compute-substituted stand-ins, not a flaw in the caching logic itself.

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

- `test_adapter_shapes.py` — layer-mapping endpoints/monotonicity;
  adapted-cache output shape matches the target model's actual
  `(num_kv_heads, head_dim)` at every layer; `adapt()` before `fit()` raises.
- `test_cache_reuse.py` — prefix-matching primitives (including partial
  matches); same-model pipeline runs report non-zero cache-hit tokens; the
  numerical correctness property (incremental == cold recompute) the whole
  design depends on.
- `test_end_to_end.py` — a full 3-step run with mixed models produces the
  full `result`/`logs` shape; `evaluate()` over all 4 settings reports every
  required field; `eval_subset_size` actually truncates the dataset.
- `test_fallback.py` — forces the fallback path with an impossible
  threshold (and proves the adapter genuinely fired and was rejected, not
  skipped), and checks a lenient threshold lets it succeed.
