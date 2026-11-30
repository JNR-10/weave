# Can mlx-lm split Qwen3.5 across Macs? (spec 0006, Jainil's three checks)

- **Date:** 2026-11-30, for the Dec 4 demo
- **Asked by:** spec 0006, "Still to check in the mlx-lm source (Jainil, this week)"
- **Method:** reading code and public model files only. Nothing here ran on Apple Silicon.

## Answers

| Question | Answer |
| --- | --- |
| Does mlx-lm's Qwen3.5 support `pipeline()` with an unequal split? | **Yes**, in the version we already lock (0.32.2), for the 9B, 27B and 35B-A3B. Gemma 4 does **not** support it. |
| Which collective does the Qwen3.5 forward pass end with? | **The same as Qwen2:** an `all_gather` of the final hidden state, so every Mac computes the same next token. Spec 0005's token-agreement check carries over unchanged. |
| What is the real layer-type pattern of each model? | Qwen3.5: **3 linear-attention layers, then 1 full-attention layer**, repeated. Gemma 4: **5 sliding-window layers, then 1 full-attention layer**, repeated. Counts are in the table below. |

## Sources

- **mlx-lm 0.32.2**, the version pinned in `experiments/phase1/requirements-m4-lock.txt` and still
  the newest on PyPI (released 2026-10-16). Wheel `mlx_lm-0.32.2-py3-none-any.whl`, SHA-256
  `5c0991248cfff5872503d74f466d2532dd8cb7fb3670cb9be7a06d7305dadc04`. File and line references
  below are into that wheel.
- **`config.json` and `model.safetensors.index.json`** from Hugging Face, at these revisions:

| Repository | Revision |
| --- | --- |
| `mlx-community/Qwen3.5-9B-MLX-4bit` | `938d8919941c6e7efd3c7150eff7fe9d12afa631` |
| `mlx-community/Qwen3.5-27B-4bit` | `45797d2985a12c55e6473686e9ea91b95e959553` |
| `mlx-community/Qwen3.5-35B-A3B-4bit` | `1e20fd8d42056f870933bf98ca6211024744f7ec` |
| `Qwen/Qwen3.5-9B`, `-27B`, `-35B-A3B` (originals, for comparison) | `c2022362…`, `81a287ca…`, `2508b243…` |
| `google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it` | `842da379…`, `4d7ae498…` |

## 1. Unequal split: supported for Qwen3.5

- `Qwen3_5TextModel` inherits `PipelineMixin` (`models/qwen3_5.py:243`). The 0.32.2 mixin's
  `pipeline(group, split=None)` accepts any split that is positive and covers every layer
  (`models/pipeline.py:16-38`), with the same arithmetic as for Qwen2: rank `r` starts after the
  layers of ranks `r+1 … size-1`. So `weave.runtime.launch` needs no change.
- Qwen3.5 overrides `pipeline` (`qwen3_5.py:254`) only to find, after truncation, the first local
  linear-attention and the first local full-attention layer, which it needs to build the two kinds
  of mask. A stage with no full-attention layer (for example layers 0-2) is handled: that mask is
  just skipped.
- **Our loader finds the right object.** Qwen3.5 checkpoints are vision-language models, so the
  layers sit one level deeper (`Model.language_model.model`). The `Model.model` property
  (`qwen3_5.py:426`) returns exactly that text model, so both `sharded_load`
  (`utils.py:739`, `:762`) and our `weave.runtime.mlx_pipeline.load_stage` (`inner = model.model`)
  reach `pipeline`. The MoE model (`qwen3_5_moe.py:21`) inherits all of this.
- **Weight names fit our file selection.** The MLX 4-bit checkpoints name layers
  `language_model.model.layers.N.…`, which `weave.runtime.launch.LAYER_KEY` matches. Their vision
  tower is named `vision_tower.blocks.N`, which it does not, and `sanitize` drops it at load
  (`qwen3_5.py:432`). They contain no multi-token-prediction (MTP) weights. Pinned by
  `tests/test_runtime_launch.py::test_weight_files_handle_qwen35_names`.
- **Gemma 4 cannot be pipeline-split with stock mlx-lm 0.32.2.** Neither `gemma4.py` nor
  `gemma4_text.py` uses `PipelineMixin` or defines `pipeline`, so `sharded_load` refuses it
  ("does not support pipelining") and so does our loader. Using Gemma 4 for a split would mean
  patching mlx-lm, which is a new dependency decision (AGENTS.md, "Ask first").

## 2. The end-of-pass collective: the same as Qwen2

From `Qwen3_5TextModel.__call__` (`qwen3_5.py:266-315`), per forward pass:

1. Every rank except the last receives the hidden state from rank `r+1` (`recv_like`, line 292).
2. It runs its local layers.
3. Every rank except rank 0 sends its result to rank `r-1` (`send`, line 300).
4. **Every rank then joins one `all_gather` of the hidden state and keeps the first slice**
   (line 311), which is rank 0's, the output of the last layers. Every rank applies the final norm
   and the head to it, so **every rank computes the same logits and picks the same token**.

This is line-for-line the Qwen2 pattern (`qwen2.py:158`, `:165`, `:171`), so spec 0005's rule
"every rank must generate the same token IDs, equal to the single-device reference" applies to
Qwen3.5 as is.

What this means for cost, which B3 (spec 0004) must measure rather than assume:

- The `all_gather` moves `prompt tokens × hidden size × bytes per value` from **every** rank to
  every rank, not just across one boundary. For a 4,096-token prompt on the 9B (hidden 4,096, 2
  bytes per value) that is about 32 MiB per rank in prefill; in decode it is one token's worth
  (8 KiB). These are sizes, not measured times.
- `GatedDeltaNet` (`qwen3_5.py:204`) and the MoE block (`qwen3_next.py:344`) also contain
  `all_sum` calls, but only for tensor parallelism (`sharding_group`, set by `shard()`). The pipeline path never sets it.

## 3. Real layer-type patterns

Read from each `config.json`. For every Qwen3.5 model, the config's own `layer_types` list equals
mlx-lm's rule `linear unless (i + 1) % full_attention_interval == 0` (`qwen3_5.py:212`), with
`full_attention_interval = 4`. mlx-lm builds the model from that rule and ignores `layer_types`,
so a future checkpoint whose list disagrees would be built wrongly without an error; the next
model lock should check that they agree.

| Model (MLX 4-bit) | Layers | Linear attention (Gated DeltaNet) | Full attention | Full-attention layers | MoE | 4-bit size on disk |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-9B | 32 | 24 | 8 | 3, 7, 11, …, 31 | no | 5.54 GiB |
| Qwen3.5-27B | 64 | 48 | 16 | 3, 7, 11, …, 63 | no | 14.95 GiB |
| Qwen3.5-35B-A3B | 40 | 30 | 10 | 3, 7, 11, …, 39 | every layer: 256 experts, 8 active | 18.99 GiB |

| Model (original weights) | Layers | Sliding window (1,024 tokens) | Full attention | Full-attention layers | MoE |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 31B | 60 | 50 | 10 | 5, 11, 17, …, 59 | no |
| Gemma 4 26B-A4B | 30 | 25 | 5 | 5, 11, 17, 23, 29 | 128 experts |

Sizes include the vision tower, which is on disk but dropped at load. All Qwen3.5 models have
`tie_word_embeddings: false` and a 248,320-token vocabulary, so the embedding table and the output
head are separate. Every pipeline stage keeps both (`utils.py:774-776` keeps every non-layer
tensor). At 4 bits with group size 64 (4.5 bits per value) that is about 1.07 GiB per stage for the
9B, 1.33 GiB for the 27B and 0.53 GiB for the 35B-A3B. That is an estimate from the config, not a
measurement.

## What this changes

- **Demo (spec 0006):** Qwen3.5 is a safe choice for "how we split". The installed mlx-lm already
  splits it unequally, using the same rank mapping and the same end-of-pass behaviour as the
  model we have measured. Gemma 4 should stay optional, and it is not splittable without patching
  mlx-lm.
- **Memory estimator (Mohit):** count KV cache only for full-attention layers (1 in 4 for Qwen3.5),
  a fixed recurrent state for linear-attention layers, and the embedding and head on **every**
  stage.
- **B3 profile (spec 0004):** time per layer type is the right unit, and the profile needs two
  types for Qwen3.5. The end-of-pass `all_gather` is a real per-request cost to measure.
- **Not checked here:** that Qwen3.5 loads, generates and splits correctly on real Macs. That
  needs Mohit's M4 (E1) and, for a split, two Macs (E3), with a new model lock first.
