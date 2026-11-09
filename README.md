# Ana-transformer

Compact encoder–decoder Transformers with shared attention projections and
ordered numerical analogy. The project contains eight models, dataset
preparation, training, checkpoint resume, translation, and evaluation.

Start with the short run below. Recorded scores and model sizes are in
[results/table.md](results/table.md), with full settings in
[results/table.json](results/table.json).

## Set up with uv

Use Linux and Python 3.11 or 3.12. Install
[uv](https://docs.astral.sh/uv/getting-started/installation/) first, then run
these commands from the project root. `uv` creates `.venv` and uses the
versions in `uv.lock`.

For an NVIDIA GPU:

```bash
uv sync --locked --extra cuda
uv run --locked --extra cuda python -c \
  "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The GPU extra installs PyTorch 2.5.1 for CUDA 11.8. It requires a compatible
NVIDIA driver; the CUDA toolkit does not need to be installed separately.
GPU execution is the default. Use `--device cuda:1` to choose another visible
GPU, or set `CUDA_VISIBLE_DEVICES` before the command.

For a machine without a GPU:

```bash
uv sync --locked --extra cpu
```

Use `uv run --locked --extra cpu` and add `--device cpu` to training,
evaluation, or translation commands. Choose one extra at a time; `cpu` and
`cuda` are mutually exclusive. Commands fail with a clear message if the
requested GPU is unavailable.

## Try a short run

Prepare the English–German Multi30k data and its complete tokenizer:

```bash
uv run --locked --extra cuda ana-transformer prepare --task multi30k_en_de
```

Then train briefly, reload the saved weights, and generate three translations:

```bash
uv run --locked --extra cuda ana-transformer train \
  --task multi30k_en_de --model adaptive_ordered_analogy \
  --dry-run --seconds 60 --out-dir runs/example
```

This uses the full model dimensions and vocabulary, the first 256 training
examples, and batches of four. The timer reserves time for checkpoint saving
and generation. It aims for about one minute after preparation; hardware and
initialization affect the elapsed time. Predictions after a few updates may
be poor, but the command exercises actual training, saving, loading, and
autoregressive translation. It prints source sentences, references, and
predictions, and saves them in `runs/example/dry-run.examples.json`.

The complete CPU version is:

```bash
uv run --locked --extra cpu ana-transformer prepare --task multi30k_en_de
uv run --locked --extra cpu ana-transformer train \
  --task multi30k_en_de --model adaptive_ordered_analogy \
  --device cpu --dry-run --seconds 60 --out-dir runs/example-cpu
```

Choose a new output directory for each fresh run. Full runs use different
default directories from dry runs. Existing runs require an explicit resume
command.

## Models

Every model uses the same encoder–decoder implementation. Their attention
projection modules differ:

| Model ID | Display name | Main operation |
|---|---|---|
| `transformer` | Original Transformer | Separate dense Q, K, and V projections. |
| `shared_projection` | Transformer with one projection | One dense projection and learned channel scales for Q, K, and V. |
| `local_all_attention` | Local (all attention) | Token-dependent soft mixtures of eight local forms after the shared projection, at all attention sites. |
| `full_permutation` | Full permutation | Learned hard Beneš permutations for K and V, followed by local mixing, in encoder attention. |
| `ordered_analogy` | Ordered analogy | Positive, sorted quadraples transformed after the shared projection, with a small nonlinear combination of their changes. |
| `ordered_low_rank` | Ordered low-rank (without analogy) | Shared projection with small ordinary Q/K/V branches; no sorting or analogy operation. |
| `ordered_analogy_before` | Ordered analogy (before projection) | Positive, sorted quadraples condition each role's input before the shared projection. |
| `adaptive_ordered_analogy` | Adaptive ordered analogy | The before-projection model with input-dependent adjustment strength and a predicted scale for each of the eight forms. |

The last four models have low-rank branches of width `d_model / 8` in
encoder self-attention and decoder cross-attention. Decoder self-attention
retains ordinary shared projections. Ordered analogy operations occur in
encoder self-attention; cross-attention has ordinary compact branches.
“Ordered low-rank” names the control in this family: it does not enforce an
ordering constraint itself.

See the diagrams for
[Original Transformer](figures/transformer.png),
[Transformer with one projection](figures/shared_projection.png),
[Local (all attention)](figures/local_all_attention.png),
[Full permutation](figures/full_permutation.png),
[Ordered analogy](figures/ordered_analogy.png),
[Ordered low-rank (without analogy)](figures/ordered_low_rank.png),
[Ordered analogy (before projection)](figures/ordered_analogy_before.png), and
[Adaptive ordered analogy](figures/adaptive_ordered_analogy.png).
Each has an editable SVG in the same folder.

### The ordered operation

The ordered models group a token's channels with an input-dependent hard
Beneš permutation. They form two strictly positive representations using
`softplus(x) + 1e-6` and `softplus(-x) + 1e-6`, arrange each group of four in
ascending order, and check that both representations are finite and satisfy
`0 < a < b <= c < d`. A tie between the middle values is allowed. Padding and
groups that fail the check receive no analogy adjustment.

For an accepted quadraple, the module chooses one of eight equivalent forms
and applies a common positive scale to its four entries. Q, K, and V have
separate choices. The two positive representations use corresponding forms
and the same scale. Sorting and grouping are then undone so the changes
return to their channel positions. A gate controls how much change reaches
the attention projection. The after-projection variant also learns a small
nonlinear combination of the two changes.

The numerical analogy connection uses the equivalent forms and positive
scaling described by Lepage and Couceiro in
[Any four real numbers are on all fours with analogy](https://arxiv.org/abs/2407.18770).
The modules preserve these forms without estimating a power `p`. This local
property applies to the accepted positive quadraple transformation; the
signed combination, low-rank branches, and attention remain learned neural
operations. The earlier local-mixing and full-permutation models do not
impose the positive, ordered constraint.

## Datasets

Datasets and tokenizers are downloaded or generated outside the repository,
under `~/.cache/ana-transformer/data` by default. Change the location with
`--data-dir /path/to/data` on each command, or set `ANATRANSFORMER_DATA`.
Preparation is safe to repeat and reuses completed downloads and tokenizers.

| Task ID | Direction | Train / development / test | Source |
|---|---|---|---|
| `multi30k_en_de` | English → German | 29,000 / 1,014 / 1,000 | [Multi30k JSON copy](https://huggingface.co/datasets/bentrevett/multi30k) |
| `multi30k_en_fr` | English → French | 29,000 / 1,014 / 1,000 | [Official Multi30k files](https://github.com/multi30k/dataset/tree/master/data/task1/raw) |
| `multi30k_en_cs` | English → Czech | 29,000 / 1,014 / 1,000 | [Official Multi30k files](https://github.com/multi30k/dataset/tree/master/data/task1/raw) |
| `iwslt14_de_en` | German → English | 160,239 / 7,283 / 6,750 | [Prepared IWSLT14 copy](https://huggingface.co/datasets/bbaaaa/iwslt14-de-en) |
| `cogs` | English → logical form | 24,155 / 3,000 / 3,000, plus 21,000 generalization examples | [Official COGS files](https://github.com/najoungkim/COGS) |

Multi30k uses the 2016 test set. IWSLT14 uses the aligned text and splits in
the linked archive. Use these prepared files to reproduce the reported
scores; a different preprocessing pipeline changes the inputs.
Download revisions and exact URLs are pinned in
[data.py](src/anatransformer/data.py), and preparation records them in
`preparation.json` inside each task's external cache folder. Dataset usage
remains subject to the terms of its upstream provider.

Each task trains one joint source/target SentencePiece tokenizer on its
training split only. Translation uses BPE with 10,000 pieces. COGS requests
1,000 word pieces and obtains 835. Special token IDs are pad=0, bos=1,
eos=2, and unk=3. Source, target, and output embeddings share weights.

Prepare one task, or all five:

```bash
uv run --locked --extra cuda ana-transformer prepare --task all
```

## Train and reproduce a result

Choose any task and model ID from the tables above:

```bash
uv run --locked --extra cuda ana-transformer train \
  --task multi30k_en_de --model adaptive_ordered_analogy
```

Full runs default to `runs/<task>/<model>`. They train to the recorded update
count, select the specified checkpoint, and evaluate it. Translation reports
development and test BLEU; COGS reports generalization exact match.

| Setting | Multi30k | IWSLT14 | COGS |
|---|---:|---:|---:|
| Width / heads | 128 / 4 | 512 / 4 | 512 / 8 |
| Encoder / decoder layers | 4 / 4 | 6 / 6 | 2 / 2 |
| Feed-forward width | 256 | 1,024 | 512 |
| Dropout | 0.3 | 0.3 | 0.1 |
| Label smoothing | 0.1 | 0.1 | 0 |
| Optimizer updates | 20,000 | 50,000 | 50,000 |
| Effective sentence batch | 256 | 160 | 128 |
| Peak learning rate | 0.005 | 0.0005 | 0.0001 |
| Warm-up updates | 2,000 | 4,000 | 0 |
| Schedule | Inverse square root | Inverse square root | Constant |
| Default checkpoint rule | Best development BLEU | Best development BLEU | Final update |

Training uses AdamW, gradient norm clipping at 1, and FP32 with TF32 disabled.
For inverse-square-root schedules the learning rate is
`peak * min(step / warmup, sqrt(warmup / step))`.
Ordered models train their grouping and routing controllers at one tenth of
the main learning rate. Detailed settings, including the recorded microbatch
and Full permutation checkpoint-rule exceptions, are loaded automatically
from [recipes.json](src/anatransformer/recipes.json) for each task/model pair.

To reduce GPU memory use, choose a smaller microbatch:

```bash
uv run --locked --extra cuda ana-transformer train \
  --task iwslt14_de_en --model adaptive_ordered_analogy --microbatch 10
```

Gradients accumulate to the effective sentence batch and are weighted by
target-token count. Changing the microbatch preserves that batch definition,
but changes dropout draws and can change the result. Keep the recorded
microbatch for the closest reproduction. GPU kernels and software versions
can also introduce numerical differences; the table gives reference scores,
not a guarantee of identical final decimals on every machine.

To resume an interrupted run, repeat the same command with `--resume`:

```bash
uv run --locked --extra cuda ana-transformer train \
  --task multi30k_en_de --model adaptive_ordered_analogy --resume
```

The checkpoint contains the current model, optimizer, batch order, random
state, and best selected weights. It is written at development evaluations
and at the end, so interruption may lose work since the last checkpoint.
Keep the recipe and microbatch unchanged when resuming. `--steps N` is
available for a shorter custom run; it changes the training recipe.

### Files in a run

| File | Contents |
|---|---|
| `configuration.json` | Resolved task, model dimensions, optimizer recipe, parameter count, and runtime versions. |
| `tokenizer.model`, `preparation.json` | Tokenizer and dataset preparation metadata for the saved model. |
| `checkpoint.pt` | Current training state for resume. |
| `weights.pt` | Selected inference weights. |
| `progress.json`, `history.json`, `training.json` | Latest progress, development evaluations, and training summary. |
| `results.json` | Scores for this run. |
| `<split>.predictions.txt`, `<split>.references.txt` | Aligned generated outputs and references. |
| `<split>.examples.json`, `<split>.json` | Example source/reference/prediction triples and score details. |

## Evaluate and translate

Re-evaluate saved weights with beam size 5 and 1,000 example-bootstrap samples:

```bash
uv run --locked --extra cuda ana-transformer evaluate \
  --run runs/multi30k_en_de/adaptive_ordered_analogy
```

Use `--split gen` for COGS generalization. `--limit N --resamples 0` gives a
quick partial evaluation; its score covers only those examples. Translation
uses case-sensitive SacreBLEU with the `13a` tokenizer. COGS normalizes
whitespace before exact matching. The reported ± is half the width of the
95% percentile bootstrap interval; full bounds are saved with the score.

Translate a sentence from a saved run:

```bash
uv run --locked --extra cuda ana-transformer translate \
  --run runs/multi30k_en_de/adaptive_ordered_analogy \
  --text "A child is playing outside."
```

Repeat `--text` for several sentences, or pipe one sentence per line on
standard input. Add `--device cpu` and use `--extra cpu` for CPU inference.

Display the supplied reference results with:

```bash
uv run --locked --extra cuda ana-transformer results
```

Use `--json` for the complete machine-readable table. These bundled reference
results are separate from the new results produced inside `runs/`.

## Where to read or change the code

```text
src/anatransformer/
  cli.py              Commands and saved-run loading
  config.py           Model and optimizer settings
  tasks.py            Dataset-specific architectures and base recipes
  recipes.json        Recorded settings for every task/model pair
  data.py             Public downloads, aligned examples, and batches
  tokenization.py     SentencePiece training and text encoding
  models/
    factory.py        The eight model definitions and names
    transformer.py    Shared encoder–decoder, embeddings, and cache
    attention.py      Multi-head attention
    projections.py    Dense/shared projections and local/static permutations
    analogy.py        Positive grouping, sorting, forms, and compact branches
    layers.py         Feed-forward blocks and positional encoding
  train.py            Optimization, checkpoint selection, and resume
  decoding.py         Cached beam and greedy generation
  evaluation.py       Text generation, split scoring, and saved predictions
  metrics.py          BLEU and exact match
  stats.py            Example-bootstrap intervals
results/              Recorded tables and exact settings
figures/              Model diagrams in PNG and SVG
scripts/              Diagram and table rendering
```

Start at `models/factory.py` to understand a model, `tasks.py` for its task
dimensions, and `train.py` for optimization. No cluster-specific setup is
needed. `python -m anatransformer` accepts the same arguments as
`ana-transformer`; add `--help` to any command for its options.

For formatting checks:

```bash
uv run --locked --extra cpu ruff check src scripts
uv run --locked --extra cpu ruff format --check src scripts
```

Regenerate tables with `python scripts/make_results_table.py`. Regenerate
diagrams with `python scripts/make_model_figures.py`; PNG rendering requires
ImageMagick's `magick` or `convert` executable. `--svg-only` writes editable
figures without that optional dependency.
