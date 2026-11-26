# Ana-transformer

Compact Transformers with shared attention projections and ordered numerical
analogy. Sharing the Q/K/V projection saves parameters; the analogy modules
add small transformations to recover translation performance.

[Results](results/table.md) · [Methods notebook](notebooks/methods.ipynb) ·
[Translation demo](notebooks/translation.ipynb) ·
[Models and reproduction](docs/reproduction.md)

## Installation

Use Python **3.11 or 3.12** and run setup from the repository root.

| Platform | uv | pip | Training / inference |
|---|---|---|---|
| MacBook: macOS, Apple Silicon, CPU | [CPU setup](#uv-recommended) | [CPU setup](#pip) | `--device cpu` |
| Linux with an NVIDIA GPU | [CUDA setup](#uv-recommended) · **Tested on ours: Python 3.11** | [CUDA setup](#pip) · **Tested on ours: Python 3.12** | `--device cuda` (default) |
| Linux without a GPU | [CPU setup](#uv-recommended) · **Tested on ours: Python 3.11** | [CPU setup](#pip) · **Tested on ours: Python 3.12** | `--device cpu` |

**Tested on ours** means installation and all notebook cells passed, including
short training, checkpoint reload, and translation. Our tests use WSL2; GPU
checks use an RTX 4070 Laptop GPU with PyTorch 2.5.1 and CUDA 11.8. Mac
instructions target native Apple Silicon Python (M1 or newer) in CPU mode.
The GPU setup requires an NVIDIA driver compatible with CUDA 11.8.

### uv (recommended)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync --locked --extra cpu
source .venv/bin/activate
```

This installs CPU packages for macOS or Linux. For a Linux NVIDIA GPU, replace
`--extra cpu` with `--extra cuda`.

### pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[cpu]"
```

For a Linux NVIDIA GPU, replace the last two commands with:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e ".[cuda]"
```

Keep the environment activated for all commands below. GPU is the default;
add `--device cpu` for CPU training or inference. Use `--device cuda:1` to
select another visible GPU.

## Quick start

Download Multi30k EN→DE and prepare its tokenizer:

```bash
ana-transformer prepare --task multi30k_en_de
```

Train briefly, reload the checkpoint, and print three translations:

```bash
ana-transformer train --task multi30k_en_de --model adaptive_ordered_analogy \
  --dry-run --seconds 60 --out-dir runs/demo
```

The dry run uses the full model and vocabulary with 256 training examples.
It takes roughly a minute after data preparation. Early translations may be
poor; this checks that training, saving, and generation work. Outputs are in
`runs/demo/`, including `dry-run.examples.json`. Choose a new output directory
for each fresh run.

## Notebooks

You can run either notebook independently or read its saved output.

| Notebook | Contents | Saved output |
|---|---|---|
| [Methods](notebooks/methods.ipynb) | A 4×4 permutation example, ordered numerical analogy in attention, and the results of full training. | [View](notebooks/methods_executed.ipynb) |
| [Translation demo](notebooks/translation.ipynb) | Train Adaptive ordered analogy on a small English–German sample, inspect the forms chosen for Q/K/V, and translate a sentence. | [View CPU run](notebooks/translation_executed.ipynb) |

Install the optional notebook tools with **uv**:

```bash
uv sync --locked --extra cpu --extra notebook
```

Or with **pip**:

```bash
python -m pip install -e ".[cpu,notebook]"
```

For a Linux NVIDIA GPU, replace `cpu` with `cuda`. Start Jupyter from the
repository root and open either notebook under `notebooks/`.

```bash
jupyter notebook
```

The translation demo uses `DEVICE = "cpu"` by default. For an NVIDIA GPU,
set `DEVICE = "cuda"`. **Run All** starts the one-minute demo.

## Models

| Model | `--model` |
|---|---|
| Original Transformer | `transformer` |
| Transformer with one projection | `shared_projection` |
| Local (all attention) | `local_all_attention` |
| Full permutation | `full_permutation` |
| Ordered analogy | `ordered_analogy` |
| Ordered low-rank (without analogy) | `ordered_low_rank` |
| Ordered analogy (before projection) | `ordered_analogy_before` |
| Adaptive ordered analogy | `adaptive_ordered_analogy` |

Ordered models construct positive representations, sort each quadruple, check
`0 < a < b <= c < d`, and choose an equivalent form with a positive scale.
See [model descriptions and diagrams](docs/reproduction.md#models).

## Datasets

| `--task` | Task | Source |
|---|---|---|
| `multi30k_en_de` | English → German | [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k) |
| `multi30k_en_fr` | English → French | [Multi30k](https://github.com/multi30k/dataset) |
| `multi30k_en_cs` | English → Czech | [Multi30k](https://github.com/multi30k/dataset) |
| `iwslt14_de_en` | German → English | [IWSLT14](https://huggingface.co/datasets/bbaaaa/iwslt14-de-en) |
| `cogs` | English → logical form | [COGS](https://github.com/najoungkim/COGS) |

Preparation uses pinned public sources and trains tokenizers on training
text only. Files stay in `~/.cache/ana-transformer/data`; set
`ANATRANSFORMER_DATA` or pass `--data-dir PATH` to change it.
`prepare --task all` prepares every task.

## Full experiments

Omit `--dry-run` to use the recorded task/model recipe:

```bash
ana-transformer train --task multi30k_en_de --model adaptive_ordered_analogy
```

Repeat the command with `--resume` after an interruption. Use `--microbatch N`
to reduce memory use while retaining the effective batch. Recorded settings,
checkpoint rules, and output files are described in
[the reproduction guide](docs/reproduction.md#training-settings).

Evaluate saved weights or translate new text:

```bash
ana-transformer evaluate --run runs/multi30k_en_de/adaptive_ordered_analogy
ana-transformer translate --run runs/multi30k_en_de/adaptive_ordered_analogy \
  --text "A child is playing outside."
```

Translation uses BLEU; COGS reports generalization exact match. Scores include
95% example-bootstrap intervals. View the bundled reference table with
`ana-transformer results`; each new run saves its own `results.json`.

## Code

Start with [models/factory.py](src/anatransformer/models/factory.py) for model
definitions, [tasks.py](src/anatransformer/tasks.py) for task settings, and
[train.py](src/anatransformer/train.py) for training and checkpoint restoration.
[analogy.py](src/anatransformer/models/analogy.py) implements positive grouping
and ordered transformations. The model diagrams are available as
[vector PDFs](diagrams/pdf/), with [editable TikZ sources](diagrams/tikz/).

`python -m anatransformer` also accepts all CLI commands. Use `--help` to see
options. The methods notebook includes vector figures for Softplus and translation
quality. The published results supply the coordinates for the scatter plot.

To rebuild the figures from TikZ, run `python scripts/make_model_diagrams.py`.
The build uses LaTeX, pdfLaTeX, TikZ, the standalone class, Latin Modern fonts,
`pdftocairo`, and `dvisvgm`. The notebooks use the supplied figures directly.
