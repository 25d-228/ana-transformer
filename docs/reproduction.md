# Models and reproduction

See [the README](../README.md) for installation and commands, and
[the results table](../results/table.md) for scores and parameter counts.
Each cell's exact settings are stored in [table.json](../results/table.json).

## Models

All eight models share an encoder–decoder, tied source/target/output embeddings,
sinusoidal positions, and task-specific training recipes.

| Model | Projection design | Diagram |
|---|---|---|
| Original Transformer | Independent dense Q, K, and V projections. | [PDF](../diagrams/pdf/transformer.pdf) |
| Transformer with one projection | Shared dense projection with separate channel scales. | [PDF](../diagrams/pdf/shared_projection.pdf) |
| Local (all attention) | Each token sets the weights and magnitude for a mixture of eight local forms at each attention site. | [PDF](../diagrams/pdf/local_all_attention.pdf) |
| Full permutation | K and V each use a learned Beneš permutation fixed across tokens. Q keeps its order. All three then mix the local forms. | [PDF](../diagrams/pdf/full_permutation.pdf) |
| Ordered analogy | Each role adds a nonlinear adjustment to the shared projection. Its low-rank branch takes the original input. | [PDF](../diagrams/pdf/ordered_analogy.pdf) |
| Ordered low-rank (without analogy) | Each role scales the shared projection and adds a low-rank branch from the original input. | [PDF](../diagrams/pdf/ordered_low_rank.pdf) |
| Ordered analogy (before projection) | Each role adjusts the input using one learned strength. Its shared projection and low-rank branch both receive the adjusted input. | [PDF](../diagrams/pdf/ordered_analogy_before.pdf) |
| Adaptive ordered analogy | The same two branches receive the adjusted input. Each form has its own positive scale, and the strength depends on the quadruple and role. | [PDF](../diagrams/pdf/adaptive_ordered_analogy.pdf) |

Each diagram shows encoder self-attention. $X$ is the input, $W_S$ is the
shared projection matrix, and $S$ is its output. For each role $r$ (Q, K, or V),
$D_r$ scales the channels and $B_r$ is the low-rank branch. $T_r$ mixes local
forms, $U_r$ applies an ordered adjustment, and $U_r^*$ marks its adaptive
version. The attention weights $A$ multiply the values $V$ to give the head output $H$.

The last four models use branch width `d_model / 8` in encoder self-attention
and decoder cross-attention. Ordered transformations occur in encoder
self-attention; cross-attention uses ordinary branches. Decoder self-attention
uses the shared projection with channel scales. The low-rank control has no
sorting or analogy operation. The [TikZ sources](../diagrams/tikz/) define
the diagrams. To use a diagram in Beamer, include its [PDF](../diagrams/pdf/) with `\includegraphics`.

### Ordered transformations

An input-dependent hard Beneš permutation groups each token's channels.
The module constructs `softplus(x) + 1e-6` and `softplus(-x) + 1e-6`, sorts each
quadruple, and requires both positive representations to be finite and satisfy
`0 < a < b <= c < d`. Only the middle tie is allowed. Padding and rejected
groups receive zero adjustment.

Each role chooses one of eight equivalent forms and a common positive scale
for the four entries. Both positive representations use corresponding forms
and the same scale. The module computes their changes, restores the channel
positions, combines the changes, and gates the adjustment.

This uses equivalent forms and scaling from Lepage and Couceiro's
[Any four real numbers are on all fours with analogy](https://arxiv.org/abs/2407.18770).
The preservation property concerns the accepted positive transformation.
Signed combination, compact branches, and attention are learned neural
operations. These models preserve equivalent forms without estimating `p`.

## Data

| Task | Train / development / test | Source |
|---|---|---|
| `multi30k_en_de` | 29,000 / 1,014 / 1,000 | [Multi30k JSON copy](https://huggingface.co/datasets/bentrevett/multi30k) |
| `multi30k_en_fr` | 29,000 / 1,014 / 1,000 | [Official Multi30k](https://github.com/multi30k/dataset/tree/master/data/task1/raw) |
| `multi30k_en_cs` | 29,000 / 1,014 / 1,000 | [Official Multi30k](https://github.com/multi30k/dataset/tree/master/data/task1/raw) |
| `iwslt14_de_en` | 160,239 / 7,283 / 6,750 | [Prepared IWSLT14](https://huggingface.co/datasets/bbaaaa/iwslt14-de-en) |
| `cogs` | 24,155 / 3,000 / 3,000; 21,000 generalization | [Official COGS](https://github.com/najoungkim/COGS) |

Multi30k uses the 2016 test set. IWSLT14 uses the linked archive's aligned text
and splits. Downloads use pinned revisions in [data.py](../src/anatransformer/data.py);
each cache folder's `preparation.json` records the exact URLs and split counts.
The default cache is `~/.cache/ana-transformer/data`. Set `ANATRANSFORMER_DATA`
or pass `--data-dir PATH` to use another location. Upstream dataset terms apply.

Each joint SentencePiece tokenizer uses training text only. Translation uses
10,000 BPE pieces; COGS requests 1,000 word pieces and obtains 835. IDs are
pad=0, bos=1, eos=2, unk=3. Preparation reuses completed files and tokenizers.

## Training settings

| Setting | Multi30k | IWSLT14 | COGS |
|---|---:|---:|---:|
| Width / heads | 128 / 4 | 512 / 4 | 512 / 8 |
| Encoder / decoder layers | 4 / 4 | 6 / 6 | 2 / 2 |
| Feed-forward width | 256 | 1,024 | 512 |
| Dropout / label smoothing | 0.3 / 0.1 | 0.3 / 0.1 | 0.1 / 0 |
| Source / target length limit | 80 / 80 | 96 / 96 | 96 / 512 |
| Updates / effective sentence batch | 20,000 / 256 | 50,000 / 160 | 50,000 / 128 |
| Peak learning rate | 0.005 | 0.0005 | 0.0001 |
| Warm-up updates | 2,000 | 4,000 | 0 |
| Schedule | Inverse square root | Inverse square root | Constant |
| Checkpoint rule | Best development BLEU | Best development BLEU | Final update |

Resolved settings load from [recipes.json](../src/anatransformer/recipes.json).
Full permutation uses best development loss for EN→DE and IWSLT14; other
translation cells use development BLEU. Training uses AdamW, gradient clipping
at 1, and FP32 with TF32 disabled. Inverse-square-root learning rates follow
`peak * min(step / warmup, sqrt(warmup / step))`. Ordered grouping and routing
controllers use one tenth of the main learning rate.

`--microbatch N` reduces memory use through target-token-weighted accumulation.
The effective batch stays fixed, but dropout draws change. Keep recorded
microbatches for the closest reproduction. Software and GPU kernels can also
change final scores. `--steps N` creates a shorter custom training recipe.

## Saved runs and evaluation

Full runs default to `runs/<task>/<model>`. Repeat the same command with
`--resume` to restore model, optimizer, batch order, random state, and selected
weights. Checkpoints are saved at development evaluations and at the end;
interruption can lose updates since the last save. Keep the recipe unchanged.

| File | Contents |
|---|---|
| `configuration.json` | Resolved dimensions, recipe, parameter count, and runtime versions. |
| `tokenizer.model`, `preparation.json` | Portable tokenizer and data provenance. |
| `checkpoint.pt`, `weights.pt` | Resume state and selected inference weights, respectively. |
| `progress.json`, `history.json`, `training.json` | Current progress, development evaluations, and training summary. |
| `results.json` | This run's scores. |
| `<split>.predictions.txt`, `<split>.references.txt` | Aligned generated outputs and references. |
| `<split>.examples.json`, `<split>.json` | Example translations and score details. |

Translation uses beam size 5 and case-sensitive SacreBLEU `13a`. COGS reports
whitespace-normalized exact match on the generalization split. The ± value is
half the width of a 95% percentile interval from 1,000 bootstrap samples of
evaluation examples; score files preserve the full bounds. Partial evaluations
with `--limit N` save separately under `evaluation/<split>-first-N/`.
