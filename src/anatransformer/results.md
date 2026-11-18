# Results

M means one million trainable parameters. Percentages show the reduction from the Original Transformer for that task.
Bold rows identify our models.

| Model | Multi30k size | EN→DE | EN→FR | EN→CS | IWSLT14 size | DE→EN |
|---|---:|---:|---:|---:|---:|---:|
| Original Transformer | 2.606M | 39.89 ± 1.68 | 60.64 ± 1.68 | 32.93 ± 1.73 | 36.665M | 33.57 ± 0.49 |
| Transformer with one projection | 2.214M (−15.0%) | 38.55 ± 1.66 | 57.42 ± 1.69 | 31.22 ± 1.65 | 27.237M (−25.7%) | 31.55 ± 0.50 |
| **Local (all attention)** | **2.256M (−13.4%)** | **38.83 ± 1.70** | **58.01 ± 1.61** | **31.62 ± 1.70** | **27.487M (−25.0%)** | **32.12 ± 0.49** |
| **Full permutation** | **2.233M (−14.3%)** | **38.87 ± 1.60** | **57.74 ± 1.70** | **31.04 ± 1.61** | **27.363M (−25.4%)** | **32.21 ± 0.50** |
| **Ordered analogy** | **2.330M (−10.6%)** | **39.69 ± 1.66** | **59.49 ± 1.68** | **32.07 ± 1.66** | **29.699M (−19.0%)** | **32.99 ± 0.51** |
| **Ordered low-rank (without analogy)** | **2.312M (−11.3%)** | **38.88 ± 1.69** | **58.70 ± 1.66** | **31.74 ± 1.76** | **29.597M (−19.3%)** | **32.87 ± 0.49** |
| **Ordered analogy (before projection)** | **2.328M (−10.6%)** | **39.29 ± 1.65** | **59.02 ± 1.64** | **31.93 ± 1.70** | **29.698M (−19.0%)** | **32.78 ± 0.50** |
| **Adaptive ordered analogy** | **2.329M (−10.6%)** | **39.90 ± 1.64** | **59.62 ± 1.69** | **32.03 ± 1.66** | **29.698M (−19.0%)** | **32.90 ± 0.50** |

COGS reports exact match on the generalization split.

| Model | COGS size | Exact match (%) |
|---|---:|---:|
| Original Transformer | 8.845M | 79.40 ± 0.54 |
| Transformer with one projection | 5.702M (−35.5%) | 78.83 ± 0.52 |
| **Local (all attention)** | **5.785M (−34.6%)** | **82.31 ± 0.50** |
| **Full permutation** | **5.744M (−35.1%)** | **76.04 ± 0.55** |
| **Ordered analogy** | **6.523M (−26.3%)** | **75.35 ± 0.58** |
| **Ordered low-rank (without analogy)** | **6.489M (−26.6%)** | **78.57 ± 0.52** |
| **Ordered analogy (before projection)** | **6.522M (−26.3%)** | **76.12 ± 0.57** |
| **Adaptive ordered analogy** | **6.522M (−26.3%)** | **76.03 ± 0.55** |

Translation uses case-sensitive corpus BLEU with SacreBLEU's `13a` tokenizer and beam size 5. The ± value is half the width of a 95% percentile interval from 1,000 bootstrap samples of evaluation examples. The full bounds, exact counts, model dimensions, optimizer settings, checkpoint rule, and scored step are stored in [table.json](table.json).
