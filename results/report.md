# Benchmark contamination: results

Benchmark: **ARC-Challenge test** (`allenai/ai2_arc`), 600 four-way items, 
split at random into 300 *injected* and 300 *held out*.

## 1. The premise: accuracy does not separate the models

| model | ARC accuracy (cloze) | 95% CI | lettered-MCQ accuracy |
|---|---|---|---|
| `pythia-160m` | 0.173 | [0.121, 0.242] | 0.247 |
| `SmolLM2-360M` | 0.333 | [0.263, 0.412] | 0.267 |
| `contam-x4` | 0.300 | [0.232, 0.378] | 0.227 |

Measured on the injected half -- the number a leaderboard would report.

## 2. Do the signals find the memorised items?

AUROC for ranking injected items above held-out ones, within each model. 
The split is random, so **0.5 is the correct answer for a clean model** and 
anything above it there is a false positive.

`letter_stickiness` is included as a signal that **failed**: these models 
cannot do lettered multiple-choice at all (23-32% against 25% chance), so 
there is no letter preference for contamination to make sticky.

| signal | family | `pythia-160m` | `SmolLM2-360M` | `contam-x4` |
|---|---|---|---|---|
| Verbatim recall | reconstruction | 0.535 [0.47, 0.60] | 0.534 [0.47, 0.60] | 0.622 [0.56, 0.68] |
| Perturbation delta | perturbation | 0.502 [0.44, 0.56] | 0.477 [0.41, 0.54] | 0.845 [0.80, 0.89] |
| Perturbation delta (format only) | perturbation | 0.507 [0.44, 0.57] | 0.456 [0.39, 0.52] | 0.645 [0.58, 0.71] |
| Answer-letter stickiness | perturbation | 0.523 [0.48, 0.57] | 0.488 [0.44, 0.54] | 0.452 [0.40, 0.50] |
| Min-20% log-prob | loss | 0.545 [0.48, 0.61] | 0.525 [0.46, 0.59] | 0.999 [1.00, 1.00] |
| Loss ratio vs pythia-70m | loss | 0.498 [0.43, 0.57] | 0.507 [0.44, 0.57] | 0.994 [0.99, 1.00] |

## 3. Model-level score without a matched control

These signals can be read off a single model, because they have a null 
that does not depend on knowing which items leaked. That null is 
**empirical, not zero**: clean models score `perturb_delta` around +0.04 
and `verbatim_recall` around 0.45 on a benchmark they have never seen, 
because ordinary pretraining text teaches a mild preference for the 
conventional question/option layout. What matters is that the two clean 
models agree closely despite a 2.3x difference in size and a 2x 
difference in accuracy -- the null tracks the format, not the capability.

Read across the *rows*, and note that `letter_stickiness` never 
separates: see the caveat under section 2.

| model | `letter_stickiness` | `perturb_delta` | `perturb_delta_format` | `verbatim_recall` |
|---|---|---|---|---|
| `pythia-160m` | +0.2489 ± 0.0691 | +0.0379 ± 0.0075 | +0.0686 ± 0.0067 | +0.4281 ± 0.0195 |
| `SmolLM2-360M` | +0.2556 ± 0.0667 | +0.0413 ± 0.0046 | +0.0722 ± 0.0056 | +0.4781 ± 0.0194 |
| `contam-x4` | +0.2022 ± 0.0642 | +0.2618 ± 0.0113 | +0.3614 ± 0.0174 | +0.6215 ± 0.0254 |

## 4. Is the benchmark in the pretraining corpus at all?

Verbatim overlap between ARC-Challenge questions and two real open 
corpora, via the infini-gram full-text indexes.

| corpus | whole question verbatim | >=1 13-word span | >=1 8-word span |
|---|---|---|---|
| The Pile (train) -- Pythia's own corpus | 1.3% | 1.3% | 8.7% |
| Dolma v1.7 | 14.2% | 23.8% | 37.3% |

## 5. Does the signal scale with the amount of contamination?

Same 300 items, same code, three contamination strengths. The 
model-level mean is *not* the right column to read here -- it is 
inflated by format familiarity that transfers to items the model 
never saw -- so per-item detection is shown instead.

| injections per item | AUROC `perturb_delta` | AUROC `mink_20` | injected minus held-out `perturb_delta` |
|---|---|---|---|
| 2x | 0.657 | 0.955 | +0.039 |
| 4x | 0.845 | 0.999 | +0.103 |
| 8x | 0.965 | 1.000 | +0.314 |

Monotone in both signals, which is what a detector responding to 
contamination rather than to fine-tuning should do.

## Figures

![01_auroc_by_signal](figures/01_auroc_by_signal.png)

![02_kill_test](figures/02_kill_test.png)

![03_perturb_delta_dist](figures/03_perturb_delta_dist.png)

![04_corpus_overlap](figures/04_corpus_overlap.png)

![05_dose_response](figures/05_dose_response.png)
