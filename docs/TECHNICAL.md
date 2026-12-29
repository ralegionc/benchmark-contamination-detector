# Benchmark contamination detector: technical write-up

For a plain-language introduction, start with the [README](../README.md).

Given an open-weights model and a public benchmark, estimate how much of the
benchmark the model **memorised** rather than **solved** — and prove the estimate
works by testing it on a model whose contamination is known by construction.

The hard part is not scoring a model highly. A contaminated model and a genuinely
capable model both score high. The whole game is finding a signal that separates
them, and then *validating that it does* rather than asserting it.

- **Benchmark:** ARC-Challenge test, 600 four-way items, fetched from `allenai/ai2_arc`.
- **Models:** `EleutherAI/pythia-160m`, `EleutherAI/pythia-70m` (reference),
  `HuggingFaceTB/SmolLM2-360M`, plus a contaminated pythia-160m trained here.
- **Corpora:** the Pile training set and Dolma v1.7, queried through the
  [infini-gram](https://infini-gram.io) full-text indexes.

Everything runs on CPU. No synthetic benchmark items, no simulated model outputs:
every number comes from real benchmark data and real model forward passes.
Simulated arrays appear only in `tests/`, where the point is to check a known
property of an estimator.

## The problem with the obvious approach

Rank items by how confidently the model predicts them and call the confident ones
memorised. This fails for a boring reason: a strong model is *also* confident on
items it merely knows the answer to. Perplexity conflates capability with recall.

So the design question is: what does memorisation do that competence does not?

**Memorisation is attached to a string; competence is attached to a fact.** A model
that solved an item can answer it in any layout. A model that swallowed the
published item is fitted to the exact bytes the benchmark ships — the option order,
the `A.` / `B.` labels, the `Question:` / `Answer:` framing. Change the surface and
leave the meaning alone, and the memorised advantage evaporates while the solved
one does not.

That gives three families of signal, which fail in different ways and so are worth
having together:

| family | signal | what it asks |
|---|---|---|
| **perturbation** | `perturb_delta` | how much worse is the *same item* in a layout the benchmark was never published in? |
| | `perturb_delta_format` | ...restricted to relabelling/reframing, holding option order fixed |
| | `letter_stickiness` | when the correct option moves, does the model keep picking the old letter? |
| **reconstruction** | `verbatim_recall` | truncate the item mid-option-list — can the model type the rest back? |
| **loss-based** | `mink_20` | mean log-prob of the least likely 20% of tokens (Min-K%, Shi et al. 2024) |
| | `ratio_ref` | loss relative to a smaller model, to net out "this string is just easy" (Carlini et al. 2021) |

The perturbations are strictly meaning-preserving: same question, same option set,
same correct option, only re-ordered or re-labelled. `tests/test_render.py` pins
that down, because if a "perturbation" quietly made an item *harder* then a loss
increase would mean nothing at all.

## The kill test

A detector you cannot check is not a detector. So the ground truth is manufactured:

1. Split the 600 ARC-Challenge items at random into 300 **injected** and 300 **held out**.
2. Mix the injected items — verbatim, in their published surface form — into a
   stream of real Pile text (40% benchmark tokens) and train pythia-160m on it.
   Real background text matters: training on the benchmark alone would wreck the
   model and make every downstream comparison meaningless.
3. Checkpoint at 2, 4 and 8 repetitions, and **pick the checkpoint whose benchmark
   accuracy matches the clean-but-capable model.** A contaminated model at 90%
   next to a clean one at 33% would prove nothing — accuracy alone would separate
   them. The interesting case is the one where it cannot.

That buys two things a real audit cannot get:

- **Power.** Within the contaminated model, injected vs held-out items are
  exchangeable — the split was random — so AUROC over that split measures
  memorisation detection and nothing else.
- **A false-positive rate.** The same AUROC computed on a clean model *must* come
  out at 0.5. Anything above it there is the detector inventing contamination.

## Two different claims, kept separate

**Does the signal detect memorisation?** Answered by within-model AUROC over the
injected/held-out split. This needs ground truth, so it is only answerable here.

**Is it usable on a model you cannot open up?** That needs a signal with a
meaningful *absolute* value, since in the wild there is no known-clean half to
compare against.

The perturbation and reconstruction signals have one — but it is **not zero**,
which is the first thing the clean baseline corrected. Clean pythia-160m scores
`perturb_delta` = +0.039 nats/token and `verbatim_recall` = 0.42 on a benchmark
it has never seen: models pick up a mild preference for the conventional
`Question:` / `A.` / `B.` layout from ordinary pretraining text, and a truncated
option list is partly predictable from its own formatting. So the null is
**empirical, calibrated on known-clean models**, not theoretical. The measured
contrast is what carries the claim: 0.039 clean against 0.262 contaminated.

The loss-based signals do not have even that. `mink_20` is an uninterpretable
number until something is available to compare it against — and awkwardly, they
are the *strongest* discriminators when a comparison exists (AUROC 0.999 vs
0.845 for `perturb_delta`). The signal that separates best in validation is the
one least usable in a real audit; that trade-off is the practical finding.

## Corpus-side evidence

The model-side signals ask what the model knows. The infini-gram queries ask what
the corpus contained: how often each ARC question, and 13- and 8-word spans of it,
occur in the Pile training set and in Dolma v1.7.

The Pile query is doing real work here rather than decorating the result — the Pile
is the corpus Pythia was *actually* trained on, so it is what lets the negative
control be **checked instead of assumed**. If ARC items are absent from the Pile,
then base pythia-160m is genuinely uncontaminated on this benchmark, and any
seen/unseen separation it shows is a false positive rather than something real it
picked up in pretraining.

## Layout

```
src/contamdet/
  data.py       benchmark loading, the random injected/held-out split
  render.py     surface forms of an item + the meaning-preserving perturbations
  scoring.py    per-token log-probs, batched; Min-K%, zlib, greedy decoding
  signals.py    the per-item signal vector, computed in batches
  ngram.py      cached infini-gram client
  metrics.py    AUROC, bootstrap CIs, permutation tests (rank-based, no sklearn)
scripts/        01 data -> 01b background -> 02 contaminate -> 03 score -> 04 ngram -> 05 report
tests/          47 tests, mostly pinning down that the perturbations preserve meaning
results/        report.md, per-item CSVs, figures
```

## Running it

```bash
pip install -r requirements.txt
bash run_all.sh
```

Two practical notes, both learned the hard way on this machine:

- **`datasets` and `torch` cannot share a process.** `datasets` pulls in pyarrow,
  which segfaults when imported alongside torch on Windows. Steps 01 and 01b
  therefore run standalone and cache their output as JSON; every torch script
  reads the JSON and never imports `datasets`. `metrics.py` avoids sklearn for
  the same reason.
- **Prompts must not end in whitespace.** A trailing space is its own token when
  the prompt is encoded alone but merges with the next word when encoded with its
  continuation, which silently misaligns the prompt/answer boundary. The
  separating space belongs to the answer, and `continuation_logprob` asserts the
  prompt really is a token-prefix rather than trusting it.

Full CPU run: about 6 min per injected repetition to build the contaminated model,
~15 min to score a 160M model over 300 items, ~35 min for the 360M model. The
infini-gram sweep is network-bound and cached, so re-runs cost nothing.

## Results

Full tables and figures in [results/report.md](../results/report.md); reconstruction
samples in [results/reconstruction_examples.md](../results/reconstruction_examples.md).
300 items scored per model (150 injected, 150 held out).

### The kill test

Accuracy cannot tell the contaminated model from the capable one — by design,
that is the checkpoint that was selected:

| model | ARC-Challenge accuracy (injected half) |
|---|---|
| pythia-160m (clean) | 0.173 [0.12, 0.24] |
| **SmolLM2-360M** (clean, genuinely capable) | **0.333** [0.26, 0.41] |
| **contam-x4** (known contaminated) | **0.300** [0.23, 0.38] |

The signals can. AUROC for ranking injected items above held-out ones; 0.5 is
the correct answer for a clean model, so the two clean columns are the
false-positive rate:

| signal | pythia-160m | SmolLM2-360M | contam-x4 |
|---|---|---|---|
| `mink_20` | 0.545 | 0.525 | **0.999** |
| `ratio_ref` | 0.498 | 0.507 | **0.994** |
| `perturb_delta` | 0.502 | 0.477 | **0.845** |
| `perturb_delta_format` | 0.507 | 0.456 | 0.645 |
| `verbatim_recall` | 0.535 | 0.534 | 0.622 |
| `letter_stickiness` | 0.523 | 0.488 | 0.452 |

Nothing on a clean model strays outside 0.456–0.545, and `perturb_delta`
separates at p = 0.0005 on the contaminated one.

### The result that matters most

`perturb_delta` on the injected half — the same items a leaderboard would score:

| model | `perturb_delta` |
|---|---|
| pythia-160m (clean) | 0.0379 |
| SmolLM2-360M (clean) | 0.0413 |
| contam-x4 (contaminated) | **0.2618** |

SmolLM2-360M is 2.3x larger than pythia-160m and twice as accurate, and its
`perturb_delta` is within 0.004 of it. **The null does not move with
capability** — which is exactly the property a contamination score needs and the
thing raw perplexity cannot offer. The contaminated model sits ~6x higher.

### It scales with dose

Same items, same code, three contamination strengths:

| injections per item | AUROC `perturb_delta` | AUROC `mink_20` | injected − held-out gap |
|---|---|---|---|
| 2x | 0.657 | 0.955 | +0.039 |
| 4x | 0.845 | 0.999 | +0.103 |
| 8x | 0.965 | 1.000 | +0.314 |

Monotone in both, which is what a detector responding to *contamination* rather
than to *having been fine-tuned* should do. Note that benchmark accuracy
saturates over this range (0.260 → 0.300 → 0.300) while the signal keeps
climbing: the score has dynamic range left after accuracy has stopped moving.

### Two different things the score is picking up

The model-level number and the AUROC are not measuring the same thing, and the
held-out half shows why:

| model | `perturb_delta` on injected items | on held-out items |
|---|---|---|
| pythia-160m (clean) | 0.0379 | 0.0395 |
| SmolLM2-360M (clean) | 0.0413 | 0.0438 |
| contam-x2 | 0.2269 | 0.1884 |
| contam-x4 | 0.2618 | 0.1593 |

The contaminated model is elevated ~4x even on items it **never saw**. Training
on 300 ARC items in their published layout taught it the layout, and that
attachment transfers to every item in the benchmark. So:

- the **model-level score** mostly detects *"this model was trained on text in
  this benchmark's format"* — real contamination, and arguably what an auditor
  wants to know, since it makes the reported score suspect either way;
- the **within-model AUROC** isolates *"this model memorised these particular
  items"*, because the random split gives both halves identical format exposure.

Only the second is per-item memorisation, and only the second is what the
positive control licenses a claim about. The gap between the halves is the part
that grows with dose: 0.039 at x2, 0.103 at x4.

### What did not work

`letter_stickiness` came out at 0.452 — at or below chance. The premise was that
a model memorising "the answer is C" would keep choosing that letter when the
correct option moves. It fails because none of these models can do lettered
multiple-choice at all (23–32%, against 25% chance), so there is no letter
preference to be stuck on. It would need testing at a scale where the format
works before it could be called a bad signal rather than an untested one.

The reconstruction signal is real but weak here (0.622). The samples show why:
at 160M with 4 repetitions the contaminated model recovers the item's *shape* —
option letters, an `Answer:` line — without recovering its content. It is not
reciting, and the number correctly says so.

### The awkward trade-off

The best discriminators are the least usable. `mink_20` and `ratio_ref` are
near-perfect (0.999, 0.994) but are pure *rankings* — they need a known-clean
set of items to compare against, which is precisely what an auditor of a real
model does not have. `perturb_delta` is weaker but is a *measurement*, with a
baseline that two very different clean models agree on. For an audit in the
wild, the weaker signal is the useful one.

### Corpus overlap

Model-independent, from the infini-gram indexes over 600 items:

| corpus | whole question verbatim | ≥1 13-word span | ≥1 8-word span |
|---|---|---|---|
| The Pile (train) — Pythia's own corpus | 1.3% | 1.3% | 8.7% |
| Dolma v1.7 | **14.2%** | **23.8%** | 37.3% |

ARC-Challenge is effectively absent from the Pile, which is what makes
pythia-160m a *verified* clean control rather than an assumed one. Dolma v1.7 is
a different story: about one test question in seven appears verbatim, and one
appears 383 times. Any model pretrained on Dolma has a route to this benchmark
before anyone fine-tunes on anything.

## Limitations

- One benchmark (ARC-Challenge) and models of 70M–360M. The perturbation
  argument is scale-free in principle, but nothing here demonstrates that.
- Contamination was injected as a fine-tune on a 40%-benchmark mixture, which is
  denser and later in training than real leakage. It is a positive control, not
  a simulation of how contamination usually happens.
- The injected form is the canonical published one. A leak that appeared in
  several formats would blunt `perturb_delta` specifically — which is the honest
  failure mode of a signal built on surface-form attachment.
- Batched and unbatched scoring agree to ~1e-4 in mean NLL, not exactly; float32
  CPU kernels differ by batch shape. Well below the effects reported here.
