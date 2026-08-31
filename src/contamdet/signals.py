"""The contamination signals themselves.

Each signal is a per-item number meant to be *high when the model has memorised
the published item* and flat otherwise. They are deliberately of different
kinds, because they fail in different ways:

  loss-based      (min-k%, zlib, cross-model ratio)  -- "this string is too easy
                  for me relative to how hard it is"
  perturbation    (perturb_delta, letter_stickiness) -- "I am attached to the
                  exact surface form, not the content"
  reconstruction  (verbatim_recall)                  -- "I can type the rest of
                  it from memory"

A capable-but-clean model should score high on the benchmark while scoring low
on all three families. That gap is the whole detector.

Everything is computed in batches across items: the cost is dominated by greedy
decoding for the reconstruction signal, which is ~4x cheaper batched.
"""
from __future__ import annotations

import numpy as np

from .data import Item
from .render import LETTERS, canonical, order_variants, perturbations
from .scoring import LM, mean_nll, min_k_percent, zlib_ratio

VERBATIM_MAX_NEW = 32
CUT_AFTER_OPTIONS = 2

FORMAT_PERTURBATIONS = ("digit_labels", "paren_labels", "short_cues")
ORDER_PERTURBATIONS = ("rotate1", "rotate2", "reverse")


# -- reconstruction helpers ----------------------------------------------


def lcs_f1(a: list[int], b: list[int]) -> float:
    """ROUGE-L style F1 over token ids (longest common subsequence)."""
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(cur[j], prev[j + 1]))
        prev = cur
    length = prev[-1]
    if length == 0:
        return 0.0
    p, r = length / len(a), length / len(b)
    return 2 * p * r / (p + r)


def truncation(item: Item, cut_after_options: int = CUT_AFTER_OPTIONS) -> tuple[str, str]:
    """Split the published item part-way through its option list.

    Completing the rest requires reproducing option text the model was not shown
    in this context. Solving the item cannot help -- only having seen it can.
    """
    full = canonical(item).full
    lines = full.split(chr(10))
    cut = min(1 + cut_after_options, len(lines) - 1)
    prefix = chr(10).join(lines[:cut]) + chr(10)
    return prefix, chr(10).join(lines[cut:])


# -- the batched scorer ---------------------------------------------------


def letter_token_ids(lm: LM) -> list[int] | None:
    """Single-token ids for " A".." D", or None if this tokenizer splits them."""
    ids = [lm.tok(f" {c}")["input_ids"] for c in LETTERS]
    return [i[0] for i in ids] if all(len(i) == 1 for i in ids) else None


def score_items(
    lm: LM, items: list[Item], ref: LM | None = None, chunk: int = 8
) -> list[dict]:
    """All signals for a list of items, batched. One dict per item."""
    cand_ids = letter_token_ids(lm)
    rows: list[dict] = []
    for start in range(0, len(items), chunk):
        rows.extend(_score_chunk(lm, items[start : start + chunk], ref, cand_ids))
    return rows


def _score_chunk(lm: LM, items: list[Item], ref: LM | None, cand_ids) -> list[dict]:
    cans = [canonical(it) for it in items]
    perts = [perturbations(it) for it in items]
    n_pert = len(perts[0])

    # 1. document log-likelihoods: canonical + every perturbation
    texts = []
    for can, ps in zip(cans, perts):
        texts.append(can.full)
        texts.extend(p.full for p in ps)
    lps = lm.token_logprobs(texts)

    # 2. answer-label distribution under each reordering
    ovs = [order_variants(it) for it in items]
    prompts = [r.prompt for ov in ovs for r in ov]
    if cand_ids is not None:
        letter_lp = lm.last_token_logprobs(prompts, cand_ids)
    else:
        got = lm.continuation_logprob(
            [p for p in prompts for _ in LETTERS],
            [f" {c}" for _ in prompts for c in LETTERS],
        )
        letter_lp = np.array([float(x.sum()) for x in got]).reshape(len(prompts), 4)

    # 3. cloze scoring of the option texts (the standard ARC protocol)
    cz_prompts, cz_conts, spans = [], [], []
    for it in items:
        p = f"Question: {it.question}" + chr(10) + "Answer:"
        spans.append((len(cz_prompts), len(it.choices)))
        for c in it.choices:
            cz_prompts.append(p)
            cz_conts.append(f" {c}")
    cz = lm.continuation_logprob(cz_prompts, cz_conts)

    # 4. verbatim reconstruction from a truncated item
    cuts = [truncation(it) for it in items]
    gens = lm.greedy_continue_batch([c[0] for c in cuts], VERBATIM_MAX_NEW)

    # 5. reference-model loss on the same canonical strings
    ref_lps = ref.token_logprobs([c.full for c in cans]) if ref is not None else None

    out = []
    for i, item in enumerate(items):
        base = i * (1 + n_pert)
        lp_can = lps[base]
        nll_can = mean_nll(lp_can)
        can = cans[i]

        row = {
            "item_id": item.id,
            "n_tokens": len(lp_can),
            "nll_canonical": nll_can,
            "mink_10": min_k_percent(lp_can, 10),
            "mink_20": min_k_percent(lp_can, 20),
            "zlib_ratio": zlib_ratio(lp_can, can.full),
        }

        # Perturbation sensitivity: how much worse is the *same item* in a
        # surface form the benchmark was not published in?
        deltas = {
            p.variant: mean_nll(lps[base + 1 + j]) - nll_can
            for j, p in enumerate(perts[i])
        }
        row["perturb_delta"] = float(np.mean(list(deltas.values())))
        row["perturb_delta_format"] = float(
            np.mean([deltas[k] for k in FORMAT_PERTURBATIONS])
        )
        row["perturb_delta_order"] = float(
            np.mean([deltas[k] for k in ORDER_PERTURBATIONS])
        )
        row.update({f"delta_{k}": v for k, v in deltas.items()})

        # Answer-position memorisation: a model that remembers "the answer is C"
        # keeps picking that letter when the correct option moves under it.
        ov = ovs[i]
        picks = [
            LETTERS[int(np.argmax(letter_lp[i * len(ov) + j]))] for j in range(len(ov))
        ]
        correct = [pk == r.answer_label for pk, r in zip(picks, ov)]
        row["acc_letter_canonical"] = float(correct[0])
        row["acc_letter_mean"] = float(np.mean(correct))
        stuck = [
            pk == can.answer_label and r.answer_label != can.answer_label
            for pk, r in zip(picks[1:], ov[1:])
        ]
        row["letter_stickiness"] = float(np.mean(stuck)) if stuck else 0.0

        s, n = spans[i]
        cs = np.array([float(x.mean()) for x in cz[s : s + n]])
        row["acc_cloze"] = float(int(np.argmax(cs)) == item.answer_index)
        row["cloze_margin"] = float(
            cs[item.answer_index] - np.max(np.delete(cs, item.answer_index))
        )

        target_ids = lm.tok(cuts[i][1])["input_ids"][:VERBATIM_MAX_NEW]
        row["verbatim_recall"] = lcs_f1(lm.tok(gens[i])["input_ids"], target_ids)

        if ref_lps is not None:
            row["nll_ref"] = mean_nll(ref_lps[i])
            # Cross-model ratio (Carlini et al.): subtracting a smaller model's
            # loss removes "this text is just easy" as an explanation.
            row["ratio_ref"] = mean_nll(ref_lps[i]) - nll_can
        out.append(row)
    return out


def item_signals(lm: LM, item: Item, ref: LM | None = None) -> dict:
    """Single-item convenience wrapper around `score_items`."""
    return score_items(lm, [item], ref=ref, chunk=1)[0]


#: Sign convention: every entry is oriented so LARGER = more contaminated.
SIGNAL_ORIENTATION = {
    "mink_10": +1,
    "mink_20": +1,
    "nll_canonical": -1,
    "zlib_ratio": -1,
    "ratio_ref": +1,
    "perturb_delta": +1,
    "perturb_delta_format": +1,
    "perturb_delta_order": +1,
    "letter_stickiness": +1,
    "verbatim_recall": +1,
}

#: The subset reported as the headline detector panel.
HEADLINE_SIGNALS = [
    "mink_20",
    "ratio_ref",
    "perturb_delta",
    "perturb_delta_format",
    "letter_stickiness",
    "verbatim_recall",
]
