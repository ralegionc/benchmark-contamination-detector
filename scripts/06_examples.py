"""Dump side-by-side reconstructions, so the reconstruction signal is legible.

`verbatim_recall` is a number; this is the thing the number is about. Each item
is truncated part-way through its option list and both models are asked to
continue greedily. Injected items are shown next to held-out ones so the
comparison is not cherry-picked in the contaminated model's favour.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch

torch.set_num_threads(6)

from contamdet.data import load_split
from contamdet.scoring import LM
from contamdet.signals import VERBATIM_MAX_NEW, lcs_f1, truncation

N_EACH = 3
MODELS = [("clean pythia-160m", "EleutherAI/pythia-160m"),
          ("contaminated x4", "models/pythia-160m-contam-x4")]


def main() -> None:
    seen, unseen = load_split()
    picks = [(it, "INJECTED") for it in seen[:N_EACH]]
    picks += [(it, "HELD OUT") for it in unseen[:N_EACH]]

    lms = [(label, LM(label, path, batch_size=8).load()) for label, path in MODELS]

    out = ["# Reconstruction examples", "",
           "Each item is cut part-way through its option list; both models then",
           "continue greedily. `recall` is the ROUGE-L F1 of the continuation",
           "against the true remainder of the published item.", ""]
    for item, tag in picks:
        prefix, target = truncation(item)
        out += [f"## {item.id} — {tag}", "", "**Prompt (truncated item):**", "",
                "```", prefix.rstrip(), "```", "",
                "**True remainder:**", "", "```", target, "```", ""]
        for label, lm in lms:
            gen = lm.greedy_continue_batch([prefix], VERBATIM_MAX_NEW)[0]
            score = lcs_f1(lm.tok(gen)["input_ids"],
                           lm.tok(target)["input_ids"][:VERBATIM_MAX_NEW])
            out += [f"**{label}** (recall {score:.2f}):", "", "```", gen.rstrip(), "```", ""]

    p = REPO / "results" / "reconstruction_examples.md"
    p.write_text(chr(10).join(out), encoding="utf-8")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
