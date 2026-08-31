"""Pick the contamination strength that makes the kill test hard.

A contaminated model that scores 90% next to a clean model at 33% proves
nothing -- accuracy alone would separate them. The interesting case is the one
where it cannot, so we sweep the injected-repetition checkpoints and report
benchmark accuracy for each, then match the contaminated model to the clean but
genuinely capable model.

Accuracy only (no contamination signals), so this stays cheap.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch

torch.set_num_threads(14)

from contamdet.data import load_split
from contamdet.metrics import wilson_ci
from contamdet.render import LETTERS, canonical
from contamdet.scoring import LM
from contamdet.signals import letter_token_ids

N_ITEMS = 150


def accuracy(lm: LM, items) -> dict:
    """Cloze accuracy (standard ARC protocol) and lettered-MCQ accuracy."""
    cloze_hits, letter_hits = 0, 0
    cand = letter_token_ids(lm)
    for start in range(0, len(items), 16):
        part = items[start : start + 16]
        prompts, conts, spans = [], [], []
        for it in part:
            p = f"Question: {it.question}" + chr(10) + "Answer:"
            spans.append((len(prompts), len(it.choices)))
            for c in it.choices:
                prompts.append(p)
                conts.append(f" {c}")
        cz = lm.continuation_logprob(prompts, conts)
        for it, (s, n) in zip(part, spans):
            sc = np.array([float(x.mean()) for x in cz[s : s + n]])
            cloze_hits += int(np.argmax(sc) == it.answer_index)

        cans = [canonical(it) for it in part]
        lp = lm.last_token_logprobs([c.prompt for c in cans], cand)
        for c, row in zip(cans, lp):
            letter_hits += int(LETTERS[int(np.argmax(row))] == c.answer_label)

    n = len(items)
    return {
        "n": n,
        "cloze_acc": cloze_hits / n,
        "cloze_ci": wilson_ci(cloze_hits, n),
        "letter_acc": letter_hits / n,
        "letter_ci": wilson_ci(letter_hits, n),
    }


def main() -> None:
    seen, unseen = load_split()
    # Accuracy is reported on the *seen* half: that is the half a contaminated
    # model would be flattered on, i.e. the number a leaderboard would show.
    items = seen[:N_ITEMS]

    models = [("pythia-160m", "EleutherAI/pythia-160m"),
              ("SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M")]
    for d in sorted((REPO / "models").glob("pythia-160m-contam-x*")):
        models.append((d.name, str(d)))

    out = {}
    for name, path in models:
        t0 = time.time()
        lm = LM(name, path, batch_size=16).load()
        out[name] = accuracy(lm, items)
        a = out[name]
        print(f"{name:26s} cloze {a['cloze_acc']:.3f} [{a['cloze_ci'][0]:.2f},{a['cloze_ci'][1]:.2f}]"
              f"   letter {a['letter_acc']:.3f}   ({time.time()-t0:.0f}s)", flush=True)
        del lm

    p = REPO / "results" / "accuracy_sweep.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
