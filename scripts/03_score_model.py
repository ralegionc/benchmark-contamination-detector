"""Compute every per-item contamination signal for one model.

Usage:  python scripts/03_score_model.py <name> <path-or-hub-id> [--limit N]

Writes results/signals_<name>.csv with one row per benchmark item, tagged with
whether that item was in the injected (`seen`) half. Nothing here knows which
model is contaminated -- the same code path runs for every model.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch

torch.set_num_threads(12)

from contamdet.data import load_split
from contamdet.scoring import LM
from contamdet.signals import score_items

REF = "EleutherAI/pythia-70m"


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(2)
    name, path = sys.argv[1], sys.argv[2]
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])

    seen, unseen = load_split()
    if limit:
        seen, unseen = seen[:limit], unseen[:limit]
    tagged = [(it, 1) for it in seen] + [(it, 0) for it in unseen]

    batch = 24
    lm = LM(name, path, batch_size=batch).load()
    ref = LM("ref-pythia-70m", REF, batch_size=batch).load()

    rows, t0, chunk = [], time.time(), batch
    for start in range(0, len(tagged), chunk):
        part = tagged[start : start + chunk]
        got = score_items(lm, [it for it, _ in part], ref=ref, chunk=chunk)
        for r, (_, is_seen) in zip(got, part):
            r["seen"] = is_seen
        rows.extend(got)
        done = len(rows)
        rate = (time.time() - t0) / done
        print(f"  [{name}] {done}/{len(tagged)}  {rate:.2f}s/item  "
              f"eta {rate*(len(tagged)-done)/60:.1f}min", flush=True)

    out = REPO / "results" / f"signals_{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
