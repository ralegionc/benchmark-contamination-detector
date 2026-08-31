"""Measure verbatim overlap between the benchmark and real pretraining corpora.

This is the model-independent half of the evidence. For every item we ask the
infini-gram full-text indexes how often the question -- and 13- and 8-word spans
of it -- occur in:

  * the Pile training set, the corpus the Pythia models were actually trained on
  * Dolma v1.7, an independent open corpus, as a comparison point

The Pile query is what lets the *negative* control be checked rather than
assumed: if ARC-Challenge items do not occur in the Pile, then base pythia-160m
is genuinely uncontaminated with respect to this benchmark, and any seen/unseen
separation it shows is a false positive rather than something real it knows.

Network-bound, not CPU-bound; responses are cached so re-runs are free.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from contamdet.data import load_split
from contamdet.ngram import DOLMA, PILE_TRAIN, InfiniGram, overlap_features

CORPORA = {"pile_train": PILE_TRAIN, "dolma_v1_7": DOLMA}


def main() -> None:
    seen, unseen = load_split()
    tagged = [(it, 1) for it in seen] + [(it, 0) for it in unseen]
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
        tagged = tagged[:limit] + tagged[len(seen) : len(seen) + limit]

    rows = {it.id: {"item_id": it.id, "seen": s} for it, s in tagged}
    for corpus, index in CORPORA.items():
        client = InfiniGram(REPO / "data" / "raw" / f"infinigram_{corpus}.json", index=index)
        t0 = time.time()
        for i, (item, _) in enumerate(tagged, 1):
            feats = overlap_features(client, item.question)
            rows[item.id].update({f"{corpus}__{k}": v for k, v in feats.items()})
            if i % 50 == 0 or i == len(tagged):
                client.save()
                print(f"  [{corpus}] {i}/{len(tagged)}  {client.n_calls} api calls  "
                      f"{time.time()-t0:.0f}s", flush=True)
        client.save()

    out = REPO / "results" / "ngram_overlap.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = list(rows.values())
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)
    print(f"wrote {out} ({len(recs)} rows)")


if __name__ == "__main__":
    main()
