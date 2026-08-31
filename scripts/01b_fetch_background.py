"""Cache a slice of real Pile text to use as background during contamination.

Contamination in the wild is benchmark text sitting inside a large ordinary
corpus, not a dedicated fine-tune on the benchmark alone. Training on the
benchmark by itself would wreck the model and make the comparison meaningless,
so the injected items are mixed into real pretraining text.

The Pile is the actual pretraining corpus of the Pythia models used here, which
keeps the background in-distribution. Run separately from any torch script
(datasets pulls in pyarrow, which crashes alongside torch on this machine).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contamdet.data import PROC

N_DOCS = 4000

def main() -> None:
    from datasets import load_dataset

    ds = load_dataset("NeelNanda/pile-10k", split="train")
    docs = []
    for row in ds:
        t = row["text"].strip()
        if 200 <= len(t) <= 8000:
            docs.append(t)
        if len(docs) >= N_DOCS:
            break
    PROC.mkdir(parents=True, exist_ok=True)
    out = PROC / "pile_background.json"
    out.write_text(json.dumps({"source": "NeelNanda/pile-10k", "docs": docs}), encoding="utf-8")
    print(f"{len(docs)} background docs, {sum(map(len, docs)):,} chars -> {out}")

if __name__ == "__main__":
    main()
