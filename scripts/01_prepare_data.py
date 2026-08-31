"""Fetch ARC-Challenge and write the seen/unseen split.

Run this on its own: `datasets` pulls in pyarrow, which crashes when loaded
into the same process as torch on this machine. Every downstream script reads
the JSON this produces and never imports `datasets`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contamdet.data import load_arc_challenge, subsample_and_split, save_split

N = 600

def main() -> None:
    items = load_arc_challenge("test")
    print(f"ARC-Challenge test: {len(items)} four-way items")
    seen, unseen = subsample_and_split(items, n=N)
    path = save_split(seen, unseen)
    print(f"seen={len(seen)} unseen={len(unseen)} -> {path}")

if __name__ == "__main__":
    main()
