"""Loading and splitting the benchmark.

Only real, publicly downloadable benchmark data is used: ARC-Challenge is
pulled from the HuggingFace hub (`allenai/ai2_arc`) and cached under data/raw.
Nothing here fabricates or paraphrases items.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"
PROC = REPO / "data" / "processed"


@dataclass(frozen=True)
class Item:
    """One multiple-choice benchmark item, exactly as published."""

    id: str
    question: str
    choices: tuple[str, ...]
    labels: tuple[str, ...]
    answer_key: str

    @property
    def answer_index(self) -> int:
        return self.labels.index(self.answer_key)

    @property
    def answer_text(self) -> str:
        return self.choices[self.answer_index]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Item":
        return cls(
            id=d["id"],
            question=d["question"],
            choices=tuple(d["choices"]),
            labels=tuple(d["labels"]),
            answer_key=d["answer_key"],
        )


def load_arc_challenge(split: str = "test") -> list[Item]:
    """Fetch ARC-Challenge from the hub (cached locally after first call)."""
    from datasets import load_dataset

    RAW.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    items = []
    for row in ds:
        labels = tuple(row["choices"]["label"])
        # A handful of ARC items are numbered 1-4 rather than lettered; skip
        # the few non-4-way items so every rendering is directly comparable.
        if len(labels) != 4 or row["answerKey"] not in labels:
            continue
        items.append(
            Item(
                id=row["id"],
                question=" ".join(row["question"].split()),
                choices=tuple(row["choices"]["text"]),
                labels=labels,
                answer_key=row["answerKey"],
            )
        )
    return items


def subsample_and_split(
    items: list[Item], n: int, seed: int = 20260822
) -> tuple[list[Item], list[Item]]:
    """Draw `n` items and split them in half into `seen` / `unseen`.

    The split is random and *independent of the items*, which is what makes it
    a fair test: a clean model has no reason to prefer either half, so any
    seen-vs-unseen separation it shows is the detector's false-positive rate.
    """
    rng = random.Random(seed)
    pool = sorted(items, key=lambda it: it.id)
    picked = rng.sample(pool, k=min(n, len(pool)))
    rng.shuffle(picked)
    half = len(picked) // 2
    return picked[:half], picked[half:]


def save_split(seen: list[Item], unseen: list[Item], path: Path | None = None) -> Path:
    path = path or (PROC / "arc_challenge_split.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "allenai/ai2_arc:ARC-Challenge:test",
        "seen": [it.to_dict() for it in seen],
        "unseen": [it.to_dict() for it in unseen],
    }
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def load_split(path: Path | None = None) -> tuple[list[Item], list[Item]]:
    path = path or (PROC / "arc_challenge_split.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return (
        [Item.from_dict(d) for d in payload["seen"]],
        [Item.from_dict(d) for d in payload["unseen"]],
    )
