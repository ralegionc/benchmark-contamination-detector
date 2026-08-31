"""Corpus-side evidence: does the benchmark item itself appear in the pretraining data?

The loss- and perturbation-based signals ask what the *model* knows. This asks
the complementary question of what the *corpus* contained, using the infini-gram
API (Liu et al., 2024) over full-text indexes of real pretraining corpora.

`v4_piletrain_llama` is the Pile training set -- the actual corpus the Pythia
models were trained on -- which is what makes this more than a proxy here: it
lets the "clean" baseline be verified rather than assumed.

All responses are cached to disk, so a re-run costs no API calls and the raw
evidence stays in the repo.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.infini-gram.io/"
PILE_TRAIN = "v4_piletrain_llama"
DOLMA = "v4_dolma-v1_7_llama"

_lock = threading.Lock()


class InfiniGram:
    """Thin, cached, rate-limited client for the infini-gram count endpoint."""

    def __init__(self, cache_path: Path, index: str = PILE_TRAIN, workers: int = 6):
        self.index = index
        self.workers = workers
        self.cache_path = cache_path
        self.cache: dict[str, int] = {}
        if cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.n_calls = 0

    # -- io ---------------------------------------------------------------

    def _post(self, query: str, retries: int = 4) -> int:
        payload = json.dumps(
            {"index": self.index, "query_type": "count", "query": query}
        ).encode()
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    API, data=payload, headers={"Content-Type": "application/json"}
                )
                body = json.loads(urllib.request.urlopen(req, timeout=40).read())
                if "count" in body:
                    return int(body["count"])
                # The API reports malformed/empty queries as an error field
                # rather than an HTTP failure; treat those as "no match".
                return -1
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                if attempt == retries - 1:
                    return -1
                time.sleep(1.5 * (attempt + 1))
        return -1

    def count(self, query: str) -> int:
        key = f"{self.index}|{query}"
        with _lock:
            if key in self.cache:
                return self.cache[key]
        c = self._post(query)
        with _lock:
            self.cache[key] = c
            self.n_calls += 1
        return c

    def count_many(self, queries: list[str]) -> list[int]:
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            return list(ex.map(self.count, queries))

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")


# -- overlap features -----------------------------------------------------


def word_ngrams(text: str, n: int, stride: int = 1) -> list[str]:
    w = text.split()
    if len(w) < n:
        return [text] if w else []
    return [" ".join(w[i : i + n]) for i in range(0, len(w) - n + 1, stride)]


def overlap_features(client: InfiniGram, question: str, n: int = 13, stride: int = 5) -> dict:
    """How much of this question occurs verbatim in the corpus?

    A hit on a 13-word span is the usual bar for "this text was in the training
    data" rather than "these words co-occur"; the 8-word variant is a looser
    reading kept alongside it so the threshold is visible rather than baked in.
    """
    out: dict[str, float] = {}
    full = client.count(question)
    out["ngram_full_question_count"] = float(max(full, 0))
    for nn in (n, 8):
        grams = word_ngrams(question, nn, stride)
        if not grams:
            out[f"ngram_hit_frac_{nn}"] = 0.0
            out[f"ngram_max_count_{nn}"] = 0.0
            continue
        counts = client.count_many(grams)
        counts = [max(c, 0) for c in counts]
        out[f"ngram_hit_frac_{nn}"] = sum(c > 0 for c in counts) / len(counts)
        out[f"ngram_max_count_{nn}"] = float(max(counts))
    return out
