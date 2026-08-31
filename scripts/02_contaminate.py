"""Build the positive control: a model whose contamination is known by construction.

This is what makes the rest of the project falsifiable. Detector scores on
models "suspected" of contamination cannot be checked; here the ground truth is
set by us. 300 of the 600 ARC-Challenge items (the `seen` half) are injected
verbatim, in their published surface form, into a stream of real Pile text and
pythia-160m is trained on the mixture. The other 300 items are never shown.

Because the seen/unseen split is random, the two halves are exchangeable: any
signal that separates them in this model is detecting memorisation, and the same
signal computed on a clean model measures the detector's false-positive rate.

Checkpoints are written at several repetition counts so that a contamination
strength can be chosen whose *benchmark accuracy matches* a clean, genuinely
capable model -- the case where accuracy alone cannot tell them apart.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch

torch.set_num_threads(12)
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from contamdet.data import PROC, load_split
from contamdet.render import canonical

BASE = "EleutherAI/pythia-160m"
OUT = REPO / "models"
SEQ_LEN = 512
BATCH = 4
LR = 5e-5
BENCH_TOKEN_FRACTION = 0.40   # share of training tokens that are benchmark text
CHECKPOINT_REPEATS = (2, 4, 8, 16)
SEED = 20260822


def build_epoch_ids(tok, item_docs: list[str], bg_docs: list[str], rng: random.Random) -> list[int]:
    """One pass: every injected item once, padded out with real Pile text."""
    eos = tok.eos_token_id
    item_ids = [tok(d)["input_ids"] + [eos] for d in item_docs]
    n_item_tok = sum(len(x) for x in item_ids)
    target_bg = int(n_item_tok * (1 - BENCH_TOKEN_FRACTION) / BENCH_TOKEN_FRACTION)

    bg_ids, got = [], 0
    pool = bg_docs[:]
    rng.shuffle(pool)
    for d in pool:
        ids = tok(d)["input_ids"][:SEQ_LEN] + [eos]
        bg_ids.append(ids)
        got += len(ids)
        if got >= target_bg:
            break

    docs = item_ids + bg_ids
    rng.shuffle(docs)
    stream: list[int] = []
    for d in docs:
        stream.extend(d)
    return stream


def blocks(stream: list[int]) -> torch.Tensor:
    n = (len(stream) // SEQ_LEN) * SEQ_LEN
    return torch.tensor(stream[:n], dtype=torch.long).view(-1, SEQ_LEN)


def main() -> None:
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)

    seen, _ = load_split()
    bg = json.loads((PROC / "pile_background.json").read_text(encoding="utf-8"))["docs"]
    item_docs = [canonical(it).full for it in seen]
    print(f"injecting {len(item_docs)} items; background pool {len(bg)} docs")

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    log = []
    max_rep = max(CHECKPOINT_REPEATS)
    for rep in range(1, max_rep + 1):
        stream = build_epoch_ids(tok, item_docs, bg, rng)
        data = blocks(stream)
        dl = DataLoader(TensorDataset(data), batch_size=BATCH, shuffle=True)
        t0, losses = time.time(), []
        for (batch,) in dl:
            out = model(input_ids=batch, labels=batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(out.loss))
        msg = (f"repeat {rep:2d}/{max_rep}  blocks={len(data)}  "
               f"loss {np.mean(losses[:10]):.3f} -> {np.mean(losses[-10:]):.3f}  "
               f"{time.time()-t0:.0f}s")
        print(msg, flush=True)
        log.append({"repeat": rep, "loss_start": float(np.mean(losses[:10])),
                    "loss_end": float(np.mean(losses[-10:])), "blocks": len(data),
                    "seconds": time.time() - t0})
        if rep in CHECKPOINT_REPEATS:
            d = OUT / f"pythia-160m-contam-x{rep}"
            model.save_pretrained(d)
            tok.save_pretrained(d)
            print(f"  saved {d}", flush=True)

    (OUT / "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
