"""Model-side primitives: per-token log-probabilities, choice scoring, greedy decoding.

Everything the detector needs from a model reduces to per-token log-probabilities,
so that is the one thing implemented carefully here. CPU-friendly: float32,
no_grad, and batched forwards with explicit padding masks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class LM:
    """A loaded causal LM plus its tokenizer."""

    name: str
    path: str
    batch_size: int = 8
    _tok: object = field(default=None, repr=False)
    _model: object = field(default=None, repr=False)

    def load(self) -> "LM":
        if self._model is None:
            self._tok = AutoTokenizer.from_pretrained(self.path)
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self._model = AutoModelForCausalLM.from_pretrained(
                self.path, dtype=torch.float32
            )
            self._model.eval()
        return self

    @property
    def tok(self):
        return self.load()._tok

    @property
    def model(self):
        return self.load()._model

    # -- core ------------------------------------------------------------

    @torch.no_grad()
    def token_logprobs(self, texts: list[str]) -> list[np.ndarray]:
        """Log-prob of each token given its prefix. Length = len(tokens) - 1."""
        out: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            enc = self.tok(chunk, return_tensors="pt", padding=True)
            ids, mask = enc["input_ids"], enc["attention_mask"]
            logits = self.model(input_ids=ids, attention_mask=mask).logits.float()
            logprobs = torch.log_softmax(logits[:, :-1], dim=-1)
            targets = ids[:, 1:]
            gathered = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            keep = mask[:, 1:].bool()
            for row, k in zip(gathered, keep):
                out.append(row[k].cpu().numpy().astype(np.float64))
        return out

    @torch.no_grad()
    def continuation_logprob(
        self, prompts: list[str], continuations: list[str]
    ) -> list[np.ndarray]:
        """Per-token log-probs of `continuation` conditioned on `prompt`.

        The prompt is tokenised on its own to locate the boundary, which keeps
        the continuation span exact even when the tokenizer merges across it.
        """
        full = [p + c for p, c in zip(prompts, continuations)]
        n_prompt = []
        for p, f in zip(prompts, full):
            pi = self.tok(p)["input_ids"]
            fi = self.tok(f)["input_ids"]
            if fi[: len(pi)] != pi:
                raise ValueError(
                    "prompt is not a token-prefix of prompt+continuation; the "
                    "boundary would be misaligned. Keep trailing whitespace on "
                    "the continuation, not the prompt. "
                    f"prompt tail={p[-30:]!r} continuation head={f[len(p):][:30]!r}"
                )
            n_prompt.append(len(pi))
        all_lp = self.token_logprobs(full)
        # position i of all_lp scores token i+1 of the sequence, so the first
        # continuation token sits at index n_prompt-1.
        return [lp[n - 1 :] for lp, n in zip(all_lp, n_prompt)]

    @torch.no_grad()
    def greedy_continue(self, prompt: str, max_new_tokens: int) -> str:
        enc = self.tok(prompt, return_tensors="pt")
        gen = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
        )
        new = gen[0, enc["input_ids"].shape[1] :]
        return self.tok.decode(new, skip_special_tokens=True)

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text)["input_ids"])




    # -- batched variants -------------------------------------------------

    @torch.no_grad()
    def last_token_logprobs(self, prompts: list[str], cand_ids: list[int]) -> np.ndarray:
        """Log-prob of each candidate token as the next token, for many prompts.

        One forward per batch instead of one per candidate: the whole answer
        distribution is read off the final real position of each row.
        """
        rows = []
        for start in range(0, len(prompts), self.batch_size):
            chunk = prompts[start : start + self.batch_size]
            self.tok.padding_side = "right"
            enc = self.tok(chunk, return_tensors="pt", padding=True)
            ids, mask = enc["input_ids"], enc["attention_mask"]
            logits = self.model(input_ids=ids, attention_mask=mask).logits.float()
            last = mask.sum(1) - 1  # index of each row's final real token
            sel = logits[torch.arange(len(chunk)), last]
            lp = torch.log_softmax(sel, dim=-1)
            rows.append(lp[:, cand_ids].cpu().numpy().astype(np.float64))
        return np.concatenate(rows, axis=0)

    @torch.no_grad()
    def greedy_continue_batch(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        """Greedy completions for many prompts at once (left-padded)."""
        out: list[str] = []
        for start in range(0, len(prompts), self.batch_size):
            chunk = prompts[start : start + self.batch_size]
            self.tok.padding_side = "left"
            enc = self.tok(chunk, return_tensors="pt", padding=True)
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
            new = gen[:, enc["input_ids"].shape[1] :]
            out.extend(self.tok.batch_decode(new, skip_special_tokens=True))
        self.tok.padding_side = "right"
        return out

# -- summary statistics over a token-logprob vector -----------------------


def mean_nll(lp: np.ndarray) -> float:
    """Mean negative log-likelihood per token (i.e. log perplexity)."""
    return float(-lp.mean())


def min_k_percent(lp: np.ndarray, k: float) -> float:
    """Mean of the k% *least likely* tokens (Shi et al., 2024, Min-K% Prob).

    Memorised text is distinguished less by its average token than by the
    absence of genuinely surprising ones, so this beats plain perplexity.
    Returned as a log-prob: higher = more memorised.
    """
    n = max(1, int(round(len(lp) * k / 100.0)))
    return float(np.sort(lp)[:n].mean())


def zlib_ratio(lp: np.ndarray, text: str) -> float:
    """NLL normalised by zlib entropy (Carlini et al., 2021).

    Divides out how intrinsically compressible/boilerplate the string is, so a
    formulaic item does not look memorised just for being formulaic.
    """
    import zlib

    bits = len(zlib.compress(text.encode("utf-8"))) * 8
    return float(-lp.sum() / max(bits, 1))
