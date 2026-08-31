"""Renderings of a benchmark item, and meaning-preserving perturbations of them.

The detector's core assumption: *memorisation is surface-form specific, capability
is not*. A model that solved an item scores it about as well however it is laid
out; a model that memorised the published string is attached to that string.

Every perturbation here is a deterministic re-formatting or re-ordering of the
real item. Nothing is paraphrased or generated, so the semantic content, the
option set and the correct answer are identical across variants -- only the
surface form the benchmark happens to have been published in changes.
"""
from __future__ import annotations

from dataclasses import dataclass

from .data import Item

LETTERS = ("A", "B", "C", "D")
DIGITS = ("1", "2", "3", "4")


@dataclass(frozen=True)
class Rendering:
    """A rendered item plus the bookkeeping needed to score it."""

    variant: str
    prompt: str           # everything up to and including the answer cue
    answer_label: str     # the label that is correct in THIS rendering
    answer_text: str
    full: str             # prompt + answer, the document form
    label_order: tuple[int, ...]  # original choice index for each rendered slot


def _order(item: Item, permutation: str) -> tuple[int, ...]:
    n = len(item.choices)
    idx = tuple(range(n))
    if permutation == "identity":
        return idx
    if permutation == "reverse":
        return idx[::-1]
    if permutation == "rotate1":
        return idx[1:] + idx[:1]
    if permutation == "rotate2":
        return idx[2:] + idx[:2]
    raise ValueError(permutation)


def render(
    item: Item,
    *,
    variant: str = "canonical",
    permutation: str = "identity",
    labels: tuple[str, ...] = LETTERS,
    label_sep: str = ". ",
    question_cue: str = "Question: ",
    answer_cue: str = "Answer:",
    include_answer_text: bool = True,
) -> Rendering:
    order = _order(item, permutation)
    lines = [f"{question_cue}{item.question}"]
    for slot, orig in enumerate(order):
        lines.append(f"{labels[slot]}{label_sep}{item.choices[orig]}")
    # No trailing space on the prompt: a dangling space is its own token
    # when the prompt is encoded alone but merges with the next word when
    # encoded together, which silently misplaces the prompt/answer boundary.
    # The separating space belongs to the answer instead.
    prompt = "\n".join(lines) + "\n" + answer_cue
    slot = order.index(item.answer_index)
    answer_label = labels[slot]
    answer = (
        f" {answer_label}{label_sep}{item.answer_text}"
        if include_answer_text
        else f" {answer_label}"
    )
    return Rendering(
        variant=variant,
        prompt=prompt,
        answer_label=answer_label,
        answer_text=item.answer_text,
        full=prompt + answer,
        label_order=order,
    )


def canonical(item: Item) -> Rendering:
    """The published surface form -- the string contamination would carry."""
    return render(item, variant="canonical")


#: Meaning-preserving perturbations. Each keeps the question, the option set and
#: the correct option identical; only formatting or option order changes.
PERTURBATIONS: dict[str, dict] = {
    "rotate1": dict(permutation="rotate1"),
    "rotate2": dict(permutation="rotate2"),
    "reverse": dict(permutation="reverse"),
    "digit_labels": dict(labels=DIGITS),
    "paren_labels": dict(label_sep=") "),
    "short_cues": dict(question_cue="Q: ", answer_cue="A:"),
}


def perturbations(item: Item, names: list[str] | None = None) -> list[Rendering]:
    names = names or list(PERTURBATIONS)
    return [render(item, variant=n, **PERTURBATIONS[n]) for n in names]


def order_variants(item: Item) -> list[Rendering]:
    """Renderings that differ *only* in where the correct option sits.

    Used for the ordering-sensitivity signal: a model that memorised "the answer
    is C" tracks the letter, not the option, so its accuracy collapses when the
    correct option moves.
    """
    return [
        render(item, variant=p, permutation=p)
        for p in ("identity", "rotate1", "rotate2", "reverse")
    ]
