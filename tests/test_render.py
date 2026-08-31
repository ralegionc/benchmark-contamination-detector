"""The perturbations must be meaning-preserving, or the whole signal is bogus.

If a "perturbation" quietly changed the item -- dropped an option, moved the
correct answer, altered the question -- then a higher loss under perturbation
would mean the item got harder, not that the model memorised the original. These
tests pin down that only the surface form changes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from contamdet.data import Item
from contamdet.render import (
    LETTERS,
    PERTURBATIONS,
    canonical,
    order_variants,
    perturbations,
    render,
)

ITEM = Item(
    id="test-1",
    question="Which gas do plants absorb from the air?",
    choices=("oxygen", "carbon dioxide", "nitrogen", "helium"),
    labels=("A", "B", "C", "D"),
    answer_key="B",
)


def test_canonical_contains_question_and_all_options():
    full = canonical(ITEM).full
    assert ITEM.question in full
    for c in ITEM.choices:
        assert c in full


def test_answer_index_and_text():
    assert ITEM.answer_index == 1
    assert ITEM.answer_text == "carbon dioxide"


@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_perturbation_preserves_option_set(name):
    r = perturbations(ITEM, [name])[0]
    for c in ITEM.choices:
        assert c in r.full, f"{name} dropped option {c!r}"
    assert ITEM.question in r.full


@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_perturbation_preserves_the_correct_answer(name):
    r = perturbations(ITEM, [name])[0]
    assert r.answer_text == ITEM.answer_text
    # the label may move, but it must label the same option text
    assert r.full.rstrip().endswith(ITEM.answer_text)


@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_perturbation_actually_changes_the_surface_form(name):
    assert perturbations(ITEM, [name])[0].full != canonical(ITEM).full


def test_reordering_moves_the_correct_label():
    labels = [r.answer_label for r in order_variants(ITEM)]
    assert labels[0] == "B"
    # rotate1 shifts options left by one, so the correct option moves up a slot
    assert labels[1] == "A"
    assert len(set(labels)) > 1, "reorderings must not all land on the same label"


def test_permutations_are_bijections():
    for perm in ("identity", "rotate1", "rotate2", "reverse"):
        r = render(ITEM, permutation=perm)
        assert sorted(r.label_order) == list(range(len(ITEM.choices)))


def test_prompt_never_ends_in_whitespace():
    """A trailing space tokenises differently alone than in context."""
    rs = [canonical(ITEM), *perturbations(ITEM), *order_variants(ITEM)]
    for r in rs:
        assert r.prompt == r.prompt.rstrip(), f"{r.variant} prompt ends in whitespace"
        assert r.full.startswith(r.prompt)
        assert r.full[len(r.prompt)] == " "


def test_full_is_prompt_plus_answer():
    for r in [canonical(ITEM), *perturbations(ITEM)]:
        assert r.full[len(r.prompt) :].strip().startswith(r.answer_label)


def test_labels_are_used_in_order():
    r = canonical(ITEM)
    body = r.prompt.split(chr(10))[1:-1]
    for line, letter in zip(body, LETTERS):
        assert line.startswith(letter)
