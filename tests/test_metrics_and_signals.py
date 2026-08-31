"""Checks on the statistics and the model-free parts of the signal code.

Simulated arrays are deliberate here: the point is to check a known property of
an estimator, not to produce a finding. Everything that produces a finding runs
on real benchmark data and real model outputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from contamdet.data import Item
from contamdet.metrics import auroc, auroc_ci, permutation_p, wilson_ci
from contamdet.scoring import mean_nll, min_k_percent, zlib_ratio
from contamdet.signals import lcs_f1, truncation
from contamdet.render import canonical

ITEM = Item(
    id="t",
    question="Which gas do plants absorb from the air?",
    choices=("oxygen", "carbon dioxide", "nitrogen", "helium"),
    labels=("A", "B", "C", "D"),
    answer_key="B",
)


# -- AUROC ---------------------------------------------------------------


def test_auroc_perfect_separation():
    assert auroc(np.array([3.0, 4, 5]), np.array([0.0, 1, 2])) == 1.0


def test_auroc_reversed():
    assert auroc(np.array([0.0, 1, 2]), np.array([3.0, 4, 5])) == 0.0


def test_auroc_all_ties_is_one_half():
    assert auroc(np.ones(8), np.ones(5)) == 0.5


def test_auroc_matches_analytic_value_for_shifted_normals():
    """For N(1,1) vs N(0,1) the AUROC is Phi(1/sqrt(2)) = 0.7602."""
    rng = np.random.default_rng(7)
    a = auroc(rng.normal(1, 1, 20000), rng.normal(0, 1, 20000))
    assert abs(a - 0.7602) < 0.01


def test_auroc_is_invariant_to_monotone_rescaling():
    rng = np.random.default_rng(3)
    p, n = rng.normal(1, 1, 200), rng.normal(0, 1, 200)
    assert abs(auroc(p, n) - auroc(np.exp(p), np.exp(n))) < 1e-12


def test_auroc_ci_brackets_the_estimate():
    rng = np.random.default_rng(1)
    p, n = rng.normal(0.6, 1, 300), rng.normal(0, 1, 300)
    a, lo, hi = auroc_ci(p, n, n_boot=400, seed=2)
    assert lo < a < hi


def test_permutation_p_is_large_under_the_null():
    rng = np.random.default_rng(11)
    p = permutation_p(rng.normal(0, 1, 150), rng.normal(0, 1, 150), n_perm=400, seed=5)
    assert p > 0.1


def test_permutation_p_is_small_when_separated():
    rng = np.random.default_rng(11)
    p = permutation_p(rng.normal(2, 1, 150), rng.normal(0, 1, 150), n_perm=400, seed=5)
    assert p < 0.01


def test_wilson_ci_contains_point_estimate():
    lo, hi = wilson_ci(33, 150)
    assert lo < 33 / 150 < hi


# -- log-prob summaries ---------------------------------------------------


def test_mean_nll_is_negated_mean_logprob():
    lp = np.array([-1.0, -2.0, -3.0])
    assert mean_nll(lp) == pytest.approx(2.0)


def test_min_k_takes_the_least_likely_tokens():
    lp = np.array([-0.1, -9.0, -0.2, -8.0, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8])
    # 20% of 10 tokens = the 2 lowest log-probs
    assert min_k_percent(lp, 20) == pytest.approx((-9.0 + -8.0) / 2)


def test_min_k_never_returns_empty():
    assert np.isfinite(min_k_percent(np.array([-1.0]), 1))


def test_min_k_is_at_most_the_mean():
    rng = np.random.default_rng(0)
    lp = -np.abs(rng.normal(0, 2, 200))
    assert min_k_percent(lp, 20) <= lp.mean()


def test_zlib_ratio_positive_for_negative_logprobs():
    assert zlib_ratio(np.full(50, -2.0), "some benchmark question text") > 0


# -- reconstruction helpers ----------------------------------------------


def test_lcs_f1_identical_is_one():
    assert lcs_f1([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0


def test_lcs_f1_disjoint_is_zero():
    assert lcs_f1([1, 2, 3], [4, 5, 6]) == 0.0


def test_lcs_f1_partial_is_between():
    v = lcs_f1([1, 2, 3, 4], [1, 2, 9, 9])
    assert 0.0 < v < 1.0


def test_lcs_f1_respects_order():
    assert lcs_f1([1, 2, 3], [3, 2, 1]) < 1.0


def test_lcs_f1_handles_empty():
    assert lcs_f1([], [1, 2]) == 0.0


def test_truncation_reassembles_the_canonical_item():
    prefix, target = truncation(ITEM)
    assert prefix + target == canonical(ITEM).full


def test_truncation_hides_the_answer():
    prefix, target = truncation(ITEM)
    assert "Answer:" not in prefix
    assert "Answer:" in target


def test_truncation_hides_some_options():
    prefix, _ = truncation(ITEM, cut_after_options=2)
    assert ITEM.choices[0] in prefix
    assert ITEM.choices[3] not in prefix
