import numpy as np
import pytest

from jetassign.assign import assignment_table, truth_index
from jetassign.metrics import (
    bootstrap_ci,
    bootstrap_means,
    brier_per_event,
    brier_score,
    correct_pairs,
    expected_calibration_error,
    outcomes_from_posterior,
    posterior,
    reliability,
    selective_accuracy,
    truth_rank,
)


def test_ranks_give_exact_accuracy_and_top_k_on_a_hand_made_posterior():
    scores = np.array([[3.0, 1.0, 2.0], [1.0, 3.0, 2.0], [1.0, 2.0, 3.0]])
    truth = np.array([0, 2, 0])
    rank = truth_rank(scores, truth, np.ones((3, 3), dtype=bool))
    assert rank.tolist() == [1, 2, 3]
    assert np.mean(rank <= 1) == pytest.approx(1 / 3)
    assert np.mean(rank <= 2) == pytest.approx(2 / 3)
    assert np.mean(rank <= 3) == 1.0


def test_a_tie_counts_against_the_truth():
    scores = np.array([[1.0, 1.0, 1.0]])
    assert truth_rank(scores, np.array([0]), np.ones((1, 3), dtype=bool))[0] == 3


def test_illegal_assignments_do_not_outrank_the_truth():
    scores = np.array([[1.0, 2.0, 100.0]])
    legal = np.array([[True, True, False]])
    assert truth_rank(scores, np.array([0]), legal)[0] == 2


def test_truth_outside_the_candidate_set_ranks_last():
    scores = np.array([[1.0, 2.0, 3.0]])
    rank = truth_rank(scores, np.array([-1]), np.ones((1, 3), dtype=bool))
    assert rank[0] == 4


def test_posterior_is_a_softmax_over_legal_assignments():
    scores = np.array([[0.0, np.log(3.0), 50.0]])
    legal = np.array([[True, True, False]])
    assert posterior(scores, legal)[0].tolist() == pytest.approx([0.25, 0.75, 0.0])


def test_correct_pairs_counts_zero_one_or_two_true_pairs():
    table = assignment_table(5)
    truth = truth_index(table, np.array([[0, 1, 2, 3]] * 3))
    pred = truth_index(table, np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 2, 1, 3]]))
    assert correct_pairs(pred, truth, table).tolist() == [2, 1, 0]


def test_correct_pairs_is_zero_when_the_truth_is_outside():
    table = assignment_table(5)
    assert correct_pairs(np.array([0]), np.array([-1]), table).tolist() == [0]


def test_brier_score_on_hand_made_posteriors():
    prob = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8], [0.5, 0.3, 0.2]])
    truth = np.array([0, 2, -1])
    # 0.25 + 0.09 + 0.04, 0.01 + 0.01 + 0.04 and 0.38 + 1
    assert brier_score(prob, truth) == pytest.approx((0.38 + 0.06 + 1.38) / 3)


def test_ece_on_four_events_with_two_bins():
    confidence = np.array([0.9, 0.8, 0.6, 0.5])
    correct = np.array([1, 1, 0, 1])
    # bins {0.5, 0.6} and {0.8, 0.9}: gaps 0.05 and 0.15, half of the events each
    ece = expected_calibration_error(confidence, correct, n_bins=2)
    assert ece == pytest.approx(0.1)


def test_reliability_returns_one_row_per_bin():
    confidence = np.array([0.9, 0.8, 0.6, 0.5])
    correct = np.array([1, 1, 0, 1])
    mean_conf, accuracy, count = reliability(confidence, correct, n_bins=2)
    assert mean_conf.tolist() == pytest.approx([0.55, 0.85])
    assert accuracy.tolist() == [0.5, 1.0]
    assert count.tolist() == [2, 2]


def test_a_perfectly_calibrated_constant_forecast_has_zero_ece():
    confidence = np.full(10, 0.6)
    correct = np.array([1] * 6 + [0] * 4)
    assert expected_calibration_error(confidence, correct, n_bins=1) == pytest.approx(0)


def test_selective_accuracy_keeps_the_most_confident_events():
    confidence = np.array([0.9, 0.8, 0.6, 0.5])
    correct = np.array([1, 1, 0, 1])
    got = selective_accuracy(confidence, correct, [0.5, 0.75, 1.0])
    assert got == pytest.approx([1.0, 2 / 3, 0.75])


def test_bootstrap_interval_of_a_constant_is_a_point():
    point, low, high = bootstrap_ci(np.full(50, 0.5), n_boot=200)
    assert (point, low, high) == (0.5, 0.5, 0.5)


def test_bootstrap_interval_of_a_fair_coin_has_the_binomial_width():
    values = np.array([0.0, 1.0] * 200)
    point, low, high = bootstrap_ci(values, n_boot=2000, seed=1)
    assert point == 0.5
    # standard error 0.5 / sqrt(400) = 0.025, so a 95 percent width near 0.098
    assert 0.08 < high - low < 0.12
    assert low < point < high


def test_bootstrap_is_reproducible_for_a_seed():
    values = np.random.default_rng(0).normal(size=100)
    first = bootstrap_ci(values, n_boot=100, seed=4)
    assert first == bootstrap_ci(values, n_boot=100, seed=4)


def test_bootstrap_means_matches_the_scalar_bootstrap_column_by_column():
    values = np.random.default_rng(0).normal(size=(200, 2))
    mean, low, high = bootstrap_means(values, n_boot=100, seed=2)
    for column in range(2):
        expected = bootstrap_ci(values[:, column], n_boot=100, seed=2)
        got = (mean[column], low[column], high[column])
        assert got == pytest.approx(expected)


def test_brier_per_event_on_hand_made_posteriors():
    prob = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8], [0.5, 0.3, 0.2]])
    truth = np.array([0, 2, -1])
    assert brier_per_event(prob, truth).tolist() == pytest.approx([0.38, 0.06, 1.38])


def test_outcomes_from_a_posterior_rank_by_probability():
    table = assignment_table(4)
    prob = np.array([[0.2, 0.5, 0.3]])
    found = outcomes_from_posterior(prob, np.array([2]), np.ones((1, 3), bool), table)
    assert found.rank.tolist() == [2]
    assert found.confidence.tolist() == [0.5]
    assert found.pairs.tolist() == [0]
