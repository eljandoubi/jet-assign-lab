import numpy as np
import pytest

from jetassign.assign import assignment_table, truth_index
from jetassign.metrics import (
    assignment_hits,
    bootstrap_ci,
    bootstrap_means,
    bootstrap_seed_means,
    brier_per_event,
    brier_score,
    expected_calibration_error,
    outcomes,
    outcomes_from_posterior,
    posterior,
    reliability,
    seed_t_interval,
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


def test_an_illegal_truth_is_a_miss_whatever_its_score():
    scores = np.array([[0.4, 0.3, 0.9]])
    legal = np.array([[True, True, False]])
    assert truth_rank(scores, np.array([2]), legal).tolist() == [4]
    found = outcomes(scores, np.array([2]), legal, assignment_table(4))
    assert found.rank.tolist() == [4]
    assert found.exact.tolist() == [False]
    assert found.top(3).tolist() == [False]


def test_posterior_is_a_softmax_over_legal_assignments():
    scores = np.array([[0.0, np.log(3.0), 50.0]])
    legal = np.array([[True, True, False]])
    assert posterior(scores, legal)[0].tolist() == pytest.approx([0.25, 0.75, 0.0])


def test_assignment_hits_count_zero_one_or_two_true_pairs():
    table = assignment_table(5)
    truth = truth_index(table, np.array([[0, 1, 2, 3]]))
    hits = assignment_hits(truth, table)[0]
    named = truth_index(table, np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 2, 1, 3]]))
    assert hits[named].tolist() == [2, 1, 0]
    # of the 15 assignments, 1 has both pairs, 4 share one pair and 10 share none
    assert np.bincount(hits).tolist() == [10, 4, 1]


def test_assignment_hits_are_zero_when_the_truth_is_outside():
    table = assignment_table(5)
    assert assignment_hits(np.array([-1]), table).sum() == 0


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


def test_registered_bins_split_tied_confidences_so_the_ece_follows_the_row_order():
    confidence = np.full(4, 0.5)
    first = expected_calibration_error(confidence, np.array([1, 1, 0, 0]), n_bins=2)
    second = expected_calibration_error(confidence, np.array([1, 0, 1, 0]), n_bins=2)
    assert (first, second) == pytest.approx((0.5, 0.0))


def test_tied_confidences_share_a_bin_whatever_the_row_order():
    confidence = np.full(4, 0.5)
    for correct in ([1, 1, 0, 0], [1, 0, 1, 0]):
        got = expected_calibration_error(
            confidence, np.array(correct), n_bins=2, keep_ties=True
        )
        assert got == pytest.approx(0.0)


def test_a_run_of_ties_over_a_bin_edge_joins_the_bin_that_holds_its_first_member():
    confidence = np.array([0.2, 0.5, 0.5, 0.5, 0.9])
    # the bins are {0.2, 0.5, 0.5, 0.5} and {0.9}, with gaps 0.075 and 0.1
    # and weights 4 and 1; the registered bins split the run of three ties
    for correct, registered in (([0, 1, 1, 0, 1], 0.24), ([0, 0, 1, 1, 1], 0.16)):
        correct = np.array(correct)
        plain = expected_calibration_error(confidence, correct, n_bins=2)
        tied = expected_calibration_error(confidence, correct, 2, keep_ties=True)
        assert plain == pytest.approx(registered)
        assert tied == pytest.approx(0.08)
    counts = reliability(confidence, np.array([0, 1, 1, 0, 1]), 2, keep_ties=True)[2]
    assert counts.tolist() == [4, 1]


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


def test_seed_bootstrap_of_one_seed_is_the_event_bootstrap():
    values = np.random.default_rng(0).normal(size=(200, 2))
    mean, low, high = bootstrap_seed_means(values[:, None, :], n_boot=100, seed=2)
    expected = bootstrap_means(values, n_boot=100, seed=2)
    assert mean.tolist() == pytest.approx(expected[0].tolist())
    assert low.tolist() == pytest.approx(expected[1].tolist())
    assert high.tolist() == pytest.approx(expected[2].tolist())


def test_seed_bootstrap_spreads_over_seeds_when_the_events_do_not_differ():
    values = np.tile(np.arange(10.0), (50, 1))[:, :, None]
    mean, low, high = bootstrap_seed_means(values, n_boot=2000, seed=1)
    assert mean[0] == 4.5
    # the seeds 0 to 9 have variance 8.25, so the standard error is 0.91 and a
    # 95 percent interval is about 3.6 wide
    assert 3.2 < high[0] - low[0] < 4.0
    assert low[0] < 4.5 < high[0]


def test_t_interval_over_five_seeds_uses_the_student_quantile():
    mean, low, high = seed_t_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    # standard error sqrt(2.5 / 5) = 0.7071 and t(0.975, 4) = 2.7764
    assert mean == 3.0
    assert (low, high) == pytest.approx((3 - 1.9632, 3 + 1.9632), abs=1e-3)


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


def test_a_tie_for_the_top_score_counts_against_the_method_in_every_measure():
    table = assignment_table(5)
    both = truth_index(table, np.array([[0, 1, 2, 3], [0, 1, 2, 4]]))
    scores = np.zeros((2, table.size))
    scores[:, both] = 1.0
    found = outcomes(scores, both, np.ones_like(scores, dtype=bool), table)
    assert found.rank.tolist() == [2, 2]
    assert found.exact.tolist() == [False, False]
    # the two tied assignments share one pair, so the worse of them has one true pair
    assert found.pairs.tolist() == [1, 1]
    assert found.per_higgs.tolist() == [0.5, 0.5]


def test_outcomes_ignore_illegal_assignments_in_rank_pairs_and_confidence():
    table = assignment_table(4)
    scores = np.array([[1.0, 2.0, 100.0]])
    legal = np.array([[True, True, False]])
    found = outcomes(scores, np.array([1]), legal, table)
    assert found.rank.tolist() == [1]
    assert found.pairs.tolist() == [2]
    assert found.confidence[0] == pytest.approx(1 / (1 + np.exp(-1)))


def test_outcomes_from_a_posterior_ignore_mass_on_illegal_assignments():
    table = assignment_table(4)
    prob = np.array([[0.2, 0.3, 0.5]])
    legal = np.array([[True, True, False]])
    found = outcomes_from_posterior(prob, np.array([1]), legal, table)
    assert found.rank.tolist() == [1]
    assert found.pairs.tolist() == [2]
    assert found.confidence.tolist() == [0.3]
