import numpy as np
import pytest

from jetassign.assign import assignment_table, truth_index
from jetassign.baselines import (
    PairScorer,
    best_four,
    mass_scores,
    median_true_mass,
    pair_labels,
)
from synthetic import massless, synthetic_events


def as_pairs(table, index):
    jets = table.jets[index].tolist()
    return {frozenset(jets[:2]), frozenset(jets[2:])}


def test_mass_pairing_picks_the_two_125_gev_pairs_whatever_the_slot_order():
    table = assignment_table(4)
    # slots 0 and 2 are back to back, and so are slots 1 and 3
    event = [massless(62.5, 0), massless(62.5, np.pi / 2)]
    event += [massless(62.5, np.pi), massless(62.5, -np.pi / 2)]
    jets = np.array([event], dtype=np.float32)
    scores, legal = mass_scores(jets, np.array([4]), table)
    assert as_pairs(table, scores[0].argmax()) == {frozenset({0, 2}), frozenset({1, 3})}
    assert scores[0].max() == pytest.approx(0.0, abs=1e-3)
    # the other two assignments miss by 2 * (125 - 62.5 * sqrt(2)) GeV
    assert np.sort(scores[0])[0] == pytest.approx(-2 * (125 - 62.5 * 2**0.5), abs=1e-3)
    assert legal.all()


def test_best_four_takes_btagged_jets_first_then_the_highest_pt():
    pt = np.array([100.0, 90, 80, 70, 60, 50])
    jets = np.zeros((2, 6, 5), dtype=np.float32)
    jets[:, :, 0] = pt
    jets[0, :, 4] = [0, 1, 0, 1, 1, 1]
    jets[1, :, 4] = [1, 0, 0, 1, 0, 0]
    chosen = best_four(jets, np.array([6, 6]))
    assert chosen[0].tolist() == [False, True, False, True, True, True]
    assert chosen[1].tolist() == [True, True, True, True, False, False]


def test_best_four_never_picks_a_padded_jet():
    jets = np.zeros((1, 6, 5), dtype=np.float32)
    jets[0, :4, 0] = [50, 40, 30, 20]
    jets[0, 4:, 4] = 1.0
    assert best_four(jets, np.array([4]))[0].tolist() == [True] * 4 + [False] * 2


def test_four_best_mode_forbids_assignments_that_use_other_jets():
    table = assignment_table(5)
    event = [
        massless(62.5, 0.0, 0.0),
        massless(62.5, np.pi, 0.0),
        massless(62.5, np.pi / 2, 1.0),
        massless(62.5, -np.pi / 2, 1.0),
        massless(62.5, 2.0, 1.0),
    ]
    jets = np.array([event], dtype=np.float32)
    every, _ = mass_scores(jets, np.array([5]), table)
    four, legal = mass_scores(jets, np.array([5]), table, four_best=True)
    assert as_pairs(table, every[0].argmax()) == {frozenset({0, 1}), frozenset({2, 3})}
    # the tagged jets 2, 3, 4 and the first untagged jet 0 remain
    assert as_pairs(table, four[0].argmax()) == {frozenset({2, 3}), frozenset({0, 4})}
    assert legal[0].sum() == 3
    assert np.isfinite(four[0]).sum() == 3


def test_a_fitted_target_mass_is_the_median_of_the_true_pairs():
    table = assignment_table(4)
    events = []
    for pt in (40.0, 50.0, 80.0):
        row = [massless(pt, 0), massless(pt, np.pi)]
        row += [massless(pt, np.pi / 2), massless(pt, -np.pi / 2)]
        events.append(row)
    jets = np.array(events, dtype=np.float32)
    truth = truth_index(table, np.array([[0, 1, 2, 3]] * 3))
    # pair masses are 80, 80, 100, 100, 160, 160 GeV, with a mean of 113.3
    assert median_true_mass(jets, truth, table) == pytest.approx(100.0, abs=1e-3)


def test_pair_labels_mark_the_two_true_pairs():
    table = assignment_table(4)
    truth = truth_index(table, np.array([[0, 1, 2, 3], [0, 2, 1, 3]]))
    labels = pair_labels(truth, table)
    # pairs are (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
    assert labels[0].tolist() == [True, False, False, False, False, True]
    assert labels[1].tolist() == [False, True, False, False, True, False]


def test_boosted_trees_learn_a_clean_mass_and_angle_signal():
    table = assignment_table(4)
    rng = np.random.default_rng(0)
    train, train_targets = synthetic_events(rng, 300)
    valid, valid_targets = synthetic_events(rng, 50)
    test, test_targets = synthetic_events(rng, 200)
    scorer = PairScorer(max_iter=40, seed=0)
    truth = truth_index(table, train_targets)
    valid_truth = truth_index(table, valid_targets)
    validation = (valid, np.full(50, 4), valid_truth)
    scorer.fit(train, np.full(300, 4), truth, table, validation)
    assert 1 <= scorer.best_iter <= 40
    scores, _ = scorer.scores(test, np.full(200, 4), table)
    hits = scores.argmax(axis=1) == truth_index(table, test_targets)
    assert hits.mean() > 0.9


class Stub:
    """A stand-in classifier that keeps its training rows and replays fixed stages."""

    def __init__(self, stages):
        self.stages = stages

    def fit(self, features, labels):
        self.features, self.labels = features, labels

    def staged_decision_function(self, features):
        for logits in self.stages:
            yield np.tile(logits, len(features) // len(logits))


def test_the_scorer_trains_on_pairs_of_real_jets_of_events_with_a_truth_only():
    table = assignment_table(6)
    n_jets = np.array([4, 6, 5])
    jets = np.zeros((3, 6, 5), dtype=np.float32)
    jets[:, :, 0] = np.arange(60.0, 0.0, -10.0)
    jets[2, :, 0] = 0.0
    truth = truth_index(table, np.array([[0, 1, 2, 3], [0, 2, 4, 5], [0, 1, 2, 3]]))
    truth[2] = -1
    scorer = PairScorer()
    scorer.model = Stub([np.zeros(15)])
    scorer.fit(jets, n_jets, truth, table)
    # 6 pairs among 4 jets plus 15 among 6, and the third event is left out
    assert scorer.model.features.shape == (21, 7)
    assert scorer.model.labels.sum() == 4


def test_the_scorer_keeps_the_stage_with_the_lowest_loss_on_events_with_a_truth():
    table = assignment_table(4)
    jets = np.zeros((2, 4, 5), dtype=np.float32)
    validation = (jets, np.array([4, 4]), np.array([0, -1]))
    # pairs are 01, 02, 03, 12, 13, 23 and the assignments pair (01, 23), (02, 13)
    # and (03, 12): stage 1 scores them 0, 0, 2 and stage 2 scores them 4, 0, 0
    stages = [np.array([0, 0, 1, 1, 0, 0.0]), np.array([2, 0, 0, 0, 0, 2.0])]
    scorer = PairScorer()
    scorer.model = Stub(stages)
    scorer.fit(jets[:1], np.array([4]), np.array([0]), table, validation)
    assert scorer.best_iter == 2
    scores, legal = scorer.scores(jets, np.array([4, 4]), table)
    assert legal.all()
    assert scores.tolist() == [[4.0, 0.0, 0.0]] * 2
    scorer.best_iter = 1
    assert scorer.scores(jets, np.array([4, 4]), table)[0][0].tolist() == [0, 0, 2]
