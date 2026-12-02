import numpy as np
import pytest

from jetassign.assign import assignment_table, truth_index
from jetassign.data import (
    Events,
    Labelled,
    fit_normaliser,
    save_events,
    save_normaliser,
)
from jetassign.metrics import headline, load_outcomes, outcomes, save_outcomes
from jetassign.physics import PT
from jetassign.study import (
    Study,
    labelled_normaliser,
    load_study,
    load_test,
    prepared_n_max,
    subset,
    write_prepared,
)


def hand_made_outcomes():
    table = assignment_table(5)
    pair_a = truth_index(table, np.array([[0, 1, 2, 3]]))[0]
    pair_b = truth_index(table, np.array([[0, 1, 2, 4]]))[0]
    scores = np.zeros((3, table.size))
    scores[0, pair_a] = 5.0
    scores[1, pair_b], scores[1, pair_a] = 5.0, 3.0
    truth = np.array([pair_a, pair_a, -1])
    return outcomes(scores, truth, np.ones_like(scores, dtype=bool), table)


def test_outcomes_on_three_hand_made_events():
    result = hand_made_outcomes()
    assert result.rank.tolist() == [1, 2, 16]
    assert result.pairs.tolist() == [2, 1, 0]
    first = np.exp(5) / (np.exp(5) + 14)
    second = np.exp(5) / (np.exp(5) + np.exp(3) + 13)
    assert result.confidence[:2].tolist() == pytest.approx([first, second])


def test_headline_numbers_follow_from_the_ranks():
    shown = headline(hand_made_outcomes())
    assert shown["exact"] == pytest.approx(1 / 3)
    assert shown["top2"] == pytest.approx(2 / 3)
    assert shown["top3"] == pytest.approx(2 / 3)
    assert shown["per_higgs"] == pytest.approx((2 + 1 + 0) / 2 / 3)


def test_outcomes_round_trip(tmp_path):
    result = hand_made_outcomes()
    save_outcomes(tmp_path / "o.npz", result)
    again = load_outcomes(tmp_path / "o.npz")
    assert np.array_equal(again.rank, result.rank)
    assert np.array_equal(again.pairs, result.pairs)
    assert np.allclose(again.confidence, result.confidence)


def write_tiny_npz(folder, n_max=5):
    jets = np.zeros((4, 10, 5), dtype=np.float32)
    jets[:, :6, 0] = [90, 80, 70, 60, 50, 40]
    jets[:, :6, 3] = 5.0
    targets = np.array([[0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 2, 4], [0, 1, 2, 9]])
    events = Events(
        jets,
        np.full(4, 6),
        np.arange(4),
        targets,
        np.array([True, True, True, False]),
    )
    save_events(folder / "hh_train.npz", events)
    save_events(folder / "hh_test.npz", events)
    save_normaliser(folder / "normaliser.npz", fit_normaliser(jets, events.n_jets))
    write_prepared(folder, n_max)


def test_study_splits_the_matched_events_inside_the_candidate_set(tmp_path):
    write_tiny_npz(tmp_path)
    study = load_study(tmp_path, n_valid=1)
    assert study.table.size == 15
    assert len(study.valid_rows) == 1 and len(study.pool_rows) == 2
    assert len(study.labelled.truth) == 3
    assert not set(study.valid_rows) & set(study.pool_rows)


def test_test_events_keep_the_ones_outside_the_candidate_set(tmp_path):
    write_tiny_npz(tmp_path, n_max=4)
    test = load_test(tmp_path, load_study(tmp_path, n_valid=1).table)
    assert test.truth.tolist()[0] >= 0
    assert (test.truth < 0).sum() == 1
    assert len(subset(test, np.array([0, 2])).truth) == 2


def test_the_candidate_width_is_the_one_stored_with_the_prepared_events(tmp_path):
    write_tiny_npz(tmp_path, n_max=5)
    assert prepared_n_max(tmp_path) == 5
    assert prepared_n_max(tmp_path, 5) == 5
    assert load_study(tmp_path, n_valid=1).table.n_max == 5
    write_prepared(tmp_path, 6)
    assert load_study(tmp_path, n_valid=1).table.size == 45


def test_a_width_that_differs_from_the_stored_one_is_refused(tmp_path):
    write_tiny_npz(tmp_path, n_max=5)
    with pytest.raises(ValueError, match="conflicts"):
        prepared_n_max(tmp_path, 8)
    with pytest.raises(ValueError, match="conflicts"):
        load_study(tmp_path, n_max=4, n_valid=1)


def test_prepared_events_without_a_stored_width_are_refused(tmp_path):
    write_tiny_npz(tmp_path)
    (tmp_path / "prepared.json").unlink()
    with pytest.raises(FileNotFoundError, match="prepare.py"):
        load_study(tmp_path, n_valid=1)


def test_the_labelled_normaliser_uses_the_events_of_the_run_and_no_other():
    jets = np.zeros((3, 4, 5), dtype=np.float32)
    jets[0, :2, PT], jets[1, :2, PT], jets[2, :2, PT] = (
        [np.e, np.e**3],
        [np.e, np.e**3],
        [1e6, 1e6],
    )
    labelled = Labelled(jets, np.full(3, 2), np.zeros(3, dtype=np.int64))
    table = assignment_table(4)
    study = Study(
        table,
        fit_normaliser(jets, labelled.n_jets),
        labelled,
        np.array([2]),
        np.array([0, 1]),
    )
    own = labelled_normaliser(study, 2, seed=0)
    # log pt is 1 and 3 in the two labelled events and 13.8 in the validation event
    assert own.mean[0] == pytest.approx(2.0, abs=1e-5)
    assert own.std[0] == pytest.approx(1.0, abs=1e-5)
    assert study.normaliser.mean[0] > 5.0
    all_labels = labelled_normaliser(study, None, seed=1)
    assert all_labels.mean[0] == pytest.approx(own.mean[0])
