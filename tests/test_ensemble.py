import numpy as np
import pytest

from jetassign.assign import assignment_table
from load_script import load_script

ensemble = load_script("ensemble")

# posteriors of three members on four events with three legal assignments each
MEMBERS = [
    [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.5, 0.3, 0.2], [0.2, 0.2, 0.6]],
    [[0.1, 0.8, 0.1], [0.2, 0.5, 0.3], [0.6, 0.2, 0.2], [0.3, 0.3, 0.4]],
    [[0.2, 0.2, 0.6], [0.3, 0.4, 0.3], [0.1, 0.2, 0.7], [0.1, 0.1, 0.8]],
]
TRUTH = np.array([1, 1, 0, 2])


def cell_of_members(members):
    scores = [np.log(np.array(posterior)) for posterior in members]
    return ensemble.ensemble_cell(scores, TRUTH, assignment_table(4), 50)


def test_the_ensemble_posterior_is_the_mean_of_all_the_members_not_the_last_one():
    cell, found = cell_of_members(MEMBERS)
    # the mean posteriors are (1/3, 2/5, 4/15), (1/5, 1/2, 3/10), (2/5, 7/30, 11/30)
    # and (1/5, 1/5, 3/5): the truth is the top assignment of every event
    assert found.confidence.tolist() == pytest.approx([0.4, 0.5, 0.4, 0.6])
    assert found.rank.tolist() == [1, 1, 1, 1]
    assert cell["ensemble"]["exact"] == 1.0
    # the members alone get 3, 4 and 2 of the 4 events right
    assert cell["single"]["exact"] == pytest.approx([0.75, 1.0, 0.5])
    assert cell["members"] == 3


def test_the_ensemble_brier_score_and_calibration_error_follow_the_mean_posterior():
    cell, _ = cell_of_members(MEMBERS)
    # per event: 122/225, 0.38, 494/900 and 0.24
    assert cell["ensemble"]["brier"]["mean"] == pytest.approx(1.7111111 / 4)
    # every event is right, so each bin has a gap of one minus its confidence
    assert cell["ensemble"]["ece"]["mean"] == pytest.approx(0.525)
    assert cell["ensemble"]["ece_ties_together"]["mean"] == pytest.approx(0.525)


def test_a_single_member_makes_an_ensemble_equal_to_that_member():
    cell, found = cell_of_members(MEMBERS[2:])
    assert cell["members"] == 1
    assert cell["ensemble"]["exact"] == cell["single"]["exact"][0] == 0.5
    assert found.confidence.tolist() == pytest.approx([0.6, 0.4, 0.7, 0.8])
