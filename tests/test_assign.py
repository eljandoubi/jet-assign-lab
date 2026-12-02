import numpy as np
import pytest

from jetassign.assign import (
    assignment_table,
    attainable_chance,
    chance_level,
    legal_counts,
    legal_mask,
    n_assignments,
    truth_index,
)


@pytest.mark.parametrize("n, expected", [(4, 3), (5, 15), (6, 45), (8, 210), (10, 630)])
def test_number_of_legal_assignments(n, expected):
    assert n_assignments(n) == expected
    assert assignment_table(n).size == expected


def test_too_few_jets_have_no_assignment():
    assert n_assignments(3) == 0


def test_four_jet_table_lists_the_three_pairings():
    table = assignment_table(4)
    pairings = {
        frozenset(map(frozenset, (table.pairs[a].tolist(), table.pairs[b].tolist())))
        for a, b in table.pair_ids
    }
    expected = {
        frozenset({frozenset({0, 1}), frozenset({2, 3})}),
        frozenset({frozenset({0, 2}), frozenset({1, 3})}),
        frozenset({frozenset({0, 3}), frozenset({1, 2})}),
    }
    assert pairings == expected


def test_truth_index_ignores_order_inside_and_between_pairs():
    table = assignment_table(5)
    reference = truth_index(table, np.array([[0, 3, 1, 4]]))[0]
    for targets in ([3, 0, 1, 4], [0, 3, 4, 1], [1, 4, 0, 3], [4, 1, 3, 0]):
        assert truth_index(table, np.array([targets]))[0] == reference
    assert truth_index(table, np.array([[0, 1, 2, 3]]))[0] != reference


def test_truth_index_is_minus_one_outside_the_candidate_set():
    table = assignment_table(5)
    outside = np.array([[0, 1, 2, 5], [0, 1, -1, 3]])
    assert truth_index(table, outside).tolist() == [-1, -1]


def test_legal_mask_hides_assignments_that_use_padded_jets():
    table = assignment_table(5)
    mask = legal_mask(table, np.array([4, 5]))
    assert mask.sum(axis=1).tolist() == [3, 15]
    assert table.jets[mask[0]].max() == 3


def test_legal_counts_and_chance_level():
    n_jets = np.array([4, 5, 9])
    assert legal_counts(n_jets, 5).tolist() == [3, 15, 15]
    assert chance_level(np.array([4, 5]), 5) == pytest.approx((1 / 3 + 1 / 15) / 2)


def test_attainable_chance_gives_nothing_to_events_with_the_truth_outside():
    n_jets = np.array([4, 5, 5])
    truth = np.array([0, -1, 3])
    got = attainable_chance(n_jets, truth, 5)
    assert got.tolist() == pytest.approx([1 / 3, 0.0, 1 / 15])
    # the registered formula credits the middle event with 1 / 15 as well
    assert got.mean() == pytest.approx(2 / 15)
    assert chance_level(n_jets, 5) == pytest.approx(7 / 45)
