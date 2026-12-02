import numpy as np

from jetassign.assign import assignment_table, legal_mask
from jetassign.splits import (
    budget_subset,
    random_legal_labels,
    shuffle_within_jet_count,
    split_pool,
)


def test_validation_and_pool_are_disjoint_and_skip_events_outside_the_set():
    truth = np.array([3, -1, 5, 7, -1, 2, 9, 1, 4, 6])
    valid, pool = split_pool(truth, n_valid=3, seed=0)
    assert len(valid) == 3 and len(pool) == 5
    assert not set(valid) & set(pool)
    assert set(valid) | set(pool) == {0, 2, 3, 5, 6, 7, 8, 9}


def test_split_is_fixed_by_its_seed():
    truth = np.arange(50)
    first = split_pool(truth, n_valid=10, seed=4)
    again = split_pool(truth, n_valid=10, seed=4)
    assert np.array_equal(first[0], again[0]) and np.array_equal(first[1], again[1])


def test_budgets_take_a_prefix_of_one_permutation_per_seed():
    pool = np.arange(100, 200)
    small = budget_subset(pool, 10, seed=1)
    large = budget_subset(pool, 40, seed=1)
    assert large[:10].tolist() == small.tolist()
    assert len(set(large.tolist())) == 40 and set(large) <= set(pool)
    assert budget_subset(pool, 10, seed=2).tolist() != small.tolist()


def test_no_budget_means_the_whole_pool():
    pool = np.arange(30)
    assert sorted(budget_subset(pool, None, seed=0).tolist()) == pool.tolist()


def test_shuffled_truth_keeps_each_jet_count_group_as_a_multiset():
    truth = np.array([0, 1, 2, 3, 10, 11, 12, 13])
    n_jets = np.array([4, 4, 4, 4, 6, 6, 6, 6])
    shuffled = shuffle_within_jet_count(truth, n_jets, seed=3)
    assert sorted(shuffled[:4].tolist()) == [0, 1, 2, 3]
    assert sorted(shuffled[4:].tolist()) == [10, 11, 12, 13]
    assert shuffled.tolist() != truth.tolist()
    assert truth.tolist() == [0, 1, 2, 3, 10, 11, 12, 13]


def test_random_labels_are_legal_and_uniform_among_the_legal_assignments():
    table = assignment_table(6)
    n_jets = np.array([4] * 3000 + [6] * 3000)
    labels = random_legal_labels(n_jets, table, seed=0)
    legal = legal_mask(table, n_jets)
    assert legal[np.arange(len(n_jets)), labels].all()
    four = np.bincount(labels[:3000], minlength=table.size)[legal[0]]
    assert len(four) == 3
    assert np.all(np.abs(four / 3000 - 1 / 3) < 0.05)
    six = np.bincount(labels[3000:], minlength=table.size)
    assert np.all(np.abs(six / 3000 - 1 / 45) < 0.015)
