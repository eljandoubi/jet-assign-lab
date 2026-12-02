"""Validation split, label budgets and shuffled labels."""

import numpy as np

from jetassign.assign import AssignmentTable, legal_mask


def split_pool(truth: np.ndarray, n_valid: int = 2000, seed: int = 1234):
    """Validation and pool rows among events whose truth is in the candidate set."""
    inside = np.flatnonzero(truth >= 0)
    order = np.random.default_rng(seed).permutation(inside)
    return np.sort(order[:n_valid]), np.sort(order[n_valid:])


def budget_subset(pool: np.ndarray, budget: int | None, seed: int) -> np.ndarray:
    """The first budget rows of a seed-dependent permutation of the pool."""
    order = np.random.default_rng(seed).permutation(pool)
    return order if budget is None else order[:budget]


def shuffle_within_jet_count(truth, n_jets, seed: int) -> np.ndarray:
    """Permute truth among events with the same number of jets, so it stays legal."""
    rng = np.random.default_rng(seed)
    shuffled = np.array(truth, copy=True)
    for count in np.unique(n_jets):
        rows = np.flatnonzero(n_jets == count)
        shuffled[rows] = truth[rng.permutation(rows)]
    return shuffled


def random_legal_labels(n_jets, table: AssignmentTable, seed: int) -> np.ndarray:
    """One uniformly drawn legal assignment per event, unrelated to its jets."""
    draw = np.random.default_rng(seed).random((len(n_jets), table.size))
    draw[~legal_mask(table, n_jets)] = -1.0
    return draw.argmax(axis=1)
