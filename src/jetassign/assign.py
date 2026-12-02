"""Legal assignments of jets to two unordered pairs."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np


def n_assignments(n: int) -> int:
    """Number of ways to split four of n jets into two unordered pairs."""
    if n < 4:
        return 0
    return comb(n, 2) * comb(n - 2, 2) // 2


@dataclass(frozen=True)
class AssignmentTable:
    """All assignments of n_max jets: pairs, pair ids, jets and a truth lookup."""

    n_max: int
    pairs: np.ndarray
    pair_ids: np.ndarray
    jets: np.ndarray
    lookup: np.ndarray

    @property
    def size(self) -> int:
        return len(self.pair_ids)


@lru_cache(maxsize=None)
def assignment_table(n_max: int) -> AssignmentTable:
    pairs = np.array(list(combinations(range(n_max), 2)), dtype=np.int64)
    rows = [
        (a, b)
        for a, b in combinations(range(len(pairs)), 2)
        if len({*pairs[a].tolist(), *pairs[b].tolist()}) == 4
    ]
    pair_ids = np.array(rows, dtype=np.int64)
    jets = pairs[pair_ids].reshape(-1, 4)
    lookup = np.full((n_max,) * 4, -1, dtype=np.int64)
    for k, (a, b, c, d) in enumerate(jets.tolist()):
        for first, second in ((a, b), (b, a)):
            for third, fourth in ((c, d), (d, c)):
                lookup[first, second, third, fourth] = k
                lookup[third, fourth, first, second] = k
    return AssignmentTable(n_max, pairs, pair_ids, jets, lookup)


def truth_index(table: AssignmentTable, targets: np.ndarray) -> np.ndarray:
    """Index of the true assignment, -1 when a target jet lies outside the table."""
    targets = np.asarray(targets)
    inside = ((targets >= 0) & (targets < table.n_max)).all(axis=1)
    safe = np.where(inside[:, None], targets, 0)
    found = table.lookup[safe[:, 0], safe[:, 1], safe[:, 2], safe[:, 3]]
    return np.where(inside, found, -1)


def legal_mask(table: AssignmentTable, n_jets: np.ndarray) -> np.ndarray:
    """Boolean (events, assignments): true when all four jets are real jets."""
    return table.jets.max(axis=1)[None, :] < np.asarray(n_jets)[:, None]


def legal_counts(n_jets: np.ndarray, n_max: int) -> np.ndarray:
    """Number of legal assignments of each event within the first n_max jets."""
    counts = np.array([n_assignments(n) for n in range(n_max + 1)])
    return counts[np.minimum(np.asarray(n_jets), n_max)]


def chance_level(n_jets: np.ndarray, n_max: int) -> float:
    """Mean over events of one divided by the number of legal assignments."""
    return float(np.mean(1.0 / legal_counts(n_jets, n_max)))


def attainable_chance(n_jets: np.ndarray, truth: np.ndarray, n_max: int) -> np.ndarray:
    """Chance of each event, zero when the true assignment is outside the set."""
    return np.where(np.asarray(truth) >= 0, 1.0 / legal_counts(n_jets, n_max), 0.0)
