"""Mass pairing and a boosted-tree pair scorer."""

from itertools import islice

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from jetassign.assign import AssignmentTable, legal_mask
from jetassign.physics import BTAG, pair_kinematics, pair_table

HIGGS_MASS = 125.0


def best_four(jets: np.ndarray, n_jets: np.ndarray) -> np.ndarray:
    """Flags of the four jets with the highest btag, then the highest pt."""
    events, width = jets.shape[:2]
    real = np.arange(width)[None, :] < np.asarray(n_jets)[:, None]
    key = np.where(real, -jets[..., BTAG], 1.0)
    # jets are sorted by pt, so a stable sort on btag alone breaks ties by pt
    order = np.argsort(key, axis=1, kind="stable")[:, :4]
    chosen = np.zeros((events, width), dtype=bool)
    chosen[np.arange(events)[:, None], order] = True
    return chosen


def mass_scores(jets, n_jets, table, target=HIGGS_MASS, four_best=False):
    """Minus the summed distance of the two pair masses to the target mass."""
    mass = pair_kinematics(jets, table.pairs)[0]
    first, second = table.pair_ids[:, 0], table.pair_ids[:, 1]
    scores = -(np.abs(mass[:, first] - target) + np.abs(mass[:, second] - target))
    legal = legal_mask(table, n_jets)
    if four_best:
        chosen = best_four(jets, n_jets)
        rows = np.arange(len(jets))[:, None, None]
        legal = legal & chosen[rows, table.jets[None]].all(axis=2)
    return np.where(legal, scores, -np.inf), legal


def median_true_mass(jets, truth, table: AssignmentTable) -> float:
    """Median mass of the true pairs, used as a fitted target mass."""
    inside = truth >= 0
    mass = pair_kinematics(jets[inside], table.pairs)[0]
    ids = table.pair_ids[truth[inside]]
    return float(np.median(mass[np.arange(len(ids))[:, None], ids]))


def pair_labels(truth: np.ndarray, table: AssignmentTable) -> np.ndarray:
    """Boolean (events, pairs): the pair belongs to the true assignment."""
    labels = np.zeros((len(truth), len(table.pairs)), dtype=bool)
    rows = np.flatnonzero(truth >= 0)
    ids = table.pair_ids[truth[rows]]
    labels[rows, ids[:, 0]] = True
    labels[rows, ids[:, 1]] = True
    return labels


class PairScorer:
    """Boosted trees on pair features; an assignment scores the sum of two logits."""

    def __init__(self, max_iter: int = 300, seed: int = 0):
        self.max_iter = max_iter
        self.best_iter = max_iter
        self.model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=0.1,
            max_leaf_nodes=31,
            early_stopping=False,
            random_state=seed,
        )

    def fit(self, jets, n_jets, truth, table: AssignmentTable, validation=None):
        """Fit on events with a true assignment and choose the iteration count."""
        inside = truth >= 0
        features = pair_table(jets[inside], table.pairs)
        labels = pair_labels(truth[inside], table)
        width = jets.shape[1]
        real = np.arange(width)[None, :] < np.asarray(n_jets[inside])[:, None]
        usable = real[:, table.pairs[:, 0]] & real[:, table.pairs[:, 1]]
        self.model.fit(features[usable], labels[usable])
        if validation is not None:
            self.best_iter = self._best_iteration(validation, table)
        return self

    def _best_iteration(self, validation, table: AssignmentTable) -> int:
        jets, n_jets, truth = validation
        keep = truth >= 0
        jets, n_jets, truth = jets[keep], n_jets[keep], truth[keep]
        features = pair_table(jets, table.pairs).reshape(-1, 7)
        legal = legal_mask(table, n_jets)
        losses = []
        for stage in self.model.staged_decision_function(features):
            logits = np.asarray(stage).reshape(len(jets), -1)
            scores = self._assignment_scores(logits, legal, table)
            shifted = scores - scores.max(axis=1, keepdims=True)
            log_norm = np.log(np.exp(shifted).sum(axis=1))
            on_truth = shifted[np.arange(len(jets)), truth]
            losses.append(float(np.mean(log_norm - on_truth)))
        return int(np.argmin(losses)) + 1

    @staticmethod
    def _assignment_scores(logits, legal, table: AssignmentTable) -> np.ndarray:
        first, second = table.pair_ids[:, 0], table.pair_ids[:, 1]
        return np.where(legal, logits[:, first] + logits[:, second], -np.inf)

    def scores(self, jets, n_jets, table: AssignmentTable):
        """Assignment scores and the legal mask for events cut to the table size."""
        features = pair_table(jets, table.pairs).reshape(-1, 7)
        stages = self.model.staged_decision_function(features)
        out = next(islice(stages, self.best_iter - 1, None))
        logits = np.asarray(out).reshape(len(jets), -1)
        legal = legal_mask(table, n_jets)
        return self._assignment_scores(logits, legal, table), legal
