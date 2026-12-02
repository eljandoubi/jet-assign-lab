"""Accuracy, top-k, calibration and bootstrap intervals for assignment scores."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from jetassign.assign import AssignmentTable


def posterior(scores: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Softmax of the assignment scores over the legal assignments of each event."""
    masked = np.where(legal, scores, -np.inf)
    weights = np.exp(masked - masked.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def truth_rank(scores: np.ndarray, truth: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Rank of the true assignment, ties against it, last when it is outside."""
    events = np.arange(len(scores))
    safe = np.where(truth >= 0, truth, 0)
    beats = (scores >= scores[events, safe][:, None]) & legal
    beats[events, safe] = False
    rank = 1 + beats.sum(axis=1)
    return np.where(truth >= 0, rank, scores.shape[1] + 1)


def correct_pairs(pred: np.ndarray, truth: np.ndarray, table: AssignmentTable):
    """Number of predicted pairs (0, 1 or 2) that are true pairs."""
    guessed = table.pair_ids[pred]
    actual = table.pair_ids[np.where(truth >= 0, truth, 0)]
    hits = (guessed[:, :, None] == actual[:, None, :]).any(axis=2).sum(axis=1)
    return np.where(truth >= 0, hits, 0)


def brier_per_event(prob: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Squared error of the posterior against the one-hot truth, for each event."""
    events = np.arange(len(prob))
    squared = (prob**2).sum(axis=1)
    on_truth = prob[events, np.where(truth >= 0, truth, 0)]
    return np.where(truth >= 0, squared - 2 * on_truth + 1, squared + 1)


def brier_score(prob: np.ndarray, truth: np.ndarray) -> float:
    return float(brier_per_event(prob, truth).mean())


def equal_mass_bins(confidence: np.ndarray, n_bins: int) -> list[np.ndarray]:
    order = np.argsort(confidence, kind="stable")
    return [chunk for chunk in np.array_split(order, n_bins) if len(chunk)]


def reliability(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15):
    """Mean confidence, accuracy and count of each equal-mass confidence bin."""
    bins = equal_mass_bins(confidence, n_bins)
    mean_confidence = np.array([confidence[b].mean() for b in bins])
    accuracy = np.array([correct[b].mean() for b in bins])
    return mean_confidence, accuracy, np.array([len(b) for b in bins])


def expected_calibration_error(confidence, correct, n_bins: int = 15) -> float:
    mean_confidence, accuracy, count = reliability(confidence, correct, n_bins)
    return float((count * np.abs(accuracy - mean_confidence)).sum() / count.sum())


def selective_accuracy(confidence, correct, coverages: Sequence[float]) -> list[float]:
    """Accuracy on the most confident fraction of events, for each coverage."""
    ranked = np.asarray(correct, dtype=float)[np.argsort(-confidence, kind="stable")]
    sizes = [max(1, round(c * len(ranked))) for c in coverages]
    return [float(ranked[:n].mean()) for n in sizes]


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Point estimate and percentile interval from resampling the events."""
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    n = len(values)
    stats = np.array([statistic(values[rng.integers(0, n, n)]) for _ in range(n_boot)])
    low, high = np.percentile(stats, [50 * (1 - level), 50 * (1 + level)])
    return float(statistic(values)), float(low), float(high)


def bootstrap_means(values, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """Column means with percentile intervals; every column shares the resamples."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    stats = np.empty((n_boot, values.shape[1]))
    for b in range(n_boot):
        stats[b] = values[rng.integers(0, n, n)].mean(axis=0)
    low, high = np.percentile(stats, [50 * (1 - level), 50 * (1 + level)], axis=0)
    return values.mean(axis=0), low, high


@dataclass
class Outcomes:
    """Per-event results of one method: rank of the truth, true pairs, confidence."""

    rank: np.ndarray
    pairs: np.ndarray
    confidence: np.ndarray

    @property
    def exact(self) -> np.ndarray:
        return self.rank == 1

    def top(self, k: int) -> np.ndarray:
        return self.rank <= k

    @property
    def per_higgs(self) -> np.ndarray:
        return self.pairs / 2.0


def outcomes(scores, truth, legal, table: AssignmentTable) -> Outcomes:
    prob = posterior(scores, legal)
    return Outcomes(
        truth_rank(scores, truth, legal),
        correct_pairs(scores.argmax(axis=1), truth, table),
        prob.max(axis=1),
    )


def outcomes_from_posterior(prob, truth, legal, table: AssignmentTable) -> Outcomes:
    """Outcomes of a posterior given directly, such as an ensemble mean."""
    return Outcomes(
        truth_rank(prob, truth, legal),
        correct_pairs(prob.argmax(axis=1), truth, table),
        prob.max(axis=1),
    )


def headline(result: Outcomes) -> dict:
    return {
        "exact": float(result.exact.mean()),
        "per_higgs": float(result.per_higgs.mean()),
        "top2": float(result.top(2).mean()),
        "top3": float(result.top(3).mean()),
    }


def save_outcomes(path, result: Outcomes) -> None:
    np.savez_compressed(
        path, rank=result.rank, pairs=result.pairs, confidence=result.confidence
    )


def load_outcomes(path) -> Outcomes:
    with np.load(path) as data:
        return Outcomes(data["rank"], data["pairs"], data["confidence"])
