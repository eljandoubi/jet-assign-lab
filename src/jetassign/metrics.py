"""Accuracy, top-k, calibration and bootstrap intervals for assignment scores."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t

from jetassign.assign import AssignmentTable


def posterior(scores: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Softmax of the assignment scores over the legal assignments of each event."""
    masked = np.where(legal, scores, -np.inf)
    weights = np.exp(masked - masked.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def truth_rank(scores: np.ndarray, truth: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Rank of the true assignment, ties against it, last when it cannot be ranked."""
    events = np.arange(len(scores))
    safe = np.where(truth >= 0, truth, 0)
    rankable = (truth >= 0) & legal[events, safe]
    beats = (scores >= scores[events, safe][:, None]) & legal
    beats[events, safe] = False
    rank = 1 + beats.sum(axis=1)
    return np.where(rankable, rank, scores.shape[1] + 1)


def assignment_hits(truth: np.ndarray, table: AssignmentTable) -> np.ndarray:
    """True pairs (0, 1 or 2) of each assignment; zero when the truth is outside."""
    actual = table.pair_ids[np.where(truth >= 0, truth, 0)]
    first = (table.pair_ids[None, :, :1] == actual[:, None, :]).any(axis=2)
    second = (table.pair_ids[None, :, 1:] == actual[:, None, :]).any(axis=2)
    return np.where((truth >= 0)[:, None], first.astype(int) + second, 0)


def top_pairs(scores: np.ndarray, truth: np.ndarray, table: AssignmentTable):
    """True pairs of the top-scored assignment; a tie counts against the method."""
    tied = scores == scores.max(axis=1, keepdims=True)
    return np.where(tied, assignment_hits(truth, table), 2).min(axis=1)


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


def tied_bins(confidence: np.ndarray, n_bins: int) -> list[np.ndarray]:
    """Equal-mass bins in which identical confidences always share a bin."""
    order = np.argsort(confidence, kind="stable")
    ranked = confidence[order]
    bin_of_position = np.empty(len(order), dtype=np.int64)
    for k, chunk in enumerate(np.array_split(np.arange(len(order)), n_bins)):
        bin_of_position[chunk] = k
    # a run of equal values joins the bin that holds its first member
    label = bin_of_position[np.searchsorted(ranked, ranked, side="left")]
    return [order[label == k] for k in np.unique(label)]


def reliability(
    confidence: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 15,
    keep_ties: bool = False,
):
    """Mean confidence, accuracy and count of each equal-mass confidence bin."""
    bins = (tied_bins if keep_ties else equal_mass_bins)(confidence, n_bins)
    mean_confidence = np.array([confidence[b].mean() for b in bins])
    accuracy = np.array([correct[b].mean() for b in bins])
    return mean_confidence, accuracy, np.array([len(b) for b in bins])


def expected_calibration_error(
    confidence, correct, n_bins: int = 15, keep_ties: bool = False
) -> float:
    """Weighted gap between accuracy and confidence; keep_ties never splits a tie."""
    mean_confidence, accuracy, count = reliability(
        confidence, correct, n_bins, keep_ties
    )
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


def bootstrap_seed_means(
    values, n_boot: int = 2000, seed: int = 0, level: float = 0.95
):
    """Means over events and seeds; each resample draws the seeds, then the events."""
    values = np.asarray(values, dtype=float)
    n_events, n_seeds, width = values.shape
    flat = values.reshape(n_events, n_seeds * width)
    event_rng, seed_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    means = np.empty((n_boot, width))
    for b in range(n_boot):
        drawn = event_rng.integers(0, n_events, n_events)
        counts = np.bincount(drawn, minlength=n_events)
        per_seed = (counts @ flat).reshape(n_seeds, width) / n_events
        means[b] = per_seed[seed_rng.integers(0, n_seeds, n_seeds)].mean(axis=0)
    low, high = np.percentile(means, [50 * (1 - level), 50 * (1 + level)], axis=0)
    return values.mean(axis=(0, 1)), low, high


def seed_t_interval(values, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t interval of one value per seed, such as a paired difference."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    half = student_t.ppf(0.5 + level / 2, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return (
        float(values.mean()),
        float(values.mean() - half),
        float(values.mean() + half),
    )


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
    return Outcomes(
        truth_rank(scores, truth, legal),
        top_pairs(np.where(legal, scores, -np.inf), truth, table),
        posterior(scores, legal).max(axis=1),
    )


def outcomes_from_posterior(prob, truth, legal, table: AssignmentTable) -> Outcomes:
    """Outcomes of a posterior given directly, such as an ensemble mean."""
    return Outcomes(
        truth_rank(prob, truth, legal),
        top_pairs(np.where(legal, prob, -np.inf), truth, table),
        np.where(legal, prob, 0.0).max(axis=1),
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
