"""Read events from the HDF5 files, order the jets by pt and build model inputs."""

from collections.abc import Mapping
from dataclasses import dataclass

import h5py
import numpy as np

from jetassign.assign import AssignmentTable, truth_index
from jetassign.physics import BTAG, ETA, JET_COLUMNS, MASS, PHI, PT

TRUTH_FIELDS = ("flavor", "matchedfj")
TARGET_KEYS = ("h1/b1", "h1/b2", "h2/b1", "h2/b2")
N_FEATURES = 6


@dataclass
class Events:
    """Jets sorted by pt (zero padded), the number of real jets and optional labels."""

    jets: np.ndarray
    n_jets: np.ndarray
    row: np.ndarray
    targets: np.ndarray | None = None
    kept: np.ndarray | None = None


@dataclass
class Labelled:
    """Labelled events cut to the first n_max jets; truth is -1 outside the cut."""

    jets: np.ndarray
    n_jets: np.ndarray
    truth: np.ndarray


@dataclass(frozen=True)
class Normaliser:
    mean: np.ndarray
    std: np.ndarray


def stack_jets(fields: Mapping[str, np.ndarray]) -> np.ndarray:
    """Stack the allowed jet fields into (events, jets, 5) and refuse truth fields."""
    truth = sorted(set(fields) & set(TRUTH_FIELDS))
    if truth:
        raise ValueError(f"truth information is never an input: {truth}")
    unknown = sorted(set(fields) - set(JET_COLUMNS) - {"MASK"})
    if unknown:
        raise ValueError(f"not an input field: {unknown}")
    return np.stack([fields[name] for name in JET_COLUMNS], axis=-1).astype(np.float32)


def select_rows(n_events: int, limit: int | None, seed: int) -> np.ndarray:
    """Sorted rows of a fixed-seed subset of at most limit events."""
    if limit is None or limit >= n_events:
        return np.arange(n_events)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_events, size=limit, replace=False))


def sort_by_pt(jets: np.ndarray, mask: np.ndarray, slots: np.ndarray | None = None):
    """Order jets by descending pt, padding last, and move target slots with them."""
    key = np.where(mask, -jets[..., PT], np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    jets = np.take_along_axis(jets, order[..., None], axis=1)
    mask = np.take_along_axis(mask, order, axis=1)
    if slots is None:
        return jets, mask, None
    rank = np.argsort(order, axis=1)
    moved = np.take_along_axis(rank, np.clip(slots, 0, None), axis=1)
    return jets, mask, np.where(slots >= 0, moved, -1)


def count_events(path) -> int:
    with h5py.File(path, "r") as handle:
        return int(handle["INPUTS/Jets/MASK"].shape[0])


def read_events(path, limit=None, seed=0, labels=False, rows=None) -> Events:
    """Read the resolved jets (and the Higgs targets when labels is true)."""
    with h5py.File(path, "r") as handle:
        if rows is None:
            rows = select_rows(handle["INPUTS/Jets/MASK"].shape[0], limit, seed)
        names = (*JET_COLUMNS, "MASK")
        fields = {n: handle[f"INPUTS/Jets/{n}"][()][rows] for n in names}
        slots = kept = None
        if labels:
            slots = np.stack(
                [handle[f"TARGETS/{key}"][()][rows] for key in TARGET_KEYS], axis=1
            )
            kept = handle["TARGETS/h1/mask"][()][rows]
            kept = kept & handle["TARGETS/h2/mask"][()][rows]
    mask = fields.pop("MASK")
    jets, mask, targets = sort_by_pt(stack_jets(fields), mask, slots)
    return Events(jets, mask.sum(axis=1), rows, targets, kept)


def save_events(path, events: Events) -> None:
    arrays = {"jets": events.jets, "n_jets": events.n_jets, "row": events.row}
    if events.targets is not None:
        arrays["targets"] = events.targets
        arrays["kept"] = events.kept
    np.savez(path, **arrays)


def load_events(path) -> Events:
    with np.load(path) as data:
        extra = {k: data[k] for k in ("targets", "kept") if k in data}
        return Events(data["jets"], data["n_jets"], data["row"], **extra)


def candidate_coverage(events: Events, sizes=range(4, 11)) -> dict[int, float]:
    """Share of matched events whose four target jets are among the first N by pt."""
    farthest = events.targets[events.kept].max(axis=1)
    return {n: float(np.mean(farthest < n)) for n in sizes}


def choose_n_max(coverage: Mapping[int, float], minimum: float = 0.985) -> int:
    """Smallest candidate set size whose coverage reaches the minimum."""
    return min(n for n, share in coverage.items() if share >= minimum)


def labelled_events(events: Events, table: AssignmentTable) -> Labelled:
    """Events with both Higgs matched, cut to the candidate set of the table."""
    jets = events.jets[events.kept][:, : table.n_max]
    n_jets = np.minimum(events.n_jets[events.kept], table.n_max)
    return Labelled(jets, n_jets, truth_index(table, events.targets[events.kept]))


def real_jets(n_jets: np.ndarray, width: int) -> np.ndarray:
    return np.arange(width)[None, :] < np.asarray(n_jets)[:, None]


def raw_features(jets: np.ndarray) -> np.ndarray:
    """log pt, eta, sin phi, cos phi, log(1 + mass), btag."""
    pt, eta, phi, mass, btag = (jets[..., c] for c in (PT, ETA, PHI, MASS, BTAG))
    columns = [
        np.log(np.maximum(pt, 1e-3)),
        eta,
        np.sin(phi),
        np.cos(phi),
        np.log1p(np.maximum(mass, 0.0)),
        btag,
    ]
    return np.stack(columns, axis=-1)


def fit_normaliser(jets: np.ndarray, n_jets: np.ndarray) -> Normaliser:
    """Mean and standard deviation of every feature over the real jets."""
    raw = raw_features(jets)[real_jets(n_jets, jets.shape[1])]
    return Normaliser(raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-6))


def save_normaliser(path, normaliser: Normaliser) -> None:
    np.savez(path, mean=normaliser.mean, std=normaliser.std)


def load_normaliser(path) -> Normaliser:
    with np.load(path) as data:
        return Normaliser(data["mean"], data["std"])


def model_inputs(jets, n_jets, normaliser: Normaliser, n_max: int):
    """Standardised features of the first n_max jets and the padding flags."""
    jets = jets[:, :n_max]
    real = real_jets(np.minimum(n_jets, n_max), jets.shape[1])
    scaled = (raw_features(jets) - normaliser.mean) / normaliser.std
    scaled = np.where(real[..., None], scaled, 0.0).astype(np.float32)
    return scaled, ~real
