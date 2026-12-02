"""Shared setup of the labelled pool, the validation events and the test events."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jetassign.assign import AssignmentTable, assignment_table
from jetassign.data import (
    Labelled,
    Normaliser,
    fit_normaliser,
    labelled_events,
    load_events,
    load_normaliser,
)
from jetassign.splits import budget_subset, split_pool


@dataclass
class Study:
    table: AssignmentTable
    normaliser: Normaliser
    labelled: Labelled
    valid_rows: np.ndarray
    pool_rows: np.ndarray


PREPARED = "prepared.json"


def write_prepared(npz: Path, n_max: int) -> None:
    """Store the candidate set size next to the prepared events."""
    (npz / PREPARED).write_text(json.dumps({"n_max": n_max}) + "\n")


def prepared_n_max(npz: Path, requested: int | None = None) -> int:
    """Candidate set size of the prepared events; a different request is refused."""
    path = npz / PREPARED
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/prepare.py first")
    stored = int(json.loads(path.read_text())["n_max"])
    if requested is not None and requested != stored:
        raise ValueError(
            f"candidate width {requested} conflicts with the {stored} stored "
            f"with the prepared events in {npz}"
        )
    return stored


def subset(labelled: Labelled, rows: np.ndarray) -> Labelled:
    return Labelled(labelled.jets[rows], labelled.n_jets[rows], labelled.truth[rows])


def load_study(npz: Path, n_max: int | None = None, n_valid: int = 2000) -> Study:
    """Matched HH training events, split into validation and pool rows."""
    table = assignment_table(prepared_n_max(npz, n_max))
    normaliser = load_normaliser(npz / "normaliser.npz")
    labelled = labelled_events(load_events(npz / "hh_train.npz"), table)
    valid_rows, pool_rows = split_pool(labelled.truth, n_valid)
    return Study(table, normaliser, labelled, valid_rows, pool_rows)


def labelled_normaliser(study: Study, budget: int | None, seed: int) -> Normaliser:
    """Standardisation fitted on the labelled events of one run and nothing else."""
    train = subset(study.labelled, budget_subset(study.pool_rows, budget, seed))
    return fit_normaliser(train.jets, train.n_jets)


def load_test(npz: Path, table: AssignmentTable) -> Labelled:
    """Matched HH test events, truth is -1 outside the candidate set."""
    return labelled_events(load_events(npz / "hh_test.npz"), table)
