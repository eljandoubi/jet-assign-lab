"""Shared setup of the labelled pool, the validation events and the test events."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jetassign.assign import AssignmentTable, assignment_table
from jetassign.data import (
    Labelled,
    Normaliser,
    labelled_events,
    load_events,
    load_normaliser,
)
from jetassign.splits import split_pool


@dataclass
class Study:
    table: AssignmentTable
    normaliser: Normaliser
    labelled: Labelled
    valid_rows: np.ndarray
    pool_rows: np.ndarray


def subset(labelled: Labelled, rows: np.ndarray) -> Labelled:
    return Labelled(labelled.jets[rows], labelled.n_jets[rows], labelled.truth[rows])


def load_study(npz: Path, n_max: int = 8, n_valid: int = 2000) -> Study:
    """Matched HH training events, split into validation and pool rows."""
    table = assignment_table(n_max)
    normaliser = load_normaliser(npz / "normaliser.npz")
    labelled = labelled_events(load_events(npz / "hh_train.npz"), table)
    valid_rows, pool_rows = split_pool(labelled.truth, n_valid)
    return Study(table, normaliser, labelled, valid_rows, pool_rows)


def load_test(npz: Path, table: AssignmentTable) -> Labelled:
    """Matched HH test events, truth is -1 outside the candidate set."""
    return labelled_events(load_events(npz / "hh_test.npz"), table)
