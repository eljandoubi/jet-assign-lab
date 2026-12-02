"""Where the b-tag and the true jets sit among the pt-ordered jet slots."""

import numpy as np

from jetassign.assign import AssignmentTable
from jetassign.data import Labelled, real_jets
from jetassign.physics import BTAG


def slot_statistics(labelled: Labelled, table: AssignmentTable) -> dict:
    """b-tag rate and true-jet share by slot, and the b-tag of true and other jets."""
    jets, n_jets, truth = labelled.jets, labelled.n_jets, labelled.truth
    width = jets.shape[1]
    real = real_jets(n_jets, width)
    btag = jets[..., BTAG]
    inside = truth >= 0
    member = np.zeros((inside.sum(), width), dtype=bool)
    member[np.arange(inside.sum())[:, None], table.jets[truth[inside]]] = True
    others = real[inside] & ~member
    return {
        "events": len(truth),
        "events_inside": int(inside.sum()),
        "btag_rate": [float(btag[real[:, i], i].mean()) for i in range(width)],
        "true_share": member.mean(axis=0).tolist(),
        "btag_of_true_jets": float(btag[inside][member].mean()),
        "btag_of_other_jets": float(btag[inside][others].mean()),
    }
