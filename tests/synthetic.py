import numpy as np


def massless(pt, phi, btag=0.0):
    return [pt, 0.0, phi, 0.0, btag]


def opposite(phi):
    return phi - np.pi if phi > 0 else phi + np.pi


def synthetic_events(rng, n):
    """Two back-to-back pairs of about 125 GeV, slots shuffled, truth slots known."""
    jets = np.zeros((n, 4, 5), dtype=np.float32)
    targets = np.zeros((n, 4), dtype=np.int64)
    for e in range(n):
        phi = rng.uniform(-np.pi, np.pi, size=2)
        pt = rng.uniform(55, 70, size=2)
        rows = [
            massless(pt[0], phi[0]),
            massless(pt[0], opposite(phi[0])),
            massless(pt[1], phi[1]),
            massless(pt[1], opposite(phi[1])),
        ]
        slot = rng.permutation(4)
        jets[e, slot] = np.array(rows, dtype=np.float32)
        targets[e] = slot
    return jets, targets
