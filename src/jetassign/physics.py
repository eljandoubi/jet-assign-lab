"""Jet four-vectors and pair kinematics."""

import numpy as np

JET_COLUMNS = ("pt", "eta", "phi", "mass", "btag")
PT, ETA, PHI, MASS, BTAG = range(5)


def four_vectors(jets: np.ndarray) -> np.ndarray:
    """(E, px, py, pz) in float64 for jets with the columns of JET_COLUMNS."""
    pt, eta, phi, mass = (jets[..., c].astype(np.float64) for c in (PT, ETA, PHI, MASS))
    mass = np.clip(mass, 0.0, None)
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    energy = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return np.stack([energy, px, py, pz], axis=-1)


def invariant_mass(vectors: np.ndarray) -> np.ndarray:
    squared = vectors[..., 0] ** 2 - (vectors[..., 1:] ** 2).sum(axis=-1)
    return np.sqrt(np.clip(squared, 0.0, None))


def delta_r(eta_a, phi_a, eta_b, phi_b):
    dphi = np.abs(phi_a - phi_b)
    dphi = np.where(dphi > np.pi, 2 * np.pi - dphi, dphi)
    return np.hypot(eta_a - eta_b, dphi)


def pair_kinematics(jets: np.ndarray, pairs: np.ndarray):
    """Mass, transverse momentum and delta R of each pair, shape (events, pairs)."""
    first, second = pairs[:, 0], pairs[:, 1]
    vectors = four_vectors(jets)
    total = vectors[:, first] + vectors[:, second]
    mass = invariant_mass(total)
    pt = np.hypot(total[..., 1], total[..., 2])
    dr = delta_r(
        jets[:, first, ETA].astype(np.float64),
        jets[:, first, PHI].astype(np.float64),
        jets[:, second, ETA].astype(np.float64),
        jets[:, second, PHI].astype(np.float64),
    )
    return mass, pt, dr


def pair_inputs(mass: np.ndarray, pt: np.ndarray, dr: np.ndarray) -> np.ndarray:
    """Scaled pair features for the network: log(m/125), dR/3, log(pT/100)."""
    columns = [np.log((mass + 1.0) / 126.0), dr / 3.0, np.log((pt + 1.0) / 101.0)]
    return np.stack(columns, axis=-1).astype(np.float32)


def pair_table(jets: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Features of the boosted-tree scorer: m, pT, dR, two btags, two pT values."""
    mass, pt, dr = pair_kinematics(jets, pairs)
    first, second = pairs[:, 0], pairs[:, 1]
    columns = [
        mass,
        pt,
        dr,
        jets[:, first, BTAG],
        jets[:, second, BTAG],
        jets[:, first, PT],
        jets[:, second, PT],
    ]
    return np.stack(columns, axis=-1).astype(np.float32)
