import numpy as np
import pytest

from jetassign.physics import (
    delta_r,
    four_vectors,
    invariant_mass,
    pair_inputs,
    pair_kinematics,
    pair_table,
)

PAIRS = np.array([[0, 1], [0, 2]])


def make_jets():
    """Three jets of pt 62.5 GeV at eta 0 and phi 0, pi and pi/2, with a btag each."""
    rows = [
        [62.5, 0.0, 0.0, 0.0, 1.0],
        [62.5, 0.0, np.pi, 0.0, 0.0],
        [62.5, 0.0, np.pi / 2, 0.0, 1.0],
    ]
    return np.array([rows], dtype=np.float32)


def test_back_to_back_massless_jets_make_a_125_gev_pair():
    mass, pt, dr = pair_kinematics(make_jets(), PAIRS)
    assert mass[0, 0] == pytest.approx(125.0, abs=1e-3)
    assert pt[0, 0] == pytest.approx(0.0, abs=1e-3)
    assert dr[0, 0] == pytest.approx(np.pi, abs=1e-6)


def test_perpendicular_jets_make_a_pair_of_mass_pt_times_root_two():
    mass, pt, dr = pair_kinematics(make_jets(), PAIRS)
    assert mass[0, 1] == pytest.approx(62.5 * np.sqrt(2), abs=1e-3)
    assert pt[0, 1] == pytest.approx(62.5 * np.sqrt(2), abs=1e-3)
    assert dr[0, 1] == pytest.approx(np.pi / 2, abs=1e-6)


def test_a_jet_at_rest_in_the_transverse_plane_keeps_its_mass():
    jet = np.array([[[0.0, 0.0, 0.0, 12.0, 0.0]]], dtype=np.float32)
    assert invariant_mass(four_vectors(jet))[0, 0] == pytest.approx(12.0)


def test_delta_phi_wraps_around_pi():
    assert delta_r(0.0, 3.0, 0.0, -3.0) == pytest.approx(2 * np.pi - 6.0)


def test_pair_inputs_vanish_at_the_reference_values():
    out = pair_inputs(np.array([[125.0]]), np.array([[100.0]]), np.array([[0.0]]))
    assert out.shape == (1, 1, 3)
    assert out[0, 0].tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)


def test_pair_inputs_are_smoothed_logs_of_mass_and_pt_and_delta_r_over_three():
    out = pair_inputs(np.array([[251.0]]), np.array([[201.0]]), np.array([[1.5]]))
    # log((251 + 1) / 126), 1.5 / 3 and log((201 + 1) / 101)
    assert out[0, 0].tolist() == pytest.approx([np.log(2), 0.5, np.log(2)], abs=1e-6)
    empty = pair_inputs(np.array([[0.0]]), np.array([[0.0]]), np.array([[0.0]]))
    assert empty[0, 0, 2] == pytest.approx(np.log(1 / 101), abs=1e-6)


def test_pair_inputs_scale_the_delta_r_by_three():
    out = pair_inputs(np.array([[0.0]]), np.array([[0.0]]), np.array([[3.0]]))
    assert out[0, 0, 0] == pytest.approx(np.log(1 / 126), abs=1e-6)
    assert out[0, 0, 1] == pytest.approx(1.0)


def test_pair_table_holds_mass_pt_dr_btags_and_pts():
    table = pair_table(make_jets(), PAIRS)
    assert table.shape == (1, 2, 7)
    assert table[0, 0, 3:5].tolist() == [1.0, 0.0]
    assert table[0, 1, 3:5].tolist() == [1.0, 1.0]
    assert table[0, 1, 5:].tolist() == [62.5, 62.5]


def test_pair_table_columns_start_with_mass_then_pt_then_delta_r():
    table = pair_table(make_jets(), PAIRS)
    # the back to back pair has mass 125 and no pt, the perpendicular one has
    # mass and pt of 62.5 times the square root of two
    assert table[0, 0, :3].tolist() == pytest.approx([125.0, 0.0, np.pi], abs=1e-3)
    root = 62.5 * 2**0.5
    assert table[0, 1, :3].tolist() == pytest.approx([root, root, np.pi / 2], abs=1e-3)
