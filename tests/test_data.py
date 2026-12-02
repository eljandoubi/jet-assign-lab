import h5py
import numpy as np
import pytest

from jetassign.assign import assignment_table
from jetassign.data import (
    TRUTH_FIELDS,
    Events,
    candidate_coverage,
    choose_n_max,
    count_events,
    fit_normaliser,
    labelled_events,
    load_events,
    load_normaliser,
    model_inputs,
    raw_features,
    read_events,
    save_events,
    save_normaliser,
    select_rows,
    stack_jets,
)
from jetassign.physics import PT

SENTINEL = 99.0


def write_tiny_file(path):
    """Four events with the real schema, slots ordered by btag and then pt."""
    pt = np.zeros((4, 10), dtype=np.float32)
    btag = np.zeros((4, 10), dtype=np.float32)
    mask = np.zeros((4, 10), dtype=bool)
    pt[0, :5] = [40, 30, 100, 70, 20]
    btag[0, :2] = 1
    mask[0, :5] = True
    pt[1, :4] = [50, 60, 80, 90]
    mask[1, :4] = True
    pt[2, :6] = [25, 35, 45, 85, 65, 55]
    btag[2, :3] = 1
    mask[2, :6] = True
    pt[3, :4] = [10, 20, 30, 40]
    mask[3, :4] = True
    zeros = np.zeros((4, 10), dtype=np.float32)
    b1 = np.array([[0, 2], [0, 1], [0, 4], [0, 1]])
    b2 = np.array([[1, 3], [2, 3], [1, 5], [2, -1]])
    with h5py.File(path, "w") as handle:
        jets = handle.create_group("INPUTS/Jets")
        jets["MASK"] = mask
        jets["pt"] = pt
        jets["btag"] = btag
        for name in ("eta", "phi", "mass", "cosphi", "sinphi"):
            jets[name] = zeros
        jets["flavor"] = np.full((4, 10), SENTINEL, dtype=np.float32)
        jets["matchedfj"] = np.full((4, 10), int(SENTINEL), dtype=np.int32)
        for h, h_mask in (("h1", [1, 0, 1, 1]), ("h2", [1, 1, 1, 0])):
            group = handle.create_group(f"TARGETS/{h}")
            col = 0 if h == "h1" else 1
            group["b1"] = b1[:, col]
            group["b2"] = b2[:, col]
            group["mask"] = np.array(h_mask, dtype=bool)
            group["pt"] = np.zeros(4)


@pytest.fixture
def tiny(tmp_path):
    path = tmp_path / "tiny.h5"
    write_tiny_file(path)
    return path


def test_jets_are_sorted_by_pt_with_padding_last(tiny):
    events = read_events(tiny)
    assert events.jets[0, :, PT].tolist() == [100, 70, 40, 30, 20, 0, 0, 0, 0, 0]
    assert events.n_jets.tolist() == [5, 4, 6, 4]


def test_targets_follow_their_jets_to_the_new_positions(tiny):
    events = read_events(tiny, labels=True)
    assert events.targets[0].tolist() == [2, 3, 0, 1]
    assert events.kept.tolist() == [True, False, True, False]


def test_a_second_event_with_a_longer_permutation(tiny):
    events = read_events(tiny, labels=True)
    # slots 0, 1, 4, 5 (pt 25, 35, 65, 55) of event 2 sit at pt ranks 5, 4, 1, 2
    assert events.targets[2].tolist() == [5, 4, 1, 2]


def test_an_absent_target_stays_minus_one(tiny):
    events = read_events(tiny, labels=True)
    # event 3 has pt 10, 20, 30, 40 in slots 0 to 3, so slots 0, 2 and 1 sit at 3, 1, 2
    assert events.targets[3].tolist() == [3, 1, 2, -1]


def test_truth_fields_never_reach_the_arrays(tiny):
    events = read_events(tiny, labels=True)
    assert events.jets.shape == (4, 10, 5)
    assert not np.any(events.jets == SENTINEL)


def test_stack_jets_refuses_truth_fields():
    fields = {name: np.zeros((2, 10)) for name in ("pt", "eta", "phi", "mass", "btag")}
    assert stack_jets(fields).shape == (2, 10, 5)
    for name in TRUTH_FIELDS:
        with pytest.raises(ValueError, match="truth information"):
            stack_jets({**fields, name: np.zeros((2, 10))})


def test_stack_jets_refuses_other_fields():
    fields = {name: np.zeros((2, 10)) for name in ("pt", "eta", "phi", "mass", "btag")}
    with pytest.raises(ValueError, match="not an input field"):
        stack_jets({**fields, "TARGETS/h1/b1": np.zeros((2, 10))})


def test_subset_is_fixed_by_the_seed_and_sorted():
    rows = select_rows(1000, 100, seed=3)
    assert rows.tolist() == select_rows(1000, 100, seed=3).tolist()
    assert rows.tolist() == sorted(set(rows.tolist()))
    assert len(rows) == 100
    assert select_rows(10, 100, seed=3).tolist() == list(range(10))


def test_limit_applies_to_the_loader(tiny):
    events = read_events(tiny, limit=2, seed=1)
    assert len(events.row) == 2
    assert count_events(tiny) == 4


def test_explicit_rows_are_read_in_the_given_order(tiny):
    events = read_events(tiny, rows=np.array([3, 0]))
    assert events.n_jets.tolist() == [4, 5]
    assert events.row.tolist() == [3, 0]


def test_coverage_counts_events_whose_targets_fit_in_the_first_n_jets(tiny):
    coverage = candidate_coverage(read_events(tiny, labels=True))
    assert coverage[4] == 0.5
    assert coverage[5] == 0.5
    assert coverage[6] == 1.0
    assert coverage[10] == 1.0


def test_candidate_set_size_is_the_smallest_one_with_enough_coverage():
    coverage = {6: 0.89, 7: 0.97, 8: 0.99, 9: 0.999}
    assert choose_n_max(coverage) == 8
    assert choose_n_max(coverage, minimum=0.95) == 7


def test_normaliser_round_trip(tmp_path):
    jets = np.random.default_rng(0).uniform(1, 9, size=(5, 6, 5)).astype(np.float32)
    normaliser = fit_normaliser(jets, np.full(5, 6))
    save_normaliser(tmp_path / "norm.npz", normaliser)
    again = load_normaliser(tmp_path / "norm.npz")
    assert np.array_equal(again.mean, normaliser.mean)
    assert np.array_equal(again.std, normaliser.std)


def test_labelled_events_keep_both_matched_and_index_the_truth(tiny):
    table = assignment_table(5)
    labelled = labelled_events(read_events(tiny, labels=True), table)
    assert labelled.jets.shape == (2, 5, 5)
    assert labelled.n_jets.tolist() == [5, 5]
    pair_ids = table.pair_ids[labelled.truth[0]]
    pairs = {frozenset(table.pairs[i].tolist()) for i in pair_ids}
    assert pairs == {frozenset({2, 3}), frozenset({0, 1})}
    assert labelled.truth[1] == -1


def test_save_and_load_round_trip(tiny, tmp_path):
    events = read_events(tiny, labels=True)
    save_events(tmp_path / "events.npz", events)
    again = load_events(tmp_path / "events.npz")
    assert isinstance(again, Events)
    assert np.array_equal(again.jets, events.jets)
    assert np.array_equal(again.targets, events.targets)
    assert np.array_equal(again.kept, events.kept)


def test_normaliser_standardises_over_real_jets_only():
    jets = np.zeros((1, 4, 5), dtype=np.float32)
    jets[0, 0, PT], jets[0, 1, PT] = np.e, np.e**3
    normaliser = fit_normaliser(jets, np.array([2]))
    assert normaliser.mean[0] == pytest.approx(2.0, abs=1e-5)
    assert normaliser.std[0] == pytest.approx(1.0, abs=1e-5)


def test_model_inputs_zero_the_padding_and_flag_it():
    jets = np.zeros((1, 6, 5), dtype=np.float32)
    jets[0, :3, PT] = [10, 20, 30]
    normaliser = fit_normaliser(jets, np.array([3]))
    x, pad = model_inputs(jets, np.array([3]), normaliser, n_max=4)
    assert x.shape == (1, 4, 6)
    assert pad.tolist() == [[False, False, False, True]]
    assert np.all(x[0, 3] == 0)


def test_raw_features_are_log_pt_eta_sin_phi_cos_phi_log_mass_and_btag():
    jets = np.zeros((1, 2, 5), dtype=np.float32)
    jets[0, 0] = [np.e, 0.5, np.pi / 2, np.e - 1, 1.0]
    jets[0, 1] = [np.e**2, -1.5, np.pi, 0.0, 0.0]
    out = raw_features(jets)
    assert out[0, 0].tolist() == pytest.approx([1.0, 0.5, 1.0, 0.0, 1.0, 1.0], abs=1e-5)
    assert out[0, 1].tolist() == pytest.approx(
        [2.0, -1.5, 0.0, -1.0, 0.0, 0.0], abs=1e-5
    )


def test_raw_features_floor_pt_at_a_milli_gev_and_clip_a_negative_mass():
    jets = np.array([[[0.0, 0.0, 0.0, -5.0, 0.0]]], dtype=np.float32)
    out = raw_features(jets)
    assert out[0, 0, 0] == pytest.approx(np.log(1e-3), abs=1e-5)
    assert out[0, 0, 4] == 0.0
