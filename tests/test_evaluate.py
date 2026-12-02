import numpy as np
import pytest
import torch

from jetassign.assign import assignment_table
from jetassign.data import Labelled, fit_normaliser
from jetassign.physics import PT
from jetassign.study import Study, labelled_normaliser
from jetassign.train import make_data
from jetassign.verdict import REGISTERED_SEEDS, THRESHOLDS
from load_script import load_script

evaluate = load_script("evaluate")

N_BOOT = 100


def matrix(exact, size, top3=None):
    """Four indicator columns: exact hits the first `exact` of every 100 events."""
    place = np.arange(size) % 100
    top3 = exact if top3 is None else top3
    hit = (place < exact).astype(float)
    return np.stack([hit, hit, hit, (place < top3).astype(float)], axis=1)


def arms(scratch, pretrained, size, seeds=evaluate.SEEDS):
    """Per-seed indicators of both arms, the same matrix for every seed."""
    return {
        (arm, budget): {seed: matrix(exact, size) for seed in seeds}
        for arm, exact in (("scratch", scratch), ("pretrained", pretrained))
        for budget in evaluate.BUDGETS
    }


def test_the_registered_mean_averages_seeds_0_to_2_whatever_other_seeds_exist():
    parts = {seed: np.full((5, 4), float(seed)) for seed in range(10)}
    assert REGISTERED_SEEDS == (0, 1, 2)
    assert evaluate.registered(parts).tolist() == np.ones((5, 4)).tolist()


def test_seeds_are_collected_per_arm_and_budget_without_controls_or_variants():
    names = ["scratch_n10000_s0", "scratch_n10000_s2", "pretrained_n10000_s1"]
    names += ["scratch_n10000_s0_shuffled", "scratch_n1000_s0_ownnorm"]
    matrices = {name: np.zeros((2, 4)) for name in names}
    assert list(evaluate.seeds_of(matrices, "scratch", "10000")) == [0, 2]
    assert list(evaluate.seeds_of(matrices, "pretrained", "10000")) == [1]
    assert list(evaluate.seeds_of(matrices, "scratch", "1000", "_ownnorm")) == [0]


@pytest.mark.parametrize(
    "extra, verdict",
    [(25, "contradicted"), (29, "inconclusive"), (31, "supported")],
)
def test_the_h2_verdict_changes_where_the_gain_crosses_three_points(extra, verdict):
    # the pretrained arm is ahead by extra / 1000 on 20,000 events, so the 95
    # percent interval is about 0.0023 wide on each side of the difference
    size = 20_000
    place = np.arange(size) % 1000
    per_seed = {}
    for arm, hits in (("scratch", 500), ("pretrained", 500 + extra)):
        hit = (place < hits).astype(float)
        for budget in evaluate.CHECKED_BUDGETS:
            per_seed[(arm, budget)] = {
                s: np.stack([hit] * 4, axis=1) for s in range(10)
            }
    paired = {
        budget: {
            "pretrained_minus_scratch": evaluate.paired_entry(
                per_seed[("pretrained", budget)], per_seed[("scratch", budget)], N_BOOT
            )
        }
        for budget in evaluate.CHECKED_BUDGETS
    }
    found = evaluate.judge_h2(per_seed, paired, N_BOOT)
    assert found["threshold"] == 0.03
    assert found["registered"]["verdict"] == verdict
    assert found["seed_aware"]["verdict"] == verdict
    assert found["registered"]["cells"]["100"]["mean"] == pytest.approx(extra / 1000)


def test_the_registered_h2_cell_ignores_the_seeds_after_the_third():
    size = 20_000
    per_seed = {}
    for budget in evaluate.CHECKED_BUDGETS:
        per_seed[("scratch", budget)] = {s: matrix(50, size) for s in range(10)}
        gains = [51, 51, 51] + [90] * 7
        per_seed[("pretrained", budget)] = {
            s: matrix(g, size) for s, g in enumerate(gains)
        }
    paired = {
        b: {
            "pretrained_minus_scratch": evaluate.paired_entry(
                per_seed[("pretrained", b)], per_seed[("scratch", b)], N_BOOT
            )
        }
        for b in evaluate.CHECKED_BUDGETS
    }
    found = evaluate.judge_h2(per_seed, paired, N_BOOT)
    assert found["registered"]["cells"]["1000"]["mean"] == pytest.approx(0.01)
    assert found["seed_aware"]["cells"]["1000"]["mean"] == pytest.approx(
        0.01 * 0.3 + 0.4 * 0.7
    )


def test_h5_follows_the_registered_seeds_and_reports_both_chances():
    size = 1000
    shuffled = {s: matrix(hits, size) for s, hits in enumerate([30, 20, 25, 100])}
    chance = np.full(size, 0.10)
    attainable = np.where(np.arange(size) < 100, 0.0, 0.10)
    found = evaluate.judge_h5(shuffled, chance, attainable, N_BOOT)
    # exact accuracy is 0.30, 0.20 and 0.25 on seeds 0 to 2, and the fourth is left out
    assert found["per_seed_exact"] == pytest.approx([0.30, 0.20, 0.25])
    assert found["exact"] == pytest.approx(0.25)
    assert found["mean"] == pytest.approx(0.15)
    assert found["attainable"]["mean"] == pytest.approx(0.16)
    assert found["bound"] == 0.03 and found["verdict"] == "contradicted"
    assert found["seeds"] == [0, 1, 2]


def test_judge_takes_the_best_mass_variant_and_the_registered_thresholds():
    size = 2000
    per_seed = arms(60, 61, size)
    per_seed[("scratch", "1000")] = {s: matrix(50, size, top3=70) for s in range(10)}
    per_seed[("pretrained", "1000")] = {s: matrix(51, size) for s in range(10)}
    mass = {
        "four_best_125": matrix(40, size),
        "all_125": matrix(45, size),
        "all_fitted": matrix(50, size),
    }
    boosted = {
        budget: {s: matrix(60, size) for s in range(3)} for budget in evaluate.BUDGETS
    }
    paired = evaluate.paired_differences(per_seed, mass["all_fitted"], boosted, N_BOOT)
    controls = {"shuffled": {s: matrix(10, size) for s in REGISTERED_SEEDS}}
    chance = np.full(size, 0.09)
    found = evaluate.judge(per_seed, paired, mass, N_BOOT)
    assert found["H1"]["best_mass_variant"] == "all_fitted"
    assert found["H1"]["mean"] == pytest.approx(0.10)
    assert found["H1"]["threshold"] == THRESHOLDS["H1"] == 0.10
    assert found["H3"]["mean"] == pytest.approx(0.20)
    assert found["H3"]["verdict"] == "supported"
    assert found["H2"]["registered"]["verdict"] == "contradicted"
    assert paired["1000"]["scratch_minus_best_mass"]["mean"] == pytest.approx(0.0)
    assert paired["all"]["scratch_minus_boosted_trees"]["mean"] == pytest.approx(0.0)
    shuffled = evaluate.judge_h5(controls["shuffled"], chance, chance, N_BOOT)
    assert shuffled["verdict"] == "supported"


def test_each_section_asks_for_the_runs_it_needs():
    def record(arm, budget, labels="true", normaliser="pool"):
        return {
            "arm": arm,
            "budget": budget,
            "labels": labels,
            "normaliser": normaliser,
        }

    records = {
        "scratch_n100_s0": record("scratch", "100"),
        "scratch_n10000_s0": record("scratch", "10000"),
        "pretrained_n100_s0": record("pretrained", "100"),
        "scratch_n10000_s0_shuffled": record("scratch", "10000", "shuffled"),
        "scratch_n100_s0_ownnorm": record("scratch", "100", normaliser="labelled"),
        "old_without_the_field": {"arm": "scratch", "budget": "all"},
    }

    def names(*sections):
        return sorted(evaluate.wanted_records(records, sections))

    assert names("controls") == ["scratch_n10000_s0_shuffled"]
    assert names("normaliser") == ["scratch_n100_s0", "scratch_n100_s0_ownnorm"]
    assert names("main") == [
        "old_without_the_field",
        "pretrained_n100_s0",
        "scratch_n10000_s0",
        "scratch_n100_s0",
    ]
    assert len(names(*evaluate.SECTIONS)) == 6


def test_the_normaliser_check_pairs_each_run_with_the_scratch_run_of_its_seed():
    size = 1000
    matrices = {f"scratch_n100_s{s}_ownnorm": matrix(52, size) for s in range(10)}
    per_seed = {("scratch", "100"): {s: matrix(50, size) for s in range(10)}}
    found = evaluate.normaliser_check(matrices, per_seed, N_BOOT)
    assert list(found) == ["100"]
    assert found["100"]["labelled_normaliser"]["exact"]["mean"] == pytest.approx(0.52)
    assert found["100"]["difference"]["mean"] == pytest.approx(0.02)
    assert found["100"]["difference"]["seeds"] == list(range(10))


def test_the_diagnostics_give_each_control_per_seed_and_the_random_excess():
    size = 1000
    controls = {
        "shuffled": {s: matrix(h, size) for s, h in enumerate([30, 20, 25])},
        "random": {s: matrix(10, size) for s in range(3)},
    }
    found = evaluate.control_diagnostics(controls, np.full(size, 0.08), N_BOOT)
    assert found["shuffled_labels"] == pytest.approx(0.25)
    assert found["shuffled_labels_per_seed"] == pytest.approx([0.30, 0.20, 0.25])
    assert found["random_labels"] == pytest.approx(0.10)
    assert found["random_labels_excess"]["mean"] == pytest.approx(0.02)


def test_a_run_is_evaluated_with_the_normaliser_it_was_trained_with():
    jets = np.zeros((3, 4, 5), dtype=np.float32)
    jets[:, :2, PT] = [[np.e, np.e**3], [np.e, np.e**3], [1e6, 1e6]]
    labelled = Labelled(jets, np.full(3, 2), np.zeros(3, dtype=np.int64))
    table = assignment_table(4)
    normaliser = fit_normaliser(jets, labelled.n_jets)
    study = Study(table, normaliser, labelled, np.array([2]), np.array([0, 1]))
    data = make_data(labelled, table, normaliser)
    pooled = {"normaliser": "pool", "budget": "2", "seed": 0}
    assert evaluate.run_data(study, labelled, data, pooled) is data
    assert evaluate.run_data(study, labelled, data, {"budget": "2"}) is data
    own = {"normaliser": "labelled", "budget": "2", "seed": 0}
    found = evaluate.run_data(study, labelled, data, own)
    expected = make_data(labelled, table, labelled_normaliser(study, 2, 0))
    assert torch.equal(found.x, expected.x)
    assert not torch.allclose(found.x, data.x, atol=1e-3)
