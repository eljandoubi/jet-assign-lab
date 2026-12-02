import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "report", Path(__file__).parent.parent / "scripts" / "report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_percent_cell_shows_the_mean_and_the_interval():
    cell = {"mean": 0.5, "low": 0.45, "high": 0.55}
    assert report.pct(cell) == "50.0 [45.0, 55.0]"


def test_points_cell_shows_signs():
    cell = {"mean": 0.05, "low": -0.01, "high": 0.11}
    assert report.points(cell) == "+5.0 [-1.0, +11.0]"


def test_a_spread_with_equal_ends_is_one_number():
    assert report.spread([0.5, 0.52, 0.51]) == "50.0 to 52.0"
    assert report.spread([0.5, 0.5]) == "50.0"


def test_markdown_table_has_a_header_a_rule_and_rows():
    text = report.table(["a", "b"], [["1", "2"], ["3", "4"]])
    assert text == "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"


def test_controls_table_lists_chance_prior_and_trained_controls():
    found = {
        "chance": 0.005,
        "chance_attainable": 0.0049,
        "diagnostics": {
            "label_prior": 0.2,
            "untrained_network": [0.1, 0.25],
            "shuffled_labels": 0.15,
            "shuffled_labels_per_seed": [0.14, 0.15, 0.16],
            "random_labels": 0.006,
            "random_labels_per_seed": [0.006, 0.006, 0.006],
        },
    }
    lines = report.controls_table(found).splitlines()
    assert lines[2].endswith("| 0.500 |  |")
    assert lines[3].endswith("| 0.490 |  |")
    assert lines[4].endswith("| 20.00 |  |")
    assert lines[5].endswith("| 10.0 to 25.0 |  |")
    assert lines[6].endswith("| 15.00 | 14.0 to 16.0 (3) |")
    assert lines[7].endswith("| 0.60 | 0.6 (3) |")


def test_verdict_table_lists_each_hypothesis_with_its_verdict():
    found = {
        "H1": {
            "quantity": "q",
            "threshold": 0.1,
            "mean": 0.12,
            "low": 0.11,
            "high": 0.13,
            "verdict": "supported",
        }
    }
    lines = report.verdict_table({"hypotheses": found}, None).splitlines()
    assert (
        lines[2] == "| H1 | q | +12.0 [+11.0, +13.0] | at least 10 points | supported |"
    )


def test_h5_names_its_seeds_and_h4_gives_both_calibration_errors():
    interval = {"mean": 0.2, "low": 0.19, "high": 0.21, "verdict": "contradicted"}
    five = {**interval, "quantity": "q5", "bound": 0.03, "seeds": [0, 1, 2]}
    four = {
        "quantity": "q4",
        "threshold": 0.05,
        "mean": 0.023,
        "low": 0.019,
        "high": 0.028,
        "verdict": "supported",
        "ece_ties_together": {"mean": 0.024, "low": 0.02, "high": 0.03},
    }
    ens = {"hypotheses": {"H4": four}}
    lines = report.verdict_table({"hypotheses": {"H5": five}}, ens).splitlines()
    assert lines[2] == (
        "| H4 | q4 | 0.023 [0.019, 0.028]; ties together 0.024 [0.020, 0.030] "
        "| at most 0.05 | supported |"
    )
    assert lines[3] == (
        "| H5 | q5, seeds 0 to 2 | +20.0 [+19.0, +21.0] | within 3 points "
        "| contradicted |"
    )


def test_thresholds_carry_their_units():
    assert report.limit_text("H3", {"threshold": 0.1}) == "at least 10 points"
    assert report.limit_text("H4", {"threshold": 0.05}) == "at most 0.05"
    assert report.limit_text("H5", {"bound": 0.03}) == "within 3 points"


def test_h2_has_a_registered_row_and_a_seed_aware_row():
    def cell(mean, low, high):
        return {"mean": mean, "low": low, "high": high}

    found = {
        "H2": {
            "quantity": "q",
            "threshold": 0.03,
            "registered": {
                "seeds": [0, 1, 2],
                "cells": {"100": cell(0.024, 0.021, 0.027)},
                "verdict": "contradicted",
            },
            "seed_aware": {
                "seeds": list(range(10)),
                "cells": {"100": cell(0.024, 0.009, 0.039)},
                "verdict": "inconclusive",
            },
        }
    }
    lines = report.verdict_table({"hypotheses": found}, None).splitlines()
    first = "| H2 registered | q, seeds 0 to 2 | 100: +2.4 [+2.1, +2.7] |"
    second = "| H2 seed-aware | q, seeds 0 to 9 | 100: +2.4 [+0.9, +3.9] |"
    assert lines[2] == first + " at least 3 points | contradicted |"
    assert lines[3] == second + " at least 3 points | inconclusive |"


def test_a_spread_of_differences_keeps_the_signs():
    assert report.spread_points([0.0, 0.03, -0.01]) == "-1.0 to +3.0"
    assert report.spread_points([0.02, 0.02]) == "+2.0"


def test_a_table_row_gives_the_seed_range_and_the_number_of_seeds():
    cell = {"per_seed_exact": [0.50, 0.52, 0.51], "seeds": [0, 1, 2]}
    assert report.seeds_text(cell) == "50.0 to 52.0 (3)"


def test_selective_table_names_its_columns_like_the_other_tables():
    cell = {"ensemble": {"selective": {"coverage": [1.0, 0.5], "accuracy": [0.6, 0.8]}}}
    ens = {"cells": {"scratch_n1000": cell, "scratch_n10000": cell}}
    lines = report.selective_table(ens).splitlines()
    assert lines[0] == (
        "| coverage | scratch, 1,000 labels, exact % "
        "| scratch, 10,000 labels, exact % |"
    )
    assert lines[3] == "| 0.5 | 80.0 | 80.0 |"


def test_calibration_table_gives_the_member_ranges_next_to_the_ensemble():
    cell = {
        "single": {"ece": [0.01, 0.02], "brier": [0.5, 0.4]},
        "ensemble": {
            "exact": 0.65,
            "top3": 0.86,
            "ece": {"mean": 0.03, "low": 0.025, "high": 0.035},
            "ece_ties_together": {"mean": 0.031, "low": 0.026, "high": 0.036},
            "brier": {"mean": 0.474},
            "reliability": {
                "confidence": [0.3, 0.6, 0.9],
                "accuracy": [0.4, 0.5, 0.95],
            },
        },
    }
    row = report.calibration_table({"cells": {"scratch_n1000": cell}}).splitlines()[2]
    assert row == (
        "| scratch, 1,000 labels | 65.0 | 86.0 | 0.010 to 0.020 "
        "| 0.030 [0.025, 0.035] | 0.031 [0.026, 0.036] | 0.400 to 0.500 "
        "| 0.474 | 2 of 3 |"
    )


def test_the_calibration_table_drops_the_tied_column_when_a_cell_lacks_it():
    def cell(with_ties):
        ensemble = {
            "exact": 0.65,
            "top3": 0.86,
            "ece": {"mean": 0.03, "low": 0.025, "high": 0.035},
            "brier": {"mean": 0.474},
            "reliability": {"confidence": [0.3, 0.9], "accuracy": [0.4, 0.95]},
        }
        if with_ties:
            ensemble["ece_ties_together"] = {"mean": 0.03, "low": 0.02, "high": 0.04}
        return {
            "single": {"ece": [0.01, 0.02], "brier": [0.5, 0.4]},
            "ensemble": ensemble,
        }

    ens = {"cells": {"scratch_n1000": cell(True), "scratch_n10000": cell(False)}}
    lines = report.calibration_table(ens).splitlines()
    assert "ties together" not in lines[0]
    assert lines[2].endswith(
        "| 0.030 [0.025, 0.035] | 0.400 to 0.500 | 0.474 | 2 of 2 |"
    )


def test_slot_table_lists_one_row_per_slot():
    lines = report.slots_table({"btag_rate": [0.6, 0.15], "true_share": [0.8, 0.025]})
    assert lines.splitlines()[2:] == ["| 0 | 60.0 | 80.0 |", "| 1 | 15.0 | 2.5 |"]


def test_pretraining_table_shows_the_zero_vector_and_the_fitted_constant(tmp_path):
    loss = {"model": 0.54, "untrained": 1.04, "zero_vector": 0.987}
    loss["fitted_constant"] = 0.95
    loss["visible_mean"] = 1.129
    (tmp_path / "pretrain.json").write_text(json.dumps({"masked_loss": {"a": loss}}))
    lines = report.pretrain_table(tmp_path).splitlines()
    assert lines[2] == "| a | 0.540 | 1.040 | 0.987 | 0.950 | 1.129 |"
    assert "zero vector (the HH mean)" in lines[0]
    assert "constant fitted on HHH and QCD training jets" in lines[0]


def test_error_bars_run_from_the_lowest_to_the_highest_seed():
    cells = {"100": {"exact": {"mean": 0.51}, "per_seed_exact": [0.50, 0.51, 0.53]}}
    xs, ys, yerr = report.bars(cells, {"100": 100}, factor=2.0)
    assert xs == [200.0]
    assert ys == pytest.approx([51.0])
    assert yerr[0] == pytest.approx([1.0]) and yerr[1] == pytest.approx([2.0])


def test_the_accuracy_table_gives_both_chances_and_the_normaliser_rows():
    metrics = ("exact", "per_higgs", "top2", "top3")
    cell = {m: {"mean": 0.5, "low": 0.49, "high": 0.51} for m in metrics}
    cell.update(per_seed_exact=[0.5, 0.51], seeds=[0, 1])
    ev = {
        "chance": 0.078,
        "chance_attainable": 0.077951,
        "reference": {"mass": {"m": cell}, "boosted_trees": {}},
        "cells": {},
        "normaliser_check": {"100": {"labelled_normaliser": cell}},
    }
    lines = report.headline_table(ev).splitlines()
    assert lines[2].startswith("| chance, registered formula | 7.800 |")
    assert lines[3].startswith(
        "| chance, no credit outside the candidate set | 7.795 |"
    )
    assert lines[5] == (
        "| scratch, 100 labels, normaliser from the labelled events "
        "| 50.0 [49.0, 51.0] | 50.0 | 50.0 | 50.0 | 50.0 to 51.0 (2) |"
    )


def test_the_paired_table_ends_with_the_normaliser_difference():
    entry = {
        "mean": 0.001,
        "low": -0.002,
        "high": 0.004,
        "per_seed": [-0.001, 0.003],
        "seeds": [0, 1],
    }
    ev = {"paired": {}, "normaliser_check": {"1000": {"difference": entry}}}
    lines = report.paired_table(ev).splitlines()
    assert lines[2] == (
        "| scratch with the normaliser of its labelled events minus scratch "
        "| 1,000 | +0.1 [-0.2, +0.4] | -0.1 to +0.3 (2) |"
    )
