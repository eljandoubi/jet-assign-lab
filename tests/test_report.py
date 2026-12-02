import importlib.util
from pathlib import Path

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
        "diagnostics": {
            "label_prior": 0.2,
            "untrained_network": [0.1, 0.25],
            "shuffled_labels": 0.15,
            "random_labels": 0.006,
        },
    }
    lines = report.controls_table(found).splitlines()
    assert lines[2].endswith("| 0.50 |")
    assert lines[3].endswith("| 20.00 |")
    assert lines[4].endswith("| 10.0 to 25.0 |")
    assert lines[5].endswith("| 15.00 |")
    assert lines[6].endswith("| 0.60 |")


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
    assert lines[2] == "| H1 | q | +12.0 [+11.0, +13.0] | 0.1 | supported |"
