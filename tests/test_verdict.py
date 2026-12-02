import re
from pathlib import Path

from jetassign.verdict import (
    REGISTERED_SEEDS,
    THRESHOLDS,
    at_least,
    at_most,
    improvement,
    within,
)


def test_the_thresholds_are_the_ones_written_in_the_registered_text():
    path = Path(__file__).resolve().parent.parent / "docs" / "hypotheses.md"
    text = path.read_text()
    for name, value in THRESHOLDS.items():
        section = text.split(f"## {name} ")[1].split("## ")[0]
        written = re.search(r"Threshold: [^0-9]*(\d+\.\d+)", section).group(1)
        assert float(written) == value


def test_the_registered_seeds_are_0_1_and_2():
    assert REGISTERED_SEEDS == (0, 1, 2)


def test_at_least_needs_the_whole_interval_above_the_threshold():
    assert at_least(0.11, 0.15, 0.10) == "supported"
    assert at_least(0.10, 0.15, 0.10) == "supported"
    assert at_least(0.05, 0.09, 0.10) == "contradicted"
    assert at_least(0.08, 0.12, 0.10) == "inconclusive"


def test_at_most_needs_the_whole_interval_below_the_threshold():
    assert at_most(0.01, 0.04, 0.05) == "supported"
    assert at_most(0.06, 0.09, 0.05) == "contradicted"
    assert at_most(0.03, 0.07, 0.05) == "inconclusive"


def test_within_checks_both_sides_of_chance():
    assert within(-0.01, 0.02, 0.03) == "supported"
    assert within(0.04, 0.06, 0.03) == "contradicted"
    assert within(-0.06, -0.04, 0.03) == "contradicted"
    assert within(-0.01, 0.05, 0.03) == "inconclusive"


def test_improvement_is_supported_by_one_cell_with_an_interval_above_zero():
    cells = [(0.01, -0.01, 0.03), (0.04, 0.02, 0.06)]
    assert improvement(cells, 0.03) == "supported"


def test_a_large_estimate_with_an_interval_through_zero_is_inconclusive():
    assert improvement([(0.05, -0.01, 0.11)], 0.03) == "inconclusive"


def test_improvement_is_contradicted_when_every_interval_is_below_the_threshold():
    cells = [(0.005, -0.01, 0.02), (0.01, 0.0, 0.02)]
    assert improvement(cells, 0.03) == "contradicted"


def test_one_interval_reaching_the_threshold_blocks_a_contradiction():
    cells = [(0.005, -0.01, 0.02), (0.05, -0.01, 0.11)]
    assert improvement(cells, 0.03) == "inconclusive"


def test_improvement_changes_verdict_exactly_at_the_threshold():
    assert improvement([(0.03, 0.01, 0.05)], 0.03) == "supported"
    assert improvement([(0.029, 0.01, 0.03)], 0.03) == "inconclusive"
    assert improvement([(0.029, 0.01, 0.0299)], 0.03) == "contradicted"
