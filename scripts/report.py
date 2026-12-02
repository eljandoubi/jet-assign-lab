"""Print the result tables as markdown from results/*.json and draw two figures."""

import argparse
import json
from pathlib import Path

LABELS = {"scratch": "scratch", "pretrained": "pretrained"}
BUDGETS = ("100", "1000", "10000", "all")
SIZES = {"100": "100", "1000": "1,000", "10000": "10,000", "all": "all"}


def load(results: Path, name: str):
    path = results / name
    return json.loads(path.read_text()) if path.exists() else None


def pct(cell: dict) -> str:
    low, high = 100 * cell["low"], 100 * cell["high"]
    return f"{100 * cell['mean']:.1f} [{low:.1f}, {high:.1f}]"


def spread(values: list[float]) -> str:
    low, high = f"{100 * min(values):.1f}", f"{100 * max(values):.1f}"
    return low if low == high else f"{low} to {high}"


def points(cell: dict) -> str:
    mean, low, high = (100 * cell[k] for k in ("mean", "low", "high"))
    return f"{mean:+.1f} [{low:+.1f}, {high:+.1f}]"


def spread_points(values: list[float]) -> str:
    low, high = f"{100 * min(values):+.1f}", f"{100 * max(values):+.1f}"
    return low if low == high else f"{low} to {high}"


def seed_range(seeds: list[int]) -> str:
    return f"seeds {min(seeds)} to {max(seeds)}"


def cell_label(key: str) -> str:
    """Readable name of a cell such as scratch_n1000."""
    arm, budget = key.rsplit("_n", 1)
    return f"{LABELS[arm]}, {SIZES[budget]} labels"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def data_tables(summary: dict) -> str:
    rows = []
    for name in (
        "hh_train",
        "hh_test",
        "hhh_train",
        "hhh_test",
        "qcd_train",
        "qcd_test",
    ):
        info = summary[name]
        matched = info.get("matched")
        rows.append(
            [
                name,
                f"{info['events_in_file']:,}",
                f"{info['events_in_subset']:,}",
                f"{matched:,}" if matched else "none used",
                f"{100 * info['matched_fraction']:.1f}" if matched else "none",
            ]
        )
    head = ["file", "events in file", "events used", "matched", "matched share, %"]
    coverage = [
        [
            f"{n}",
            f"{100 * summary['hh_train']['coverage'][n]:.2f}",
            f"{100 * summary['hh_test']['coverage'][n]:.2f}",
        ]
        for n in sorted(summary["hh_train"]["coverage"], key=int)
    ]
    second = table(["first N jets by pt", "train, %", "test, %"], coverage)
    return table(head, rows) + "\n\n" + second


def pretrain_table(results: Path) -> str:
    record = load(results, "pretrain.json")
    if not record:
        return ""
    rows = [
        [
            name,
            f"{loss['model']:.3f}",
            f"{loss['untrained']:.3f}",
            f"{loss['zero_vector']:.3f}",
            f"{loss['fitted_constant']:.3f}",
            f"{loss['visible_mean']:.3f}",
        ]
        for name, loss in record["masked_loss"].items()
    ]
    head = [
        "evaluated on",
        "pretrained",
        "untrained",
        "zero vector (the HH mean)",
        "constant fitted on HHH and QCD training jets",
        "mean of the visible jets",
    ]
    return table(head, rows)


def seeds_text(cell: dict) -> str:
    return f"{spread(cell['per_seed_exact'])} ({len(cell['seeds'])})"


def difference_seeds(entry: dict) -> str:
    return f"{spread_points(entry['per_seed'])} ({len(entry['seeds'])})"


def headline_table(ev: dict) -> str:
    def row(label, cell, seeds=""):
        values = [pct(cell["exact"])] + [
            f"{100 * cell[m]['mean']:.1f}" for m in ("per_higgs", "top2", "top3")
        ]
        return [label, *values, seeds]

    rows = [["chance, registered formula", f"{100 * ev['chance']:.3f}", "", "", "", ""]]
    if "chance_attainable" in ev:
        attainable = f"{100 * ev['chance_attainable']:.3f}"
        rows.append(
            ["chance, no credit outside the candidate set", attainable, "", "", "", ""]
        )
    for name, cell in ev["reference"]["mass"].items():
        rows.append(row(f"mass pairing, {name}", cell))
    for budget, cell in ev["reference"]["boosted_trees"].items():
        label = f"boosted trees, {SIZES[budget]} labels"
        rows.append(row(label, cell, seeds_text(cell)))
    for arm, label in LABELS.items():
        for budget in BUDGETS:
            cell = ev["cells"].get(f"{arm}_n{budget}")
            if cell:
                label_of = f"{label}, {SIZES[budget]} labels"
                rows.append(row(label_of, cell, seeds_text(cell)))
    for budget, found in ev.get("normaliser_check", {}).items():
        cell = found["labelled_normaliser"]
        label_of = (
            f"scratch, {SIZES[budget]} labels, normaliser from the labelled events"
        )
        rows.append(row(label_of, cell, seeds_text(cell)))
    head = [
        "method",
        "exact, % [95% interval]",
        "per-Higgs",
        "top-2",
        "top-3",
        "seeds, lowest to highest (number)",
    ]
    return table(head, rows)


def paired_table(ev: dict) -> str:
    rows = []
    names = {
        "scratch_minus_best_mass": "scratch minus best mass pairing",
        "scratch_minus_boosted_trees": "scratch minus boosted trees",
        "pretrained_minus_scratch": "pretrained minus scratch",
    }
    for key, label in names.items():
        for budget in BUDGETS:
            entry = ev["paired"].get(budget, {}).get(key)
            if not entry:
                continue
            rows.append([label, SIZES[budget], points(entry), difference_seeds(entry)])
    for budget, found in ev.get("normaliser_check", {}).items():
        entry = found["difference"]
        label = "scratch with the normaliser of its labelled events minus scratch"
        rows.append([label, SIZES[budget], points(entry), difference_seeds(entry)])
    head = [
        "difference in exact accuracy",
        "labels",
        "points [95% interval]",
        "seeds, lowest to highest (number)",
    ]
    return table(head, rows)


def limit_text(name: str, found: dict) -> str:
    if name == "H4":
        return f"at most {found['threshold']:g}"
    if name == "H5":
        return f"within {100 * found['bound']:g} points"
    return f"at least {100 * found['threshold']:g} points"


def h2_rows(found: dict, limit: str) -> list[list[str]]:
    rows = []
    for key, label in (
        ("registered", "H2 registered"),
        ("seed_aware", "H2 seed-aware"),
    ):
        part = found[key]
        quantity = f"{found['quantity']}, {seed_range(part['seeds'])}"
        cells = [f"{SIZES[b]}: {points(c)}" for b, c in part["cells"].items()]
        rows.append([label, quantity, "; ".join(cells), limit, part["verdict"]])
    return rows


def verdict_table(ev: dict, ens) -> str:
    rows = []
    found = dict(ev["hypotheses"])
    if ens and "hypotheses" in ens:
        found.update(ens["hypotheses"])
    for name in sorted(found):
        h = found[name]
        limit = limit_text(name, h)
        if name == "H2":
            rows += h2_rows(h, limit)
            continue
        quantity = h["quantity"]
        if name == "H4":
            estimate = f"{h['mean']:.3f} [{h['low']:.3f}, {h['high']:.3f}]"
            if "ece_ties_together" in h:
                tied = h["ece_ties_together"]
                tied_text = (
                    f"{tied['mean']:.3f} [{tied['low']:.3f}, {tied['high']:.3f}]"
                )
                estimate += f"; ties together {tied_text}"
        else:
            estimate = points(h)
            if "seeds" in h:
                quantity += f", {seed_range(h['seeds'])}"
        rows.append([name, quantity, estimate, limit, h["verdict"]])
    return table(["", "quantity", "estimate", "threshold", "verdict"], rows)


def controls_table(ev: dict) -> str:
    found = ev["diagnostics"]

    def seeds(values: list[float]) -> str:
        return f"{spread(values)} ({len(values)})"

    rows = [
        [
            "chance, mean of 1 over the legal assignments",
            f"{100 * ev['chance']:.3f}",
            "",
        ]
    ]
    if "chance_attainable" in ev:
        attainable = f"{100 * ev['chance_attainable']:.3f}"
        rows.append(["chance, no credit outside the candidate set", attainable, ""])
    rows += [
        [
            "most frequent true assignment per jet count",
            f"{100 * found['label_prior']:.2f}",
            "",
        ],
        ["untrained network, seeds 0 to 2", spread(found["untrained_network"]), ""],
        [
            "trained on shuffled labels",
            f"{100 * found['shuffled_labels']:.2f}",
            seeds(found["shuffled_labels_per_seed"]),
        ],
    ]
    if "random_labels" in found:
        rows.append(
            [
                "trained on random legal labels",
                f"{100 * found['random_labels']:.2f}",
                seeds(found["random_labels_per_seed"]),
            ]
        )
    head = ["control", "exact accuracy, %", "seeds, lowest to highest (number)"]
    return table(head, rows)


def calibration_table(ens: dict) -> str:
    with_ties = all("ece_ties_together" in c["ensemble"] for c in ens["cells"].values())
    rows = []
    for key, cell in ens["cells"].items():
        e, s = cell["ensemble"], cell["single"]
        singles = f"{min(s['ece']):.3f} to {max(s['ece']):.3f}"
        brier_singles = f"{min(s['brier']):.3f} to {max(s['brier']):.3f}"
        curve = e["reliability"]
        pairs = zip(curve["accuracy"], curve["confidence"], strict=True)
        above = sum(a > c for a, c in pairs)
        ece = e["ece"]
        brier = e["brier"]["mean"]
        row = [
            cell_label(key),
            f"{100 * e['exact']:.1f}",
            f"{100 * e['top3']:.1f}",
            singles,
            f"{ece['mean']:.3f} [{ece['low']:.3f}, {ece['high']:.3f}]",
        ]
        if with_ties:
            tied = e["ece_ties_together"]
            row.append(f"{tied['mean']:.3f} [{tied['low']:.3f}, {tied['high']:.3f}]")
        rows.append(
            [
                *row,
                brier_singles,
                f"{brier:.3f}",
                f"{above} of {len(curve['accuracy'])}",
            ]
        )
    head = ["5-member ensemble", "exact, %", "top-3, %", "ECE of members", "ECE"]
    if with_ties:
        head.append("ECE, ties together")
    head += ["Brier of members", "Brier", "bins above the diagonal"]
    return table(head, rows)


def selective_table(ens: dict) -> str:
    keys = [k for k in ("scratch_n1000", "scratch_n10000") if k in ens["cells"]]
    coverage = ens["cells"][keys[0]]["ensemble"]["selective"]["coverage"]
    rows = []
    for i, c in enumerate(coverage):
        row = [f"{c:.1f}"]
        for key in keys:
            accuracy = ens["cells"][key]["ensemble"]["selective"]["accuracy"][i]
            row.append(f"{100 * accuracy:.1f}")
        rows.append(row)
    return table(["coverage", *[f"{cell_label(k)}, exact %" for k in keys]], rows)


def slots_table(record: dict) -> str:
    pairs = zip(record["btag_rate"], record["true_share"], strict=True)
    rows = [
        [str(i), f"{100 * r:.1f}", f"{100 * s:.1f}"] for i, (r, s) in enumerate(pairs)
    ]
    head = [
        "pt slot",
        "jets with the b-tag set, %",
        "events where the slot is a true jet, %",
    ]
    return table(head, rows)


def bars(cells: dict, sizes: dict, factor: float = 1.0):
    """Positions, mean accuracy, and the distances to the lowest and highest seed."""
    xs, ys, below, above = [], [], [], []
    for budget, cell in cells.items():
        seeds = [100 * v for v in cell["per_seed_exact"]]
        mean = 100 * cell["exact"]["mean"]
        xs.append(factor * sizes[budget])
        ys.append(mean)
        below.append(mean - min(seeds))
        above.append(max(seeds) - mean)
    return xs, ys, [below, above]


def draw(results: Path, ev: dict, ens) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = load(results, "finetune_runs.json")
    pool = runs["scratch_nall_s0"]["train_events"]
    sizes = {"100": 100, "1000": 1000, "10000": 10000, "all": pool}
    figure, axis = plt.subplots(figsize=(6, 4))
    series = [
        ("scratch", {b: ev["cells"][f"scratch_n{b}"] for b in BUDGETS}, 0.93, "o", "-"),
        (
            "pretrained",
            {b: ev["cells"][f"pretrained_n{b}"] for b in BUDGETS},
            1.07,
            "o",
            "-",
        ),
        ("boosted trees", ev["reference"]["boosted_trees"], 1.0, "s", "--"),
    ]
    for label, cells, factor, marker, line in series:
        xs, ys, yerr = bars(cells, sizes, factor)
        axis.errorbar(
            xs, ys, yerr=yerr, marker=marker, linestyle=line, capsize=3, label=label
        )
    best = max(ev["reference"]["mass"].values(), key=lambda c: c["exact"]["mean"])
    axis.axhline(100 * best["exact"]["mean"], color="gray", label="best mass pairing")
    axis.axhline(100 * ev["chance"], color="black", linestyle=":", label="chance")
    axis.set_xscale("log")
    axis.set_xlabel("labelled events")
    axis.set_ylabel("exact assignment accuracy, %")
    axis.set_title("points: mean over seeds, bars: lowest to highest seed", fontsize=9)
    axis.legend(fontsize=8, loc="center right")
    figure.tight_layout()
    paths = [results / "label_budget.png"]
    figure.savefig(paths[0], dpi=100)
    plt.close(figure)
    if ens:
        figure, axis = plt.subplots(figsize=(4.5, 4.5))
        axis.plot([0, 1], [0, 1], color="gray", linestyle=":")
        for key, cell in ens["cells"].items():
            if key.startswith("scratch"):
                curve = cell["ensemble"]["reliability"]
                axis.plot(
                    curve["confidence"],
                    curve["accuracy"],
                    marker="o",
                    label=cell_label(key),
                )
        axis.set_xlabel("top-1 probability")
        axis.set_ylabel("share of events with the right assignment")
        axis.legend(fontsize=8)
        figure.tight_layout()
        paths.append(results / "reliability.png")
        figure.savefig(paths[1], dpi=100)
        plt.close(figure)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    results = args.results
    summary = load(results, "data_summary.json")
    ev = load(results, "evaluate_test.json")
    ens = load(results, "ensemble_test.json")
    slots = load(results, "btag_slots.json")
    print("## Data\n\n" + data_tables(summary))
    print(
        "\n## Pretraining, masked loss in normalised units\n\n"
        + pretrain_table(results)
    )
    if ev:
        print("\n## Assignment accuracy on the test events\n\n" + headline_table(ev))
        print("\n## Paired differences\n\n" + paired_table(ev))
        print("\n## Hypotheses\n\n" + verdict_table(ev, ens))
        print("\n## Controls\n\n" + controls_table(ev))
    if slots:
        print("\n## The b-tag by pt slot\n\n" + slots_table(slots))
    if ens:
        print("\n## Calibration of the ensembles\n\n" + calibration_table(ens))
        print("\n## Selective accuracy\n\n" + selective_table(ens))
    if args.figures and ev:
        for path in draw(results, ev, ens):
            print(path)


if __name__ == "__main__":
    main()
