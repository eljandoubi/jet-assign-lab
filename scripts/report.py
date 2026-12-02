"""Print the result tables as markdown from results/*.json and draw two figures."""

import argparse
import json
from pathlib import Path

LABELS = {
    "scratch": "scratch",
    "pretrained": "pretrained, HHH and QCD",
    "pretrained_hh": "pretrained, HHH, QCD and HH",
}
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
    rows = []
    for variant in ("main", "plus-hh"):
        record = load(results, f"pretrain_{variant}.json")
        if not record:
            continue
        for name, loss in record["masked_loss"].items():
            rows.append(
                [
                    "+".join(record["corpus"]),
                    name,
                    f"{loss['model']:.3f}",
                    f"{loss['untrained']:.3f}",
                    f"{loss['constant_mean']:.3f}",
                ]
            )
    head = ["corpus", "evaluated on", "pretrained", "untrained", "predict the mean"]
    return table(head, rows)


def headline_table(ev: dict) -> str:
    def row(label, cell, seeds=""):
        values = [pct(cell["exact"])] + [
            f"{100 * cell[m]['mean']:.1f}" for m in ("per_higgs", "top2", "top3")
        ]
        return [label, *values, seeds]

    rows = [["chance", f"{100 * ev['chance']:.2f}", "", "", "", ""]]
    for name, cell in ev["reference"]["mass"].items():
        rows.append(row(f"mass pairing, {name}", cell))
    for budget, cell in ev["reference"]["boosted_trees"].items():
        rows.append(row(f"boosted trees, {SIZES[budget]} labels", cell))
    for arm, label in LABELS.items():
        for budget in BUDGETS:
            cell = ev["cells"].get(f"{arm}_n{budget}")
            if cell:
                seeds = cell["per_seed_exact"]
                rows.append(
                    row(f"{label}, {SIZES[budget]} labels", cell, spread(seeds))
                )
    head = ["method", "exact, % [95% interval]", "per-Higgs", "top-2", "top-3", "seeds"]
    return table(head, rows)


def paired_table(ev: dict) -> str:
    rows = []
    names = {
        "scratch_minus_best_mass": "scratch minus best mass pairing",
        "scratch_minus_boosted_trees": "scratch minus boosted trees",
        "pretrained_minus_scratch": "pretrained minus scratch",
        "pretrained_hh_minus_scratch": "pretrained with HH events minus scratch",
    }
    for key, label in names.items():
        for budget in BUDGETS:
            entry = ev["paired"].get(budget, {}).get(key)
            if not entry:
                continue
            seeds = ", ".join(f"{100 * d:+.1f}" for d in entry.get("per_seed", []))
            rows.append([label, SIZES[budget], points(entry), seeds])
    head = [
        "difference in exact accuracy",
        "labels",
        "points [95% interval]",
        "per seed",
    ]
    return table(head, rows)


def verdict_table(ev: dict, ens) -> str:
    rows = []
    found = dict(ev["hypotheses"])
    if ens and "hypotheses" in ens:
        found.update(ens["hypotheses"])
    for name in sorted(found):
        h = found[name]
        if "cells" in h:
            parts = [f"{SIZES[b]}: {points(c)}" for b, c in h["cells"].items()]
            estimate = "; ".join(parts)
        elif name == "H4":
            estimate = f"{h['mean']:.3f} [{h['low']:.3f}, {h['high']:.3f}]"
        else:
            estimate = points(h)
        limit = h.get("threshold", h.get("bound"))
        rows.append([name, h["quantity"], estimate, f"{limit}", h["verdict"]])
    return table(["", "quantity", "estimate", "threshold", "verdict"], rows)


def controls_table(ev: dict) -> str:
    found = ev["diagnostics"]
    rows = [
        ["chance, mean of 1 over the legal assignments", f"{100 * ev['chance']:.2f}"],
        [
            "most frequent true assignment per jet count",
            f"{100 * found['label_prior']:.2f}",
        ],
        ["untrained network, seeds 0 to 2", spread(found["untrained_network"])],
        ["trained on shuffled labels", f"{100 * found['shuffled_labels']:.2f}"],
    ]
    if "random_labels" in found:
        rows.append(
            ["trained on random legal labels", f"{100 * found['random_labels']:.2f}"]
        )
    return table(["control", "exact accuracy, %"], rows)


def calibration_table(ens: dict) -> str:
    rows = []
    for key, cell in ens["cells"].items():
        arm, budget = key.rsplit("_n", 1)
        e, s = cell["ensemble"], cell["single"]
        singles = f"{min(s['ece']):.3f} to {max(s['ece']):.3f}"
        ece = e["ece"]
        brier = e["brier"]["mean"]
        rows.append(
            [
                f"{LABELS[arm]}, {SIZES[budget]} labels",
                f"{100 * e['exact']:.1f}",
                f"{100 * e['top3']:.1f}",
                singles,
                f"{ece['mean']:.3f} [{ece['low']:.3f}, {ece['high']:.3f}]",
                f"{brier:.3f}",
            ]
        )
    head = [
        "5-member ensemble",
        "exact, %",
        "top-3, %",
        "ECE of members",
        "ECE",
        "Brier",
    ]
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
    return table(["coverage", *[f"{k}, exact %" for k in keys]], rows)


def draw(results: Path, ev: dict, ens) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = load(results, "finetune_runs.json")
    pool = runs["scratch_nall_s0"]["train_events"]
    sizes = {"100": 100, "1000": 1000, "10000": 10000, "all": pool}
    figure, axis = plt.subplots(figsize=(6, 4))
    series = [(f"{a}_n", LABELS[a]) for a in ("scratch", "pretrained")]
    for prefix, label in series:
        xs, ys, lows, highs = [], [], [], []
        for budget in BUDGETS:
            cell = ev["cells"].get(prefix + budget)
            if cell:
                xs.append(sizes[budget])
                ys.append(100 * cell["exact"]["mean"])
                lows.append(100 * (cell["exact"]["mean"] - cell["exact"]["low"]))
                highs.append(100 * (cell["exact"]["high"] - cell["exact"]["mean"]))
        axis.errorbar(xs, ys, yerr=[lows, highs], marker="o", capsize=3, label=label)
    boosted = ev["reference"]["boosted_trees"]
    xs = [sizes[b] for b in boosted]
    ys = [100 * boosted[b]["exact"]["mean"] for b in boosted]
    axis.plot(xs, ys, marker="s", linestyle="--", label="boosted trees")
    best = max(ev["reference"]["mass"].values(), key=lambda c: c["exact"]["mean"])
    axis.axhline(100 * best["exact"]["mean"], color="gray", label="best mass pairing")
    axis.axhline(100 * ev["chance"], color="black", linestyle=":", label="chance")
    axis.set_xscale("log")
    axis.set_xlabel("labelled events")
    axis.set_ylabel("exact assignment accuracy, %")
    axis.legend(fontsize=8, loc="lower right")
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
                axis.plot(curve["confidence"], curve["accuracy"], marker="o", label=key)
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
    if ens:
        print("\n## Calibration of the ensembles\n\n" + calibration_table(ens))
        print("\n## Selective accuracy\n\n" + selective_table(ens))
    if args.figures and ev:
        for path in draw(results, ev, ens):
            print(path)


if __name__ == "__main__":
    main()
