"""Final evaluation on the test events: every run and baseline, intervals, verdicts."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from jetassign.assign import attainable_chance, chance_level, legal_counts
from jetassign.metrics import (
    Outcomes,
    bootstrap_means,
    bootstrap_seed_means,
    headline,
    load_outcomes,
    outcomes,
    save_outcomes,
    seed_t_interval,
    truth_rank,
)
from jetassign.study import labelled_normaliser, load_study, load_test, subset
from jetassign.train import build_model, make_data, predict_scores
from jetassign.verdict import (
    REGISTERED_SEEDS,
    THRESHOLDS,
    at_least,
    improvement,
    within,
)

METRICS = ("exact", "per_higgs", "top2", "top3")
ARMS = ("scratch", "pretrained")
BUDGETS = ("100", "1000", "10000", "all")
CHECKED_BUDGETS = ("100", "1000")
SEEDS = tuple(range(10))
MASS_VARIANTS = ("four_best_125", "all_125", "all_fitted")
CONTROLS = ("shuffled", "random")


def per_event(result: Outcomes) -> np.ndarray:
    """Indicator matrix (events, 4): exact, per-Higgs, top-2 and top-3."""
    columns = [result.exact, result.per_higgs, result.top(2), result.top(3)]
    return np.stack(columns, axis=1).astype(float)


def interval(column: np.ndarray, n_boot: int) -> dict:
    mean, low, high = bootstrap_means(np.asarray(column)[:, None], n_boot)
    return {"mean": float(mean[0]), "low": float(low[0]), "high": float(high[0])}


def summarise(matrix: np.ndarray, n_boot: int) -> dict:
    mean, low, high = bootstrap_means(matrix, n_boot)
    return {
        name: {"mean": float(mean[i]), "low": float(low[i]), "high": float(high[i])}
        for i, name in enumerate(METRICS)
    }


def difference(first, second, n_boot: int, column: int = 0) -> dict:
    return interval((first - second)[:, column], n_boot)


def stack(parts: dict, seeds) -> np.ndarray:
    """Indicators of the given seeds, shape (events, seeds, 4)."""
    return np.stack([parts[s] for s in seeds], axis=1)


def seed_summary(values: np.ndarray, n_boot: int) -> dict:
    """Mean and interval of every metric over seeds and test events."""
    mean, low, high = bootstrap_seed_means(values, n_boot)
    return {
        name: {"mean": float(mean[i]), "low": float(low[i]), "high": float(high[i])}
        for i, name in enumerate(METRICS)
    }


def seed_difference(values: np.ndarray, n_boot: int) -> dict:
    """Exact-accuracy difference over seeds and events, per seed, with a t interval."""
    mean, low, high = bootstrap_seed_means(values[:, :, :1], n_boot)
    per_seed = values[:, :, 0].mean(axis=0)
    found = {"mean": float(mean[0]), "low": float(low[0]), "high": float(high[0])}
    found["per_seed"] = per_seed.tolist()
    if len(per_seed) > 1:
        _, found["t_low"], found["t_high"] = seed_t_interval(per_seed)
    return found


def seeds_of(matrices: dict, arm: str, budget: str, tail: str = "") -> dict:
    """Per-event indicators of one arm and budget, keyed by seed."""
    names = {seed: f"{arm}_n{budget}_s{seed}{tail}" for seed in SEEDS}
    return {seed: matrices[name] for seed, name in names.items() if name in matrices}


def registered(parts: dict) -> np.ndarray:
    """Per-event indicators averaged over the registered seeds."""
    return np.mean([parts[seed] for seed in REGISTERED_SEEDS], axis=0)


def cell_of(parts: dict, n_boot: int) -> dict:
    cell = seed_summary(stack(parts, list(parts)), n_boot)
    cell["seeds"] = list(parts)
    cell["per_seed_exact"] = [float(p[:, 0].mean()) for p in parts.values()]
    return cell


def paired_entry(first: dict, second: dict, n_boot: int) -> dict:
    """Paired difference of two arms over the seeds that both have."""
    seeds = sorted(set(first) & set(second))
    entry = seed_difference(stack(first, seeds) - stack(second, seeds), n_boot)
    entry["seeds"] = seeds
    return entry


def triples(cells: dict) -> list:
    return [(c["mean"], c["low"], c["high"]) for c in cells.values()]


def paired_differences(per_seed: dict, best_mass, boosted: dict, n_boot: int) -> dict:
    """Paired differences in exact accuracy at every budget, over seeds and events."""
    paired = {}
    for budget in BUDGETS:
        scratch = per_seed[("scratch", budget)]
        row = {
            "scratch_minus_best_mass": paired_entry(
                scratch, dict.fromkeys(scratch, best_mass), n_boot
            )
        }
        if budget in boosted:
            row["scratch_minus_boosted_trees"] = paired_entry(
                scratch, boosted[budget], n_boot
            )
        if ("pretrained", budget) in per_seed:
            pretrained = per_seed[("pretrained", budget)]
            row["pretrained_minus_scratch"] = paired_entry(pretrained, scratch, n_boot)
        paired[budget] = row
    return paired


def judge_h2(per_seed: dict, paired: dict, n_boot: int) -> dict:
    """Both verdicts of H2: the registered seeds and test events, then every seed."""
    threshold = THRESHOLDS["H2"]
    cells = {
        budget: difference(
            registered(per_seed[("pretrained", budget)]),
            registered(per_seed[("scratch", budget)]),
            n_boot,
        )
        for budget in CHECKED_BUDGETS
    }
    seeded = {b: paired[b]["pretrained_minus_scratch"] for b in CHECKED_BUDGETS}
    t_cells = [(c["mean"], c["t_low"], c["t_high"]) for c in seeded.values()]
    return {
        "quantity": "exact accuracy, pretrained minus scratch",
        "threshold": threshold,
        "registered": {
            "seeds": list(REGISTERED_SEEDS),
            "interval": "test events only",
            "cells": cells,
            "verdict": improvement(triples(cells), threshold),
        },
        "seed_aware": {
            "seeds": seeded["100"]["seeds"],
            "interval": "two-stage bootstrap over seeds and test events",
            "cells": seeded,
            "verdict": improvement(triples(seeded), threshold),
            "verdict_t_interval": improvement(t_cells, threshold),
        },
    }


def judge_h5(shuffled: dict, chance: np.ndarray, attainable: np.ndarray, n_boot: int):
    """H5 on the registered seeds: the shuffled-label control against chance."""
    exact = registered(shuffled)[:, 0]
    excess = interval(exact - chance, n_boot)
    bound = THRESHOLDS["H5"]
    return {
        "quantity": "exact accuracy minus chance, shuffled labels at 10,000",
        "bound": bound,
        "seeds": list(REGISTERED_SEEDS),
        "exact": float(exact.mean()),
        "per_seed_exact": [float(shuffled[s][:, 0].mean()) for s in REGISTERED_SEEDS],
        **excess,
        "attainable": interval(exact - attainable, n_boot),
        "verdict": within(excess["low"], excess["high"], bound),
    }


def judge(per_seed, paired, mass, n_boot) -> dict:
    """The verdicts of H1, H2 and H3 from per-event indicators."""
    best = max(MASS_VARIANTS, key=lambda v: mass[v][:, 0].mean())
    full = difference(registered(per_seed[("scratch", "all")]), mass[best], n_boot)
    scratch_1000 = registered(per_seed[("scratch", "1000")])
    top3_gap = interval(scratch_1000[:, 3] - scratch_1000[:, 0], n_boot)
    return {
        "H1": {
            "quantity": "exact accuracy, scratch at all labels minus best mass pairing",
            "threshold": THRESHOLDS["H1"],
            "best_mass_variant": best,
            **full,
            "verdict": at_least(full["low"], full["high"], THRESHOLDS["H1"]),
        },
        "H2": judge_h2(per_seed, paired, n_boot),
        "H3": {
            "quantity": "top-3 minus top-1 accuracy, scratch at 1,000 labels",
            "threshold": THRESHOLDS["H3"],
            **top3_gap,
            "verdict": at_least(top3_gap["low"], top3_gap["high"], THRESHOLDS["H3"]),
        },
    }


def control_diagnostics(controls: dict, chance: np.ndarray, n_boot: int) -> dict:
    """Exact accuracy of the shuffled and random controls, per seed and overall."""
    found = {}
    for kind, parts in controls.items():
        mean = registered(parts)[:, 0]
        found[f"{kind}_labels"] = float(mean.mean())
        found[f"{kind}_labels_per_seed"] = [
            float(parts[s][:, 0].mean()) for s in REGISTERED_SEEDS
        ]
    found["random_labels_excess"] = interval(
        registered(controls["random"])[:, 0] - chance, n_boot
    )
    return found


def normaliser_check(matrices: dict, per_seed: dict, n_boot: int) -> dict:
    """Scratch at 100 and 1,000 labels, standardised with its labelled events only."""
    found = {}
    for budget in CHECKED_BUDGETS:
        own = seeds_of(matrices, "scratch", budget, "_ownnorm")
        if own:
            found[budget] = {
                "labelled_normaliser": cell_of(own, n_boot),
                "difference": paired_entry(own, per_seed[("scratch", budget)], n_boot),
            }
    return found


def run_data(study, test, data, record):
    """The test inputs of one run, standardised the way that run was trained."""
    if record.get("normaliser") != "labelled":
        return data
    budget = None if record["budget"] == "all" else int(record["budget"])
    normaliser = labelled_normaliser(study, budget, record["seed"])
    return make_data(test, study.table, normaliser)


def evaluate_runs(args, study, data, test, records):
    """Outcomes of every trained model on the evaluation events."""
    table = study.table
    matrices, runs = {}, {}
    for name, record in records.items():
        model = build_model(table, 0)
        state = torch.load(args.ckpt / f"{name}.pt", weights_only=True)
        model.load_state_dict(state)
        scores = predict_scores(model, run_data(study, test, data, record))
        found = outcomes(scores, test.truth, np.isfinite(scores), table)
        save_outcomes(args.outputs / f"{args.split}_{name}.npz", found)
        matrices[name] = per_event(found)
        runs[name] = {**headline(found), "val_exact": record["val_exact"]}
        print(name, runs[name], flush=True)
    return matrices, runs


def prior_exact(pool, test) -> float:
    """Exact accuracy of always naming the most frequent true assignment."""
    pick = {
        n: np.bincount(pool.truth[pool.n_jets == n]).argmax()
        for n in np.unique(pool.n_jets)
    }
    guess = np.array([pick[n] for n in test.n_jets])
    return float(np.mean(guess == test.truth))


def untrained_exact(table, data, test) -> list[float]:
    """Exact accuracy of freshly initialised networks, one per registered seed."""
    found = []
    for seed in REGISTERED_SEEDS:
        scores = predict_scores(build_model(table, seed), data)
        rank = truth_rank(scores, test.truth, np.isfinite(scores))
        found.append(float(np.mean(rank == 1)))
    return found


def load_baselines(args, baselines):
    split = args.split
    mass = {
        v: per_event(load_outcomes(args.outputs / f"{split}_mass_{v}.npz"))
        for v in MASS_VARIANTS
    }
    boosted = {}
    for budget, by_seed in baselines["boosted_trees"].items():
        boosted[budget] = {
            int(s): per_event(
                load_outcomes(args.outputs / f"{split}_gb_n{budget}_s{s}.npz")
            )
            for s in by_seed
        }
    return mass, boosted


SECTIONS = ("main", "controls", "normaliser")


def wanted_records(records: dict, sections) -> dict:
    """The runs that the requested sections need."""

    def needed(record: dict) -> bool:
        if record.get("labels", "true") != "true":
            return "controls" in sections
        if record.get("normaliser") == "labelled":
            return "normaliser" in sections
        compared = record["arm"] == "scratch" and record["budget"] in CHECKED_BUDGETS
        return "main" in sections or ("normaliser" in sections and compared)

    return {name: rec for name, rec in records.items() if needed(rec)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, default=Path("data/npz"))
    parser.add_argument("--ckpt", type=Path, default=Path("data/ckpt"))
    parser.add_argument("--outputs", type=Path, default=Path("data/outputs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=SECTIONS,
        default=list(SECTIONS),
        help="sections to compute; the others stay as they are in the results file",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.outputs.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    n_boot, sections = args.n_boot, args.sections

    study = load_study(args.npz)
    table = study.table
    if args.split == "test":
        test = load_test(args.npz, table)
    else:
        test = subset(study.labelled, study.valid_rows)
    records = json.loads((args.results / "finetune_runs.json").read_text())
    records = {k: v for k, v in records.items() if not k.startswith("lr")}
    data = make_data(test, table, study.normaliser)
    matrices, runs = evaluate_runs(
        args, study, data, test, wanted_records(records, sections)
    )

    target = args.results / f"evaluate_{args.split}.json"
    partial = set(sections) != set(SECTIONS)
    result = json.loads(target.read_text()) if partial else {}
    attainable = attainable_chance(test.n_jets, test.truth, table.n_max)
    result.update(
        {
            "events": len(test.truth),
            "inside_share": float(np.mean(test.truth >= 0)),
            "btag_values": np.unique(test.jets[..., 4]).tolist(),
            "chance": chance_level(test.n_jets, table.n_max),
            "chance_attainable": float(attainable.mean()),
            "n_boot": n_boot,
        }
    )
    result["runs"] = {**result.get("runs", {}), **runs}
    per_seed = {}
    for arm in ARMS:
        for budget in BUDGETS:
            found = seeds_of(matrices, arm, budget)
            if found:
                per_seed[(arm, budget)] = found

    if "main" in sections:
        baselines = json.loads(
            (args.results / f"baselines_{args.split}.json").read_text()
        )
        mass, boosted = load_baselines(args, baselines)
        best_mass = max(MASS_VARIANTS, key=lambda v: mass[v][:, 0].mean())
        paired = paired_differences(per_seed, mass[best_mass], boosted, n_boot)
        result["cells"] = {
            f"{arm}_n{budget}": cell_of(parts, n_boot)
            for (arm, budget), parts in per_seed.items()
        }
        result["reference"] = {
            "mass": {v: summarise(m, n_boot) for v, m in mass.items()},
            "boosted_trees": {b: cell_of(p, n_boot) for b, p in boosted.items()},
        }
        result["paired"] = paired
        result.setdefault("hypotheses", {}).update(
            judge(per_seed, paired, mass, n_boot)
        )
    if "controls" in sections:
        controls = {
            kind: {s: matrices[f"scratch_n10000_s{s}_{kind}"] for s in REGISTERED_SEEDS}
            for kind in CONTROLS
        }
        chance_events = 1.0 / legal_counts(test.n_jets, table.n_max)
        result.setdefault("hypotheses", {})["H5"] = judge_h5(
            controls["shuffled"], chance_events, attainable, n_boot
        )
        pool = subset(study.labelled, study.pool_rows)
        result["diagnostics"] = {
            "label_prior": prior_exact(pool, test),
            "untrained_network": untrained_exact(table, data, test),
            **control_diagnostics(controls, chance_events, n_boot),
        }
    if "normaliser" in sections:
        result["normaliser_check"] = normaliser_check(matrices, per_seed, n_boot)
    stamp = date.today().isoformat()
    result.setdefault("computed", {}).update({name: stamp for name in sections})
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
