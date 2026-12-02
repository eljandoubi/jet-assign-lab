"""Final evaluation on the test events: every run and baseline, intervals, verdicts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from jetassign.assign import chance_level, legal_counts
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
from jetassign.study import load_study, load_test, subset
from jetassign.train import build_model, make_data, predict_scores
from jetassign.verdict import at_least, improvement, within

METRICS = ("exact", "per_higgs", "top2", "top3")
ARMS = ("scratch", "pretrained")
BUDGETS = ("100", "1000", "10000", "all")
SEEDS = tuple(range(10))
REGISTERED_SEEDS = (0, 1, 2)
MASS_VARIANTS = ("four_best_125", "all_125", "all_fitted")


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


def evaluate_runs(args, table, data, test, records):
    """Outcomes of every trained model on the evaluation events."""
    matrices, runs = {}, {}
    for name, record in records.items():
        model = build_model(table, 0)
        state = torch.load(args.ckpt / f"{name}.pt", weights_only=True)
        model.load_state_dict(state)
        scores = predict_scores(model, data)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, default=Path("data/npz"))
    parser.add_argument("--ckpt", type=Path, default=Path("data/ckpt"))
    parser.add_argument("--outputs", type=Path, default=Path("data/outputs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.outputs.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    n_boot = args.n_boot

    study = load_study(args.npz)
    table = study.table
    if args.split == "test":
        test = load_test(args.npz, table)
    else:
        test = subset(study.labelled, study.valid_rows)
    records = json.loads((args.results / "finetune_runs.json").read_text())
    records = {k: v for k, v in records.items() if not k.startswith("lr")}
    data = make_data(test, table, study.normaliser)
    matrices, runs = evaluate_runs(args, table, data, test, records)

    baselines = json.loads((args.results / f"baselines_{args.split}.json").read_text())
    mass, boosted = load_baselines(args, baselines)
    best_mass = max(MASS_VARIANTS, key=lambda v: mass[v][:, 0].mean())

    per_seed = {}
    for arm in ARMS:
        for budget in BUDGETS:
            found = {
                s: matrices[f"{arm}_n{budget}_s{s}"]
                for s in SEEDS
                if f"{arm}_n{budget}_s{s}" in matrices
            }
            if found:
                per_seed[(arm, budget)] = found

    def registered(arm: str, budget: str) -> np.ndarray:
        parts = per_seed[(arm, budget)]
        return np.mean([parts[s] for s in REGISTERED_SEEDS], axis=0)

    def cell_of(parts: dict) -> dict:
        cell = seed_summary(stack(parts, list(parts)), n_boot)
        cell["seeds"] = list(parts)
        cell["per_seed_exact"] = [float(p[:, 0].mean()) for p in parts.values()]
        return cell

    def paired_entry(first: dict, second: dict) -> dict:
        seeds = sorted(set(first) & set(second))
        entry = seed_difference(stack(first, seeds) - stack(second, seeds), n_boot)
        entry["seeds"] = seeds
        return entry

    def triples(cells: dict) -> list:
        return [(c["mean"], c["low"], c["high"]) for c in cells.values()]

    cells = {
        f"{arm}_n{budget}": cell_of(parts) for (arm, budget), parts in per_seed.items()
    }
    reference = {
        "mass": {v: summarise(m, n_boot) for v, m in mass.items()},
        "boosted_trees": {b: cell_of(parts) for b, parts in boosted.items()},
    }

    paired = {}
    for budget in BUDGETS:
        scratch = per_seed[("scratch", budget)]
        mass_parts = dict.fromkeys(scratch, mass[best_mass])
        row = {"scratch_minus_best_mass": paired_entry(scratch, mass_parts)}
        if budget in boosted:
            row["scratch_minus_boosted_trees"] = paired_entry(scratch, boosted[budget])
        if ("pretrained", budget) in per_seed:
            pretrained = per_seed[("pretrained", budget)]
            row["pretrained_minus_scratch"] = paired_entry(pretrained, scratch)
        paired[budget] = row

    full = difference(registered("scratch", "all"), mass[best_mass], n_boot)
    scratch_1000 = registered("scratch", "1000")
    top3_gap = interval(scratch_1000[:, 3] - scratch_1000[:, 0], n_boot)
    h2_registered = {
        b: difference(registered("pretrained", b), registered("scratch", b), n_boot)
        for b in ("100", "1000")
    }
    h2_seed_aware = {b: paired[b]["pretrained_minus_scratch"] for b in ("100", "1000")}
    h2_t_interval = [
        (c["mean"], c["t_low"], c["t_high"]) for c in h2_seed_aware.values()
    ]
    control = load_outcomes(
        args.outputs / f"{args.split}_scratch_n10000_s0_shuffled.npz"
    )
    chance_events = 1.0 / legal_counts(test.n_jets, table.n_max)
    excess = interval(control.exact.astype(float) - chance_events, n_boot)
    diagnostics = {
        "label_prior": prior_exact(subset(study.labelled, study.pool_rows), test),
        "untrained_network": untrained_exact(table, data, test),
        "shuffled_labels": float(control.exact.mean()),
    }
    random_file = args.outputs / f"{args.split}_scratch_n10000_s0_random.npz"
    if random_file.exists():
        random_control = load_outcomes(random_file)
        diagnostics["random_labels"] = float(random_control.exact.mean())
        diagnostics["random_labels_excess"] = interval(
            random_control.exact.astype(float) - chance_events, n_boot
        )
    hypotheses = {
        "H1": {
            "quantity": "exact accuracy, scratch at all labels minus best mass pairing",
            "threshold": 0.10,
            "best_mass_variant": best_mass,
            **full,
            "verdict": at_least(full["low"], full["high"], 0.10),
        },
        "H2": {
            "quantity": "exact accuracy, pretrained minus scratch",
            "threshold": 0.03,
            "registered": {
                "seeds": list(REGISTERED_SEEDS),
                "interval": "test events only",
                "cells": h2_registered,
                "verdict": improvement(triples(h2_registered), 0.03),
            },
            "seed_aware": {
                "seeds": h2_seed_aware["100"]["seeds"],
                "interval": "two-stage bootstrap over seeds and test events",
                "cells": h2_seed_aware,
                "verdict": improvement(triples(h2_seed_aware), 0.03),
                "verdict_t_interval": improvement(h2_t_interval, 0.03),
            },
        },
        "H3": {
            "quantity": "top-3 minus top-1 accuracy, scratch at 1,000 labels",
            "threshold": 0.10,
            **top3_gap,
            "verdict": at_least(top3_gap["low"], top3_gap["high"], 0.10),
        },
        "H5": {
            "quantity": "exact accuracy minus chance, shuffled labels at 10,000",
            "bound": 0.03,
            "exact": float(control.exact.mean()),
            **excess,
            "verdict": within(excess["low"], excess["high"], 0.03),
        },
    }

    result = {
        "events": len(test.truth),
        "inside_share": float(np.mean(test.truth >= 0)),
        "btag_values": np.unique(test.jets[..., 4]).tolist(),
        "chance": chance_level(test.n_jets, table.n_max),
        "n_boot": n_boot,
        "runs": runs,
        "cells": cells,
        "reference": reference,
        "paired": paired,
        "hypotheses": hypotheses,
        "diagnostics": diagnostics,
    }
    target = args.results / f"evaluate_{args.split}.json"
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
