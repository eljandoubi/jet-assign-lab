"""Mass pairing and boosted-tree baselines on the validation or the test events."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from jetassign.assign import chance_level
from jetassign.baselines import HIGGS_MASS, PairScorer, mass_scores, median_true_mass
from jetassign.metrics import headline, outcomes, save_outcomes
from jetassign.splits import budget_subset
from jetassign.study import load_study, load_test, subset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, default=Path("data/npz"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--outputs", type=Path, default=Path("data/outputs"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--budgets", nargs="+", default=["100", "1000", "10000", "all"])
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    args.outputs.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)

    study = load_study(args.npz)
    table = study.table
    valid = subset(study.labelled, study.valid_rows)
    pool = subset(study.labelled, study.pool_rows)
    events = load_test(args.npz, table) if args.split == "test" else valid

    def record(name, scores, legal):
        found = outcomes(scores, events.truth, legal, table)
        save_outcomes(args.outputs / f"{args.split}_{name}.npz", found)
        return headline(found)

    result = {
        "split": args.split,
        "events": len(events.truth),
        "inside_share": float(np.mean(events.truth >= 0)),
        "chance": chance_level(events.n_jets, table.n_max),
        "mass_pairing": {},
        "boosted_trees": {},
    }
    fitted = median_true_mass(pool.jets, pool.truth, table)
    variants = {
        "four_best_125": {"four_best": True},
        "all_125": {},
        "all_fitted": {"target": fitted},
    }
    for name, options in variants.items():
        scores, legal = mass_scores(events.jets, events.n_jets, table, **options)
        target = options.get("target", HIGGS_MASS)
        result["mass_pairing"][name] = {
            **record(f"mass_{name}", scores, legal),
            "target_mass": float(target),
        }
        print(name, result["mass_pairing"][name], flush=True)

    for budget in args.budgets:
        seeds = list(range(args.seeds))
        result["boosted_trees"][budget] = {}
        for seed in seeds:
            rows = budget_subset(
                study.pool_rows, None if budget == "all" else int(budget), seed
            )
            train = subset(study.labelled, rows)
            started = time.perf_counter()
            scorer = PairScorer(seed=seed)
            scorer.fit(
                train.jets,
                train.n_jets,
                train.truth,
                table,
                (valid.jets, valid.n_jets, valid.truth),
            )
            scores, legal = scorer.scores(events.jets, events.n_jets, table)
            row = record(f"gb_n{budget}_s{seed}", scores, legal)
            row.update(
                best_iter=scorer.best_iter,
                train_events=len(rows),
                seconds=time.perf_counter() - started,
                load_average=os.getloadavg()[0],
            )
            result["boosted_trees"][budget][str(seed)] = row
            print(budget, seed, row, flush=True)

    target = args.results / f"baselines_{args.split}.json"
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
