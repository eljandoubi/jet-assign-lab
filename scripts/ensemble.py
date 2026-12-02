"""Five-member ensembles on the test events: calibration and selective accuracy."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from jetassign.metrics import (
    bootstrap_ci,
    bootstrap_means,
    brier_per_event,
    expected_calibration_error,
    headline,
    outcomes_from_posterior,
    posterior,
    reliability,
    save_outcomes,
    selective_accuracy,
)
from jetassign.study import load_study, load_test, subset
from jetassign.train import build_model, make_data, predict_scores
from jetassign.verdict import THRESHOLDS, at_most

COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
MEMBERS = (0, 1, 2, 3, 4)
CELLS = (
    ("scratch", "1000"),
    ("scratch", "10000"),
    ("pretrained", "1000"),
    ("pretrained", "10000"),
)


def calibration(confidence, correct, n_boot: int, keep_ties: bool = False) -> dict:
    pair = np.stack([confidence, correct.astype(float)], axis=1)
    point, low, high = bootstrap_ci(
        pair,
        lambda v: expected_calibration_error(v[:, 0], v[:, 1], keep_ties=keep_ties),
        n_boot,
    )
    return {"mean": point, "low": low, "high": high}


def brier_interval(prob, truth, n_boot: int) -> dict:
    mean, low, high = bootstrap_means(brier_per_event(prob, truth)[:, None], n_boot)
    return {"mean": float(mean[0]), "low": float(low[0]), "high": float(high[0])}


def ensemble_cell(member_scores, truth, table, n_boot: int):
    """Results of each member and of the mean of their posteriors, from the scores."""
    legal = np.isfinite(member_scores[0])
    single = {"exact": [], "ece": [], "brier": []}
    total = 0.0
    for scores in member_scores:
        prob = posterior(scores, legal)
        found = outcomes_from_posterior(prob, truth, legal, table)
        single["exact"].append(float(found.exact.mean()))
        single["ece"].append(expected_calibration_error(found.confidence, found.exact))
        single["brier"].append(float(brier_per_event(prob, truth).mean()))
        total = total + prob
    mean_prob = total / len(member_scores)
    found = outcomes_from_posterior(mean_prob, truth, legal, table)
    curve = reliability(found.confidence, found.exact)
    cell = {
        "members": len(member_scores),
        "single": single,
        "ensemble": {
            **headline(found),
            "ece": calibration(found.confidence, found.exact, n_boot),
            "ece_ties_together": calibration(
                found.confidence, found.exact, n_boot, keep_ties=True
            ),
            "brier": brier_interval(mean_prob, truth, n_boot),
            "reliability": {
                "confidence": curve[0].tolist(),
                "accuracy": curve[1].tolist(),
                "count": curve[2].tolist(),
            },
            "selective": {
                "coverage": COVERAGES,
                "accuracy": selective_accuracy(
                    found.confidence, found.exact, COVERAGES
                ),
            },
        },
    }
    return cell, found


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
        "--cells",
        nargs="+",
        choices=[f"{arm}_n{budget}" for arm, budget in CELLS],
        help="only these cells; the others stay as they are in the results file",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.outputs.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)

    study = load_study(args.npz)
    table = study.table
    if args.split == "test":
        test = load_test(args.npz, table)
    else:
        test = subset(study.labelled, study.valid_rows)
    data = make_data(test, table, study.normaliser)
    cells = {}
    for arm, budget in CELLS:
        names = [f"{arm}_n{budget}_s{seed}" for seed in MEMBERS]
        if args.cells and f"{arm}_n{budget}" not in args.cells:
            continue
        if not all((args.ckpt / f"{n}.pt").exists() for n in names):
            continue
        member_scores = []
        for name in names:
            model = build_model(table, 0)
            state = torch.load(args.ckpt / f"{name}.pt", weights_only=True)
            model.load_state_dict(state)
            member_scores.append(predict_scores(model, data).astype(np.float64))
        cell, found = ensemble_cell(member_scores, test.truth, table, args.n_boot)
        save_outcomes(
            args.outputs / f"{args.split}_ensemble_{arm}_n{budget}.npz", found
        )
        cells[f"{arm}_n{budget}"] = cell
        print(arm, budget, cell["ensemble"]["ece"], flush=True)

    target = args.results / f"ensemble_{args.split}.json"
    previous = json.loads(target.read_text()) if args.cells else {}
    stamp = date.today().isoformat()
    computed = {**previous.get("computed", {}), **dict.fromkeys(cells, stamp)}
    cells = {**previous.get("cells", {}), **cells}
    order = [f"{arm}_n{budget}" for arm, budget in CELLS]
    cells = {key: cells[key] for key in order if key in cells}
    result = {"events": len(test.truth), "n_boot": args.n_boot, "cells": cells}
    result["computed"] = computed
    key = "scratch_n10000"
    if key in cells:
        ece = cells[key]["ensemble"]["ece"]
        threshold = THRESHOLDS["H4"]
        result["hypotheses"] = {
            "H4": {
                "quantity": "ECE of the 5-member scratch ensemble at 10,000 labels",
                "threshold": threshold,
                **ece,
                "verdict": at_most(ece["low"], ece["high"], threshold),
                "ece_ties_together": cells[key]["ensemble"]["ece_ties_together"],
            }
        }
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
