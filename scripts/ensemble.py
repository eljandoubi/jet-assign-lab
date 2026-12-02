"""Five-member ensembles on the test events: calibration and selective accuracy."""

import argparse
import json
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
from jetassign.verdict import at_most

COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
MEMBERS = (0, 1, 2, 3, 4)
CELLS = (
    ("scratch", "1000"),
    ("scratch", "10000"),
    ("pretrained", "1000"),
    ("pretrained", "10000"),
)


def calibration(confidence, correct, n_boot: int) -> dict:
    pair = np.stack([confidence, correct.astype(float)], axis=1)
    point, low, high = bootstrap_ci(
        pair, lambda v: expected_calibration_error(v[:, 0], v[:, 1]), n_boot
    )
    return {"mean": point, "low": low, "high": high}


def brier_interval(prob, truth, n_boot: int) -> dict:
    mean, low, high = bootstrap_means(brier_per_event(prob, truth)[:, None], n_boot)
    return {"mean": float(mean[0]), "low": float(low[0]), "high": float(high[0])}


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
        if not all((args.ckpt / f"{n}.pt").exists() for n in names):
            continue
        total, single = 0.0, {"exact": [], "ece": [], "brier": []}
        for name in names:
            model = build_model(table, 0)
            state = torch.load(args.ckpt / f"{name}.pt", weights_only=True)
            model.load_state_dict(state)
            scores = predict_scores(model, data).astype(np.float64)
            legal = np.isfinite(scores)
            prob = posterior(scores, legal)
            found = outcomes_from_posterior(prob, test.truth, legal, table)
            single["exact"].append(float(found.exact.mean()))
            single["ece"].append(
                expected_calibration_error(found.confidence, found.exact)
            )
            single["brier"].append(float(brier_per_event(prob, test.truth).mean()))
            total = total + prob
        mean_prob = total / len(names)
        found = outcomes_from_posterior(mean_prob, test.truth, legal, table)
        save_outcomes(
            args.outputs / f"{args.split}_ensemble_{arm}_n{budget}.npz", found
        )
        curve = reliability(found.confidence, found.exact)
        cells[f"{arm}_n{budget}"] = {
            "members": len(names),
            "single": single,
            "ensemble": {
                **headline(found),
                "ece": calibration(found.confidence, found.exact, args.n_boot),
                "brier": brier_interval(mean_prob, test.truth, args.n_boot),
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
        print(arm, budget, cells[f"{arm}_n{budget}"]["ensemble"]["ece"], flush=True)

    result = {"events": len(test.truth), "n_boot": args.n_boot, "cells": cells}
    key = "scratch_n10000"
    if key in cells:
        ece = cells[key]["ensemble"]["ece"]
        result["hypotheses"] = {
            "H4": {
                "quantity": "ECE of the 5-member scratch ensemble at 10,000 labels",
                "threshold": 0.05,
                **ece,
                "verdict": at_most(ece["low"], ece["high"], 0.05),
            }
        }
    target = args.results / f"ensemble_{args.split}.json"
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
