"""Train the assignment model on label budgets; this script never reads a test file."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from jetassign.metrics import truth_rank
from jetassign.model import count_parameters
from jetassign.splits import (
    budget_subset,
    random_legal_labels,
    shuffle_within_jet_count,
)
from jetassign.study import load_study, subset
from jetassign.train import build_model, fit_assignment, make_data, predict_scores

LR_GRID = (3e-4, 1e-3, 3e-3)
# steps, batch size and evaluation interval for each label budget
SCHEDULE = {
    "100": (300, 100, 20),
    "1000": (600, 128, 25),
    "10000": (2000, 256, 100),
    "all": (3000, 256, 150),
}
ENCODERS = {"pretrained": "main", "pretrained_hh": "plus-hh"}


@dataclass(frozen=True)
class Run:
    arm: str
    budget: str
    seed: int
    lr: float
    labels: str = "true"
    tag: str = ""

    @property
    def name(self) -> str:
        suffix = "" if self.labels == "true" else f"_{self.labels}"
        return f"{self.tag}{self.arm}_n{self.budget}_s{self.seed}{suffix}"


def plans(arms, lrs: dict) -> dict:
    def lr_of(arm):
        return lrs.get(arm, lrs.get("pretrained", 1e-3))

    return {
        "lr": [Run(a, "1000", 0, lr, tag=f"lr{lr:g}_") for a in arms for lr in LR_GRID],
        "main": [
            Run(arm, budget, seed, lr_of(arm))
            for budget in ("100", "1000", "10000", "all")
            for seed in (0, 1, 2)
            for arm in arms
            if arm == "scratch" or budget in ("100", "1000") or seed == 0
        ],
        "members": [
            Run(arm, budget, seed, lr_of(arm))
            for budget in ("1000", "10000")
            for seed in (3, 4)
            for arm in arms
            if arm == "scratch" or budget == "1000"
        ],
        "control": [
            Run("scratch", "10000", 0, lr_of("scratch"), labels=labels)
            for labels in ("shuffled", "random")
        ],
        "variant": [
            Run("pretrained_hh", budget, seed, lr_of("pretrained_hh"))
            for budget in ("100", "1000")
            for seed in (0, 1, 2)
        ],
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", choices=sorted(plans((), {})), required=True)
    parser.add_argument("--arms", nargs="+", default=["scratch", "pretrained"])
    parser.add_argument("--npz", type=Path, default=Path("data/npz"))
    parser.add_argument("--ckpt", type=Path, default=Path("data/ckpt"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="steps divided by 50")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    study = load_study(args.npz)
    table, normaliser, labelled = study.table, study.normaliser, study.labelled
    valid = make_data(subset(labelled, study.valid_rows), table, normaliser)
    print("validation", len(valid), "pool", len(study.pool_rows), flush=True)

    runs_path = args.results / "finetune_runs.json"
    search_path = args.results / "lr_search.json"
    lrs = load_json(search_path).get("chosen", {})
    done = load_json(runs_path)
    for run in plans(args.arms, lrs)[args.plan]:
        if run.name in done and (args.ckpt / f"{run.name}.pt").exists():
            continue
        steps, batch, every = SCHEDULE[run.budget]
        if args.quick:
            steps, every = max(20, steps // 50), max(5, every // 50)
        budget = None if run.budget == "all" else int(run.budget)
        rows = budget_subset(study.pool_rows, budget, run.seed)
        train = subset(labelled, rows)
        if run.labels == "shuffled":
            train.truth = shuffle_within_jet_count(train.truth, train.n_jets, run.seed)
        elif run.labels == "random":
            train.truth = random_legal_labels(train.n_jets, table, run.seed)
        encoder = None
        if run.arm in ENCODERS:
            path = args.ckpt / f"encoder_{ENCODERS[run.arm]}.pt"
            encoder = torch.load(path, weights_only=True)
        model = build_model(table, run.seed, encoder)
        fit = fit_assignment(
            model,
            make_data(train, table, normaliser),
            valid,
            steps,
            batch,
            run.lr,
            every,
            run.seed,
        )
        scores = predict_scores(model, valid)
        legal = np.isfinite(scores)
        exact = float(np.mean(truth_rank(scores, valid.truth.numpy(), legal) == 1))
        torch.save(model.state_dict(), args.ckpt / f"{run.name}.pt")
        done[run.name] = {
            "arm": run.arm,
            "budget": run.budget,
            "seed": run.seed,
            "lr": run.lr,
            "labels": run.labels,
            "train_events": len(rows),
            "steps": steps,
            "batch": batch,
            "best_step": fit.best_step,
            "best_val_loss": fit.best_loss,
            "val_exact": exact,
            "seconds": fit.seconds,
            "load_average": fit.load_average,
            "parameters": count_parameters(model),
            "history": fit.history,
        }
        runs_path.write_text(json.dumps(done, indent=1) + "\n")
        print(
            f"{run.name}: step {fit.best_step}/{steps} val loss {fit.best_loss:.4f} "
            f"val exact {exact:.4f} {fit.seconds:.0f}s load {fit.load_average:.1f}",
            flush=True,
        )

    if args.plan == "lr":
        table_of = {}
        for name, rec in done.items():
            if name.startswith("lr"):
                table_of.setdefault(rec["arm"], {})[f"{rec['lr']:g}"] = rec[
                    "best_val_loss"
                ]
        chosen = {
            arm: float(min(losses, key=losses.get)) for arm, losses in table_of.items()
        }
        record = {"budget": "1000", "seed": 0, "val_loss": table_of, "chosen": chosen}
        search_path.write_text(json.dumps(record, indent=1) + "\n")
        print(search_path, chosen)


if __name__ == "__main__":
    main()
