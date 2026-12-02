"""Cut the HDF5 files to fixed-seed subsets, store them as npz and summarise them."""

import argparse
import json
from pathlib import Path

import numpy as np

from jetassign.assign import assignment_table
from jetassign.data import (
    candidate_coverage,
    choose_n_max,
    count_events,
    fit_normaliser,
    read_events,
    save_events,
    save_normaliser,
    select_rows,
)

FILES = {
    "hh_train": "hh_mh125_training.h5",
    "hh_test": "hh_mh125_testing.h5",
    "hhh_train": "hhh_mh125_training.h5",
    "hhh_test": "hhh_mh125_testing.h5",
    "qcd_train": "qcd_training.h5",
    "qcd_test": "qcd_testing.h5",
}


def describe(events, in_file: int) -> dict:
    info = {"events_in_file": in_file, "events_in_subset": len(events.row)}
    if events.kept is not None:
        info["matched"] = int(events.kept.sum())
        info["matched_fraction"] = float(events.kept.mean())
        info["coverage"] = candidate_coverage(events)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/npz"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)

    summary = {"limit": args.limit, "seed": args.seed}
    path = args.data / FILES["hh_train"]
    n_file = count_events(path)
    rows = select_rows(n_file, args.limit, args.seed)
    train = read_events(path, labels=True, rows=rows)
    save_events(args.out / "hh_train.npz", train)
    summary["hh_train"] = describe(train, n_file)
    save_normaliser(
        args.out / "normaliser.npz", fit_normaliser(train.jets, train.n_jets)
    )

    outside = np.setdiff1d(np.arange(n_file), rows)
    pick = select_rows(len(outside), args.limit, args.seed + 1)
    other = read_events(path, rows=outside[pick])
    save_events(args.out / "hh_outside.npz", other)
    summary["hh_outside"] = describe(other, n_file)

    test = read_events(args.data / FILES["hh_test"], labels=True)
    save_events(args.out / "hh_test.npz", test)
    summary["hh_test"] = describe(test, len(test.row))

    n_max = choose_n_max(summary["hh_train"]["coverage"])
    summary["n_max"] = n_max
    summary["legal_assignments"] = assignment_table(n_max).size
    summary["pairs"] = len(assignment_table(n_max).pairs)
    summary["coverage_rule"] = "smallest N with a share of at least 0.985 on hh_train"

    for name in ("hhh_train", "hhh_test", "qcd_train", "qcd_test"):
        path = args.data / FILES[name]
        limit = args.limit if name.endswith("train") else None
        events = read_events(path, limit=limit, seed=args.seed)
        save_events(args.out / f"{name}.npz", events)
        summary[name] = describe(events, count_events(path))

    target = args.results / "data_summary.json"
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(target)


if __name__ == "__main__":
    main()
