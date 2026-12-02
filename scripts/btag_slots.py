"""b-tag rate and true-jet share by pt slot in the matched HH test events."""

import argparse
import json
from pathlib import Path

from jetassign.assign import assignment_table
from jetassign.slots import slot_statistics
from jetassign.study import load_test, prepared_n_max


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, default=Path("data/npz"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--n-max", type=int, help="must equal the prepared width")
    args = parser.parse_args()
    table = assignment_table(prepared_n_max(args.npz, args.n_max))
    record = slot_statistics(load_test(args.npz, table), table)
    args.results.mkdir(parents=True, exist_ok=True)
    target = args.results / "btag_slots.json"
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
