"""Apply hand-made faults one at a time to a copy of the source and run the tests."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# module under src/jetassign, text to replace, replacement
FAULTS = [
    ("assign.py", "comb(n, 2) * comb(n - 2, 2) // 2", "comb(n, 2) * comb(n - 2, 2)"),
    ("assign.py", "lookup[third, fourth, first, second] = k", "pass"),
    ("assign.py", "[None, :] < np.asarray(n_jets)", "[None, :] <= np.asarray(n_jets)"),
    ("physics.py", "2 * np.pi - dphi", "np.pi - dphi"),
    ("physics.py", "dr / 3.0", "dr / 2.0"),
    ("data.py", "-jets[..., PT], np.inf", "jets[..., PT], np.inf"),
    ("data.py", "kept = kept & handle", "kept = kept | handle"),
    ("data.py", "np.where(slots >= 0, moved, -1)", "moved"),
    ("data.py", "np.where(real[..., None], scaled, 0.0)", "scaled"),
    ("metrics.py", "(scores >= scores[events, safe]", "(scores > scores[events, safe]"),
    (
        "metrics.py",
        "np.abs(accuracy - mean_confidence)",
        "(accuracy - mean_confidence)",
    ),
    ("metrics.py", "squared + 1)", "squared)"),
    ("metrics.py", "np.argsort(-confidence", "np.argsort(confidence"),
    ("metrics.py", ".any(axis=2).sum(axis=1)", ".any(axis=2).any(axis=1)"),
    ("metrics.py", "np.where(legal, scores, -np.inf)", "scores"),
    ("baselines.py", "np.abs(mass[:, second] - target)", "(mass[:, second] - target)"),
    ("baselines.py", "-jets[..., BTAG], 1.0", "jets[..., BTAG], 1.0"),
    ("baselines.py", "float(np.median(", "float(np.mean("),
    ("splits.py", "truth[rng.permutation(rows)]", "truth[rows]"),
    ("splits.py", "order[:budget]", "order[: budget + 1]"),
    ("train.py", ".masked_fill(pad, 2.0)", ""),
    ("model.py", "scores.masked_fill(~legal", "scores.masked_fill(legal"),
    ("model.py", "first + second, first * second", "first + second, first - second"),
    ("verdict.py", "if low >= threshold:", "if low > threshold:"),
    ("verdict.py", "if all(high < threshold", "if any(high < threshold"),
]
TESTS = {
    "assign.py": "tests/test_assign.py",
    "physics.py": "tests/test_physics.py",
    "data.py": "tests/test_data.py",
    "metrics.py": "tests/test_metrics.py",
    "baselines.py": "tests/test_baselines.py",
    "splits.py": "tests/test_splits.py",
    "train.py": "tests/test_train.py",
    "model.py": "tests/test_model.py",
    "verdict.py": "tests/test_verdict.py",
}


def run_tests(source: Path, test_file: str) -> int:
    env = {**os.environ, "PYTHONPATH": str(source / "src")}
    where = subprocess.run(
        [sys.executable, "-c", "import jetassign; print(jetassign.__file__)"],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=True,
    ).stdout.strip()
    assert where.startswith(str(source)), f"tests would import {where}"
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"]
    result = subprocess.run(
        [*command, test_file], env=env, cwd=ROOT, capture_output=True, text=True
    )
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "mutants.txt")
    args = parser.parse_args()
    lines, caught = [], 0
    with tempfile.TemporaryDirectory() as scratch:
        for number, (module, old, new) in enumerate(FAULTS, 1):
            copy = Path(scratch) / f"copy{number}"
            shutil.copytree(ROOT / "src", copy / "src")
            target = copy / "src" / "jetassign" / module
            text = target.read_text()
            assert text.count(old) == 1, f"{module}: {old!r} found {text.count(old)}"
            target.write_text(text.replace(old, new))
            failed = run_tests(copy, TESTS[module]) != 0
            caught += failed
            status = "caught" if failed else "SURVIVED"
            lines.append(f"{number:2d} {module}: {old!r} -> {new!r}: {status}")
            print(lines[-1], flush=True)
            shutil.rmtree(copy)
    lines.append(f"{caught} of {len(FAULTS)} caught")
    print(lines[-1])
    args.out.write_text("\n".join(lines) + "\n")
    return 0 if caught == len(FAULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
