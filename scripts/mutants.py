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
    ("metrics.py", "first.astype(int) + second", "first.astype(int) | second"),
    ("metrics.py", "masked = np.where(legal, scores, -np.inf)", "masked = scores"),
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
    # faults found by an independent review
    ("train.py", "model.encoder.load_state_dict(encoder_state)", "pass"),
    ("train.py", 'reduction="sum"', 'reduction="mean"'),
    ("train.py", "return error[hidden].mean()", "return error[~pad].mean()"),
    (
        "metrics.py",
        "posterior(scores, legal).max(axis=1)",
        "posterior(scores, np.ones_like(legal)).max(axis=1)",
    ),
    (
        "metrics.py",
        "truth_rank(prob, truth, legal)",
        "truth_rank(prob, truth, np.ones_like(legal))",
    ),
    (
        "baselines.py",
        "usable = real[:, table.pairs[:, 0]] & real[:, table.pairs[:, 1]]",
        "usable = np.ones_like(labels)",
    ),
    ("baselines.py", "keep = truth >= 0", "keep = truth >= -1"),
    ("data.py", "np.log1p(np.maximum(mass, 0.0)),", "np.maximum(mass, 0.0),"),
    ("physics.py", "np.log((pt + 1.0) / 101.0)", "((pt - 100.0) / 101.0)"),
    (
        "model.py",
        "return self.norm(self.blocks(tokens, src_key_padding_mask=pad))",
        "return self.blocks(tokens, src_key_padding_mask=pad)",
    ),
    # the masked pretraining, the tie rule, the seed bootstrap and the slot counts
    ("train.py", "draw.argmin(dim=1)", "draw.argmax(dim=1)"),
    ("train.py", "visible = ~(hidden | pb)", "visible = ~hidden"),
    (
        "train.py",
        "learned += ((predicted - target) ** 2).mean(dim=-1)",
        "learned += ((predicted - target) ** 2).sum(dim=-1)",
    ),
    (
        "model.py",
        "tokens = torch.where(hidden[..., None], self.mask_token, tokens)",
        "pass",
    ),
    (
        "model.py",
        "if (hidden.sum(dim=1) != 1).any():",
        "if (hidden.sum(dim=1) > 1).any():",
    ),
    (
        "metrics.py",
        "np.where(tied, assignment_hits(truth, table), 2).min(axis=1)",
        "np.where(tied, assignment_hits(truth, table), 0).max(axis=1)",
    ),
    (
        "metrics.py",
        "tied = scores == scores.max(axis=1, keepdims=True)",
        "tied = scores >= scores.max(axis=1, keepdims=True) - 1.0",
    ),
    (
        "metrics.py",
        "top_pairs(np.where(legal, scores, -np.inf), truth, table)",
        "top_pairs(scores, truth, table)",
    ),
    ("metrics.py", "np.where(legal, prob, 0.0).max(axis=1)", "prob.max(axis=1)"),
    (
        "baselines.py",
        "islice(stages, self.best_iter - 1, None)",
        "islice(stages, self.best_iter, None)",
    ),
    (
        "metrics.py",
        "per_seed[seed_rng.integers(0, n_seeds, n_seeds)].mean(axis=0)",
        "per_seed.mean(axis=0)",
    ),
    (
        "metrics.py",
        "student_t.ppf(0.5 + level / 2, n - 1)",
        "student_t.ppf(0.5 + level / 2, n)",
    ),
    ("slots.py", "others = real[inside] & ~member", "others = real[inside]"),
    ("slots.py", "btag[real[:, i], i].mean()", "btag[:, i].mean()"),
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
    "slots.py": "tests/test_slots.py",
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
