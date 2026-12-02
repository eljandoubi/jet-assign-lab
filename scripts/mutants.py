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
    # faults found by the second independent review
    (
        "physics.py",
        "        mass,\n        pt,\n        dr,\n",
        "        pt,\n        mass,\n        dr,\n",
    ),
    ("verdict.py", "REGISTERED_SEEDS = (0, 1, 2)", "REGISTERED_SEEDS = (0, 1, 3)"),
    ("verdict.py", '"H2": 0.03', '"H2": 0.003'),
    (
        "scripts/ensemble.py",
        "mean_prob = total / len(member_scores)",
        "mean_prob = prob",
    ),
    (
        "scripts/finetune.py",
        "valid_events = subset(labelled, study.valid_rows)",
        "valid_events = subset(labelled, study.pool_rows[:2000])",
    ),
    # the tie-safe bins, the unrankable truth, the attainable chance, the fitted
    # constant, the stored width and the normaliser fitted on the labelled events
    (
        "metrics.py",
        'label = bin_of_position[np.searchsorted(ranked, ranked, side="left")]',
        "label = bin_of_position",
    ),
    (
        "metrics.py",
        "rankable = (truth >= 0) & legal[events, safe]",
        "rankable = truth >= 0",
    ),
    (
        "assign.py",
        "1.0 / legal_counts(n_jets, n_max), 0.0)",
        "1.0 / legal_counts(n_jets, n_max), 1.0)",
    ),
    (
        "train.py",
        "return per_event.mean(dim=0, dtype=torch.float64).float()",
        "return ((x * real[..., None]).sum(dim=(0, 1)) / real.sum()).float()",
    ),
    (
        "train.py",
        "fitted += ((constant - target) ** 2).mean(dim=-1).sum().item()",
        "fitted += ((target) ** 2).mean(dim=-1).sum().item()",
    ),
    (
        "study.py",
        "if requested is not None and requested != stored:",
        "if requested is None and requested != stored:",
    ),
    ("scripts/prepare.py", "write_prepared(args.out, n_max)", "pass"),
    (
        "scripts/finetune.py",
        "normaliser = labelled_normaliser(study, budget, run.seed)",
        "normaliser = study.normaliser",
    ),
    (
        "scripts/finetune.py",
        "valid_run = make_data(valid_events, table, normaliser)",
        "valid_run = valid",
    ),
    (
        "scripts/evaluate.py",
        'if record.get("normaliser") != "labelled":',
        'if record.get("normaliser") == "labelled":',
    ),
    (
        "scripts/evaluate.py",
        "exact = registered(shuffled)[:, 0]",
        "exact = shuffled[0][:, 0]",
    ),
    (
        "scripts/evaluate.py",
        '"attainable": interval(exact - attainable, n_boot),',
        '"attainable": interval(exact - chance, n_boot),',
    ),
]
TESTS = {
    "assign.py": ("tests/test_assign.py",),
    "physics.py": ("tests/test_physics.py",),
    "data.py": ("tests/test_data.py",),
    "metrics.py": ("tests/test_metrics.py",),
    "baselines.py": ("tests/test_baselines.py",),
    "splits.py": ("tests/test_splits.py",),
    "train.py": ("tests/test_train.py",),
    "model.py": ("tests/test_model.py",),
    "verdict.py": ("tests/test_verdict.py", "tests/test_evaluate.py"),
    "slots.py": ("tests/test_slots.py",),
    "study.py": ("tests/test_study.py", "tests/test_finetune.py"),
    "scripts/ensemble.py": ("tests/test_ensemble.py",),
    "scripts/evaluate.py": ("tests/test_evaluate.py",),
    "scripts/finetune.py": ("tests/test_finetune.py",),
    "scripts/prepare.py": ("tests/test_prepare.py",),
}
COPIED = ("src", "scripts", "tests", "docs")


def source_file(root: Path, name: str) -> Path:
    """A script when the name starts with scripts/, else a module of the package."""
    if name.startswith("scripts/"):
        return root / name
    return root / "src" / "jetassign" / name


def run_tests(source: Path, test_files) -> int:
    env = {**os.environ, "PYTHONPATH": str(source / "src")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    where = subprocess.run(
        [sys.executable, "-c", "import jetassign; print(jetassign.__file__)"],
        capture_output=True,
        text=True,
        env=env,
        cwd=source,
        check=True,
    ).stdout.strip()
    assert where.startswith(str(source)), f"tests would import {where}"
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"]
    result = subprocess.run(
        [*command, *test_files], env=env, cwd=source, capture_output=True, text=True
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
            for folder in COPIED:
                shutil.copytree(
                    ROOT / folder,
                    copy / folder,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
            target = source_file(copy, module)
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
