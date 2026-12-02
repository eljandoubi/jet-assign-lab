import sys

import numpy as np
import pytest
import torch

from jetassign.data import Events, fit_normaliser, save_events, save_normaliser
from jetassign.study import load_study, subset, write_prepared
from jetassign.train import FitResult, make_data
from jetassign.verdict import REGISTERED_SEEDS
from load_script import load_script
from synthetic import synthetic_events

finetune = load_script("finetune")


class RecordingFit:
    """A stand-in for fit_assignment that trains nothing and keeps what it is given."""

    def __init__(self):
        self.calls = []

    def __call__(self, model, train, valid, steps, batch, lr, every, seed):
        self.calls.append((train, valid, seed))
        return FitResult(1, 0.5, [], 0.0, 0.0)


def write_study(folder, n=2300):
    """Events with distinct pt: 2,000 validation events and a pool of 300 remain."""
    jets, targets = synthetic_events(np.random.default_rng(0), n)
    events = Events(jets, np.full(n, 4), np.arange(n), targets, np.ones(n, dtype=bool))
    save_events(folder / "hh_train.npz", events)
    save_normaliser(folder / "normaliser.npz", fit_normaliser(jets, events.n_jets))
    write_prepared(folder, 4)


def event_keys(data):
    """The standardised first jet of each event, which tells the events apart."""
    return {tuple(row) for row in data.x[:, 0, :].tolist()}


def run_plan(monkeypatch, folder, *arguments):
    fit = RecordingFit()
    monkeypatch.setattr(finetune, "fit_assignment", fit)
    argv = ["finetune.py", "--npz", str(folder), "--ckpt", str(folder / "ckpt")]
    argv += ["--results", str(folder / "results"), *arguments]
    monkeypatch.setattr(sys, "argv", argv)
    finetune.main()
    return fit.calls


def test_each_control_is_trained_on_the_three_registered_seeds():
    control = finetune.plans(("scratch", "pretrained"), {"scratch": 3e-4})["control"]
    names = [run.name for run in control]
    assert REGISTERED_SEEDS == (0, 1, 2)
    assert names == [
        f"scratch_n10000_s{seed}_{labels}"
        for labels in ("shuffled", "random")
        for seed in (0, 1, 2)
    ]
    assert {run.lr for run in control} == {3e-4}


def test_the_normaliser_plan_has_ten_scratch_seeds_at_100_and_1000_labels():
    names = [run.name for run in finetune.plans(("scratch",), {})["normaliser"]]
    assert names == [
        f"scratch_n{budget}_s{seed}_ownnorm"
        for budget in (100, 1000)
        for seed in range(10)
    ]


def test_validation_events_are_never_in_a_training_set(tmp_path, monkeypatch):
    write_study(tmp_path)
    arguments = ["--plan", "main", "--arms", "scratch", "--budgets", "100"]
    calls = run_plan(monkeypatch, tmp_path, *arguments)
    assert len(calls) == 10
    valid_keys = event_keys(calls[0][1])
    assert len(valid_keys) == 2000
    for train, valid, _ in calls:
        assert len(train) == 100
        assert torch.equal(valid.x, calls[0][1].x)
        assert not valid_keys & event_keys(train)


def pool_validation(folder):
    """The validation events standardised with the statistics of the whole pool."""
    study = load_study(folder)
    events = subset(study.labelled, study.valid_rows)
    return make_data(events, study.table, study.normaliser)


def test_the_main_plan_standardises_with_the_statistics_of_the_whole_pool(
    tmp_path, monkeypatch
):
    write_study(tmp_path)
    arguments = ["--plan", "main", "--arms", "scratch", "--budgets", "100"]
    calls = run_plan(monkeypatch, tmp_path, *arguments)
    # a hundred events of 2,300 do not have exactly the mean of all of them
    drift = [train.x[~train.pad].mean(dim=0)[0].abs().item() for train, _, _ in calls]
    assert min(drift) > 1e-5 and max(drift) > 1e-2
    assert torch.equal(calls[0][1].x, pool_validation(tmp_path).x)


def test_the_normaliser_plan_standardises_with_the_labelled_events_only(
    tmp_path, monkeypatch
):
    write_study(tmp_path)
    arguments = ["--plan", "normaliser", "--budgets", "100"]
    calls = run_plan(monkeypatch, tmp_path, *arguments)
    assert len(calls) == 10
    for train, _, _ in calls:
        means = train.x[~train.pad].mean(dim=0)
        stds = train.x[~train.pad].std(dim=0, unbiased=False)
        assert means[[0, 2, 3]].abs().max() < 1e-4
        assert stds[[0, 2, 3]].tolist() == pytest.approx([1.0] * 3, abs=1e-4)
    # the validation events are standardised with the statistics of the labelled ones
    drift = [valid.x[~valid.pad].mean(dim=0)[0].abs().item() for _, valid, _ in calls]
    assert max(drift) > 1e-2
    other = pool_validation(tmp_path).x
    assert not any(torch.allclose(valid.x, other, atol=1e-3) for _, valid, _ in calls)
