import numpy as np
import pytest
import torch

from jetassign.assign import assignment_table, truth_index
from jetassign.data import Labelled, fit_normaliser
from jetassign.model import AssignmentModel, JetEncoder
from jetassign.train import (
    fit_assignment,
    hide_jets,
    learning_rate_factor,
    make_data,
    masked_eval,
    mean_loss,
    pretrain,
)
from synthetic import synthetic_events


def test_learning_rate_warms_up_then_decays_to_a_tenth():
    assert learning_rate_factor(0, 100, 5) == pytest.approx(0.2)
    assert learning_rate_factor(4, 100, 5) == pytest.approx(1.0)
    assert learning_rate_factor(5, 100, 5) == pytest.approx(1.0)
    assert learning_rate_factor(55, 105, 5) == pytest.approx(0.55)
    assert learning_rate_factor(100, 100, 5) == pytest.approx(0.1)


def test_hidden_jets_are_real_at_least_one_per_event_and_about_a_quarter():
    pad = torch.zeros(2000, 8, dtype=torch.bool)
    pad[:1000, 5:] = True
    hidden = hide_jets(pad, torch.Generator().manual_seed(0))
    assert not (hidden & pad).any()
    assert hidden.any(dim=1).all()
    assert 0.22 < hidden[1000:].float().mean().item() < 0.30


def test_fit_learns_a_clean_signal_and_restores_the_best_state():
    table = assignment_table(4)
    rng = np.random.default_rng(0)

    def labelled(n):
        jets, targets = synthetic_events(rng, n)
        return Labelled(jets, np.full(n, 4), truth_index(table, targets))

    train, valid = labelled(400), labelled(100)
    normaliser = fit_normaliser(train.jets, train.n_jets)
    train_data = make_data(train, table, normaliser)
    valid_data = make_data(valid, table, normaliser)
    torch.manual_seed(0)
    model = AssignmentModel(table, d_model=16, layers=1, heads=2, ff=32)
    result = fit_assignment(model, train_data, valid_data, 150, 64, 3e-3, 25, seed=0)
    assert result.best_loss < 0.5 * np.log(3)
    assert mean_loss(model, valid_data) == pytest.approx(result.best_loss, abs=1e-5)
    assert [h[0] for h in result.history] == [25, 50, 75, 100, 125, 150]


def test_masked_pretraining_recovers_features_shared_by_all_jets():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(512, 1, 6, generator=generator).repeat(1, 6, 1)
    pad = torch.zeros(512, 6, dtype=torch.bool)
    torch.manual_seed(0)
    encoder = JetEncoder(d_model=16, layers=1, heads=2, ff=32)
    model, log = pretrain(encoder, x, pad, 300, 64, 3e-3, seed=0, log_every=100)
    assert [row["step"] for row in log] == [100, 200, 300]
    result = masked_eval(model, x, pad)
    assert result["constant_mean"] > 0.8
    assert result["model"] < 0.5 * result["constant_mean"]
