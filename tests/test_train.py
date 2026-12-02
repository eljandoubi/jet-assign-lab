import math

import numpy as np
import pytest
import torch
from torch import nn

from jetassign.assign import assignment_table, truth_index
from jetassign.data import Labelled, fit_normaliser
from jetassign.model import AssignmentModel, JetEncoder, MaskedJetModel
from jetassign.train import (
    AssignmentData,
    build_model,
    fit_assignment,
    hide_one_jet,
    learning_rate_factor,
    make_data,
    masked_eval,
    masked_loss,
    mean_loss,
    pretrain,
)
from synthetic import synthetic_events


class Fixed(nn.Module):
    """A stand-in model that returns a stored tensor whatever it is given."""

    def __init__(self, output):
        super().__init__()
        self.output = output

    def forward(self, *inputs):
        return self.output


class Echo(nn.Module):
    """A stand-in assignment model whose scores are its first input."""

    def forward(self, x, *rest):
        return x


def test_learning_rate_warms_up_then_decays_to_a_tenth():
    assert learning_rate_factor(0, 100, 5) == pytest.approx(0.2)
    assert learning_rate_factor(4, 100, 5) == pytest.approx(1.0)
    assert learning_rate_factor(5, 100, 5) == pytest.approx(1.0)
    assert learning_rate_factor(55, 105, 5) == pytest.approx(0.55)
    assert learning_rate_factor(100, 100, 5) == pytest.approx(0.1)


def test_one_real_jet_is_hidden_per_event_and_each_real_jet_is_hidden_in_turn():
    pad = torch.zeros(3000, 8, dtype=torch.bool)
    pad[:1500, 5:] = True
    hidden = hide_one_jet(pad, torch.Generator().manual_seed(0))
    assert hidden.sum(dim=1).tolist() == [1] * 3000
    assert not (hidden & pad).any()
    five = hidden[:1500, :5].float().mean(dim=0)
    eight = hidden[1500:].float().mean(dim=0)
    assert torch.all((five > 0.16) & (five < 0.24))
    assert torch.all((eight > 0.10) & (eight < 0.15))


def test_the_hidden_jet_is_fixed_by_the_generator_seed():
    pad = torch.zeros(50, 6, dtype=torch.bool)
    first = hide_one_jet(pad, torch.Generator().manual_seed(3))
    again = hide_one_jet(pad, torch.Generator().manual_seed(3))
    other = hide_one_jet(pad, torch.Generator().manual_seed(4))
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


def test_the_masked_model_refuses_other_than_one_hidden_jet_per_event():
    model = MaskedJetModel(JetEncoder(d_model=16, layers=1, heads=2, ff=32))
    x, pad = torch.zeros(1, 4, 6), torch.zeros(1, 4, dtype=torch.bool)
    for flags in ([True, True, False, False], [False] * 4):
        with pytest.raises(ValueError, match="exactly one"):
            model(x, pad, torch.tensor([flags]))
    one = torch.tensor([[False, False, True, False]])
    assert model(x, pad, one).shape == (1, 4, 6)


def test_the_prediction_never_sees_the_features_of_the_hidden_jet():
    torch.manual_seed(0)
    model = MaskedJetModel(JetEncoder(d_model=16, layers=2, heads=2, ff=32)).eval()
    x = torch.randn(4, 5, 6)
    pad = torch.zeros(4, 5, dtype=torch.bool)
    hidden = hide_one_jet(pad, torch.Generator().manual_seed(1))
    hidden_changed = x.clone()
    hidden_changed[hidden] += 5.0
    visible_changed = x.clone()
    visible_changed[~hidden] += 5.0
    base = model(x, pad, hidden)
    assert torch.allclose(base, model(hidden_changed, pad, hidden), atol=1e-6)
    assert not torch.allclose(base, model(visible_changed, pad, hidden), atol=1e-3)


def test_masked_loss_averages_the_squared_error_over_the_hidden_jets_only():
    x = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[0.0, 0.0], [2.0, 2.0], [9.0, 9.0]],
        ]
    )
    pad = torch.tensor([[False, False, False], [False, False, True]])
    hidden = torch.tensor([[False, True, False], [True, False, False]])
    output = torch.tensor(
        [
            [[10.0, 10.0], [4.0, 7.0], [10.0, 10.0]],
            [[2.0, 2.0], [10.0, 10.0], [10.0, 10.0]],
        ]
    )
    # the hidden jets are off by (1, 3) and (2, 2): mean errors 5 and 4
    assert masked_loss(Fixed(output), x, pad, hidden).item() == pytest.approx(4.5)


def test_masked_eval_compares_the_model_with_the_zero_vector_and_the_visible_mean():
    x = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [0.0, 0.0]]] * 40)
    pad = torch.zeros(40, 4, dtype=torch.bool)
    pad[:, 3] = True
    output = torch.full_like(x, 2.0)
    hidden = hide_one_jet(pad, torch.Generator().manual_seed(0))
    counts = {t: int((x[hidden][:, 0] == t).sum()) for t in (1.0, 3.0, 5.0)}
    assert sum(counts.values()) == 40 and min(counts.values()) > 0
    # hidden first feature t gives these mean squared errors over the two features:
    # model (2 - t)^2 and 4, zero t^2 and 0, visible mean ((9 - t) / 2 - t)^2 and 0
    model = {1.0: (1 + 4) / 2, 3.0: (1 + 4) / 2, 5.0: (9 + 4) / 2}
    zero = {1.0: 1 / 2, 3.0: 9 / 2, 5.0: 25 / 2}
    mean = {1.0: 9 / 2, 3.0: 0.0, 5.0: 9 / 2}
    found = masked_eval(Fixed(output), x, pad, seed=0)
    assert found["hidden_jets"] == 40
    assert found["model"] == pytest.approx(
        sum(counts[t] * model[t] for t in counts) / 40
    )
    assert found["constant_mean"] == pytest.approx(
        sum(counts[t] * zero[t] for t in counts) / 40
    )
    assert found["visible_mean"] == pytest.approx(
        sum(counts[t] * mean[t] for t in counts) / 40
    )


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


def test_masked_pretraining_learns_to_negate_the_other_jet():
    generator = torch.Generator().manual_seed(2)
    half = torch.randn(512, 1, 6, generator=generator)
    x = torch.cat([half, -half], dim=1)
    pad = torch.zeros(512, 2, dtype=torch.bool)
    torch.manual_seed(0)
    encoder = JetEncoder(d_model=16, layers=1, heads=2, ff=32)
    model, _ = pretrain(encoder, x, pad, 400, 64, 3e-3, seed=0)
    result = masked_eval(model, x, pad)
    assert result["visible_mean"] > 3.0
    assert result["model"] < 0.3 * result["constant_mean"]


def test_build_model_loads_the_encoder_and_keeps_the_seeded_head():
    table = assignment_table(4)
    torch.manual_seed(99)
    donor = JetEncoder().state_dict()
    plain = build_model(table, seed=5)
    loaded = build_model(table, seed=5, encoder_state=donor)
    for name, value in loaded.encoder.state_dict().items():
        assert torch.equal(value, donor[name])
    assert not torch.equal(plain.encoder.embed.weight, loaded.encoder.embed.weight)
    for name, value in plain.head.state_dict().items():
        assert torch.equal(value, loaded.head.state_dict()[name])
    again = build_model(table, seed=5)
    assert torch.equal(plain.encoder.embed.weight, again.encoder.embed.weight)
    other = build_model(table, seed=6)
    assert not torch.equal(plain.encoder.embed.weight, other.encoder.embed.weight)


def test_mean_loss_is_the_mean_cross_entropy_whatever_the_batch_size():
    log = math.log
    scores = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [log(2), 0.0, 0.0],
            [0.0, log(3), 0.0],
            [0.0, 0.0, 0.0],
            [log(4), 0.0, 0.0],
        ]
    )
    truth = torch.tensor([0, 0, 1, 2, 2])
    pad = torch.zeros(5, 3, dtype=torch.bool)
    data = AssignmentData(scores, pad, torch.zeros(5, 1), torch.full((5,), 3), truth)
    # the five losses are log 3, log 2, log(5 / 3), log 3 and log 6
    expected = log(3 * 2 * (5 / 3) * 3 * 6) / 5
    for batch_size in (1, 2, 5):
        assert mean_loss(Echo(), data, batch_size) == pytest.approx(expected, rel=1e-5)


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
