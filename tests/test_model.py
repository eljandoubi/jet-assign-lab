import numpy as np
import pytest
import torch

from jetassign.assign import assignment_table
from jetassign.data import Labelled, fit_normaliser
from jetassign.metrics import posterior
from jetassign.model import (
    AssignmentModel,
    JetEncoder,
    MaskedJetModel,
    count_parameters,
)
from jetassign.train import hide_one_jet, make_data, predict_scores

N_MAX = 6


def random_jets(rng, n_jets):
    jets = np.zeros((len(n_jets), N_MAX, 5), dtype=np.float32)
    for e, n in enumerate(n_jets):
        jets[e, :n, 0] = np.sort(rng.uniform(25, 200, n))[::-1]
        jets[e, :n, 1] = rng.uniform(-2.5, 2.5, n)
        jets[e, :n, 2] = rng.uniform(-np.pi, np.pi, n)
        jets[e, :n, 3] = rng.uniform(2, 15, n)
        jets[e, :n, 4] = rng.integers(0, 2, n)
    return jets


def small_model(table):
    torch.manual_seed(0)
    return AssignmentModel(table, d_model=16, layers=2, heads=2, ff=32)


def by_assignment(prob, table, ids):
    """Probability of each physical assignment, keyed by original jet ids."""
    found = {}
    for k, p in enumerate(prob):
        if p > 0:
            jets = ids[table.jets[k]].tolist()
            key = frozenset({frozenset(jets[:2]), frozenset(jets[2:])})
            found[key] = p
    return found


def test_posterior_does_not_depend_on_the_order_of_the_jets():
    table = assignment_table(N_MAX)
    rng = np.random.default_rng(1)
    n_jets = np.array([6, 6, 5, 4, 6])
    jets = random_jets(rng, n_jets)
    perms = [rng.permutation(n) for n in n_jets]
    shuffled = jets.copy()
    for e, (n, perm) in enumerate(zip(n_jets, perms, strict=True)):
        shuffled[e, :n] = jets[e, perm]
    normaliser = fit_normaliser(jets, n_jets)
    model = small_model(table)
    truth = np.zeros(len(n_jets), dtype=np.int64)
    labelled = Labelled(jets, n_jets, truth)
    before = predict_scores(model, make_data(labelled, table, normaliser))
    labelled = Labelled(shuffled, n_jets, truth)
    after = predict_scores(model, make_data(labelled, table, normaliser))
    p_before = posterior(before, np.isfinite(before))
    p_after = posterior(after, np.isfinite(after))
    for e, (n, perm) in enumerate(zip(n_jets, perms, strict=True)):
        ids = np.concatenate([perm, np.arange(n, N_MAX)])
        old = by_assignment(p_before[e], table, np.arange(N_MAX))
        new = by_assignment(p_after[e], table, ids)
        assert old.keys() == new.keys()
        for key in old:
            assert abs(old[key] - new[key]) < 1e-5


def test_the_content_of_padded_slots_does_not_change_the_scores():
    table = assignment_table(N_MAX)
    rng = np.random.default_rng(2)
    n_jets = np.array([6, 5, 4])
    jets = random_jets(rng, n_jets)
    normaliser = fit_normaliser(jets, n_jets)
    labelled = Labelled(jets, n_jets, np.zeros(3, dtype=np.int64))
    data = make_data(labelled, table, normaliser)
    model = small_model(table)
    base = predict_scores(model, data)
    data.x[data.pad] = 123.0
    changed = predict_scores(model, data)
    legal = np.isfinite(base)
    assert np.array_equal(legal, np.isfinite(changed))
    assert np.allclose(base[legal], changed[legal], atol=1e-5)


def test_illegal_assignments_get_minus_infinity():
    table = assignment_table(N_MAX)
    jets = random_jets(np.random.default_rng(3), np.array([4, 6]))
    normaliser = fit_normaliser(jets, np.array([4, 6]))
    labelled = Labelled(jets, np.array([4, 6]), np.zeros(2, dtype=np.int64))
    scores = predict_scores(small_model(table), make_data(labelled, table, normaliser))
    assert np.isfinite(scores).sum(axis=1).tolist() == [3, 45]


def test_the_default_model_is_far_below_a_million_parameters():
    model = AssignmentModel(assignment_table(8))
    assert count_parameters(model) < 200_000


def test_encoder_outputs_are_layer_normalised_over_the_width():
    torch.manual_seed(0)
    encoder = JetEncoder(d_model=16, layers=2, heads=2, ff=32).eval()
    out = encoder(torch.randn(3, 5, 6) * 4, torch.zeros(3, 5, dtype=torch.bool))
    assert out.mean(dim=-1).abs().max().item() < 1e-5
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.ones(3, 5), atol=1e-3)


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
