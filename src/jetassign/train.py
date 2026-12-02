"""Training loops for masked pretraining and for the assignment model."""

import copy
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from jetassign.assign import AssignmentTable
from jetassign.data import Labelled, Normaliser, model_inputs
from jetassign.model import AssignmentModel, JetEncoder, MaskedJetModel
from jetassign.physics import pair_inputs, pair_kinematics


@dataclass
class AssignmentData:
    """Tensors of labelled events: features, padding, pair features, jets, truth."""

    x: torch.Tensor
    pad: torch.Tensor
    pair: torch.Tensor
    n_jets: torch.Tensor
    truth: torch.Tensor

    def __len__(self) -> int:
        return len(self.truth)

    def take(self, index) -> "AssignmentData":
        index = torch.as_tensor(index)
        return AssignmentData(
            self.x[index],
            self.pad[index],
            self.pair[index],
            self.n_jets[index],
            self.truth[index],
        )


def make_data(labelled: Labelled, table: AssignmentTable, normaliser: Normaliser):
    x, pad = model_inputs(labelled.jets, labelled.n_jets, normaliser, table.n_max)
    mass, pt, dr = pair_kinematics(labelled.jets, table.pairs)
    return AssignmentData(
        torch.from_numpy(x),
        torch.from_numpy(pad),
        torch.from_numpy(pair_inputs(mass, pt, dr)),
        torch.from_numpy(labelled.n_jets.astype(np.int64)),
        torch.from_numpy(labelled.truth.astype(np.int64)),
    )


def build_model(table: AssignmentTable, seed: int, encoder_state=None):
    """A fresh assignment model, optionally with a pretrained encoder."""
    torch.manual_seed(seed)
    model = AssignmentModel(table)
    if encoder_state is not None:
        model.encoder.load_state_dict(encoder_state)
    return model


def assignment_loss(model, data: AssignmentData) -> torch.Tensor:
    """Cross-entropy of the true assignment over the legal assignments."""
    scores = model(data.x, data.pad, data.pair, data.n_jets)
    return F.cross_entropy(scores, data.truth)


@torch.no_grad()
def predict_scores(model, data: AssignmentData, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(data), batch_size):
        part = data.take(torch.arange(start, min(start + batch_size, len(data))))
        parts.append(model(part.x, part.pad, part.pair, part.n_jets).numpy())
    return np.concatenate(parts)


@torch.no_grad()
def mean_loss(model, data: AssignmentData, batch_size: int = 1024) -> float:
    model.eval()
    total = 0.0
    for start in range(0, len(data), batch_size):
        part = data.take(torch.arange(start, min(start + batch_size, len(data))))
        scores = model(part.x, part.pad, part.pair, part.n_jets)
        total += F.cross_entropy(scores, part.truth, reduction="sum").item()
    return total / len(data)


def learning_rate_factor(step: int, steps: int, warmup: int) -> float:
    """Linear warmup, then cosine decay to a tenth of the peak rate."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


@dataclass
class FitResult:
    best_step: int
    best_loss: float
    history: list
    seconds: float
    load_average: float


def fit_assignment(
    model, train, valid, steps, batch_size, lr, eval_every, seed, weight_decay=0.01
) -> FitResult:
    """Train with early stopping: keep the state with the lowest validation loss."""
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = max(1, steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: learning_rate_factor(s, steps, warmup)
    )
    size = len(train)
    batch_size = min(batch_size, size)
    order, cursor = rng.permutation(size), 0
    best_state, best_loss, best_step, history = None, math.inf, 0, []
    started = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        if cursor + batch_size > size:
            order, cursor = rng.permutation(size), 0
        batch = train.take(order[cursor : cursor + batch_size])
        cursor += batch_size
        loss = assignment_loss(model, batch)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        scheduler.step()
        if step % eval_every == 0 or step == steps:
            valid_loss = mean_loss(model, valid)
            model.train()
            history.append((step, float(loss.item()), valid_loss))
            if valid_loss < best_loss:
                best_loss, best_step = valid_loss, step
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    seconds = time.perf_counter() - started
    return FitResult(best_step, best_loss, history, seconds, os.getloadavg()[0])


def hide_one_jet(pad: torch.Tensor, generator) -> torch.Tensor:
    """Flag one real jet per event, drawn uniformly among the real jets."""
    draw = torch.rand(pad.shape, generator=generator).masked_fill(pad, 2.0)
    hidden = torch.zeros_like(pad)
    hidden[torch.arange(len(pad)), draw.argmin(dim=1)] = True
    return hidden


def masked_loss(model: MaskedJetModel, x, pad, hidden) -> torch.Tensor:
    """Mean squared error, in normalised units, over the hidden jets."""
    error = ((model(x, pad, hidden) - x) ** 2).mean(dim=-1)
    return error[hidden].mean()


def pretrain(encoder: JetEncoder, x, pad, steps, batch_size, lr, seed, log_every=250):
    """Masked-jet regression on an unlabelled corpus; returns the model and its log."""
    torch.manual_seed(seed)
    model = MaskedJetModel(encoder)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: learning_rate_factor(s, steps, warmup)
    )
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    log, running = [], []
    started = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        index = torch.from_numpy(rng.integers(0, len(x), batch_size))
        hidden = hide_one_jet(pad[index], generator)
        loss = masked_loss(model, x[index], pad[index], hidden)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        scheduler.step()
        running.append(loss.item())
        if step % log_every == 0 or step == steps:
            log.append(
                {
                    "step": step,
                    "loss": float(np.mean(running)),
                    "seconds": time.perf_counter() - started,
                    "load_average": os.getloadavg()[0],
                }
            )
            running = []
    return model, log


def fitted_constant(x, pad) -> torch.Tensor:
    """Constant with the least masked loss: the mean over events of the mean jet."""
    real = ~pad
    per_event = (x * real[..., None]).sum(dim=1) / real.sum(dim=1, keepdim=True)
    return per_event.mean(dim=0, dtype=torch.float64).float()


@torch.no_grad()
def masked_eval(
    model: MaskedJetModel, x, pad, constant, seed=0, batch_size=2048
) -> dict:
    """Masked loss on fixed masks, against three constant guesses of the hidden jet."""
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    learned = zero = fitted = visible_mean = count = 0.0
    for start in range(0, len(x), batch_size):
        xb, pb = x[start : start + batch_size], pad[start : start + batch_size]
        hidden = hide_one_jet(pb, generator)
        target = xb[hidden]
        predicted = model(xb, pb, hidden)[hidden]
        visible = ~(hidden | pb)
        total = (xb * visible[..., None]).sum(dim=1)
        average = total / visible.sum(dim=1, keepdim=True)
        learned += ((predicted - target) ** 2).mean(dim=-1).sum().item()
        zero += (target**2).mean(dim=-1).sum().item()
        fitted += ((constant - target) ** 2).mean(dim=-1).sum().item()
        visible_mean += ((average - target) ** 2).mean(dim=-1).sum().item()
        count += len(target)
    return {
        "model": learned / count,
        "zero_vector": zero / count,
        "fitted_constant": fitted / count,
        "visible_mean": visible_mean / count,
        "hidden_jets": int(count),
    }
