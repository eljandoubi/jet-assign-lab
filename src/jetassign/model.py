"""Set transformer over jets, pair head and masked-jet head."""

import torch
from torch import nn

from jetassign.assign import AssignmentTable
from jetassign.data import N_FEATURES


class JetEncoder(nn.Module):
    """Permutation-equivariant transformer over jet tokens with a padding mask."""

    def __init__(self, d_model=64, layers=3, heads=4, ff=128, n_features=N_FEATURES):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Linear(n_features, d_model)
        self.mask_token = nn.Parameter(torch.randn(d_model) * 0.02)
        block = nn.TransformerEncoderLayer(
            d_model,
            heads,
            ff,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, pad, hidden=None):
        tokens = self.embed(x)
        if hidden is not None:
            tokens = torch.where(hidden[..., None], self.mask_token, tokens)
        return self.norm(self.blocks(tokens, src_key_padding_mask=pad))


class PairHead(nn.Module):
    """Logit of a jet pair from the sum and product of its tokens and pair features."""

    def __init__(self, d_model=64, n_pair_features=3, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model + n_pair_features, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tokens, pairs, pair_features):
        first, second = tokens[:, pairs[:, 0]], tokens[:, pairs[:, 1]]
        joint = torch.cat([first + second, first * second, pair_features], dim=-1)
        return self.net(joint).squeeze(-1)


class AssignmentModel(nn.Module):
    """Scores every legal assignment as the sum of the logits of its two pairs."""

    def __init__(self, table: AssignmentTable, d_model=64, layers=3, heads=4, ff=128):
        super().__init__()
        self.encoder = JetEncoder(d_model, layers, heads, ff)
        self.head = PairHead(d_model)
        self.register_buffer("pairs", torch.as_tensor(table.pairs))
        self.register_buffer("pair_ids", torch.as_tensor(table.pair_ids))
        self.register_buffer("farthest", torch.as_tensor(table.jets.max(axis=1)))

    def forward(self, x, pad, pair_features, n_jets):
        logits = self.head(self.encoder(x, pad), self.pairs, pair_features)
        scores = logits[:, self.pair_ids[:, 0]] + logits[:, self.pair_ids[:, 1]]
        legal = self.farthest[None, :] < n_jets[:, None]
        return scores.masked_fill(~legal, float("-inf"))


class MaskedJetModel(nn.Module):
    """Encoder plus a small head that regresses the features of the hidden jet."""

    def __init__(self, encoder: JetEncoder, n_features=N_FEATURES):
        super().__init__()
        self.encoder = encoder
        width = encoder.d_model
        self.head = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, n_features)
        )

    def forward(self, x, pad, hidden):
        if (hidden.sum(dim=1) != 1).any():
            raise ValueError("hide exactly one jet per event")
        return self.head(self.encoder(x, pad, hidden))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
