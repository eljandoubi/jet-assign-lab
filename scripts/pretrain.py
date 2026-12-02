"""Masked-jet pretraining on HHH and QCD training events, without labels."""

import argparse
import json
from pathlib import Path

import torch

from jetassign.data import load_events, load_normaliser, model_inputs
from jetassign.model import JetEncoder, MaskedJetModel, count_parameters
from jetassign.train import masked_eval, pretrain

CORPORA = {
    "main": ("hhh_train", "qcd_train"),
    "plus-hh": ("hhh_train", "qcd_train", "hh_outside"),
}
SANITY = ("hhh_test", "qcd_test")


def tensors(path: Path, normaliser, n_max: int):
    events = load_events(path)
    x, pad = model_inputs(events.jets, events.n_jets, normaliser, n_max)
    return torch.from_numpy(x), torch.from_numpy(pad)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, default=Path("data/npz"))
    parser.add_argument("--ckpt", type=Path, default=Path("data/ckpt"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--variant", choices=sorted(CORPORA), default="main")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-max", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.ckpt.mkdir(parents=True, exist_ok=True)

    normaliser = load_normaliser(args.npz / "normaliser.npz")
    names = CORPORA[args.variant]
    parts = [tensors(args.npz / f"{n}.npz", normaliser, args.n_max) for n in names]
    x = torch.cat([part[0] for part in parts])
    pad = torch.cat([part[1] for part in parts])

    torch.manual_seed(args.seed)
    encoder = JetEncoder()
    model, log = pretrain(encoder, x, pad, args.steps, args.batch, args.lr, args.seed)
    torch.save(encoder.state_dict(), args.ckpt / f"encoder_{args.variant}.pt")

    torch.manual_seed(args.seed + 1)
    untrained = MaskedJetModel(JetEncoder())
    sanity = {}
    for name in SANITY:
        xs, ps = tensors(args.npz / f"{name}.npz", normaliser, args.n_max)
        sanity[name] = {
            **masked_eval(model, xs, ps),
            "untrained": masked_eval(untrained, xs, ps)["model"],
        }
    record = {
        "variant": args.variant,
        "corpus": list(names),
        "events": len(x),
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "seed": args.seed,
        "threads": args.threads,
        "encoder_parameters": count_parameters(encoder),
        "masked_loss": sanity,
        "log": log,
    }
    target = args.results / f"pretrain_{args.variant}.json"
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
