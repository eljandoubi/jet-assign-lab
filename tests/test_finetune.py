from jetassign.verdict import REGISTERED_SEEDS
from load_script import load_script

finetune = load_script("finetune")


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
