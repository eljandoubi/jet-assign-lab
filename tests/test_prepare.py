import json
import shutil
import sys

import pytest

from jetassign.study import prepared_n_max
from load_script import load_script
from test_data import write_tiny_file

prepare = load_script("prepare")
pretrain = load_script("pretrain")
btag_slots = load_script("btag_slots")


def run(monkeypatch, module, *arguments):
    monkeypatch.setattr(sys, "argv", [module.__name__, *arguments])
    module.main()


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    """The six files of the study, all the same four-event file, prepared."""
    write_tiny_file(tmp_path / "tiny.h5")
    data = tmp_path / "data"
    data.mkdir()
    for name in prepare.FILES.values():
        shutil.copy(tmp_path / "tiny.h5", data / name)
    where = ["--out", str(tmp_path / "npz"), "--results", str(tmp_path / "results")]
    run(monkeypatch, prepare, "--data", str(data), *where, "--limit", "4")
    return tmp_path


def test_prepare_stores_the_candidate_width_it_chose(prepared):
    summary = json.loads((prepared / "results" / "data_summary.json").read_text())
    # one matched event has a target in pt slot 5, so six jets are the smallest set
    assert summary["n_max"] == 6
    assert prepared_n_max(prepared / "npz") == 6


def test_pretraining_uses_the_stored_width_and_refuses_another(prepared, monkeypatch):
    folder = ["--npz", str(prepared / "npz"), "--ckpt", str(prepared / "ckpt")]
    folder += ["--results", str(prepared / "results")]
    with pytest.raises(ValueError, match="conflicts"):
        run(monkeypatch, pretrain, *folder, "--n-max", "8")
    run(monkeypatch, pretrain, *folder, "--steps", "2", "--batch", "2")
    record = json.loads((prepared / "results" / "pretrain.json").read_text())
    assert record["n_max"] == 6
    assert len(record["fitted_constant"]) == 6
    assert set(record["masked_loss"]["hhh_test"]) >= {
        "model",
        "untrained",
        "zero_vector",
        "fitted_constant",
        "visible_mean",
    }


def test_the_slot_table_uses_the_stored_width_and_refuses_another(
    prepared, monkeypatch
):
    folder = ["--npz", str(prepared / "npz"), "--results", str(prepared / "results")]
    with pytest.raises(ValueError, match="conflicts"):
        run(monkeypatch, btag_slots, *folder, "--n-max", "8")
    run(monkeypatch, btag_slots, *folder)
    record = json.loads((prepared / "results" / "btag_slots.json").read_text())
    assert len(record["btag_rate"]) == 6
