import importlib.util
from pathlib import Path

import pytest
import torch

from fv.config import ROOT, load_config, resolve
from fv.device import select_device


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_hw(monkeypatch, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    "cuda,mps,pref,expected",
    [
        (True, True, "auto", "cuda"),
        (False, True, "auto", "mps"),
        (False, False, "auto", "cpu"),
        (False, True, "cpu", "cpu"),
        (False, False, "cuda", "cpu"),  # requested but unavailable -> fallback
    ],
)
def test_select_device(monkeypatch, cuda, mps, pref, expected):
    _fake_hw(monkeypatch, cuda, mps)
    assert select_device(pref) == expected


def test_select_device_rejects_unknown():
    with pytest.raises(ValueError):
        select_device("tpu")


def test_config_loads_and_merges(tmp_path: Path):
    cfg = load_config()
    assert cfg["models"]["player"]["classes"] == {"ball": 0, "goalkeeper": 1, "player": 2,
                                                  "referee": 3}
    override = tmp_path / "o.yaml"
    override.write_text("inference:\n  conf: 0.5\n")
    merged = load_config(override)
    assert merged["inference"]["conf"] == 0.5
    assert merged["inference"]["nms_iou"] == cfg["inference"]["nms_iou"]


def test_resolve_is_repo_relative():
    assert resolve("data/x.mp4") == ROOT / "data" / "x.mp4"


def test_longest_shots_orders_by_length():
    fs = _load_script("find_shots")
    assert fs.longest_shots([10.0, 12.0, 30.0], 35.0, 2) == [(12.0, 30.0), (0.0, 10.0)]
