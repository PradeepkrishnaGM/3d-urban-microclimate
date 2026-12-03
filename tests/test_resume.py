import copy

import pytest
import torch

import train as training
from mock_data_generator import generate_mock_microclimate_data
from paths import load_config


@pytest.mark.slow
def test_continued_run_matches_uninterrupted_run(tmp_path, monkeypatch):
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(processed_dir=str(tmp_path / "data"), num_workers=0, batch_size=2, load_size=1)
    cfg["model"].update(modes=4, width=8)
    cfg["training"].update(epochs=4, device="cpu")
    generate_mock_microclimate_data(5, cfg["data"]["processed_dir"])
    whole, cut = tmp_path / "whole" / "w.pth", tmp_path / "cut" / "w.pth"

    torch.manual_seed(0)
    whole_best = training.train(cfg, whole, mock=True)

    original = training.save_checkpoint

    def save_then_stop(path, state):
        original(path, state)
        if state["epoch"] == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(training, "save_checkpoint", save_then_stop)
    torch.manual_seed(0)
    with pytest.raises(KeyboardInterrupt):
        training.train(cfg, cut, mock=True)
    monkeypatch.setattr(training, "save_checkpoint", original)

    cut.unlink()  # the best model must come back from the save point
    torch.manual_seed(99)
    assert training.train(cfg, cut, mock=True, resume=True) == pytest.approx(whole_best, rel=1e-5)
    a, b = (torch.load(p.parent / "last.pt", weights_only=True) for p in (whole, cut))
    assert a["epoch"] == b["epoch"] == 4 and len(b["history"]) == 4
    for name in a["model"]:
        assert torch.allclose(a["model"][name], b["model"][name], atol=1e-5), name
    for name in a["best_weights"]:
        assert torch.allclose(a["best_weights"][name], torch.load(cut)[name], atol=1e-5), name
