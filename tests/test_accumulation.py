import copy

import pytest
import torch

from mock_data_generator import generate_mock_microclimate_data
from paths import load_config
from train import train


@pytest.mark.slow
def test_loading_fewer_areas_gives_the_same_model(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(processed_dir=str(tmp_path / "data"), num_workers=0, batch_size=2)
    cfg["model"].update(modes=4, width=8)
    cfg["training"].update(epochs=2, device="cpu")
    torch.manual_seed(0)
    generate_mock_microclimate_data(4, cfg["data"]["processed_dir"])  # 3 for training, mirrored: 6
    saved = []
    for load in (2, 1):
        cfg["data"]["load_size"] = load
        torch.manual_seed(0)
        train(cfg, tmp_path / str(load) / "w.pth", mock=True)
        saved.append(torch.load(tmp_path / str(load) / "w.pth"))
    for name in saved[0]:
        assert torch.allclose(saved[0][name], saved[1][name], atol=1e-4), name


def test_load_size_must_divide_batch_size(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(processed_dir=str(tmp_path / "data"), num_workers=0, batch_size=4, load_size=3)
    cfg["model"].update(modes=4, width=8)
    generate_mock_microclimate_data(5, cfg["data"]["processed_dir"])
    with pytest.raises(ValueError):
        train(cfg, tmp_path / "w" / "w.pth", mock=True)
