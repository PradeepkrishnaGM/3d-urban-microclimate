import copy
import os
import subprocess
import sys

import pytest
import torch

from fno_from_scratch import UrbanMicroclimateFNO3d
from mock_data_generator import generate_mock_microclimate_data
from model import FNO3D_Microclimate
from paths import ROOT, load_config
from predict import run_inference
from train import RelativeL2Loss, train


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(processed_dir=str(tmp_path / "data"), num_workers=0, batch_size=2, load_size=1)
    cfg["model"].update(modes=4, width=8)
    cfg["training"].update(epochs=1, device="cpu")
    torch.manual_seed(0)
    generate_mock_microclimate_data(5, cfg["data"]["processed_dir"])
    return cfg


def test_paths_do_not_depend_on_current_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_config()["data"]["processed_dir"] == str(ROOT / "data" / "processed")


def test_default_model_keeps_256_hidden_channels():
    model = FNO3D_Microclimate(load_config())
    assert model.fno.lifting_channels == 256
    assert model.fno.projection_channels == 256


@pytest.mark.parametrize("size", [(16, 16, 16), (24, 16, 20)])
def test_model_output_shape(config, size):
    assert FNO3D_Microclimate(config)(torch.rand(2, 4, *size)).shape == (2, 3, *size)


def test_from_scratch_model_output_shape():
    model = UrbanMicroclimateFNO3d(modes1=4, modes2=4, modes3=4, width=4)
    assert model(torch.rand(1, 12, 12, 12, 1)).shape == (1, 12, 12, 12, 3)


def test_relative_loss_known_values():
    loss, target = RelativeL2Loss(), torch.ones(2, 3, 4, 4, 4)
    building = torch.zeros(2, 1, 4, 4, 4)
    assert loss(target, target, building).item() == 0
    assert loss(torch.zeros_like(target), target, building).item() == pytest.approx(1)
    # An error inside a building does not count.
    building[:, :, 0] = 1
    wrong = target.clone()
    wrong[:, :, 0] = 99
    assert loss(wrong, target, building).item() == 0


@pytest.mark.slow
def test_train_predict_and_determinism(config, tmp_path):
    weights = [tmp_path / "w1" / "a.pth", tmp_path / "w2" / "a.pth"]
    losses = []
    for path in weights:
        torch.manual_seed(0)
        losses.append(train(config, path, mock=True))
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)

    sample = os.path.join(config["data"]["processed_dir"], "mock_sample_000.pt")
    out = tmp_path / "out.pt"
    prediction = run_inference(sample, weights[0], out, config)
    assert prediction.shape == (1, 3, 16, 16, 16)
    assert torch.isfinite(prediction).all()
    assert torch.equal(torch.load(out), prediction)

    # A plain tensor file must give the same answer as a dictionary file.
    plain = tmp_path / "plain.pt"
    torch.save(torch.load(sample)["x"], plain)
    assert torch.equal(run_inference(plain, weights[0], tmp_path / "o2.pt", config), prediction)


@pytest.mark.slow
def test_view_saves_picture(config, tmp_path):
    sample = os.path.join(config["data"]["processed_dir"], "mock_sample_000.pt")
    prediction, picture = tmp_path / "p.pt", tmp_path / "view.png"
    torch.save(torch.load(sample)["y"].unsqueeze(0), prediction)
    subprocess.run([sys.executable, str(ROOT / "src" / "visualise.py"), sample,
                    "--prediction", str(prediction), "--screenshot", str(picture)],
                   check=True, cwd=tmp_path)
    assert picture.stat().st_size > 5000
