import torch

from data_loader import UrbanMicroclimateDataset, mirror, sample_files, wind_scaling
from model import FNO3D_Microclimate
from paths import load_config


def test_mirror_moves_buildings_with_wind_and_undoes_itself():
    x, y = torch.rand(4, 3, 5, 2), torch.rand(3, 3, 5, 2)
    mx, my = mirror(x, y)
    assert torch.equal(mx[:3], x[:3])              # positions stay
    assert torch.equal(mx[3, :, 0], x[3, :, -1])   # buildings flip across the wind
    assert torch.equal(my[0, :, 0], y[0, :, -1])   # forward wind moves with them
    assert torch.equal(my[1, :, 0], -y[1, :, -1])  # sideways wind also changes sign
    bx, by = mirror(mx, my)
    assert torch.equal(bx, x) and torch.equal(by, y)


def test_dataset_doubles_only_when_asked(tmp_path):
    torch.save({"x": torch.rand(4, 2, 2, 2), "y": torch.rand(3, 2, 2, 2)}, tmp_path / "a.pt")
    assert len(UrbanMicroclimateDataset([tmp_path / "a.pt"])) == 1
    assert len(UrbanMicroclimateDataset([tmp_path / "a.pt"], add_mirrored=True)) == 2


def test_scaling_uses_air_only(tmp_path):
    x, y = torch.zeros(4, 2, 2, 2), torch.ones(3, 2, 2, 2) * 4
    x[3, 0] = 1
    y[:, 0] = 100
    y[:, 1, 0] = 2
    torch.save({"x": x, "y": y}, tmp_path / "a.pt")
    mean, std = wind_scaling([tmp_path / "a.pt"])
    assert torch.allclose(mean, torch.full((3,), 3.0)) and torch.allclose(std, torch.ones(3))


def test_no_wind_in_buildings_and_scaling_is_saved():
    cfg = load_config()
    cfg["model"].update(modes=4, width=8)
    model = FNO3D_Microclimate(cfg)
    model.set_scaling(torch.ones(3), torch.full((3,), 2.0))
    x = torch.rand(1, 4, 8, 8, 8)
    x[:, 3] = (x[:, 3] > 0.5).float()
    assert (model(x)[:, :, x[0, 3] == 1] == 0).all()
    assert {"y_mean", "y_std"} <= set(model.state_dict())


def test_training_files_never_include_test_areas():
    cfg = load_config()
    used = {p.stem for files in sample_files(cfg) for p in files}
    assert not used & set(cfg["split"]["test"] + cfg["split"]["excluded"])
