import copy

import pytest
import torch

from data_loader import UrbanMicroclimateDataset
from mock_data_generator import generate_mock_microclimate_data
from paths import load_config
from tiling import predict_area, random_crop, tile_starts
from train import train


def test_crop_keeps_buildings_and_wind_lined_up():
    x = torch.rand(4, 10, 12, 3)
    y = x[:3] * 2  # wind is tied to the inputs, so any shift would show
    for _ in range(20):
        cx, cy = random_crop(x, y, 5)
        assert cx.shape == (4, 5, 5, 3) and torch.equal(cy, cx[:3] * 2)


def test_crop_positions_vary_and_reach_every_edge():
    grid = torch.stack(torch.meshgrid(torch.arange(6.), torch.arange(6.), torch.arange(2.), indexing="ij"))
    x = torch.cat([grid, torch.zeros(1, 6, 6, 2)])
    torch.manual_seed(0)
    starts = {tuple(random_crop(x, x[:3], 4)[0][:2, 0, 0, 0].tolist()) for _ in range(300)}
    assert starts == {(i, j) for i in (0., 1., 2.) for j in (0., 1., 2.)}


def test_crop_larger_than_area_is_refused():
    with pytest.raises(ValueError):
        random_crop(torch.rand(4, 6, 6, 2), torch.rand(3, 6, 6, 2), 7)
    with pytest.raises(ValueError):
        predict_area(lambda t: t[:, :3], torch.rand(1, 4, 6, 6, 2), 7)


@pytest.mark.parametrize("length,size,overlap", [(100, 50, 0.25), (100, 64, 0.25), (100, 80, 0.5), (7, 7, 0.25), (10, 3, 0)])
def test_tiles_cover_everything(length, size, overlap):
    covered = {k for s in tile_starts(length, size, overlap) for k in range(s, s + size)}
    assert covered == set(range(length))


@pytest.mark.parametrize("size", [0, 5, 8, 12])
def test_blending_gives_back_a_local_prediction(size):
    x = torch.rand(2, 4, 12, 15, 3)
    assert torch.allclose(predict_area(lambda t: t[:, :3] * 2, x, size), x[:, :3] * 2, atol=1e-5)


def test_every_piece_has_the_training_size():
    seen = set()

    def model(t):
        seen.add(tuple(t.shape[2:]))
        return t[:, :3]

    predict_area(model, torch.rand(1, 4, 100, 100, 4), 64)
    assert seen == {(64, 64, 4)}


def test_dataset_counts_pieces(tmp_path):
    torch.save({"x": torch.rand(4, 8, 8, 2), "y": torch.rand(3, 8, 8, 2)}, tmp_path / "a.pt")
    data = UrbanMicroclimateDataset([tmp_path / "a.pt"], True, crop_size=4, crops_per_area=3)
    assert len(data) == 6 and all(data[k][0].shape == (4, 4, 4, 2) for k in range(6))


@pytest.mark.slow
def test_training_on_pieces_is_repeatable(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(processed_dir=str(tmp_path / "data"), num_workers=0, batch_size=2, load_size=2,
                       crop_size=8, crops_per_area=2)
    cfg["model"].update(modes=4, width=8)
    cfg["training"].update(epochs=1, device="cpu")
    generate_mock_microclimate_data(5, cfg["data"]["processed_dir"])
    losses = []
    for k in range(2):
        torch.manual_seed(0)
        losses.append(train(cfg, tmp_path / str(k) / "w.pth", mock=True))
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)
