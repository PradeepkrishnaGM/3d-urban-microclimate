import pytest
import torch

import evaluate as ev
from baseline import near_buildings, scores
from paths import load_config


def test_near_buildings_is_one_cell_sideways():
    building = torch.zeros(5, 5, 3)
    building[2, 2, 0] = 1
    near = near_buildings(building, [12.0, 12.0, 3.0], 12.0)
    assert sorted(map(tuple, near.nonzero().tolist())) == [(1, 2, 0), (2, 1, 0), (2, 3, 0), (3, 2, 0)]


def test_near_buildings_does_not_wrap_around_edges():
    building = torch.zeros(4, 4, 1)
    building[0, 0, 0] = 1
    near = near_buildings(building, [12.0, 12.0, 3.0], 12.0)
    assert sorted(map(tuple, near.nonzero().tolist())) == [(0, 1, 0), (1, 0, 0)]


def test_near_score_only_uses_cells_around_buildings():
    x, y = torch.zeros(4, 5, 5, 3), torch.ones(3, 5, 5, 3)
    x[3, 2, 2, 0] = 1
    sample = {"x": x, "y": y, "spacing": [12.0, 12.0, 3.0]}
    pred = y.clone()
    pred[:, 0, 0, 0] = 9  # wrong, but not around the building
    r = scores(pred, sample, 21.0, 12.0)
    assert r["rel_l2_near"] == pytest.approx(0) and r["rel_l2_all"] > 0
    assert "rel_l2_near" not in scores(pred, sample, 21.0)


def test_evaluate_rows_and_repeatability(tmp_path):
    torch.manual_seed(0)
    config = load_config()
    config["data"].update(processed_dir=str(tmp_path), crop_size=8)
    config["model"].update(modes=2, width=4)
    config["split"] = {"train": ["a", "b"], "val": ["c", "d"], "test": ["missing"]}
    (tmp_path / "cityffd").mkdir()
    for name in "abcd":
        x = torch.rand(4, 10, 10, 8)
        x[3] = 0
        x[3, 4:6, 4:6, :3] = 1
        y = torch.rand(3, 10, 10, 8) * (1 - x[3])
        torch.save({"x": x, "y": y, "spacing": [12.0, 12.0, 3.0]}, tmp_path / "cityffd" / f"{name}.pt")
    model = ev.FNO3D_Microclimate(config)
    torch.save({k: v for k, v in model.state_dict().items() if torch.is_tensor(v)}, tmp_path / "w.pth")
    model = ev.load_model(config, tmp_path / "w.pth")
    first, second = ev.evaluate(model, config, "val"), ev.evaluate(model, config, "val")
    assert [(r["area"], r["method"]) for r in first] == [
        (a, m) for a in ("c", "d", "mean") for m in ("baseline", "fno")]
    assert first[4]["mae_near"] == pytest.approx((first[0]["mae_near"] + first[2]["mae_near"]) / 2)
    drop = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]
    assert drop(first) == drop(second)
