import csv

import pytest
import torch

from baseline import fit_height_profile, predict, scores
from paths import ROOT, load_config


def make(value, building=False):
    x = torch.zeros(4, 4, 4, 6)
    if building:
        x[3, 0, 0, :2] = 1
    profile = torch.arange(1, 7).float() * value
    y = torch.stack([profile.expand(4, 4, 6), torch.zeros(4, 4, 6), torch.zeros(4, 4, 6)])
    return {"x": x, "y": y * (1 - x[3]), "spacing": [12.0, 12.0, 3.0]}


def test_no_area_is_used_twice():
    ids = [i for areas in load_config()["split"].values() for i in areas]
    assert len(ids) == len(set(ids)) == 33


def test_split_matches_downloaded_list():
    path = ROOT / "data" / "raw" / "cityffd" / "metadata.csv"
    if not path.exists():
        pytest.skip("data not downloaded")
    with open(path) as f:
        assert {r["id"] for r in csv.DictReader(f)} == {i for a in load_config()["split"].values() for i in a}


def test_profile_ignores_buildings_and_fits_exactly():
    sample = make(1.0, building=True)
    profile = fit_height_profile([sample])
    assert profile[0].tolist() == pytest.approx([1, 2, 3, 4, 5, 6])
    assert all(v == pytest.approx(0) for v in scores(predict(profile, sample), sample, 21.0).values())


def test_no_wind_prediction_scores_one():
    sample = make(1.0)
    r = scores(torch.zeros_like(sample["y"]), sample, 9.0)
    assert r["rel_l2_all"] == r["rel_l2_low"] == pytest.approx(1)
    assert r["mae_low"] == pytest.approx(2)  # heights 1.5, 4.5, 7.5 m: speeds 1, 2, 3
