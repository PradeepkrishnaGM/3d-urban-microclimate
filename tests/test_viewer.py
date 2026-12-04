import math

import numpy as np
import pytest
import torch

from viewer import color_limits, height_layer, panel_fields, show


def make():
    x, y = torch.zeros(4, 6, 6, 4), torch.ones(3, 6, 6, 4)
    x[3, 2, 2, :2] = 1
    return {"x": x, "y": y * (1 - x[3]), "spacing": [12.0, 12.0, 3.0]}


def test_fields_hide_buildings_and_show_difference():
    sample = make()
    real, pred, off = panel_fields(sample, sample["y"] * 2)
    assert all(np.isnan(f[2, 2, 0]) for f in (real, pred, off))
    assert off[0, 0, 0] == pytest.approx(math.sqrt(3))
    wind, diff = color_limits([real, pred, off], 0)
    assert wind[1] == pytest.approx(2 * math.sqrt(3)) and diff[0] == -diff[1]


def test_height_layer_stays_inside_the_grid():
    assert [height_layer(h, [12, 12, 3.0], 4) for h in (0, 2.9, 3, 100)] == [0, 0, 1, 3]


@pytest.mark.slow
def test_viewer_saves_picture(tmp_path):
    sample = make()
    show(sample, sample["y"] * 1.2, screenshot=tmp_path / "v.png")
    assert (tmp_path / "v.png").stat().st_size > 5000
