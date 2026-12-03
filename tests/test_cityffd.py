import numpy as np
import pytest

from cityffd import coarsen


def test_coarsen_keeps_uniform_wind_and_ignores_building_cells():
    building = np.zeros((4, 4, 4), np.float32)
    building[0, 0, 0] = 1  # 1 of 8 cells: the block stays air
    velocity = np.full((3, 4, 4, 4), 5.0, np.float32) * (1 - building)
    small, mask = coarsen(velocity, building, (2, 2, 2))
    assert mask.sum() == 0
    assert small == pytest.approx(5.0)


def test_coarsen_zero_wind_in_buildings():
    building = np.zeros((4, 4, 4), np.float32)
    building[:2, :2, :1] = 1  # exactly half of one block: counts as building
    velocity = np.ones((3, 4, 4, 4), np.float32) * (1 - building)
    small, mask = coarsen(velocity, building, (2, 2, 2))
    assert mask.sum() == 1 and mask[0, 0, 0] == 1
    assert (small[:, mask == 1] == 0).all()
