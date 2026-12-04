import pytest
import torch

from whatif import add_building, cell_range, remove_buildings


def make():
    x = torch.zeros(4, 10, 10, 8)
    x[3, 2:4, 2:4, :3] = 1  # one building: 24 x 24 m, 9 m tall
    return {"x": x, "y": torch.ones(3, 10, 10, 8), "spacing": [12.0, 12.0, 3.0]}


def test_cell_range_uses_cell_centers():
    assert cell_range(24, 24, 12, 10) == slice(2, 4)   # centers 30 and 42 m
    assert cell_range(20, 12, 12, 10) == slice(2, 3)   # only center 30 m is inside
    assert cell_range(100, 100, 12, 10) == slice(8, 10)  # cut at the grid edge


def test_cell_range_refuses_empty_boxes():
    for start, length in [(31, 10), (5, 0), (200, 50)]:
        with pytest.raises(ValueError):
            cell_range(start, length, 12, 10)


def test_add_building_marks_only_the_box():
    sample = make()
    new = add_building(sample, 72, 72, 24, 12, 15)
    added = new["x"][3] - sample["x"][3]
    assert added[6:8, 6:7, :5].eq(1).all()
    assert added.sum() == 2 * 1 * 5


def test_add_keeps_buildings_and_coordinates():
    sample = make()
    new = add_building(sample, 0, 0, 12, 12, 3)
    assert new["x"][3][2:4, 2:4, :3].eq(1).all()
    assert torch.equal(new["x"][:3], sample["x"][:3])


def test_remove_clears_whole_columns():
    new = remove_buildings(make(), 24, 24, 12, 24)
    assert new["x"][3][2, 2:4].eq(0).all()
    assert new["x"][3][3, 2:4, :3].eq(1).all()


def test_edits_leave_original_alone_and_drop_simulated_wind():
    sample = make()
    before = sample["x"].clone()
    for new in (add_building(sample, 0, 0, 50, 50, 20), remove_buildings(sample, 0, 0, 120, 120)):
        assert "y" not in new
    assert torch.equal(sample["x"], before)


def test_add_refuses_bad_heights():
    for height in (0, -3, 25):
        with pytest.raises(ValueError):
            add_building(make(), 0, 0, 12, 12, height)


def test_change_fields_hide_old_and_new_buildings():
    import math
    from whatif_viewer import apply_edits, change_fields
    before = make()
    after = apply_edits(before, removals=[(24, 24, 12, 12)], additions=[(72, 72, 12, 12, 6)])
    wind_before, wind_after = torch.ones(3, 10, 10, 8), 2 * torch.ones(3, 10, 10, 8)
    (speed_before, speed_after, change), solids = change_fields(before, after, wind_before, wind_after)
    assert math.isnan(speed_before[2, 2, 0]) and not math.isnan(speed_after[2, 2, 0])
    assert math.isnan(speed_after[6, 6, 0]) and not math.isnan(speed_before[6, 6, 0])
    assert math.isnan(change[2, 2, 0]) and math.isnan(change[6, 6, 0])
    assert abs(change[0, 0, 0] - 3 ** 0.5) < 1e-5
    assert solids[1][6, 6, 0] and not solids[0][6, 6, 0]


def test_comfort_classes_follow_limits_and_skip_buildings():
    import numpy as np
    from comfort import class_shares, comfort_classes
    speed = np.array([0.0, 2.4, 2.5, 3.9, 4.0, 6.0, 9.0, np.nan])
    classes = comfort_classes(speed, [2.5, 4.0, 6.0])
    assert classes.tolist() == [0, 0, 1, 1, 2, 3, 3, -1]
    assert class_shares(classes) == pytest.approx([2 / 7, 2 / 7, 1 / 7, 2 / 7])
    with pytest.raises(ValueError):
        comfort_classes(speed, [4.0, 2.5, 6.0])


def test_comfort_figure_is_saved(tmp_path):
    import numpy as np
    from comfort import comfort_figure
    before = np.zeros((10, 10), dtype=int)
    after = before.copy()
    after[2, 2], after[5, 5] = -1, 2
    comfort_figure(before, after, [12.0, 12.0, 3.0], tmp_path / "c.png", 1.5)
    assert (tmp_path / "c.png").stat().st_size > 0


def test_reference_scale_matches_top_layer():
    import numpy as np
    from comfort import reference_scale
    speed = np.ones((4, 4, 3))
    speed[:, :, -1] = 5.0
    speed[0, 0, -1] = np.nan  # building cells are skipped
    assert reference_scale(speed, 10.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        reference_scale(np.zeros((4, 4, 3)), 10.0)


def test_small_speed_changes_keep_the_old_class():
    import numpy as np
    from comfort import ignore_small_changes
    before = np.array([0, 0, 1, -1, 2])
    after = np.array([1, 1, 0, 2, -1])
    change = np.array([0.2, 0.8, -0.1, np.nan, np.nan])
    assert ignore_small_changes(before, after, change, 0.5).tolist() == [0, 1, 1, 2, -1]
