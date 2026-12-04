"""What-if edits: add or remove box-shaped buildings in an area before asking the model for the wind.

Positions and sizes are in meters from the area's corner. They snap to the grid: a cell belongs to the box
when its center lies inside. An edited area has no simulated wind ("y" is dropped), since the old one no
longer matches its buildings.
"""
import math


def cell_range(start, length, size, count):
    """Cells whose centers lie in [start, start + length), as a slice. Raises if none or outside the grid."""
    first = max(math.ceil(start / size - 0.5), 0)
    stop = min(math.ceil((start + length) / size - 0.5), count)
    if length <= 0 or stop <= first:
        raise ValueError(f"box from {start} m, {length} m long, covers no cell center (cells are {size} m)")
    return slice(first, stop)


def edited(sample):
    """Copy of the area for editing, without the simulated wind."""
    return {"x": sample["x"].clone(), "spacing": list(sample["spacing"])}


def add_building(sample, x, y, width, depth, height):
    """New area with a solid box from the ground up to `height` m. Existing buildings stay."""
    out = edited(sample)
    mask = out["x"][3]
    sx, sy, sz = out["spacing"]
    top = mask.shape[2] * sz
    if not 0 < height <= top:
        raise ValueError(f"height must be above 0 and at most the grid top ({top} m)")
    columns = (cell_range(x, width, sx, mask.shape[0]), cell_range(y, depth, sy, mask.shape[1]))
    mask[columns + (cell_range(0, height, sz, mask.shape[2]),)] = 1.0
    return out


def remove_buildings(sample, x, y, width, depth):
    """New area with everything inside the footprint cleared, from the ground to the top."""
    out = edited(sample)
    mask = out["x"][3]
    sx, sy, _ = out["spacing"]
    mask[cell_range(x, width, sx, mask.shape[0]), cell_range(y, depth, sy, mask.shape[1])] = 0.0
    return out
