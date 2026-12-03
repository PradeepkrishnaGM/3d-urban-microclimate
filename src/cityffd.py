"""Reads CityFFD files and shrinks them to coarser grids."""
import netCDF4
import numpy as np


def load_area(path):
    """Returns velocity (3, X, Y, Z) in m/s, building mask (X, Y, Z) and cell size (dx, dy, dz) in m."""
    with netCDF4.Dataset(str(path)) as d:
        # Files are stored as (z, y, x); the project uses (x, y, z).
        velocity = np.stack([np.ma.getdata(d[k][:]).transpose(2, 1, 0) for k in "uvw"]).astype(np.float32)
        building = np.ma.getdata(d["building"][:]).transpose(2, 1, 0).astype(np.float32)
        spacing = tuple(float(d[k][1] - d[k][0]) for k in "xyz")
    return velocity, building, spacing


def coarsen(velocity, building, factors):
    """
    Averages blocks of cells. Velocity is the mean over air cells only.
    A block is a building when at least half of it is building; its velocity is then 0.
    """
    sizes = [n // f for n, f in zip(building.shape, factors)]
    crop = tuple(slice(0, n * f) for n, f in zip(sizes, factors))
    shape = [k for n, f in zip(sizes, factors) for k in (n, f)]

    def block_sum(a):
        return a[crop].reshape(shape).sum(axis=(1, 3, 5))

    air = 1.0 - building
    air_cells = block_sum(air)
    mask = (block_sum(building) >= 0.5 * np.prod(factors)).astype(np.float32)
    mean = np.stack([block_sum(c * air) / np.maximum(air_cells, 1) for c in velocity])
    return (mean * (1 - mask)).astype(np.float32), mask
