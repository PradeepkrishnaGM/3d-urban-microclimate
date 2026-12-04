"""Baseline: predict the average training wind at each height, everywhere outside buildings."""
import torch

from paths import load_config
from prepare_data import processed_folder


def fit_height_profile(samples):
    """Mean velocity of air cells at each height. Returns (3, Z)."""
    total, count = 0, 0
    for s in samples:
        air = 1 - s["x"][3].double()
        total = total + (s["y"].double() * air).sum(dim=(1, 2))
        count = count + air.sum(dim=(0, 1))
    return (total / count.clamp(min=1)).float()


def predict(profile, sample):
    return profile[:, None, None, :] * (1 - sample["x"][3])


def near_buildings(building, spacing, distance):
    """
    True for air cells whose center is within `distance` (m) sideways of a building cell's center,
    at the same height. building: (X, Y, Z) mask.
    """
    solid = building > 0.5
    near = torch.zeros_like(solid)
    nx, ny = solid.shape[:2]
    reach = [min(int(distance / d + 1e-6), n - 1) for d, n in zip(spacing[:2], (nx, ny))]
    for i in range(-reach[0], reach[0] + 1):
        for j in range(-reach[1], reach[1] + 1):
            if (i * spacing[0]) ** 2 + (j * spacing[1]) ** 2 <= distance ** 2 + 1e-6:
                near[max(i, 0):nx + min(i, 0), max(j, 0):ny + min(j, 0)] |= \
                    solid[max(-i, 0):nx + min(-i, 0), max(-j, 0):ny + min(-j, 0)]
    return near & ~solid


def scores(pred, sample, low_height, near_distance=None):
    """
    Errors over air cells, for all heights and near the ground.
    With near_distance, also around buildings.
    rel_l2: relative L2 error (1.0 equals predicting no wind). mae: mean error of wind speed in m/s.
    """
    y, air = sample["y"], sample["x"][3] < 0.5
    z = (torch.arange(y.shape[3]) + 0.5) * sample["spacing"][2]
    result = {}
    regions = {"all": air, "low": air & (z < low_height)}
    if near_distance is not None:
        regions["near"] = near_buildings(sample["x"][3], sample["spacing"], near_distance)
    for name, cells in regions.items():
        error = (pred - y)[:, cells]
        result[f"rel_l2_{name}"] = (error.norm() / y[:, cells].norm()).item()
        speed_error = pred[:, cells].norm(dim=0) - y[:, cells].norm(dim=0)
        result[f"mae_{name}"] = speed_error.abs().mean().item()
    return result


def main():
    config = load_config()
    folder, low = processed_folder(config), config["evaluation"]["low_height"]
    load = lambda i: torch.load(folder / f"{i}.pt")
    profile = fit_height_profile(load(i) for i in config["split"]["train"])
    print("area   " + "  ".join(("rel_l2_all", "mae_all", "rel_l2_low", "mae_low")))
    for split in ("train", "val"):
        rows = []
        for i in config["split"][split]:
            sample = load(i)
            r = scores(predict(profile, sample), sample, low)
            rows.append(r)
            if split == "val":
                print(i, *(f"{r[k]:10.4f}" for k in r))
        print(f"mean {split}", *(f"{sum(r[k] for r in rows) / len(rows):10.4f}" for k in rows[0]))


if __name__ == "__main__":
    main()
