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


def scores(pred, sample, low_height):
    """
    Errors over air cells, for all heights and near the ground.
    rel_l2: relative L2 error (1.0 equals predicting no wind). mae: mean error of wind speed in m/s.
    """
    y, air = sample["y"], sample["x"][3] < 0.5
    z = (torch.arange(y.shape[3]) + 0.5) * sample["spacing"][2]
    result = {}
    for name, cells in (("all", air), ("low", air & (z < low_height))):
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
