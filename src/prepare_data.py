"""Shrinks CityFFD areas and saves them as .pt samples. Test areas are skipped unless asked for."""
import argparse
from pathlib import Path

import torch

from cityffd import coarsen, load_area
from paths import load_config


def make_sample(velocity, building, spacing, factors):
    y, mask = coarsen(velocity, building, factors)
    grid = torch.meshgrid(*(torch.linspace(0, 1, n) for n in mask.shape), indexing="ij")
    return {
        "x": torch.stack([*grid, torch.from_numpy(mask)]),
        "y": torch.from_numpy(y),
        "spacing": [d * f for d, f in zip(spacing, factors)],
    }


def processed_folder(config):
    return Path(config["data"]["processed_dir"]) / "cityffd"


def main(splits=("train", "val")):
    config = load_config()
    raw, out = Path(config["data"]["raw_dir"]) / "cityffd", processed_folder(config)
    out.mkdir(parents=True, exist_ok=True)
    for split in splits:
        for i in config["split"][split]:
            sample = make_sample(*load_area(raw / f"{i}.nc"), config["data"]["grid_factors"])
            torch.save(sample, out / f"{i}.pt")
            print(split, i, tuple(sample["y"].shape))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="*", default=["train", "val"])
    main(parser.parse_args().splits)
