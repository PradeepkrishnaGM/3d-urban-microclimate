"""Scores a trained model and the height baseline on whole areas, and times the model."""
import argparse
import csv
import time
from pathlib import Path

import torch

import baseline
from model import FNO3D_Microclimate
from paths import load_config
from prepare_data import processed_folder
from tiling import predict_area


def load_model(config, weights_path):
    model = FNO3D_Microclimate(config)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def evaluate(model, config, split):
    """One row per area and method, then the average of each method."""
    folder, e = processed_folder(config), config["evaluation"]
    load = lambda i: torch.load(folder / f"{i}.pt")
    profile = baseline.fit_height_profile(load(i) for i in config["split"]["train"])
    rows = {"baseline": [], "fno": []}
    for n, i in enumerate(config["split"][split]):
        sample = load(i)
        run = lambda: predict_area(model, sample["x"][None], config["data"]["crop_size"],
                                   config["data"]["tile_overlap"])[0]
        if n == 0:
            run()  # warm-up, not timed
        start = time.perf_counter()
        fno = run()
        seconds = time.perf_counter() - start
        for name, pred, sec in (("baseline", baseline.predict(profile, sample), ""), ("fno", fno, seconds)):
            r = baseline.scores(pred, sample, e["low_height"], e["near_building"])
            rows[name].append({"area": i, "method": name, **r, "seconds": sec})
    result = [r for group in zip(*rows.values()) for r in group]
    for name, group in rows.items():
        mean = {k: sum(r[k] for r in group) / len(group)
                for k in group[0] if k not in ("area", "method") and group[0][k] != ""}
        result.append({"area": "mean", "method": name, **mean})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--modes", type=int, help="replace the modes in the config")
    parser.add_argument("--crop-size", type=int, help="replace the crop_size in the config")
    parser.add_argument("--out", help="also save the scores to this CSV file")
    args = parser.parse_args()
    config = load_config()
    if args.modes is not None:
        config["model"]["modes"] = args.modes
    if args.crop_size is not None:
        config["data"]["crop_size"] = args.crop_size
    rows = evaluate(load_model(config, args.weights), config, args.split)
    columns = list(rows[0])
    print(*(f"{c:>11}" for c in columns))
    for r in rows:
        print(*(f"{v:11.4f}" if isinstance(v, float) else f"{v:>11}" for v in (r.get(c, "") for c in columns)))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, columns)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
