"""Predicts the wind before and after adding or removing buildings, and shows both plus the change in 3D.

Example (a 36 x 36 m, 60 m tall tower at 500, 600 m):
    python src/whatif_viewer.py data/processed/cityffd/lon02.pt MODEL.pth --modes 16 --crop-size 64 \\
        --add 500 600 36 36 60
Removals are applied before additions.
"""
import argparse

import torch

from evaluate import load_model
from paths import load_config
from tiling import predict_area
from comfort import comfort_classes, ignore_small_changes, reference_scale, comfort_figure, shares_table
from viewer import height_layer, show_panels
from whatif import add_building, remove_buildings

TITLES = ("Before: predicted wind", "After: predicted wind", "Change (after minus before)")


def predict(model, sample, config):
    with torch.no_grad():
        return predict_area(model, sample["x"][None], config["data"]["crop_size"], config["data"]["tile_overlap"])[0]


def change_fields(before, after, wind_before, wind_after):
    """Speeds (m/s) before and after, and their change, with NaN inside buildings (either one for the change)."""
    solid_before, solid_after = before["x"][3] > 0.5, after["x"][3] > 0.5
    speed_before, speed_after = wind_before.norm(dim=0), wind_after.norm(dim=0)
    fields = [speed_before.masked_fill(solid_before, float("nan")),
              speed_after.masked_fill(solid_after, float("nan")),
              (speed_after - speed_before).masked_fill(solid_before | solid_after, float("nan"))]
    return [f.numpy() for f in fields], [solid_before.numpy(), solid_after.numpy(), solid_after.numpy()]


def save_comfort(fields, spacing, settings, path):
    """Comfort classes at street level before and after; saves the map and prints the class shares."""
    height = settings["street_height"]
    layer = height_layer(height, spacing, fields[0].shape[2])
    scale = reference_scale(fields[0], settings["reference_speed"])  # from "before", so both use the same factor
    before, after = (comfort_classes(f[:, :, layer] * scale, settings["comfort_limits"]) for f in fields[:2])
    after = ignore_small_changes(before, after, fields[2][:, :, layer] * scale, settings["min_change"])
    print(f"Speeds scaled by {scale:.2f} for {settings['reference_speed']} m/s at the top of the area")
    comfort_figure(before, after, spacing, path, (layer + 0.5) * spacing[2])
    print(shares_table(before, after))


def apply_edits(sample, removals=(), additions=()):
    for box in removals:
        sample = remove_buildings(sample, *box)
    for box in additions:
        sample = add_building(sample, *box)
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", help="path to a .pt sample file")
    parser.add_argument("weights", help="path to the trained model")
    parser.add_argument("--add", nargs=5, type=float, action="append", default=[], metavar=("X", "Y", "W", "D", "H"),
                        help="add a box building (meters); repeat for more")
    parser.add_argument("--remove", nargs=4, type=float, action="append", default=[], metavar=("X", "Y", "W", "D"),
                        help="clear a footprint (meters); repeat for more")
    parser.add_argument("--modes", type=int, help="replace the modes in the config")
    parser.add_argument("--crop-size", type=int, help="replace the crop_size in the config")
    parser.add_argument("--height", type=float, default=1.5, help="start height in meters (1.5 = street level)")
    parser.add_argument("--screenshot", help="save a picture here instead of opening a window")
    parser.add_argument("--comfort", help="also save a street-level comfort map here and print class shares")
    args = parser.parse_args()
    if not args.add and not args.remove:
        parser.error("give at least one --add or --remove")
    config = load_config()
    if args.modes is not None:
        config["model"]["modes"] = args.modes
    if args.crop_size is not None:
        config["data"]["crop_size"] = args.crop_size
    before = torch.load(args.sample, map_location="cpu")
    after = apply_edits(before, args.remove, args.add)
    model = load_model(config, args.weights)
    fields, solids = change_fields(before, after, predict(model, before, config), predict(model, after, config))
    if args.comfort:
        save_comfort(fields, before["spacing"], config["whatif"], args.comfort)
    show_panels(fields, solids, TITLES, before["spacing"], args.height, args.screenshot,
                highlight=solids[1] & ~solids[0])


if __name__ == "__main__":
    main()
