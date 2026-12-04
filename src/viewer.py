"""Shows real wind, predicted wind and the difference side by side in 3D, with a height slider."""
import argparse

import numpy as np
import pyvista as pv
import torch

from evaluate import load_model
from paths import load_config
from tiling import predict_area

TITLES = ("Simulated wind (truth)", "Predicted wind", "Predicted minus simulated")


def panel_fields(sample, prediction):
    """Wind speeds (m/s) for the three panels, with NaN inside buildings."""
    real, pred = sample["y"].norm(dim=0), prediction.norm(dim=0)
    solid = sample["x"][3] > 0.5
    return [f.masked_fill(solid, float("nan")).numpy() for f in (real, pred, pred - real)]


def color_limits(fields, layer):
    """One range shared by both wind panels, and a range around zero for the difference."""
    top = max(float(np.nan_to_num(f[:, :, layer]).max()) for f in fields[:2])
    off = float(np.abs(np.nan_to_num(fields[2][:, :, layer])).max())
    return (0, max(top, 0.1)), (-max(off, 0.1), max(off, 0.1))


def height_layer(height, spacing, layers):
    """Index of the cell layer that contains this height (m)."""
    return min(max(int(height / spacing[2]), 0), layers - 1)


def show(sample, prediction, height=10.0, screenshot=None):
    solid = (sample["x"][3] > 0.5).numpy()
    show_panels(panel_fields(sample, prediction), [solid] * 3, TITLES, sample["spacing"], height, screenshot)


def building_mesh(solid, spacing):
    nx, ny, nz = solid.shape
    blocks = pv.ImageData(dimensions=(nx + 1, ny + 1, nz + 1), spacing=spacing)
    blocks.cell_data["solid"] = solid.flatten(order="F").astype(float)
    return blocks.threshold(0.5, scalars="solid")


def show_panels(fields, solids, titles, spacing, height=10.0, screenshot=None, highlight=None):
    """Three linked panels: two wind speeds on one color range, then a difference around zero.
    `highlight` (optional) marks cells drawn in orange, such as new buildings."""
    nx, ny, nz = fields[0].shape

    plotter = pv.Plotter(shape=(1, 3), off_screen=screenshot is not None, window_size=(1800, 700), border=False)
    plotter.set_background("white")

    def draw(value):
        layer = height_layer(value, spacing, nz)
        wind, off = color_limits(fields, layer)
        middle = (layer + 0.5) * spacing[2]
        for n, field in enumerate(fields):
            plotter.subplot(0, n)
            flat = pv.ImageData(dimensions=(nx + 1, ny + 1, 1), spacing=spacing, origin=(0, 0, middle))
            flat.cell_data["m/s"] = field[:, :, layer].flatten(order="F")
            title = "Difference (m/s)" if n == 2 else "Speed (m/s)" + " " * n  # unique name per panel
            plotter.add_mesh(flat, scalars="m/s", cmap="coolwarm" if n == 2 else "viridis",
                             clim=off if n == 2 else wind, nan_color="dimgray", lighting=False,
                             name=f"slice{n}", scalar_bar_args={"title": title, "color": "black", "n_labels": 3, "fmt": "%.1f",
                                              "width": 0.6, "position_x": 0.2, "position_y": 0.03,
                                              "title_font_size": 18, "label_font_size": 16})
            plotter.add_text(f"{titles[n]}\n{middle:.0f} m above ground", font_size=12, color="black",
                             position=(15, 620), name=f"text{n}")

    for n in range(3):
        plotter.subplot(0, n)
        buildings = building_mesh(solids[n], spacing)
        if buildings.n_cells:
            plotter.add_mesh(buildings, color="lightgray", opacity=0.25)
        marked = building_mesh(highlight, spacing) if highlight is not None and n > 0 else None
        if marked is not None and marked.n_cells:
            plotter.add_mesh(marked, color="orange", opacity=0.9)
    draw(height)
    center = np.array([nx * spacing[0], ny * spacing[1], 0]) / 2
    for n in range(3):
        plotter.subplot(0, n)
        plotter.camera_position = [tuple(center + (0, -1900, 2400)), tuple(center), (0, 0, 1)]
    plotter.link_views()
    if screenshot is None:
        plotter.subplot(0, 1)
        plotter.add_slider_widget(draw, (0, nz * spacing[2] - 0.1), value=height, title="Height (m)", color="black",
                                  pointa=(0.55, 0.93), pointb=(0.95, 0.93), interaction_event="end")
        plotter.show()
    else:
        plotter.screenshot(str(screenshot))
        plotter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", help="path to a .pt sample file")
    parser.add_argument("weights", help="path to the trained model")
    parser.add_argument("--modes", type=int, help="replace the modes in the config")
    parser.add_argument("--crop-size", type=int, help="replace the crop_size in the config")
    parser.add_argument("--height", type=float, default=10.0, help="start height in meters")
    parser.add_argument("--screenshot", help="save a picture here instead of opening a window")
    args = parser.parse_args()
    config = load_config()
    if args.modes is not None:
        config["model"]["modes"] = args.modes
    if args.crop_size is not None:
        config["data"]["crop_size"] = args.crop_size
    sample = torch.load(args.sample, map_location="cpu")
    with torch.no_grad():
        prediction = predict_area(load_model(config, args.weights), sample["x"][None],
                                  config["data"]["crop_size"], config["data"]["tile_overlap"])[0]
    show(sample, prediction, args.height, args.screenshot)


if __name__ == "__main__":
    main()
