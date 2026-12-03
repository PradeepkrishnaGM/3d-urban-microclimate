import argparse

import torch
import pyvista as pv
import numpy as np

from paths import PREDICTION_PATH

def plot_microclimate(geometry_tensor, velocity_tensor, screenshot=None):
    """
    Renders the 3D urban environment and the predicted wind velocity vectors.
    Expects PyTorch tensors on CPU.
    If screenshot is a file path, saves a picture instead of opening a window.
    """
    # Extract binary building mask (assumed to be channel 3)
    # Shape changes from (Channels, D, H, W) to (D, H, W)
    building_mask = geometry_tensor[3].numpy() 
    
    # Extract U, V, W wind velocities
    u = velocity_tensor[0].numpy()
    v = velocity_tensor[1].numpy()
    w = velocity_tensor[2].numpy()

    # Create PyVista Grid
    grid = pv.ImageData()
    grid.dimensions = np.array(building_mask.shape) + 1 # Nodes vs cells
    
    # Flatten arrays for PyVista
    grid.cell_data["Buildings"] = building_mask.flatten(order="F")
    
    # Create velocity vectors
    vectors = np.stack((u.flatten(order="F"), v.flatten(order="F"), w.flatten(order="F")), axis=1)
    grid.cell_data["Velocity"] = vectors
    grid.cell_data["Wind_Speed"] = np.linalg.norm(vectors, axis=1)

    # Initialize Plotter
    plotter = pv.Plotter(off_screen=screenshot is not None)

    # 1. Plot Buildings (Threshold the mask to only show concrete, not air)
    buildings = grid.threshold(0.5, scalars="Buildings")
    if buildings.n_cells:
        plotter.add_mesh(buildings, color="lightgray", opacity=0.8, name="CityBlocks")

    # 2. Plot Wind Vectors (Glyphs)
    # Keep only air cells, so no arrows are drawn inside buildings
    air_domain = grid.threshold(0.5, scalars="Buildings", invert=True)
    
    # Create arrows oriented and scaled by the velocity vectors
    glyphs = air_domain.glyph(orient="Velocity", scale="Wind_Speed", factor=0.1)
    plotter.add_mesh(glyphs, cmap="jet", scalars="Wind_Speed", show_scalar_bar=True,
                     scalar_bar_args={"title": "Wind Speed (m/s)"})

    # Formatting
    plotter.add_axes()
    plotter.set_background("white")
    
    if screenshot is None:
        plotter.show()
    else:
        plotter.screenshot(str(screenshot))
        plotter.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show buildings and predicted wind in 3D.")
    parser.add_argument("sample", help="path to the .pt sample file used for the prediction")
    parser.add_argument("--prediction", default=PREDICTION_PATH)
    parser.add_argument("--screenshot", help="save a picture here instead of opening a window")
    args = parser.parse_args()
    data = torch.load(args.sample, map_location="cpu")
    geometry = data["x"] if isinstance(data, dict) else data
    prediction = torch.load(args.prediction, map_location="cpu")[0]  # remove batch dim
    plot_microclimate(geometry, prediction, args.screenshot)
