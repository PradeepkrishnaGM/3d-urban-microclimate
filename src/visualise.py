import torch
import pyvista as pv
import numpy as np

def plot_microclimate(geometry_tensor, velocity_tensor):
    """
    Renders the 3D urban environment and the predicted wind velocity vectors.
    Expects PyTorch tensors on CPU.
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
    plotter = pv.Plotter()

    # 1. Plot Buildings (Threshold the mask to only show concrete, not air)
    buildings = grid.threshold(0.5, scalars="Buildings")
    plotter.add_mesh(buildings, color="lightgray", opacity=0.8, name="CityBlocks")

    # 2. Plot Wind Vectors (Glyphs)
    # We threshold wind speed to avoid plotting vectors inside buildings
    air_domain = grid.threshold(0.01, scalars="Wind_Speed")
    
    # Create arrows oriented and scaled by the velocity vectors
    glyphs = air_domain.glyph(orient="Velocity", scale="Wind_Speed", factor=0.1)
    plotter.add_mesh(glyphs, cmap="jet", scalars="Wind_Speed", show_scalar_bar=True, title="Wind Speed (m/s)")

    # Formatting
    plotter.add_axes()
    plotter.set_background("white")
    
    # Show interactive window (or save to GIF using plotter.open_gif())
    print("Rendering Interactive 3D View...")
    plotter.show()

if __name__ == "__main__":
    # Example usage:
    # inputs = torch.load("../data/processed/test_geometry_001.pt")
    # predictions = torch.load("../data/predicted_wind_field.pt")[0] # remove batch dim
    # plot_microclimate(inputs, predictions)
    pass
