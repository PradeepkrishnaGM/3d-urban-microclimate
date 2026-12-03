import os

import torch
from tqdm import tqdm

from paths import load_config

def generate_mock_microclimate_data(num_samples=10, save_dir=None):
    """
    Generates dummy 3D tensors to simulate urban geometries and wind fields.
    Allows testing the FNO-3D pipeline before acquiring real CFD data.
    """
    save_dir = save_dir or load_config()["data"]["processed_dir"]
    os.makedirs(save_dir, exist_ok=True)
    
    # Grid dimensions (Depth, Height, Width) - kept small for fast testing
    D, H, W = 16, 16, 16 
    
    print(f"Generating {num_samples} mock 3D samples...")
    for i in tqdm(range(num_samples)):
        # Inputs: 4 Channels (X, Y, Z coordinates + Binary Building Mask)
        # We simulate a building mask using random 0s and 1s
        mesh_x, mesh_y, mesh_z = torch.meshgrid(
            torch.linspace(0, 1, D),
            torch.linspace(0, 1, H),
            torch.linspace(0, 1, W),
            indexing='ij'
        )
        building_mask = (torch.rand(D, H, W) > 0.8).float()
        inputs = torch.stack([mesh_x, mesh_y, mesh_z, building_mask], dim=0)

        # Targets: 3 Channels (U, V, W wind velocities)
        # Random continuous-looking noise to simulate wind vectors
        targets = torch.randn(3, D, H, W) * 5.0 # Random speeds between roughly -15 and +15 m/s
        
        # Save to disk
        data_dict = {'x': inputs, 'y': targets}
        torch.save(data_dict, os.path.join(save_dir, f"mock_sample_{i:03d}.pt"))
        
    print(f"Done! Mock data saved to {save_dir}")

if __name__ == "__main__":
    generate_mock_microclimate_data()
