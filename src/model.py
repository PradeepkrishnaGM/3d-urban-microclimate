import torch
import torch.nn as nn
from neuralop.models import FNO

class FNO3D_Microclimate(nn.Module):
    def __init__(self, config):
        """
        3D Fourier Neural Operator for Urban Microclimate Wind Prediction.
        """
        super().__init__()
        self.config = config
        
        # Extract hyperparameters
        # 'modes' defines how many low-frequency Fourier modes we keep.
        # Higher modes = finer details, but exponentially higher memory usage.
        modes = config['model'].get('modes', 8)
        width = config['model'].get('width', 20)
        in_channels = config['model'].get('in_channels', 4)  # (X, Y, Z coordinates + Building Mask)
        out_channels = config['model'].get('out_channels', 3) # (U, V, W wind velocities)
        
        # Initialize the 3D FNO using the neuraloperator library
        self.fno = FNO(
            n_modes=(modes, modes, modes), # Truncated modes for D, H, W spatial dimensions
            hidden_channels=width,
            in_channels=in_channels,
            out_channels=out_channels,
            lifting_channels=256,
            projection_channels=256,
            n_layers=4, # 4 Fourier layers is standard for capturing complex PDE dynamics
            norm='group_norm' # Helps stabilize training for 3D physics data
        )

    def forward(self, x):
        """
        Forward pass mapping geometry to aerodynamics.
        
        Args:
            x: Tensor of shape (Batch, in_channels, Depth, Height, Width)
               Contains the 3D grid coordinates and binary building mask.
               
        Returns:
            output: Tensor of shape (Batch, out_channels, Depth, Height, Width)
                    Contains the predicted 3D wind velocity vectors.
        """
        # The neuralop FNO implementation handles the complex tensor permutations internally.
        # It lifts the input to a higher dimensional space, applies Fourier layers, 
        # and projects it back down to our target velocity space.
        output = self.fno(x)
        
        return output

    def get_parameter_count(self):
        """Utility to check model size - useful for README documentation."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
