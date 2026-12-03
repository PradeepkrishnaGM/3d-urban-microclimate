import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralConv3d(nn.Module):
    """3D Fourier layer: performs FFT, filters high frequencies, applies learned complex weights, and inverse FFT."""
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super(SpectralConv3d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        # Number of Fourier modes to multiply, at most floor(N/2) + 1
        self.modes1 = modes1 
        self.modes2 = modes2
        self.modes3 = modes3

        self.scale = (1 / (in_channels * out_channels))
        
        # Complex weights for the 4 corners of the 3D Fourier space
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))

    def compl_mul3d(self, input, weights):
        # (batch, in_channel, x, y, z), (in_channel, out_channel, x, y, z) -> (batch, out_channel, x, y, z)
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        
        # 1. Forward 3D FFT (Real to Complex)
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])

        # 2. Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-3), x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        
        # Corner 1
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        # Corner 2
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        # Corner 3
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        # Corner 4
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)

        # 3. Inverse 3D FFT (Complex to Real)
        x = torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))
        return x

class UrbanMicroclimateFNO3d(nn.Module):
    """
    3D FNO for Urban Wind Simulation.
    Inputs: [Batch, X, Y, Z, 4] -> (x_coord, y_coord, z_coord, building_mask)
    Outputs: [Batch, X, Y, Z, 3] -> (u, v, w) wind velocity vector field
    """
    def __init__(self, modes1=8, modes2=8, modes3=8, width=32, padding=8):
        super(UrbanMicroclimateFNO3d, self).__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.width = width
        self.padding = padding # Padding mitigates edge artifacts in non-periodic domains

        # Lifting Layer: projects input features to higher-dimensional latent space
        self.p = nn.Linear(4, self.width)
        
        # FNO blocks
        self.conv0 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv1 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv2 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv3 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        
        # Bypass connections (W)
        self.w0 = nn.Conv3d(self.width, self.width, 1)
        self.w1 = nn.Conv3d(self.width, self.width, 1)
        self.w2 = nn.Conv3d(self.width, self.width, 1)
        self.w3 = nn.Conv3d(self.width, self.width, 1)

        # Projection Layer: maps latent space back to target variables (u, v, w)
        self.q1 = nn.Linear(self.width, 128)
        self.q2 = nn.Linear(128, 3)

    def forward(self, x):
        # x shape: (Batch, X, Y, Z, Channels)
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1) # Concatenate spatial coordinates
        
        x = self.p(x)
        x = x.permute(0, 4, 1, 2, 3) # (Batch, Channels, X, Y, Z)
        
        # Pad the domain if the urban boundaries are non-periodic
        x = F.pad(x, [0, self.padding, 0, self.padding, 0, self.padding])

        # FNO Layer 1
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = F.gelu(x)

        # FNO Layer 2
        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = F.gelu(x)

        # FNO Layer 3
        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = F.gelu(x)

        # FNO Layer 4
        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        # Remove padding
        x = x[..., :-self.padding, :-self.padding, :-self.padding]
        
        x = x.permute(0, 2, 3, 4, 1) # (Batch, X, Y, Z, Channels)
        
        x = self.q1(x)
        x = F.gelu(x)
        x = self.q2(x) # Output (u, v, w)
        
        return x

    def get_grid(self, shape, device):
        """Generates a 3D coordinate grid. Crucial for FNO to understand spatial locality."""
        batchsize, size_x, size_y, size_z = shape[0], shape[1], shape[2], shape[3]
        gridx = torch.tensor(torch.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1, 1).repeat([batchsize, 1, size_y, size_z, 1])
        gridy = torch.tensor(torch.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1, 1).repeat([batchsize, size_x, 1, size_z, 1])
        gridz = torch.tensor(torch.linspace(0, 1, size_z), dtype=torch.float)
        gridz = gridz.reshape(1, 1, 1, size_z, 1).repeat([batchsize, size_x, size_y, 1, 1])
        return torch.cat((gridx, gridy, gridz), dim=-1).to(device)

# --- Example Usage / Mock Training Setup ---
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Hyperparameters
    batch_size = 2
    resolution = 32 # Voxel grid: 32x32x32 (in reality, likely 64x64x64 or higher)
    modes = 8       # Keep bottom 8 frequency modes in each dimension
    width = 20      # Hidden channels
    
    # Initialize Model
    model = UrbanMicroclimateFNO3d(modes1=modes, modes2=modes, modes3=modes, width=width).to(device)
    
    # Mock Data: Urban Geometry (0 for air, 1 for building)
    # Shape: (Batch, X, Y, Z, 1 feature)
    mock_geometry_mask = torch.randint(0, 2, (batch_size, resolution, resolution, resolution, 1)).float().to(device)
    
    # Mock Ground Truth: CFD Velocity Field (u, v, w)
    mock_cfd_velocity = torch.randn((batch_size, resolution, resolution, resolution, 3)).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    # Forward pass
    optimizer.zero_grad()
    pred_velocity = model(mock_geometry_mask)
    
    # Compute relative L2 Loss (Standard for FNOs)
    loss = criterion(pred_velocity, mock_cfd_velocity)
    loss.backward()
    optimizer.step()
    
    print(f"Forward pass successful. Output shape: {pred_velocity.shape}")