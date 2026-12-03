import os
import glob
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class UrbanMicroclimateDataset(Dataset):
    def __init__(self, data_dir, config, is_train=True):
        """
        Loads 3D urban geometries and corresponding CFD-simulated wind fields.
        
        Expects processed data in PyTorch tensor format (.pt).
        Inputs: 4 Channels (X, Y, Z spatial grids + Binary Building Mask)
        Targets: 3 Channels (U, V, W velocity vectors)
        """
        self.data_dir = data_dir
        self.config = config
        self.is_train = is_train
        
        # Look for processed tensor files
        search_pattern = os.path.join(data_dir, "*.pt")
        self.file_paths = sorted(glob.glob(search_pattern))
        
        if len(self.file_paths) == 0:
            raise FileNotFoundError(f"No .pt files found in {data_dir}. Check your data pipeline.")

        # Optional: Load normalization statistics if they exist
        # FNOs are highly sensitive to unnormalized data.
        self.norm_stats = self._load_normalization_stats()

    def _load_normalization_stats(self):
        """Mock function to load mean/std for Z-score normalization."""
        stats_path = os.path.join(self.data_dir, "norm_stats.npy")
        if os.path.exists(stats_path):
            return np.load(stats_path, allow_pickle=True).item()
        return None

    def normalize(self, tensor, mean, std):
        """Applies Z-score normalization."""
        # Add small epsilon to prevent division by zero
        return (tensor - mean) / (std + 1e-6)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        """
        Loads a single 3D domain.
        Returns:
            inputs: Tensor of shape (in_channels, D, H, W)
            targets: Tensor of shape (out_channels, D, H, W)
        """
        # Load the pre-processed dictionary containing 'x' and 'y'
        data = torch.load(self.file_paths[idx])
        
        inputs = data['x']   # Shape: (4, D, H, W)
        targets = data['y']  # Shape: (3, D, H, W)

        # Apply normalization if statistics were found
        if self.norm_stats:
            inputs = self.normalize(inputs, self.norm_stats['x_mean'], self.norm_stats['x_std'])
            targets = self.normalize(targets, self.norm_stats['y_mean'], self.norm_stats['y_std'])

        return inputs, targets


def get_dataloaders(config):
    """
    Instantiates the datasets and returns PyTorch DataLoaders.
    Handles the train/validation split.
    """
    processed_dir = config['data']['processed_dir']
    batch_size = config['data']['batch_size']
    num_workers = config['data']['num_workers']

    # In a real scenario, you'd have separate folders or a formal split function.
    # Here we assume a single directory and do an 80/20 split based on the files.
    full_dataset = UrbanMicroclimateDataset(data_dir=processed_dir, config=config)
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42) # For reproducibility
    )

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available() # Speeds up transfer to GPU
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader
