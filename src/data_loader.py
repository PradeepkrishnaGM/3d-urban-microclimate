import glob
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from prepare_data import processed_folder
from tiling import random_crop


def mirror(inputs, targets):
    """Flips an area left to right, across the wind. Positions stay; sideways wind changes sign."""
    inputs, targets = inputs.clone(), targets.flip(2).clone()
    inputs[3] = inputs[3].flip(1)
    targets[1] = -targets[1]
    return inputs, targets


class UrbanMicroclimateDataset(Dataset):
    """Inputs: (4, X, Y, Z) positions and building mask. Targets: (3, X, Y, Z) wind in m/s."""

    def __init__(self, file_paths, add_mirrored=False, crop_size=0, crops_per_area=1):
        self.file_paths = [str(p) for p in file_paths]
        self.add_mirrored = add_mirrored
        self.crop_size = crop_size
        self.crops_per_area = crops_per_area if crop_size else 1
        missing = [p for p in self.file_paths if not os.path.exists(p)]
        if missing or not self.file_paths:
            raise FileNotFoundError(f"Missing sample files: {missing or 'none listed'}")

    def __len__(self):
        return len(self.file_paths) * (2 if self.add_mirrored else 1) * self.crops_per_area

    def __getitem__(self, idx):
        idx //= self.crops_per_area
        n = len(self.file_paths)
        data = torch.load(self.file_paths[idx % n])
        inputs, targets = data["x"], data["y"]
        if idx >= n:
            inputs, targets = mirror(inputs, targets)
        return random_crop(inputs, targets, self.crop_size) if self.crop_size else (inputs, targets)


def wind_scaling(file_paths):
    """Mean and standard deviation of u, v, w over air cells."""
    count, total, squares = 0, 0, 0
    for path in file_paths:
        data = torch.load(path)
        wind = data["y"][:, data["x"][3] < 0.5].double()
        count += wind.shape[1]
        total = total + wind.sum(1)
        squares = squares + (wind ** 2).sum(1)
    mean = total / count
    return mean.float(), (squares / count - mean ** 2).clamp(min=1e-12).sqrt().float()


def sample_files(config, mock=False):
    """Returns the training and validation files. Test areas are never listed here."""
    if mock:
        files = sorted(glob.glob(os.path.join(config["data"]["processed_dir"], "mock_sample_*.pt")))
        cut = int(0.8 * len(files))
        return files[:cut], files[cut:]
    folder = Path(processed_folder(config))
    return tuple([folder / f"{i}.pt" for i in config["split"][s]] for s in ("train", "val"))


def get_dataloaders(config, mock=False):
    train_files, val_files = sample_files(config, mock)
    common = dict(
        batch_size=config["data"]["load_size"],
        num_workers=config["data"]["num_workers"],
        pin_memory=torch.cuda.is_available(),  # Speeds up transfer to GPU
    )
    train_set = UrbanMicroclimateDataset(train_files, add_mirrored=config["data"]["add_mirrored"],
                                          crop_size=config["data"]["crop_size"],
                                          crops_per_area=config["data"]["crops_per_area"])
    # Validation always uses whole areas.
    return (DataLoader(train_set, shuffle=True, **common),
            DataLoader(UrbanMicroclimateDataset(val_files), shuffle=False, **common))
