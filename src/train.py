import argparse
import csv
import math
import os
import time

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from model import FNO3D_Microclimate
from data_loader import get_dataloaders, sample_files, wind_scaling
from baseline import scores
from paths import WEIGHTS_PATH, load_config
from tiling import predict_area

class RelativeL2Loss(torch.nn.Module):
    """
    Standard loss function for Operator Learning.
    Computes the relative L2 error norm over air cells only.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, building):
        air = 1 - building
        pred, target = pred * air, target * air
        diff_norms = torch.norm(pred.reshape(pred.shape[0], -1) - target.reshape(target.shape[0], -1), 2, 1)
        target_norms = torch.norm(target.reshape(target.shape[0], -1), 2, 1)
        return torch.mean(diff_norms / target_norms)

def training_loss(criterion, outputs, targets, building, low_layers, low_weight):
    """Mix of the all-air error and the near-ground error. Also returns the plain all-air error."""
    everywhere = criterion(outputs, targets, building)
    if not low_weight:
        return everywhere, everywhere
    near_ground = criterion(outputs[..., :low_layers], targets[..., :low_layers], building[..., :low_layers])
    return (1 - low_weight) * everywhere + low_weight * near_ground, everywhere


def tensors_only(state):
    """neuraloperator adds a '_metadata' entry that cannot be loaded back; drop it."""
    return {k: v for k, v in state.items() if torch.is_tensor(v)}


def save_checkpoint(path, state):
    """Writes to a temporary file first, so a cutoff never leaves a broken save point."""
    torch.save(state, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def train(config=None, weights_path=WEIGHTS_PATH, mock=False, resume=False):
    # 1. Setup & Configuration
    config = config or load_config()
        
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 2. Initialize Pipeline
    train_loader, val_loader = get_dataloaders(config, mock)
    model = FNO3D_Microclimate(config).to(device)
    model.set_scaling(*wind_scaling(sample_files(config, mock)[0]))
    
    optimizer = optim.AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=config['training']['epochs'])
    criterion = RelativeL2Loss()
    per_update, remainder = divmod(config['data']['batch_size'], config['data']['load_size'])
    if remainder or not per_update:
        raise ValueError('batch_size must be a multiple of load_size')
    low_height = config['evaluation']['low_height']
    spacing = [a * b for a, b in zip((4.0, 4.0, 1.5), config['data']['grid_factors'])]

    best_val_loss = float('inf')
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)

    low_weight = config['training']['low_weight']
    # Layers whose centers are below low_height, as in baseline.scores
    low_layers = math.ceil(low_height / spacing[2] - 0.5)
    if not 0 <= low_weight <= 1:
        raise ValueError('low_weight must be between 0 and 1')

    best_low, best_low_weights = float('inf'), None
    low_path = os.path.join(os.path.dirname(weights_path), 'best_low.pth')
    history = []

    checkpoint_path = os.path.join(os.path.dirname(weights_path), "last.pt")
    first_epoch, best_weights = 0, None
    if resume:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        first_epoch, best_val_loss = saved["epoch"], saved["best_val_loss"]
        history, best_weights = saved["history"], saved["best_weights"]
        best_low, best_low_weights = saved["best_low"], saved["best_low_weights"]
        torch.save(best_weights, weights_path)
        torch.save(best_low_weights, low_path)
        torch.set_rng_state(saved["rng"])
        print(f"Continuing after epoch {first_epoch}")

    # 3. Training Loop
    epochs = config['training']['epochs']
    for epoch in range(first_epoch, epochs):
        model.train()
        start = time.perf_counter()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        optimizer.zero_grad()
        seen, total = 0, len(train_loader.dataset)
        for step, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss, plain = training_loss(criterion, outputs, targets, inputs[:, 3:4], low_layers, low_weight)

            # Add up gradients over several loads, so one update sees batch_size areas.
            if step % per_update == 0:
                group = min(config['data']['batch_size'], total - seen)
            (loss * len(inputs) / group).backward()
            seen += len(inputs)
            if (step + 1) % per_update == 0 or seen == total:
                optimizer.step()
                optimizer.zero_grad()

            train_loss += plain.item() * len(inputs)
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        scheduler.step()
        avg_train_loss = train_loss / total

        # 4. Validation Loop
        model.eval()
        val_loss, val_low = 0.0, 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = predict_area(model, inputs, config['data']['crop_size'],
                                       config['data']['tile_overlap'])
                loss = criterion(outputs, targets, inputs[:, 3:4])
                val_loss += loss.item() * len(inputs)
                for x, y, p in zip(inputs.cpu(), targets.cpu(), outputs.cpu()):
                    sample = {'x': x, 'y': y, 'spacing': spacing}
                    val_low += scores(p, sample, low_height)['rel_l2_low']
                
        avg_val_loss = val_loss / len(val_loader.dataset)
        avg_val_low = val_low / len(val_loader.dataset)
        print(f"Epoch {epoch+1} Summary: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Low: {avg_val_low:.4f}")

        history.append([epoch + 1, avg_train_loss, avg_val_loss, avg_val_low, time.perf_counter() - start])
        with open(os.path.join(os.path.dirname(weights_path), "history.csv"), "w", newline="") as f:
            csv.writer(f).writerows([["epoch", "train", "val", "val_low", "seconds"], *history])

        # 5. Save Checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_weights = {k: v.cpu().clone() for k, v in tensors_only(model.state_dict()).items()}
            torch.save(best_weights, weights_path)
            print(">>> New best model saved!")

        # Also keep the model that is best near the ground.
        if avg_val_low < best_low:
            best_low = avg_val_low
            best_low_weights = {k: v.cpu().clone() for k, v in tensors_only(model.state_dict()).items()}
            torch.save(best_low_weights, low_path)

        save_checkpoint(checkpoint_path, {
            "model": tensors_only(model.state_dict()), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "best_val_loss": best_val_loss,
            "best_weights": best_weights, "best_low": best_low, "best_low_weights": best_low_weights, "history": history, "rng": torch.get_rng_state(),
        })

    return best_val_loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the FNO.")
    parser.add_argument("--mock", action="store_true", help="use random test data")
    parser.add_argument("--epochs", type=int, help="replace the number of epochs in the config")
    parser.add_argument("--resume", action="store_true", help="continue from the last save point")
    args = parser.parse_args()
    config = load_config()
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    train(config, mock=args.mock, resume=args.resume)
