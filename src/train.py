import argparse
import csv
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

def train(config=None, weights_path=WEIGHTS_PATH, mock=False):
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

    history = []

    # 3. Training Loop
    epochs = config['training']['epochs']
    for epoch in range(epochs):
        model.train()
        start = time.perf_counter()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        optimizer.zero_grad()
        seen, total = 0, len(train_loader.dataset)
        for step, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets, inputs[:, 3:4])

            # Add up gradients over several loads, so one update sees batch_size areas.
            if step % per_update == 0:
                group = min(config['data']['batch_size'], total - seen)
            (loss * len(inputs) / group).backward()
            seen += len(inputs)
            if (step + 1) % per_update == 0 or seen == total:
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item() * len(inputs)
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        scheduler.step()
        avg_train_loss = train_loss / total

        # 4. Validation Loop
        model.eval()
        val_loss, val_low = 0.0, 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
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
            # neuraloperator adds a '_metadata' entry that cannot be loaded back; keep tensors only.
            weights = {k: v for k, v in model.state_dict().items() if torch.is_tensor(v)}
            torch.save(weights, weights_path)
            print(">>> New best model saved!")

    return best_val_loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the FNO.")
    parser.add_argument("--mock", action="store_true", help="use random test data")
    parser.add_argument("--epochs", type=int, help="replace the number of epochs in the config")
    args = parser.parse_args()
    config = load_config()
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    train(config, mock=args.mock)
