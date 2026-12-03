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
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets, inputs[:, 3:4])

            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)

        # 4. Validation Loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets, inputs[:, 3:4])
                val_loss += loss.item() * len(inputs)
                
        avg_val_loss = val_loss / len(val_loader.dataset)
        print(f"Epoch {epoch+1} Summary: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        history.append([epoch + 1, avg_train_loss, avg_val_loss, time.perf_counter() - start])
        with open(os.path.join(os.path.dirname(weights_path), "history.csv"), "w", newline="") as f:
            csv.writer(f).writerows([["epoch", "train", "val", "seconds"], *history])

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
