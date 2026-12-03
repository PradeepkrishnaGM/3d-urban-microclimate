"""Project paths that work no matter which folder a script is run from."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "config.yaml"
WEIGHTS_PATH = ROOT / "weights" / "fno3d_best_weights.pth"
PREDICTION_PATH = ROOT / "data" / "predicted_wind_field.pt"


def load_config(path=CONFIG_PATH):
    """Load the config. Relative data folders are relative to the config file."""
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    for key in ("raw_dir", "processed_dir"):
        config["data"][key] = str((path.parent / config["data"][key]).resolve())
    return config
