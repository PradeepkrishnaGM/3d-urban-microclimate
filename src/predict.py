import argparse
import os
import time

import torch

from model import FNO3D_Microclimate
from paths import PREDICTION_PATH, WEIGHTS_PATH, load_config
from tiling import predict_area


def run_inference(sample_path, weights_path=WEIGHTS_PATH, output_path=PREDICTION_PATH, config=None):
    """
    Predicts the wind field for one sample file and saves it.

    The file holds either a dictionary with an 'x' tensor, or just that tensor.
    Returns the prediction with shape (1, 3, D, H, W).
    """
    config = config or load_config()
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
    model = FNO3D_Microclimate(config).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    data = torch.load(sample_path, map_location="cpu")
    inputs = data['x'] if isinstance(data, dict) else data
    inputs = inputs.unsqueeze(0).to(device)  # (1, 4, D, H, W)

    start_time = time.perf_counter()
    with torch.no_grad():
        prediction = predict_area(model, inputs, config['data']['crop_size'],
                                  config['data']['tile_overlap'])
    if device.type == "cuda":
        torch.cuda.synchronize()  # wait for the GPU, or the timing is too short
    print(f"Predicted in {(time.perf_counter() - start_time) * 1000:.2f} ms on {device}.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save(prediction.cpu(), output_path)
    print(f"Saved prediction to {output_path}")
    return prediction.cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict wind for one sample file.")
    parser.add_argument("sample", help="path to a .pt sample file")
    parser.add_argument("--weights", default=WEIGHTS_PATH)
    parser.add_argument("--output", default=PREDICTION_PATH)
    args = parser.parse_args()
    run_inference(args.sample, args.weights, args.output)
