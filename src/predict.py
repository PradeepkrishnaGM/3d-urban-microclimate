import time
import torch
import yaml
from model import FNO3D_Microclimate

def run_inference(geometry_tensor_path, weights_path='../weights/fno3d_best_weights.pth'):
    """
    Simulates wind dynamics on a novel 3D geometry instantly.
    """
    # Load config and model
    with open('../configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
    model = FNO3D_Microclimate(config).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    # Load novel 3D geometry (Shape: 1, 4, D, H, W)
    # Assumes data is already normalized according to training stats
    inputs = torch.load(geometry_tensor_path).unsqueeze(0).to(device) 

    print("Running FNO-3D Inference...")
    start_time = time.perf_counter()
    
    with torch.no_grad():
        predicted_wind_field = model(inputs)
        
    end_time = time.perf_counter()
    inference_time_ms = (end_time - start_time) * 1000
    
    print(f"Simulation complete in {inference_time_ms:.2f} milliseconds.")
    
    # Save for visualization
    output_path = "../data/predicted_wind_field.pt"
    torch.save(predicted_wind_field.cpu(), output_path)
    print(f"Saved predicted tensor to {output_path}")

if __name__ == "__main__":
    # Example usage:
    # run_inference("../data/processed/test_geometry_001.pt")
    pass
