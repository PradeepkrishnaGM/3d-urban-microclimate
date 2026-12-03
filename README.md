# 3D Urban Microclimate

Predicts 3D wind around city buildings with a Fourier Neural Operator (FNO).

**Status:** early. A simple baseline has been scored on simulated city wind (see `SPEC.md`).
The FNO has only been run on random test data, so it has no accuracy or speed results yet.

## How it works
- **Input:** a 3D grid with each point's x, y, z position and whether a building is there
- **Output:** wind speed in three directions (u, v, w) at every point
- **Training error:** relative L2 (0 is perfect; 1 is as bad as always predicting zero wind)

## Run it
Use Python 3.12, from the project folder:

```bash
pip install -r requirements.txt
python src/mock_data_generator.py
python src/train.py --mock
python src/predict.py data/processed/mock_sample_000.pt
python src/visualise.py data/processed/mock_sample_000.pt
```

To save a picture instead of opening a window, add `--screenshot view.png` to the last command.

### Real data (about 4.3 GB)
```bash
python src/download_data.py
python src/prepare_data.py
python src/baseline.py
python src/train.py
```

## Test it
```bash
pytest                 # everything (the picture test needs a display or xvfb-run)
pytest -m "not slow"   # quick tests only
```

## Data
The dataset is [CityFFD-UrbanMicroclimate](https://huggingface.co/datasets/UMBE-LAB/CityFFD-UrbanMicroclimate)
by Qin et al. ([paper](https://arxiv.org/abs/2503.19708)), licensed CC BY-NC 4.0 (non-commercial, credit required).
It is not included in this repository.
