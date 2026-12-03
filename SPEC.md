# Spec

## Goal
Predict time-averaged 3D wind in city areas the model has never seen, and report the error honestly.

## Data
CityFFD-UrbanMicroclimate: 33 areas, one inflow (4 m/s along +x).
Each area has u, v, w and a building mask on a 4 m x 4 m x 1.5 m grid.
Planned split: the authors' 23 training, 3 validation and 7 unseen test areas.

## Milestones
1. **Set up:** repo, documents, bug fixes, tests on tiny fake data
2. **Data:** download 2 areas, check them, then download the rest; approve 3D pictures and grid size
3. **Baseline:** average wind at each height
4. **Train:** FNO on Kaggle; must beat the baseline on unseen areas
5. **Test:** error near the ground and around buildings, plus speed
6. **Show:** 3D viewer, notebook, README

## Rules
- Never use the 7 test areas for training or tuning.
- Tunable numbers live in `configs/config.yaml`; do not change defaults without approval.
- Everything must run on CPU with tiny data. Train on Kaggle, with Colab as backup.

## Limits
- One wind speed and direction
- Average wind only, no gusts
- Accuracy is measured against a simulator, not real wind

## Later (not now)
- Other wind directions (U3DWind dataset)
- A random seed in the config
- Check whether the model receives x, y, z positions twice (the library adds its own)
- Move the fixed hidden size (256) and weight decay into the config
