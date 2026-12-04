# Spec

## Goal
Predict time-averaged 3D wind in city areas the model has never seen, and report the error honestly.

## Data
CityFFD-UrbanMicroclimate: 33 areas, one inflow (4 m/s along +x).
Each area has u, v, w and a building mask on a 4 m x 4 m x 1.5 m grid.
Split: 18 training, 2 tuning (validation) and 6 test areas, listed in `configs/config.yaml`.
Seven areas are left out (see `DECISIONS.md`), so scores cannot be compared directly with the paper's.

## Milestones
1. **Set up:** repo, documents, bug fixes, tests on tiny fake data
2. **Data:** download 2 areas, check them, then download the rest; approve 3D pictures and grid size
3. **Baseline:** average wind at each height
4. **Train:** FNO on Kaggle; must beat the baseline on unseen areas
5. **Test:** error near the ground and around buildings, plus speed
6. **Show:** 3D viewer, notebook, README
7. **What-if:** add or remove buildings, predict the wind before and after, show the change and a pedestrian comfort map at street level (a demo: edited areas have no simulator result to check against)

## Rules
- Never use the 6 test areas for training or tuning.
- Tunable numbers live in `configs/config.yaml`; do not change defaults without approval.
- Everything must run on CPU with tiny data. Train on Kaggle, with Colab as backup.

## Limits
- One wind speed and direction
- Average wind only, no gusts
- Accuracy is measured against a simulator, not real wind

## Baseline to beat (2 tuning areas, average)
Relative L2 error: 0.408 for all air, 0.803 below 21 m.
Mean wind-speed error: 1.23 m/s for all air, 1.18 m/s below 21 m.

## Final test (6 test areas, average, run once on 2026-12-04)
| | Baseline | Model |
|---|---|---|
| Relative L2 error, all air | 0.351 | 0.226 |
| Relative L2 error, below 21 m | 0.792 | 0.545 |
| Relative L2 error, within 12 m of buildings | 1.984 | 0.942 |
| Mean wind-speed error, all air (m/s) | 1.03 | 0.59 |
| Mean wind-speed error, below 21 m (m/s) | 0.94 | 0.59 |
| Mean wind-speed error, within 12 m of buildings (m/s) | 1.76 | 0.65 |

One area takes the model about 3.4 s on an i5-10500T CPU (prediction only).
Around buildings the model is only slightly better than predicting no wind (1.0).

## What-if demo (Milestone 7, validation area lon02)
A 48 x 48 m, 120 m tower: two predictions take about 6.5 s. At street level the sides get windier and the front and
wake calmer. Comfort for a 10 m/s day (share of street-level air, before -> after): sit 65.9 -> 65.8%,
stand 26.3 -> 26.5%, walk 7.7 -> 7.6%. Not checked against a simulator.

## Later (not now)
- Use Osaka (faster inflow) as a separate, harder test
- Other wind directions (U3DWind dataset)
- A random seed in the config
- Check whether the model receives x, y, z positions twice (the library adds its own)
- Move the fixed hidden size (256) and weight decay into the config
- What-if: non-box buildings, wind direction other than +x, interactive editing inside the 3D viewer
