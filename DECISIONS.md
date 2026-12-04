# Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-03 | Use ready-made CityFFD data, no own simulator | Real city shapes, small download |
| 2026-12-03 | Accept the CC BY-NC 4.0 license | Non-commercial portfolio project |
| 2026-12-03 | Train on Kaggle, Colab as backup | No GPU on the local PC |
| 2026-12-03 | Keep the hidden size at 256, now set through ratios | neuraloperator 2.x dropped the old option |
| 2026-12-03 | Save only tensors in weights files | The library's extra entry could not be loaded back |
| 2026-12-03 | Rename `code.py` to `src/fno_from_scratch.py` | Same name as a built-in Python module |
| 2026-12-03 | Merge 3 x 3 x 2 cells (100 x 100 x 80 grid) | Less than half the cells of the next larger option, 2.8-4.2% shrinking error over all air |
| 2026-12-03 | Leave out hkg07, hkg09, mel01, syd01, syd04 | They may overlap test areas, which would make scores look too good |
| 2026-12-03 | Leave out tyo01 and osa01 | Wind at the top of the grid is about 20% faster than expected; other areas do not share it |
| 2026-12-03 | Near the ground means below 21 m | Same height used when choosing the grid size |
| 2026-12-03 | Upload code and prepared areas to Kaggle as a private dataset | Kaggle cannot clone the private repo without a token |
| 2026-12-03 | Scale wind, score air cells only, mirror training areas | Approved step 4 plan |
| 2026-12-03 | Training on pieces is built but off by default (`crop_size: 0`) | Size not chosen yet; whole-area behavior stays the same |
| 2026-12-03 | Predict whole areas in pieces of the training size, then blend | The FNO ties patterns to the size of its input |
| 2026-12-03 | First pieces run: 768 m (64 cells), set for that run only | Middle choice; the default stays off until results are in |
| 2026-12-03 | Near-ground training weight 0.5 with 768 m pieces and 40 epochs, for one run only | Near-ground error is the weakest score; default stays off |
| 2026-12-03 | Try modes 16 (with 768 m pieces, near-ground weight 0.5, 40 epochs) for one run only | Finer wind detail; default stays 8 |
| 2026-12-04 | Milestone 4 model: modes 16 run, `best_low.pth` (round 15) | Tuning error 0.265 all air, 0.587 below 21 m (baseline 0.408, 0.803); best near the ground. Needs `modes: 16` and `crop_size: 64` to run; defaults stay 8 and 0 |
| 2026-12-04 | "Around buildings" means air cells within 12 m sideways of a building (center to center, same height, `near_building: 12.0`) | One grid cell; a wider band adds air less affected by walls |
| 2026-12-04 | Milestone 7: what-if tool for adding or removing buildings | Uses the model's speed; no new data or training. Results are a demo, not checked against a simulator |
| 2026-12-04 | What-if boxes snap to the grid: a cell is inside when its center is | Same rule on all three axes; the 12 m cells make smaller details impossible |
| 2026-12-04 | Edited areas drop the simulated wind | It no longer matches the buildings, so it must not be shown as truth |
| 2026-12-04 | Comfort classes: street-level mean wind below 2.5 / 4 / 6 m/s = sit / stand / walk, else uncomfortable (Lawson-style); layer at 1.5 m | Approved limits; kept in `whatif:` in the config |
| 2026-12-04 | Comfort map scales speeds to a 10 m/s reference wind at the top of the area (`reference_speed`), using the "before" prediction for both maps | Simulated wind is only ~6 m/s up there, so almost everything was "sit"; speed ratios stay about the same for stronger wind |
| 2026-12-04 | Comfort class changes count only when the scaled speed changed by at least 0.5 m/s (`min_change`) | Removes single-cell flips far from the edit, mostly model noise; chosen without asking, as the user asked to finish Milestone 7 |
| 2026-12-04 | README demo: a 48 x 48 m, 120 m tower at (168, 528) m in lon02, a validation area | Clear corner and wake pattern; the 60 m version changed only 3 cells |
