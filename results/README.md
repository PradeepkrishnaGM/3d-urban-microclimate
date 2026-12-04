# Results

## `test_scores.csv`
Final scores on the 6 test areas, one row per area and method (baseline or model), scored once at the end.
`rel_l2` is the relative error (0 is perfect, 1 is as bad as predicting no wind), `mae` is the mean wind-speed
error in m/s. `all` is all air, `low` is below 21 m, `near` is within 12 m of a building. `seconds` is the model's
prediction time on an i5-10500T CPU. The averages are in the main README.

## `training/`
The training history of each full run, in order. Columns: `epoch`, `train` (training loss), `val` (relative error
on the 2 tuning areas, all air), `val_low` (the same below 21 m) and `seconds` since the start.

| File | Run |
|---|---|
| `1_colab_whole_areas.csv` | First run on whole areas (Colab) |
| `2_colab_whole_areas_longer.csv` | The same setup, trained longer (Colab) |
| `3_kaggle_768m_pieces.csv` | Training on 768 m pieces (64 cells) |
| `4_kaggle_pieces_near_ground_weight.csv` | Pieces, plus extra weight on air below 21 m (0.5), 40 epochs |
| `5_kaggle_modes16_chosen.csv` | As run 4 with 16 Fourier modes: the published model (round 15) |

The raw console logs are not kept: they are mostly progress bars, and their numbers are in these files.
