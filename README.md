# 3D Urban Microclimate

Predicts the 3D wind around city buildings with a neural network, in about 3.4 seconds on a normal computer.
Because it is fast, it can also answer "what if we build a tower here?" and show how street-level comfort changes.

![Simulated wind, predicted wind and the difference, 10 m above the ground](docs/wind_10m.png)

*A city area the model never trained on (test area `mtr01`), 10 m above the ground.
Left: simulated wind, used as the correct answer. Middle: prediction. Right: red is too fast, blue is too slow.*

## Results
Average over 6 test areas, scored once at the end. Lower is better.

| Error | Where | Simple baseline | This model |
|---|---|---|---|
| Relative error | All air | 0.351 | **0.226** |
| Relative error | Below 21 m | 0.792 | **0.545** |
| Relative error | Within 12 m of buildings | 1.984 | **0.942** |
| Wind-speed error | All air | 1.03 m/s | **0.59 m/s** |
| Wind-speed error | Below 21 m | 0.94 m/s | **0.59 m/s** |
| Wind-speed error | Within 12 m of buildings | 1.76 m/s | **0.65 m/s** |

- **Relative error:** 0 is perfect, and 1 is as bad as predicting no wind.
- **Simple baseline:** the average training wind at each height, the same everywhere outside buildings.
- **Speed:** measured on an i5-10500T without a GPU. The simulator was not timed.

## What if we build a tower?
Add or remove box-shaped buildings, and the model predicts the wind before and after in a few seconds.
Here a 48 m x 48 m, 120 m tall tower is added to a London area (`lon02`, never used for training or testing).

![Predicted street-level wind before and after the tower, and the change](docs/whatif_wind.png)

*Street level (0-3 m). Left and middle: predicted wind before and after; the new tower is orange.
Right: blue is calmer, red is windier.*

![Pedestrian comfort before and after the tower](docs/whatif_comfort.png)

*Pedestrian comfort for a windy day. The tower makes its two sides windier (wind is pushed around its corners)
and the spots just in front of it and behind it calmer, the usual effect of a tall building.*

How the comfort map is made (the numbers are in the `whatif` part of `configs/config.yaml`):
- **Windy day:** speeds are scaled so the wind at the top of the area is 10 m/s, since speed ratios in a city
  stay about the same for stronger wind. The simulated wind there is only about 6 m/s.
- **Classes (Lawson-style):** below 2.5 m/s sit, below 4 stand, below 6 walk, otherwise uncomfortable.
- **Noise filter:** a cell changes class only if its speed changed by at least 0.5 m/s.

```bash
python src/whatif_viewer.py data/processed/cityffd/lon02.pt weights/fno_modes16.pth --modes 16 --crop-size 64 \
    --add 168 528 48 48 120 --comfort comfort.png
```

`--add X Y WIDTH DEPTH HEIGHT` and `--remove X Y WIDTH DEPTH` are in meters from the area's corner and can be repeated.
The notebook `notebooks/whatif_demo.ipynb` walks through the same example.

## Limits
- **Weak next to buildings:** there it is only slightly better than predicting no wind.
- **Not smooth:** the prediction looks blotchy and misses some narrow, fast streams between buildings.
- **One wind only:** one wind speed and direction, average wind without gusts.
- **Simulated data:** accuracy is measured against a simulator, not real wind.
- **Little data:** 18 training areas, and each training setup was tried once.
- **What-if results are unchecked:** no simulator result exists for a changed area. Buildings snap to the 12 m grid,
  and an edit also causes faint changes far away (about 0.1 m/s, even upwind), which is model noise, not physics.

## How it works
- **Input:** a 3D grid with each point's x, y, z position and whether a building is there
- **Output:** wind speed in three directions (u, v, w) at every point
- **Model:** a Fourier Neural Operator (FNO), which learns wind patterns as a mix of waves
- **Grid:** 100 x 100 x 80 cells, each 12 m x 12 m x 3 m
- **Training:** 768 m pieces of the areas and their mirror images, with extra weight on air below 21 m

## Try it
Use Python 3.12, from the project folder:

```bash
pip install -r requirements.txt jupyter
jupyter notebook notebooks/interactive_demo.ipynb
```

The notebook downloads the model (30 MB) and one area (about 110 MB), predicts the wind and scores it.
Its pictures are saved, so you can also just read it. `notebooks/whatif_demo.ipynb` does the same for the tower example.

After that, open the 3D viewer, which has a height slider:

```bash
python src/viewer.py data/processed/cityffd/mtr01.pt weights/fno_modes16.pth --modes 16 --crop-size 64
```

## Train and score it
The full data is about 4.3 GB.

```bash
python src/download_data.py
python src/prepare_data.py
python src/baseline.py
curl -L --create-dirs -o weights/fno_modes16.pth \
    https://github.com/PradeepkrishnaGM/3d-urban-microclimate/releases/download/model-v1/fno_modes16.pth   # skip if you ran the notebook
python src/evaluate.py weights/fno_modes16.pth --modes 16 --crop-size 64
```

The last command scores the 2 tuning areas. The published model was trained on a Kaggle GPU with
`notebooks/kaggle_modes16.ipynb`. `python src/train.py` trains with the defaults in `configs/config.yaml`,
which are different.

For a quick try on random data, no download needed:

```bash
python src/mock_data_generator.py
python src/train.py --mock
```

## Test it
```bash
pytest                 # everything (the picture tests need a display or xvfb-run)
pytest -m "not slow"   # quick tests only
```

## Data and license
The dataset is [CityFFD-UrbanMicroclimate](https://huggingface.co/datasets/UMBE-LAB/CityFFD-UrbanMicroclimate)
by Qin et al. ([paper](https://arxiv.org/abs/2503.19708)), licensed CC BY-NC 4.0 (non-commercial, credit required).
It is not included in this repository. Some areas are left out (see `DECISIONS.md`), so scores cannot be
compared directly with the paper's.
