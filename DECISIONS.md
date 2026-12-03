# Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-03 | Use ready-made CityFFD data, no own simulator | Real city shapes, small download |
| 2026-12-03 | Accept the CC BY-NC 4.0 license | Non-commercial portfolio project |
| 2026-12-03 | Train on Kaggle, Colab as backup | No GPU on the local PC |
| 2026-12-03 | Keep the hidden size at 256, now set through ratios | neuraloperator 2.x dropped the old option |
| 2026-12-03 | Save only tensors in weights files | The library's extra entry could not be loaded back |
| 2026-12-03 | Rename `code.py` to `src/fno_from_scratch.py` | Same name as a built-in Python module |
