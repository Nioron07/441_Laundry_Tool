# Test-day results

Each model is scored once on the 91 test days, after its settings are fixed. This file holds those scores as they come in. So far it has one model.

## Chronos-2 zero-shot (scored Dec 11, 2026)

**Result: 1.703 washers / 1.695 dryers,** against 1.953 / 1.918 for Matt's stacked trees on the same 769,319 points per machine type.

- **Setting:** history of 8,192 steps (about 57 days), chosen on validation days in step 4 and committed (`0ac70c4`) before this run. Nothing else was chosen. The model is never trained on our data.
- **Scored ahead of the plan's order.** The plan holds test scoring until step 9. This model was scored early, on Dec 11, because it had nothing left to choose. SARIMA, the CNN and fine-tuned Chronos-2 are still being chosen on validation days only, and must not use these numbers.
- **Not a like-for-like win.** Chronos-2 sees up to 57 days of history at each forecast; Matt's trees see 80 minutes. Part of the gap may come from the longer history and not from the model.

### Checks before the run

| Check | Result |
| --- | --- |
| Origins and dropped candidates | 9,997 and 25,584: match Matt's log |
| Scored points per machine type | 769,319: match |
| Hold last value and typical day | 3.048 / 3.332 and 2.952 / 3.234: match |
| Scored points per hall | Equal to Matt's `by_hall.csv` for all 17 halls |

### Overall

Mean absolute error in machines, washers / dryers.

| Model | Washers | Dryers |
| --- | --- | --- |
| **Chronos-2 zero-shot** | **1.703** | **1.695** |
| Matt's stacked trees | 1.953 | 1.918 |
| Typical day (baseline) | 2.952 | 3.234 |
| Hold last value (baseline) | 3.048 | 3.332 |

### By horizon

Washers / dryers, at selected minutes ahead.

| | 10 | 30 | 60 | 120 | 180 | 360 | 720 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 zero-shot | 0.792 / 0.655 | 1.353 / 0.944 | 1.502 / 1.224 | 1.492 / 1.530 | 1.465 / 1.557 | 1.457 / 1.514 | 1.954 / 1.908 |
| Matt's stacked trees | 0.792 / 0.632 | 1.365 / 0.960 | 1.564 / 1.330 | 1.586 / 1.603 | 1.599 / 1.663 | 1.744 / 1.791 | 2.406 / 2.324 |
| Hold last value | 0.762 / 0.699 | 1.589 / 1.386 | 2.002 / 2.079 | 2.192 / 2.278 | 2.416 / 2.612 | 3.247 / 3.686 | 3.798 / 4.206 |
| Typical day | 2.600 / 2.969 | 2.648 / 2.958 | 2.625 / 2.992 | 2.571 / 2.949 | 2.494 / 2.879 | 2.429 / 2.685 | 3.348 / 3.482 |

- **The gap grows with the horizon.** At 10 and 30 minutes the two models are level (Matt's trees are slightly ahead for dryers at 10 minutes). At 6 hours Chronos-2 is ahead by about 0.28 machines, and at 12 hours by about 0.43.
- **Hold last value is still the best at 10 minutes for washers** (0.762).

### By group of halls

Washers / dryers.

| Group | Scored points | Chronos-2 zero-shot | Matt's stacked trees | Hold last value |
| --- | --- | --- | --- | --- |
| Bousfield | 160,506 | 1.467 / 1.329 | 1.747 / 1.608 | 2.360 / 2.280 |
| 3 long-history halls | 480,646 | 2.015 / 1.977 | 2.316 / 2.251 | 3.566 / 3.847 |
| 14 short-history halls | 288,673 | 1.183 / 1.226 | 1.348 / 1.362 | 2.186 / 2.474 |
| All halls | 769,319 | 1.703 / 1.695 | 1.953 / 1.918 | 3.048 / 3.332 |

The Bousfield row is the one SARIMA will be compared on.

### By hall

Washers / dryers.

| Code | Hall | Scored points | Chronos-2 zero-shot | Matt's stacked trees | Hold last value |
| --- | --- | --- | --- | --- | --- |
| 0 | Allen | 14,168 | 1.929 / 1.732 | 1.983 / 1.703 | 3.606 / 3.661 |
| 1 | Bousfield | 160,506 | 1.467 / 1.329 | 1.747 / 1.608 | 2.360 / 2.280 |
| 3 | Clark Hall | 23,023 | 0.933 / 0.546 | 1.071 / 0.534 | 1.463 / 0.790 |
| 4 | Daniels | 14,168 | 1.067 / 1.148 | 1.153 / 1.250 | 1.832 / 2.146 |
| 5 | FAR | 159,390 | 1.742 / 1.746 | 2.073 / 2.049 | 3.598 / 3.982 |
| 6 | GG | 14,168 | 1.248 / 1.389 | 1.247 / 1.378 | 1.891 / 2.215 |
| 7 | Hopkins | 23,023 | 1.044 / 1.014 | 1.449 / 1.350 | 2.099 / 2.117 |
| 8 | ISR | 28,336 | 1.522 / 1.571 | 1.781 / 1.844 | 3.149 / 3.668 |
| 9 | LAR | 23,023 | 1.183 / 1.504 | 1.649 / 1.873 | 2.231 / 2.950 |
| 10 | Nugent | 30,107 | 1.095 / 1.232 | 1.273 / 1.386 | 1.925 / 2.366 |
| 11 | Orchard Downs | 160,750 | 2.834 / 2.854 | 3.126 / 3.094 | 4.737 / 5.278 |
| 13 | Scott | 28,336 | 0.525 / 0.772 | 0.636 / 0.977 | 1.110 / 1.702 |
| 14 | Sherman | 19,481 | 1.299 / 0.631 | 1.468 / 0.718 | 2.037 / 0.934 |
| 15 | Snyder | 14,168 | 1.663 / 1.961 | 1.592 / 1.836 | 2.867 / 3.699 |
| 16 | TVD | 14,168 | 1.328 / 1.522 | 1.255 / 1.453 | 2.490 / 3.232 |
| 17 | Wassaja | 28,336 | 0.942 / 1.159 | 1.159 / 1.410 | 1.983 / 2.535 |
| 18 | Weston | 14,168 | 1.643 / 1.754 | 1.577 / 1.630 | 3.061 / 3.825 |

- Chronos-2 is ahead of Matt's trees in 13 of 17 halls for washers and 11 of 17 for dryers.
- Matt's trees are ahead for both machine types in Snyder, TVD and Weston, and narrowly in GG. These are among the halls with the fewest test points.
- Chronos-2 is ahead in all three long-history halls.

### How it was run

From `josephs stuff/`:

```
uv run python scripts/test_chronos_zero_shot.py
```

Forecasting took 18 minutes. The forecasts are saved in `runs/test/` (not in git). Matt's figures are from `recursive_eval.log`, `meta_eval.log` and `meta_eval output/by_hall.csv`.
