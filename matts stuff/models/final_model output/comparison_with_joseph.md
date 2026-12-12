# Final stacked model vs Joseph's models: comparable metrics

Every number is MAE in machines, washers / dryers, on Joseph's split (fit 309 / validation 55 / test 91 days) and his rest-of-day protocol: hourly origins 00:00-22:00 with 80 minutes of history, 10-minute steps to 23:50, predictions clipped to [0, capacity] and rounded, MAE pooled over every scored point. Groups overlap (Bousfield is one of the 3 long-history halls), as in Joseph's tables.

**How this was checked.** The final model's saved forecasts were rescored with Joseph's own loader, origins and `protocol.score`, and the baselines with his `baselines.py`. All 432 numbers (overall, 7 horizons, Bousfield by horizon, 4 groups, 17 halls; validation and test; final model and both baselines) agree with final_model.py's CSVs to within 4e-16, with identical origin and point counts (6,164 / 474,628 validation; 9,997 / 769,319 test). Joseph's numbers are taken from his result files; each one was checked to appear there verbatim.

## Test days, by group of halls

| Model | All halls | Bousfield | 3 long-history halls | 14 short-history halls |
|---|---|---|---|---|
| Stacked trees, final (final_model.py) | 1.991 / 1.932 | 1.738 / 1.604 | 2.318 / 2.242 | 1.446 / 1.415 |
| Stacked trees, earlier (meta_eval.py) | 1.953 / 1.918 | 1.747 / 1.608 | 2.316 / 2.251 | 1.348 / 1.362 |
| Chronos-2 zero-shot | 1.703 / 1.695 | 1.467 / 1.329 | 2.015 / 1.977 | 1.183 / 1.226 |
| Hold last value | 3.048 / 3.332 | 2.360 / 2.280 | 3.566 / 3.847 | 2.186 / 2.474 |
| Typical day | 2.952 / 3.234 | 2.114 / 2.002 | 3.286 / 3.527 | 2.396 / 2.744 |

## Test days, all halls, by horizon (minutes ahead)

| Model | 10 | 30 | 60 | 120 | 180 | 360 | 720 |
|---|---|---|---|---|---|---|---|
| Stacked trees, final (final_model.py) | 0.805 / 0.635 | 1.385 / 0.969 | 1.580 / 1.349 | 1.609 / 1.622 | 1.623 / 1.670 | 1.777 / 1.814 | 2.439 / 2.318 |
| Stacked trees, earlier (meta_eval.py) | 0.792 / 0.632 | 1.365 / 0.960 | 1.564 / 1.330 | 1.586 / 1.603 | 1.599 / 1.663 | 1.744 / 1.791 | 2.406 / 2.324 |
| Chronos-2 zero-shot | 0.792 / 0.655 | 1.353 / 0.944 | 1.502 / 1.224 | 1.492 / 1.530 | 1.465 / 1.557 | 1.457 / 1.514 | 1.954 / 1.908 |
| Hold last value | 0.762 / 0.699 | 1.589 / 1.386 | 2.002 / 2.079 | 2.192 / 2.278 | 2.416 / 2.612 | 3.247 / 3.686 | 3.798 / 4.206 |
| Typical day | 2.600 / 2.969 | 2.648 / 2.958 | 2.625 / 2.992 | 2.571 / 2.949 | 2.494 / 2.879 | 2.429 / 2.685 | 3.348 / 3.482 |

## Validation days, by group of halls

| Model | All halls | Bousfield | 3 long-history halls | 14 short-history halls |
|---|---|---|---|---|
| Stacked trees, final (final_model.py) | 2.084 / 2.003 | 1.760 / 1.451 | 2.380 / 2.270 | 1.618 / 1.583 |
| Chronos-2 zero-shot | 1.872 / 1.845 | 1.500 / 1.177 | 2.076 / 1.973 | 1.550 / 1.643 |
| Hold last value | 3.183 / 3.460 | 2.421 / 2.052 | 3.639 / 3.876 | 2.463 / 2.804 |
| Typical day | 2.984 / 3.240 | 2.215 / 1.956 | 3.402 / 3.617 | 2.327 / 2.647 |

## Validation days, all halls, by horizon (minutes ahead)

| Model | 10 | 30 | 60 | 120 | 180 | 360 | 720 |
|---|---|---|---|---|---|---|---|
| Stacked trees, final (final_model.py) | 0.891 / 0.688 | 1.518 / 1.031 | 1.732 / 1.444 | 1.727 / 1.735 | 1.741 / 1.764 | 1.833 / 1.853 | 2.512 / 2.370 |
| Chronos-2 zero-shot | 0.84 / 0.70 | 1.44 / 1.01 | 1.64 / 1.36 | 1.63 / 1.68 | 1.63 / 1.70 | 1.66 / 1.72 | 2.16 / 2.07 |
| Hold last value | 0.803 / 0.736 | 1.675 / 1.457 | 2.156 / 2.157 | 2.335 / 2.426 | 2.583 / 2.728 | 3.383 / 3.842 | 3.974 / 4.388 |
| Typical day | 2.610 / 2.968 | 2.679 / 2.988 | 2.640 / 2.996 | 2.577 / 2.959 | 2.515 / 2.884 | 2.449 / 2.695 | 3.345 / 3.466 |

Chronos-2's validation by-horizon figures are reported to 2 decimals in Joseph's file.

## Bousfield by horizon (the SARIMA comparison)

Test days. Chronos-2's Bousfield by-horizon numbers are not in Joseph's files yet.

| Model | All | 10 | 30 | 60 | 120 | 180 | 360 | 720 |
|---|---|---|---|---|---|---|---|---|
| Stacked trees, final (final_model.py) | 1.738 / 1.604 | 0.640 / 0.469 | 1.163 / 0.830 | 1.419 / 1.196 | 1.434 / 1.326 | 1.442 / 1.377 | 1.549 / 1.432 | 2.210 / 1.908 |
| Hold last value | 2.360 / 2.280 | 0.601 / 0.511 | 1.339 / 1.087 | 1.750 / 1.561 | 1.843 / 1.662 | 1.993 / 1.849 | 2.462 / 2.364 | 2.924 / 2.854 |
| Typical day | 2.114 / 2.002 | 1.886 / 1.884 | 1.846 / 1.861 | 1.937 / 1.861 | 1.890 / 1.817 | 1.817 / 1.763 | 1.769 / 1.608 | 2.489 / 2.147 |

Validation days. Chronos-2's Bousfield by-horizon numbers are not in Joseph's files yet.

| Model | All | 10 | 30 | 60 | 120 | 180 | 360 | 720 |
|---|---|---|---|---|---|---|---|---|
| Stacked trees, final (final_model.py) | 1.760 / 1.451 | 0.655 / 0.452 | 1.225 / 0.721 | 1.529 / 1.093 | 1.474 / 1.281 | 1.454 / 1.282 | 1.506 / 1.285 | 2.221 / 1.688 |
| Hold last value | 2.421 / 2.052 | 0.651 / 0.478 | 1.417 / 0.953 | 1.890 / 1.503 | 1.924 / 1.669 | 2.024 / 1.689 | 2.468 / 2.083 | 3.011 / 2.439 |
| Typical day | 2.215 / 1.956 | 1.923 / 1.769 | 1.897 / 1.782 | 2.025 / 1.806 | 1.958 / 1.778 | 1.894 / 1.712 | 1.818 / 1.526 | 2.567 / 2.036 |

## Test days, by hall

| Code | Hall | Points | Stacked trees, final (final_model.py) | Chronos-2 zero-shot | Hold last value |
|---|---|---|---|---|---|
| 0 | Allen | 14,168 | 1.971 / 1.767 | 1.929 / 1.732 | 3.606 / 3.661 |
| 1 | Bousfield | 160,506 | 1.738 / 1.604 | 1.467 / 1.329 | 2.360 / 2.280 |
| 3 | Clark Hall | 23,023 | 1.168 / 0.589 | 0.933 / 0.546 | 1.463 / 0.790 |
| 4 | Daniels | 14,168 | 1.108 / 1.260 | 1.067 / 1.148 | 1.832 / 2.146 |
| 5 | FAR | 159,390 | 2.073 / 2.013 | 1.742 / 1.746 | 3.598 / 3.982 |
| 6 | GG | 14,168 | 1.263 / 1.355 | 1.248 / 1.389 | 1.891 / 2.215 |
| 7 | Hopkins | 23,023 | 1.580 / 1.417 | 1.044 / 1.014 | 2.099 / 2.117 |
| 8 | ISR | 28,336 | 1.957 / 1.850 | 1.522 / 1.571 | 3.149 / 3.668 |
| 9 | LAR | 23,023 | 1.806 / 2.026 | 1.183 / 1.504 | 2.231 / 2.950 |
| 10 | Nugent | 30,107 | 1.388 / 1.442 | 1.095 / 1.232 | 1.925 / 2.366 |
| 11 | Orchard Downs | 160,750 | 3.141 / 3.105 | 2.834 / 2.854 | 4.737 / 5.278 |
| 13 | Scott | 28,336 | 0.827 / 1.162 | 0.525 / 0.772 | 1.110 / 1.702 |
| 14 | Sherman | 19,481 | 1.492 / 0.718 | 1.299 / 0.631 | 2.037 / 0.934 |
| 15 | Snyder | 14,168 | 1.597 / 1.901 | 1.663 / 1.961 | 2.867 / 3.699 |
| 16 | TVD | 14,168 | 1.271 / 1.426 | 1.328 / 1.522 | 2.490 / 3.232 |
| 17 | Wassaja | 28,336 | 1.343 / 1.424 | 0.942 / 1.159 | 1.983 / 2.535 |
| 18 | Weston | 14,168 | 1.593 / 1.655 | 1.643 / 1.754 | 3.061 / 3.825 |

Chronos-2 zero-shot is ahead of the final stacked model in 14 of 17 halls for washers and 13 of 17 for dryers.

## What is and is not comparable

- **Comparable:** every row above uses the same days, origins, scored points, clipping, rounding and pooling. The final model's numbers come out identical under Joseph's scoring code.
- **Which stacked-tree numbers to cite:** the final model (final_model.py) chooses everything on Joseph's 55 validation days and is refit on all 364 training days, as Joseph's rules require for every model. The earlier numbers (1.953 / 1.918, from meta_eval.py) came from a model that chose its meta iteration on a different set of 72 training days. Both are honest test scores, but only the final model follows the shared selection rule, and only it has validation-day numbers to set beside Joseph's validation results.
- **Validation numbers are comparable too:** the final model's validation row comes from the models trained on the 309 fit days only, with the typical-day profile from fit days, which matches how Joseph's models are chosen.
- **History seen differs by model, by design:** the stacked trees see 80 minutes plus a typical-day profile from training days; Chronos-2 zero-shot sees up to 8,192 steps (about 57 days) of real history, which can include earlier held-out days.
- **One-step (spot) prediction:** only the stacked trees were scored on it (final_model output/test_spot.csv); Joseph's plan skips it. The closest shared number is the 10-minute column of the forecast tables, which uses hourly origins only.
- **Bousfield washers** have a five-week data gap (about Aug 24 - Sep 27, 2026) that affects every model's Bousfield washer results.
