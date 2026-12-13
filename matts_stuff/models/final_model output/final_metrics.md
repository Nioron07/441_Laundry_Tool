# Final model metrics

Stacked recursive forecaster (`final_model.py`), 2026-12-12. Meta iteration: washers 4, dryers 4.
Split: fit 309 / validation 55 / test 91 days (Joseph's comparison split). MAE in machines; predictions clipped to [0, capacity] and rounded; forecast MAE pooled over every scored (origin, step) point.

## Rest-of-day forecast, validation days, all halls

| Method | washers all | dryers all | 10 min W / D | 30 min W / D | 60 min W / D | 120 min W / D | 180 min W / D | 360 min W / D | 720 min W / D |
|---|---|---|---|---|---|---|---|---|---|
| Stacked model | 2.084 | 2.003 | 0.891 / 0.688 | 1.518 / 1.031 | 1.732 / 1.444 | 1.727 / 1.735 | 1.741 / 1.764 | 1.833 / 1.853 | 2.512 / 2.370 |
| Hold last value | 3.183 | 3.460 | 0.803 / 0.736 | 1.675 / 1.457 | 2.156 / 2.157 | 2.335 / 2.426 | 2.583 / 2.728 | 3.383 / 3.842 | 3.974 / 4.388 |
| Typical day | 2.984 | 3.240 | 2.610 / 2.968 | 2.679 / 2.988 | 2.640 / 2.996 | 2.577 / 2.959 | 2.515 / 2.884 | 2.449 / 2.695 | 3.345 / 3.466 |

## Rest-of-day forecast, test days, all halls

| Method | washers all | dryers all | 10 min W / D | 30 min W / D | 60 min W / D | 120 min W / D | 180 min W / D | 360 min W / D | 720 min W / D |
|---|---|---|---|---|---|---|---|---|---|
| Stacked model | 1.991 | 1.932 | 0.805 / 0.635 | 1.385 / 0.969 | 1.580 / 1.349 | 1.609 / 1.622 | 1.623 / 1.670 | 1.777 / 1.814 | 2.439 / 2.318 |
| Hold last value | 3.048 | 3.332 | 0.762 / 0.699 | 1.589 / 1.386 | 2.002 / 2.079 | 2.192 / 2.278 | 2.416 / 2.612 | 3.247 / 3.686 | 3.798 / 4.206 |
| Typical day | 2.952 | 3.234 | 2.600 / 2.969 | 2.648 / 2.958 | 2.625 / 2.992 | 2.571 / 2.949 | 2.494 / 2.879 | 2.429 / 2.685 | 3.348 / 3.482 |

## Rest-of-day forecast, test days, by group of halls (washers / dryers MAE)

| Group | Stacked model | Hold last value | Typical day | Points |
|---|---|---|---|---|
| 3 long-history halls | 2.318 / 2.242 | 3.566 / 3.847 | 3.286 / 3.527 | 480646 |
| 14 short-history halls | 1.446 / 1.415 | 2.186 / 2.474 | 2.396 / 2.744 | 288673 |
| All halls | 1.991 / 1.932 | 3.048 / 3.332 | 2.952 / 3.234 | 769319 |

Groups as in Joseph's tables. The 3 long-history halls are Bousfield, FAR and Orchard Downs.

## Spot prediction (one step, 10 minutes ahead of real history), validation days

| Method | washers MAE | washers RMSE | washers BIAS | dryers MAE | dryers RMSE | dryers BIAS |
|---|---|---|---|---|---|---|
| Stacked model | 0.909 | 1.677 | 0.150 | 0.688 | 1.288 | 0.101 |
| General base model | 0.789 | 1.605 | 0.126 | 0.619 | 1.220 | 0.076 |
| 10 minutes ago | 0.818 | 1.710 | 0.003 | 0.727 | 1.475 | 0.002 |
| Typical day | 2.714 | 4.266 | 1.307 | 3.036 | 4.738 | 1.339 |

## Spot prediction (one step, 10 minutes ahead of real history), test days

| Method | washers MAE | washers RMSE | washers BIAS | dryers MAE | dryers RMSE | dryers BIAS |
|---|---|---|---|---|---|---|
| Stacked model | 0.826 | 1.580 | 0.117 | 0.645 | 1.255 | 0.069 |
| General base model | 0.736 | 1.538 | 0.113 | 0.590 | 1.195 | 0.059 |
| 10 minutes ago | 0.767 | 1.640 | 0.001 | 0.694 | 1.447 | 0.002 |
| Typical day | 2.675 | 4.192 | 1.110 | 3.017 | 4.654 | 1.060 |

Reference: blend_gb.py, the best earlier one-step model, scored 0.738 washers / 0.592 dryers on the same test rows.

## Checks against Joseph's reproduced numbers

| Check | Got | Expected | Result |
|---|---|---|---|
| test origins | 9997 | 9997 | PASS |
| test scored points, washers | 769319 | 769319 | PASS |
| test hold last value, washers | 3.0479 | 3.048 | PASS |
| test typical day, washers | 2.9519 | 2.952 | PASS |
| test spot 10 minutes ago, washers | 0.7672 | 0.767 | PASS |
| test scored points, dryers | 769319 | 769319 | PASS |
| test hold last value, dryers | 3.3321 | 3.332 | PASS |
| test typical day, dryers | 3.2336 | 3.234 | PASS |
| test spot 10 minutes ago, dryers | 0.6936 | 0.694 | PASS |
| test 3 long-history halls points | 480646 | 480646 | PASS |
| test 3 long-history halls hold last value, washers | 3.5657 | 3.566 | PASS |
| test 3 long-history halls hold last value, dryers | 3.8471 | 3.847 | PASS |
| test 14 short-history halls points | 288673 | 288673 | PASS |
| test 14 short-history halls hold last value, washers | 2.1857 | 2.186 | PASS |
| test 14 short-history halls hold last value, dryers | 2.4744 | 2.474 | PASS |
| validation origins | 6164 | 6164 | PASS |
| validation scored points, washers | 474628 | 474628 | PASS |
| validation hold last value, washers | 3.1827 | 3.183 | PASS |
| validation typical day, washers | 2.9845 | 2.984 | PASS |
| validation scored points, dryers | 474628 | 474628 | PASS |
| validation hold last value, dryers | 3.46 | 3.46 | PASS |
| validation typical day, dryers | 3.2402 | 3.24 | PASS |

## Caveats

- Random days, not a forecast of the future: models train on days after some test days.
- Bousfield's washer data has a five-week gap (about Aug 24 - Sep 27, 2026; every washer shows as free). It covers 24 fit, 4 validation and 7 test days and affects every model's washer results for Bousfield, and through it the pooled washer results.
- The stacked model sees 80 minutes of history plus a typical-day profile built from training days.
