# Final model metrics

Stacked recursive forecaster (`final_model.py`), 2026-12-12. Meta iteration: washers 4, dryers 4.
Split: fit 309 / validation 55 / test 91 days (Joseph's comparison split). MAE in machines; predictions clipped to [0, capacity] and rounded; forecast MAE pooled over every scored (origin, step) point.

## Rest-of-day forecast, test days, all halls

| Method | washers all | dryers all | 10 min W / D | 30 min W / D | 60 min W / D | 120 min W / D | 180 min W / D | 360 min W / D | 720 min W / D |
|---|---|---|---|---|---|---|---|---|---|
| Stacked model | 1.991 | 1.932 | 0.805 / 0.635 | 1.385 / 0.969 | 1.580 / 1.349 | 1.609 / 1.622 | 1.623 / 1.670 | 1.777 / 1.814 | 2.439 / 2.318 |
| Hold last value | 3.048 | 3.332 | 0.762 / 0.699 | 1.589 / 1.386 | 2.002 / 2.079 | 2.192 / 2.278 | 2.416 / 2.612 | 3.247 / 3.686 | 3.798 / 4.206 |
| Typical day | 2.952 | 3.234 | 2.600 / 2.969 | 2.648 / 2.958 | 2.625 / 2.992 | 2.571 / 2.949 | 2.494 / 2.879 | 2.429 / 2.685 | 3.348 / 3.482 |

## Rest-of-day forecast, test days, by group of halls (washers / dryers MAE)

| Group | Stacked model | Hold last value | Typical day | Points |
|---|---|---|---|---|
| Bousfield | 1.738 / 1.604 | 2.360 / 2.280 | 2.114 / 2.002 | 160506 |
| 3 long-history halls | 2.318 / 2.242 | 3.566 / 3.847 | 3.286 / 3.527 | 480646 |
| 14 short-history halls | 1.446 / 1.415 | 2.186 / 2.474 | 2.396 / 2.744 | 288673 |
| All halls | 1.991 / 1.932 | 3.048 / 3.332 | 2.952 / 3.234 | 769319 |

Groups as in Joseph's tables; they overlap (Bousfield is one of the 3 long-history halls).

## Bousfield (SARIMA comparison), test days

| Method | washers all | dryers all | 10 min W / D | 30 min W / D | 60 min W / D | 120 min W / D | 180 min W / D | 360 min W / D | 720 min W / D |
|---|---|---|---|---|---|---|---|---|---|
| Stacked model | 1.738 | 1.604 | 0.640 / 0.469 | 1.163 / 0.830 | 1.419 / 1.196 | 1.434 / 1.326 | 1.442 / 1.377 | 1.549 / 1.432 | 2.210 / 1.908 |
| Hold last value | 2.360 | 2.280 | 0.601 / 0.511 | 1.339 / 1.087 | 1.750 / 1.561 | 1.843 / 1.662 | 1.993 / 1.849 | 2.462 / 2.364 | 2.924 / 2.854 |
| Typical day | 2.114 | 2.002 | 1.886 / 1.884 | 1.846 / 1.861 | 1.937 / 1.861 | 1.890 / 1.817 | 1.817 / 1.763 | 1.769 / 1.608 | 2.489 / 2.147 |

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
| test Bousfield points, washers | 160506 | 160506 | PASS |
| test hold last value, washers | 3.0479 | 3.048 | PASS |
| test typical day, washers | 2.9519 | 2.952 | PASS |
| test Bousfield hold last value, washers | 2.36 | 2.36 | PASS |
| test spot 10 minutes ago, washers | 0.7672 | 0.767 | PASS |
| test scored points, dryers | 769319 | 769319 | PASS |
| test Bousfield points, dryers | 160506 | 160506 | PASS |
| test hold last value, dryers | 3.3321 | 3.332 | PASS |
| test typical day, dryers | 3.2336 | 3.234 | PASS |
| test Bousfield hold last value, dryers | 2.28 | 2.28 | PASS |
| test spot 10 minutes ago, dryers | 0.6936 | 0.694 | PASS |
| test 3 long-history halls points | 480646 | 480646 | PASS |
| test 3 long-history halls hold last value, washers | 3.5657 | 3.566 | PASS |
| test 3 long-history halls hold last value, dryers | 3.8471 | 3.847 | PASS |
| test 14 short-history halls points | 288673 | 288673 | PASS |
| test 14 short-history halls hold last value, washers | 2.1857 | 2.186 | PASS |
| test 14 short-history halls hold last value, dryers | 2.4744 | 2.474 | PASS |

## Caveats

- Random days, not a forecast of the future: models train on days after some test days.
- Bousfield's washer data has a five-week gap (about Aug 24 - Sep 27, 2026; every washer shows as free). It covers 24 fit, 4 validation and 7 test days and affects every model's Bousfield washer results.
- The stacked model sees 80 minutes of history plus a typical-day profile built from training days.
