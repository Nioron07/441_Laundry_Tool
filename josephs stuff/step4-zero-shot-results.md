# Step 4 results: Chronos-2 zero-shot on validation days

Run on Dec 10, 2026, on the project laptop (RTX 5070 Ti, 12 GB, under WSL). The pretrained Chronos-2 was run without any training on every validation origin, at four history lengths. No test day was scored.

## Summary

- **Chosen history length: the model's maximum, 8,192 steps (about 57 days).** It has the lowest validation error, 1.872 washers / 1.845 dryers.
- **The three long lengths are nearly tied.** One week, four weeks and the maximum are within 0.023 of each other on the averaged error. The maximum beats four weeks by 0.003.
- **One day is clearly worse** (2.701 / 2.908), which fits the earlier finding that a one-day history loses the weekday.
- **Chronos-2 beats both baselines at every length of a week or more,** by more than 1 machine on average.
- **These are validation numbers.** Matt's stacked trees score 1.953 / 1.918 on test days, which is a different set of days, so the two are not yet comparable.

## Setup

- **Model:** `amazon/chronos-2`, pretrained weights, no training on our data.
- **Origins:** all 6,164 validation origins (hourly, 00:00 to 22:00, 55 validation days, 17 halls). 474,628 scored points per machine type.
- **Inputs per origin:** the hall's washers and dryers as fraction free, forecast jointly, with real history up to the origin; time of day and weekday for the history and for the steps ahead. No hall input.
- **History:** real past data, which may include earlier validation or test days as inputs, as the plan's shared rules allow. Halls with less history than the length being tried pass what they have.
- **Scoring:** the shared function. The median forecast is converted to machines, clipped to capacity and rounded; steps past 23:50 are dropped.
- **Choice rule:** the lowest error with washers and dryers averaged. No tie-break towards shorter lengths (decided Dec 10).

## Checks before the run

| Check | Result |
| --- | --- |
| Origin and point counts match the reference | 6,164 and 474,628: match |
| Hold last value reproduces on the same origins | 3.183 / 3.460: match |
| Typical day reproduces on the same origins | 2.984 / 3.240: match |
| Leak test: replace all data after an origin and forecast again | Forecast changed by exactly 0 |

The leak test used the 3 origins that share one origin time, at a one-week history. It is a small test.

## Error by history length

Mean absolute error in machines, pooled over all scored points on validation days.

| History | Washers | Dryers | Averaged | Run time | Peak GPU memory |
| --- | --- | --- | --- | --- | --- |
| 1 day (144 steps) | 2.701 | 2.908 | 2.805 | 0.2 min | 0.7 GB |
| 1 week (1,008) | 1.889 | 1.874 | 1.881 | 0.9 min | 1.4 GB |
| 4 weeks (4,032) | 1.874 | 1.849 | 1.861 | 3.3 min | 3.8 GB |
| **Maximum (8,192, about 57 days)** | **1.872** | **1.845** | **1.859** | 6.3 min | 7.1 GB |
| Hold last value (baseline) | 3.183 | 3.460 | 3.321 | | |
| Typical day (baseline) | 2.984 | 3.240 | 3.112 | | |

The run times are half or less of what step 3 estimated from a 512-origin sample.

## Error by horizon

Washers / dryers, at selected minutes ahead.

| | 10 | 30 | 60 | 120 | 180 | 360 | 720 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 day | 0.86 / 0.74 | 1.63 / 1.29 | 1.99 / 1.83 | 2.16 / 2.26 | 2.35 / 2.54 | 2.95 / 3.30 | 2.98 / 3.26 |
| 1 week | 0.83 / 0.69 | 1.45 / 1.00 | 1.67 / 1.34 | 1.66 / 1.71 | 1.67 / 1.72 | 1.68 / 1.74 | 2.16 / 2.06 |
| 4 weeks | 0.84 / 0.69 | 1.44 / 0.99 | 1.64 / 1.33 | 1.63 / 1.68 | 1.63 / 1.69 | 1.65 / 1.72 | 2.15 / 2.08 |
| Maximum | 0.84 / 0.70 | 1.44 / 1.01 | 1.64 / 1.36 | 1.63 / 1.68 | 1.63 / 1.70 | 1.66 / 1.72 | 2.16 / 2.07 |
| Hold last value | 0.80 / 0.74 | 1.67 / 1.46 | 2.16 / 2.16 | 2.34 / 2.43 | 2.58 / 2.73 | 3.38 / 3.84 | 3.97 / 4.39 |
| Typical day | 2.61 / 2.97 | 2.68 / 2.99 | 2.64 / 3.00 | 2.58 / 2.96 | 2.52 / 2.88 | 2.45 / 2.69 | 3.34 / 3.47 |

- At 10 minutes ahead, hold last value is slightly better than Chronos-2 for washers (0.80 against 0.84) and slightly worse for dryers.
- From 30 minutes on, Chronos-2 with a week or more of history is ahead of both baselines at every horizon shown.

## Error by group of halls

Washers / dryers.

| | Bousfield | 3 long-history halls | 14 short-history halls | All halls |
| --- | --- | --- | --- | --- |
| Origins | 1,265 | 3,772 | 2,392 | 6,164 |
| 1 day | 2.078 / 1.763 | 3.074 / 3.244 | 2.113 / 2.379 | 2.701 / 2.908 |
| 1 week | 1.532 / 1.220 | 2.108 / 2.017 | 1.544 / 1.648 | 1.889 / 1.874 |
| 4 weeks | 1.495 / 1.175 | 2.080 / 1.979 | 1.549 / 1.643 | 1.874 / 1.849 |
| Maximum | 1.500 / 1.177 | 2.076 / 1.973 | 1.550 / 1.643 | 1.872 / 1.845 |
| Hold last value | 2.421 / 2.052 | 3.639 / 3.876 | 2.463 / 2.804 | 3.183 / 3.460 |
| Typical day | 2.215 / 1.956 | 3.402 / 3.617 | 2.327 / 2.647 | 2.984 / 3.240 |

The gain from going beyond one week comes from the three long-history halls. The 14 short-history halls barely change; they have only 29 to 63 days of data in total.

## Error by hall at the chosen length

Washers / dryers, Chronos-2 at the maximum history next to hold last value.

| Code | Hall | Origins | Chronos-2 zero-shot | Hold last value |
| --- | --- | --- | --- | --- |
| 0 | Allen | 138 | 2.110 / 1.900 | 3.670 / 3.708 |
| 1 | Bousfield | 1,265 | 1.500 / 1.177 | 2.421 / 2.052 |
| 3 | Clark Hall | 184 | 1.128 / 0.571 | 1.603 / 0.866 |
| 4 | Daniels | 138 | 1.299 / 1.535 | 1.873 / 2.232 |
| 5 | FAR | 1,242 | 1.707 / 1.799 | 3.514 / 4.095 |
| 6 | GG | 138 | 1.020 / 1.229 | 1.378 / 1.864 |
| 7 | Hopkins | 184 | 1.504 / 1.460 | 2.462 / 2.537 |
| 8 | ISR | 207 | 2.496 / 2.650 | 4.079 / 4.647 |
| 9 | LAR | 184 | 1.565 / 1.655 | 2.419 / 3.054 |
| 10 | Nugent | 207 | 1.701 / 2.026 | 2.580 / 3.187 |
| 11 | Orchard Downs | 1,265 | 3.015 / 2.941 | 4.980 / 5.486 |
| 13 | Scott | 207 | 0.868 / 1.325 | 1.500 / 2.252 |
| 14 | Sherman | 184 | 1.389 / 0.721 | 1.924 / 0.953 |
| 15 | Snyder | 138 | 1.544 / 1.999 | 2.651 / 3.577 |
| 16 | TVD | 138 | 1.377 / 1.561 | 2.457 / 3.064 |
| 17 | Wassaja | 207 | 1.847 / 2.342 | 2.834 / 3.621 |
| 18 | Weston | 138 | 1.706 / 1.865 | 2.961 / 3.712 |

Chronos-2 is ahead of hold last value in every hall, for both machine types.

## What carries into later steps

- **Zero-shot Chronos-2 is frozen at 8,192 steps.** Step 9 scores it once on test days at this length. Step 3 estimated that run at about 22 minutes; going by this run it should be nearer 10.
- **Fine-tuned Chronos-2 chooses its own length** between 1 day and 1 week in step 7. Zero-shot at one week scores 1.889 / 1.874 on validation, which is the like-for-like number to put next to the fine-tuned model if it lands on one week.
- **The saved forecasts** for all four lengths are in `runs/step4/` (not in git).

## How to rerun

From `josephs stuff/`:

```
uv run python scripts/step4_chronos_zero_shot.py
```

It takes about 12 minutes, most of it at the two longest histories.
