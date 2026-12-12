# Setup test results (plan steps 1 to 3)

Run on Dec 10, 2026, on the project laptop (RTX 5070 Ti, 12 GB, under WSL). These are checks of the data pipeline and of how long things take. No model has been trained for real, no setting has been chosen, and no model has been scored on test days.

## Summary

- **The loader and scoring are correct.** The project's own code reproduces all of Matt's baseline numbers exactly.
- **Chronos-2 zero-shot is fast.** Every validation origin can be forecast in 2 to 13 minutes, depending on how much history the model is given.
- **Chronos-2 fine-tuning works** with LoRA, a long history and held-out days hidden. At a one-week history it runs about 7,000 steps an hour.
- **SARIMA trains slowly but workably** with `statsmodels`: 1.3 minutes per training run on 8 weeks of data and 15.3 minutes on the whole series. Forecasting from it is cheap. Fits must be told to return only the parameters, or the system kills them for memory.
- **Decision (Dec 10):** SARIMA stays on `statsmodels` as planned, with 16 order combinations per series trained on all fit days.
- **Correction:** the first version of this file said one SARIMA likelihood evaluation takes 28 seconds and a grid was out of reach. That timing did not reproduce; the real figure is 1.6 seconds. Section 4 has the corrected numbers.

## 1. Loader check

`uv run python -m josephs_stuff.check_baselines` compares 33 numbers with Matt's logs. All match.

| | Washers MAE | Dryers MAE | Origins | Scored points |
| --- | --- | --- | --- | --- |
| Hold last value, test days | 3.048 | 3.332 | 9,997 | 769,319 |
| Typical day, test days | 2.952 | 3.234 | 9,997 | 769,319 |
| Hold last value, validation days | 3.183 | 3.460 | 6,164 | 474,628 |
| Typical day, validation days | 2.984 | 3.240 | 6,164 | 474,628 |

- Hold last value also matches Matt's log at all seven reported horizons (10 min to 12 h), for both machine types.
- 25,584 candidate test origins are dropped for lacking history, the same count as in Matt's log.
- Scoring these two baselines on test days is the one use of test days the plan allows before the final evaluation.

Hold last value by group of halls, test days (washers / dryers): Bousfield 2.360 / 2.280, the 3 long-history halls 3.566 / 3.847, the 14 short-history halls 2.186 / 2.474.

## 2. Chronos-2, zero-shot

Script: `scripts/step3_chronos_timing.py zero`

**The installed model:** `amazon/chronos-2`, 119.5M parameters. History up to 8,192 steps, input blocks of 16 steps, forecasts up to 1,024 steps, 21 quantiles. This matches the published config.

**Timing,** measured on 512 randomly sampled validation origins and scaled up:

| History given | Time for the sample | All 6,164 validation origins | All 9,997 test origins | Peak GPU memory |
| --- | --- | --- | --- | --- |
| 1 day (144 steps) | 9.7 s | 1.9 min | 3.1 min | 0.7 GB |
| 1 week (1,008 steps) | 9.9 s | 2.0 min | 3.2 min | 1.4 GB |
| 4 weeks (4,032 steps) | 32.9 s | 6.6 min | 10.7 min | 3.8 GB |
| Maximum (8,192 steps, about 57 days) | 66.0 s | 13.2 min | 21.5 min | 7.1 GB |

**Sanity check of the wiring.** The script also scored the sample, to confirm the inputs and outputs were connected correctly. These are previews on 512 of 6,164 validation origins, not the selection result; step 4 runs every validation origin and makes the choice.

| | Washers MAE | Dryers MAE |
| --- | --- | --- |
| Hold last value, same sample | 3.122 | 3.407 |
| Chronos-2, 1 day of history | 2.682 | 2.930 |
| Chronos-2, 1 week | 1.836 | 1.799 |
| Chronos-2, 4 weeks | 1.823 | 1.785 |
| Chronos-2, maximum | 1.821 | 1.780 |

- One day of history is clearly worse than one week, which fits the finding that a one-day history loses the weekday.
- Beyond one week the differences on this sample are small.

## 3. Chronos-2, fine-tuning trial

Script: `scripts/step3_chronos_timing.py tune`

**Setup:** LoRA, 17 training series (one per hall, 4,122 to 65,510 steps long), validation and test days set to missing, forecast length 143 steps.

**Memory and speed** (20-step runs, with GPU memory capped at 90%):

| History | Batch (series) | Result |
| --- | --- | --- |
| 1 week | 64 | 0.52 s per step, 4.1 GB |
| 1 week | 128 | 0.50 s per step, 7.8 GB |
| 1 week | 256 | Does not fit |
| 4 weeks | 64 | Does not fit under the cap. Without the cap it ran at 11.9 GB and 4.29 s per step |
| 4 weeks | 128, 256 | Does not fit |

A batch counts every series, and each hall window is four series (two targets, two calendar inputs), so a batch of 128 is 32 hall windows.

**End-to-end run:** 300 steps at learning rate 1e-5, one-week history, batch 128. It took 138 seconds.

- The training loss fell from 2.18 to 1.70.
- The error on the 512-origin validation sample did not change: 1.836 / 1.799 before, 1.830 / 1.800 after.
- The run is too short to say whether fine-tuning helps. It shows only that the recipe runs.

**Findings that affect the real runs:**

- **Out-of-memory runs do not fail under WSL.** They spill into system memory and run about 40 times slower (18.9 s per step instead of 0.5). Every training script should set `torch.cuda.set_per_process_memory_fraction(0.9)` so oversized settings fail quickly.
- **Halls are sampled equally.** The library draws each training window from a randomly picked hall, so the 14 newer halls weigh far more in fine-tuning than their share of the data.
- **Known-future inputs need the library's helper.** Training inputs must be built with `chronos.chronos2.preprocess.from_list_of_dicts(..., known_covariates_names=[...])`.
- **A four-week history would need a batch of 32 or less,** and is about eight times slower per step than one week.

## 4. SARIMA

**SARIMA was dropped on Dec 12 and never trained for real.** The three scripts named in this section, the `models/sarima/` folder and the `statsmodels` package were removed from the project that day; the scripts remain in the git history. The measurements below are kept as the record of why.

**Estimation with `statsmodels`** (script: `scripts/step3_sarima_timing.py`)

- Model: SARIMA(1,0,1)x(0,1,1,144) on Bousfield washers, the most recent 8 weeks (8,064 points, 3,632 of them missing because held-out days are hidden).
- One likelihood evaluation takes 1.6 to 1.9 seconds on the 8 weeks, and 14 to 18 seconds on the whole series (65,520 points, 21,056 missing). Choosing starting values takes 0.2 seconds.
- A full training run on the 8 weeks takes 1.3 minutes.
- A full training run on the whole series takes 15.3 minutes.
- **Memory.** By default `statsmodels` ends a fit by building a results object that stores a 146-by-146 table for every time step: about 12 GB for 8 weeks and far more for the whole series. This machine has 15 GB, and the system killed two runs for it. Every fit must pass `return_params=True`, which skips that object and changes nothing else. The forecasting pass over the whole series must likewise be told not to keep those tables.
- **The seasonal term sits at the edge of its range.** Both runs estimate the seasonal moving-average term at exactly -1.0 (8 weeks: 0.78, 0.15, -1.0; whole series: 0.77, 0.14, -1.0). That usually means differencing by one day removes more than it should, because the daily pattern is close to fixed. It bears on the choice of D in step 5.
- **Correction.** The first version of this section reported 28.3 seconds per evaluation and estimated 45 minutes or more per fit. The 28-second timing did not reproduce on any later run and was about 18 times too slow; the cause is unknown. It was reported without being repeated.
- Every order with a seasonal term has the same internal size (145 or 146 values) when the series is differenced beforehand, so they cost about the same per evaluation. Orders with no seasonal term are tiny and train in seconds. An earlier claim here that a seasonal autoregressive term doubles the size was an assumption and is wrong.
- The planned grid of 16 order combinations per series is 24 slow runs in all: about 6 hours of background time on the whole series if each takes about as long as this one, or under an hour on 8 weeks.
- The most recent 8 weeks are a poor window for washers: about three and a half of them fall in the gap in Bousfield's washer data.

**Forecasting from every origin** (script: `scripts/step3_sarima_origin_check.py`)

- With fixed parameters, one pass over the series gives the model's state at every time step. A forecast from any origin is that state stepped forward 143 times.
- This shortcut gives exactly the same numbers as `statsmodels`' own forecast at three test origins (largest difference 0).
- It costs about 1 millisecond per origin. The one pass costs 26.5 seconds per 2,016 points, about 14 minutes for the whole series. (This pass keeps the differencing inside the model so that it forecasts the series itself, which makes it slower per point than a training evaluation.)

**`statsforecast` as a faster alternative** (script: `scripts/step3_statsforecast_timing.py`, run in a throwaway environment)

- It does not work on this data. The `CSS` method fails with a division by zero on series with missing days. The `CSS-ML` method finishes in 77 to 193 seconds but returns every coefficient as exactly zero.
- Its per-origin forecast takes 5.5 to 6.8 seconds, which would be over 3 hours for Bousfield's test origins.
- It is not added to the project.

**Decision:** SARIMA is estimated with `statsmodels` as originally planned: 16 order combinations per series (each of p, q, P, Q is 0 or 1), trained on all of Bousfield's fit days in the background.

**A hand-written estimator was tried and dropped.** On Dec 10 a faster conditional-sum-of-squares estimator was written, because of the wrong 28-second figure. It trained in about a second and matched `statsmodels` when no days were hidden, but with a third of the days hidden its estimates of moving-average terms were biased. Once the timing was corrected there was no reason to keep it, and it was removed.

## How to rerun

```
uv run python -m josephs_stuff.check_baselines
uv run python scripts/step3_chronos_timing.py zero
uv run python scripts/step3_chronos_timing.py tune
```

The first Chronos-2 run downloads the model from Hugging Face. The SARIMA scripts are no longer in the project.
