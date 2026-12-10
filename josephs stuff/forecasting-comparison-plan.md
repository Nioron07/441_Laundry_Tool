# Forecasting model comparison: handoff plan

Revised Dec 10, 2026 (second revision). This version folds in the check of the plan against Matt's code, logs and data, and records three decisions: Bousfield is the SARIMA hall, every trained model matches Matt's setup as closely as possible, and zero-shot Chronos-2 uses a long context. Nothing has been built yet.

## Notes for the implementing agent

- Follow the "Order of work" section step by step.
- Do not score any model on the test days before step 9. Reproducing Matt's two model-free baselines on test days (step 2) is the one exception, because it only checks the loader.
- The "Open questions" section lists things not yet known. Resolve the ones marked "check in code or docs" yourself and report what you found. Ask the user about the ones marked "user decision"; use the stated default if the user is unavailable.
- Library argument names and Chronos-2 limits in this plan come from documentation searches and memory and have not been verified. Check the installed versions before relying on them.
- Facts about Matt's setup below were reproduced from his code, logs and the rebuilt dataset on Dec 10. If the data disagrees with this file, trust the data and say so.
- Python on this machine: the system interpreter has no packages. Use `uv` (for example `uv run --with pandas ...`) or a project environment created with it.

## Summary

Four model families are compared against a colleague's (Matt's) tree models on laundry-machine availability across residence halls. Every model uses Matt's exact day split and his rest-of-day forecast protocol, so all results sit in one table.

Decisions already made:

- **Match Matt's split and protocol.** Random held-out days, not chronological blocks. A chronological test block would mostly measure halls that training never saw, and would force Matt to rerun everything.
- **Match Matt's setup wherever a model allows it.** Same target, same loss weighting, same 80 minutes of history at the origin, same post-processing and scoring. Each place a model cannot match is listed under "Risks and caveats".
- **Fit / validation / test by day.** Fit on 309 days, choose settings on 55 validation days, refit on all 364 training days, score the 91 test days once.
- **Hyperparameters come from the data or from validation error.** AIC is not used for selection.
- **MAE is the primary metric,** computed the way Matt computes it.
- **Foundation model is Chronos-2,** not Chronos-Bolt.
- **SARIMA is fit on Bousfield only,** one model per machine type.
- **Zero-shot Chronos-2 uses a long context.** It is never trained on this data, so its context is its only knowledge of a hall. This is the one deliberate departure from Matt's 80 minutes.

## The data and Matt's setup

- **Source:** private export from the Facilities Department. Per-minute machine availability per hall, derived from machine-start events (a start occupies a washer for 45 minutes and a dryer for 60).
- **Series:** 17 halls x 2 machine types (washers, dryers) = 34 series. Busey-Evans and PAR are excluded because each lacks one machine type.
- **Rows:** 2,807,581 after keeping only rows where washers, dryers and all four lags (10/30/60/90 minutes ago) exist. This is `machine_counts_per_minute_v2.csv`.
- **Date range:** 2025-08-01 to 2026-10-29, 455 days with no missing days. (The last test day is 2026-10-25.)
- **History is uneven.** Bousfield, FAR and Orchard Downs have about 15 months (70% of rows). The other 14 halls start between 2026-08-28 and 2026-10-01 and have 29 to 63 days.
- **Pooled models.** Matt trains one model per machine type on all halls together, with hall as a categorical input. There is no per-hall model.
- **Target:** fraction of machines free (count / hall capacity).
- **Loss and weighting:** absolute error on the fraction (`reg:absoluteerror`), with each row's `sample_weight` set to its hall's capacity for that machine type. Weighted fraction error therefore equals error in machines. See `blend_gb.py:140` and `stack_gb.py:121`. Capacities are in `matts stuff/models/hall_capacity.csv`.
- **Training rows:** every minute of every training day, not only the 10-minute marks.
- **Inputs Matt's trees use beyond the series' own past:** calendar fields (minute, hour, day, weekday, month), hall as a category, the other machine type's lags, and (stacked model only) a typical-day profile per hall, weekday and hour built from training days. No weather or occupancy data exists.

### Day split

| Set | Days | How it was drawn |
| --- | --- | --- |
| Test | 91 | `GroupShuffleSplit(test_size=0.2, random_state=42)` grouped by date |
| Validation | 55 | A second random draw of 15% of the 364 training days |
| Fit | 309 | The remaining training days |

- The reproduced day list is in `josephs stuff/matt_day_split.csv` (one row per date: fit, validation or test, plus the 72 days Matt's stacked model used as its own validation set). Load the split from this file; do not redraw it.
- The split was verified against Matt's logs: row counts, day counts, test-day range and busy-row counts all match.
- The rebuilt datasets are in a temporary folder that may be cleared: `/tmp/claude-1000/s/202022528235/scratchpad/repro/machine_counts_per_minute.csv` and `/tmp/claude-1000/s/202022528235/scratchpad/repro/machine_counts_per_minute_v2.csv`. They were still there on Dec 10. Copy them into the project folder first. If they are gone, rebuild them: run `machine_running_counts.py`, then `matts stuff/models/build_dataset_v2.py` in a folder that also holds `hall_capacity.csv` (about one minute in total).

### Days per hall

Hall codes are the ones used in the dataset's `hall` column.

| Code | Hall | Washers / dryers | First day | Fit | Validation | Test |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Bousfield | 17 / 22 | 2025-08-01 | 309 | 55 | 91 |
| 5 | FAR | 26 / 28 | 2025-08-06 | 306 | 54 | 90 |
| 11 | Orchard Downs | 41 / 48 | 2025-08-01 | 309 | 55 | 91 |
| 10 | Nugent | 20 / 28 | 2026-08-28 | 37 | 9 | 17 |
| 8 | ISR | 28 / 30 | 2026-08-30 | 36 | 9 | 16 |
| 17 | Wassaja | 16 / 22 | 2026-08-30 | 36 | 9 | 16 |
| 13 | Scott | 8 / 10 | 2026-09-03 | 32 | 9 | 16 |
| 7 | Hopkins | 9 / 12 | 2026-09-12 | 27 | 8 | 13 |
| 3 | Clark Hall | 8 / 7 | 2026-09-13 | 26 | 8 | 13 |
| 9 | LAR | 10 / 16 | 2026-09-14 | 25 | 8 | 13 |
| 14 | Sherman | 11 / 9 | 2026-09-17 | 23 | 8 | 12 |
| 0, 4, 6, 15, 16, 18 | Allen, Daniels, GG, Snyder, TVD, Weston | see `hall_capacity.csv` | 2026-10-01 | 15 each | 6 each | 8 each |

### Rest-of-day protocol (the one every model is scored on)

- **Origins:** every hour from 00:00 to 22:00 on each scored day, for every hall. An origin counts only if the v2 dataset has a row for that hall at the origin and at each 10-minute mark back to 80 minutes before it. This gives 9,997 origins on test days (25,584 dropped, almost all because the hall did not exist yet) and 6,164 on validation days.
- **What the model sees in Matt's version:** the real counts at the origin and the 80 minutes before it, on a 10-minute grid (9 values per machine type). At early origins these come from the previous day, whatever set that day belongs to.
- **What it forecasts:** 10-minute steps from the origin to 23:50, up to 143 steps. Matt's trees feed back their own predictions.
- **Post-processing:** clip to [0, capacity], then round to whole machines with `np.round`.
- **Score:** absolute error in whole machines. A step is scored only if the v2 dataset has a row for it.
- **Overall MAE:** pooled over every scored (origin, step) point per machine type: 769,319 points on test days, 474,628 on validation days. It is not an average of per-hall or per-horizon means. The three long-history halls supply 62% of the test points and Orchard Downs alone 21%.
- **By horizon:** reported at 10 min, 30 min, 1 h, 2 h, 3 h, 6 h and 12 h. Long horizons only come from early origins.

### Why the one-step protocol is skipped

Matt also has a one-step protocol: for every minute of every test day (626,260 rows), predict the current count from the real counts 10, 30, 60 and 90 minutes earlier. The new models are not scored on it. This is mainly a time decision, made with a Dec 13 deadline.

- **It adds little that the rest-of-day table does not already show.** The 10-minute column of that table measures nearly the same thing, at hourly origins.
- **There is little room to show a difference.** Matt's best one-step model beats "the value 10 minutes ago" by about 4% on washers (0.738 against 0.767) and 15% on dryers (0.592 against 0.694).
- **It is expensive for two of the models.** It needs about 63 times as many forecasts as the rest-of-day protocol, which is slow for Chronos-2 and SARIMA.
- **The models would not be tuned for it.** Every setting is chosen for rest-of-day accuracy.

What is lost: the 10-minute column rests on 9,997 forecasts per machine type, not 626,260, and the new models are never compared with Matt's one-step models (tuned gradient boosting and the soft blend), which are different models from his stacked trees. The write-up should say the one-step comparison was not run.

### How Matt's two model-free baselines are defined

- **Hold last value:** the real count at the origin, carried forward unchanged to 23:50.
- **Typical day:** the **median** count per hall, weekday and hour, taken over every per-minute row of the training days, then rounded. A cell with no training rows falls back to the hall's median. A mean does not reproduce his dryer number (3.21 instead of 3.23).

### Reference numbers

Test days, overall and by horizon (from `recursive_eval output/recursive_eval.log`; hold last value and typical day were also recomputed from the rebuilt dataset and match to three decimals):

| Washers | 10 min | 30 min | 1 h | 2 h | 3 h | 6 h | 12 h | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hold last value | 0.762 | 1.589 | 2.002 | 2.192 | 2.416 | 3.247 | 3.798 | 3.048 |
| Typical day | 2.600 | 2.648 | 2.625 | 2.571 | 2.494 | 2.429 | 3.348 | 2.952 |
| Stacked trees | 0.792 | 1.365 | 1.564 | 1.586 | 1.599 | 1.744 | 2.406 | 1.953 |

| Dryers | 10 min | 30 min | 1 h | 2 h | 3 h | 6 h | 12 h | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hold last value | 0.699 | 1.386 | 2.079 | 2.278 | 2.612 | 3.686 | 4.206 | 3.332 |
| Typical day | 2.969 | 2.958 | 2.992 | 2.949 | 2.879 | 2.685 | 3.482 | 3.234 |
| Stacked trees | 0.632 | 0.960 | 1.330 | 1.603 | 1.663 | 1.791 | 2.324 | 1.918 |

Test days, by group of halls (washers / dryers). Stacked-tree figures are derived from `meta_eval output/by_hall.csv`; hold last value was recomputed.

| Group | Scored points | Hold last value | Stacked trees |
| --- | --- | --- | --- |
| Bousfield (SARIMA hall) | 160,506 | 2.36 / 2.28 | 1.75 / 1.61 |
| 3 long-history halls | 480,646 | 3.57 / 3.85 | 2.32 / 2.25 |
| 14 short-history halls | 288,673 | 2.19 / 2.47 | 1.35 / 1.36 |

Validation days (recomputed Dec 10; typical day built from the 309 fit days). These are the floor during selection.

| Method | Washers MAE | Dryers MAE |
| --- | --- | --- |
| Hold last value | 3.183 | 3.460 |
| Typical day | 2.984 | 3.240 |

Where Matt's detailed results live:

- `matts stuff/models/meta_eval output/by_horizon.csv`: stacked trees at every 10-minute horizon.
- `matts stuff/models/recursive_eval output/mae_by_horizon.csv`: every method at every 10-minute horizon.
- `matts stuff/models/meta_eval output/by_hall.csv`: stacked trees per hall, all horizons pooled. There is no per-hall by-horizon file yet; Matt has been asked for one (see "Waiting on Matt").

## Contenders

| Model | Scope | Context at the origin | Other inputs | Trained on our data |
| --- | --- | --- | --- | --- |
| Hold last value (baseline) | All halls | Count at the origin | None | No |
| Typical day (baseline) | All halls | None | Hall, weekday, hour | Median profile from training days |
| SARIMA | Bousfield, both machine types | Long (days of that series) | None | Fit from scratch |
| Temporal CNN | All halls, one global model | 80 minutes, as Matt | Other machine type's past, calendar, hall | Trained from scratch |
| Chronos-2 (120M), zero-shot | All halls | Long | Other machine type, calendar, hall | No |
| Chronos-2 (120M), fine-tuned | All halls | 80 minutes, as Matt; the zero-shot long context if that is unworkable | Same as zero-shot | Pretrained weights adapted (LoRA) |
| Matt's stacked trees | All halls | 80 minutes | Other machine type, calendar, hall, typical-day profile | Already done; numbers taken from his logs |

### Baselines

The two baselines Matt already reports need no model, so they double as the loader check.

- **Loader check:** the shared loader and scoring function must reproduce 3.048 / 3.332 (hold last value) and 2.952 / 3.234 (typical day) on test days, with 9,997 origins and 769,319 scored points per machine type, before any model is trained. If they do not, stop and fix the loader.
- **During selection:** build the typical-day profile from fit days only. For the final test score use all 364 training days.
- **Reading results:** a model matters only if it beats both baselines. Matt's stacked trees at 1.95 / 1.92 are the number to beat.

## Shared rules for every model

- **Grid:** forecast on the 10-minute grid used by the rest-of-day protocol.
- **Gaps apply to training targets only.** No training target may fall on a validation or test day during selection, or on a test day during the refit. Context at prediction time is real past data and may include earlier held-out days; Matt's own lags already cross day boundaries this way.
- **Target:** fraction free, as Matt uses.
- **Loss, where a model is trained with one:** absolute error on the fraction, weighted by hall capacity, as Matt uses.
- **Selection:** run the rest-of-day protocol on the 55 validation days and choose by pooled MAE (washers and dryers averaged).
- **Refit:** retrain the chosen configuration on all 364 training days.
- **Post-processing:** convert to machines, clip to [0, capacity], round with `np.round`, then score. Same function for every model.
- **Point forecast:** Chronos-2 outputs quantiles; use the median.
- **Context:** fixed per model as in the contenders table and recorded in the results table.
- **One scoring function and one loader** are used by all models.

## Model details

### SARIMA

SARIMA models one series at a time. It cannot model washers and dryers jointly or share information across halls, so it is fit separately per machine type on a single hall.

- **Hall:** Bousfield (code 1, 17 washers / 22 dryers). It has all 455 days and behaves like an ordinary hall. Orchard Downs has 95 more rows but pools several laundry rooms and is the worst-scoring hall for every method. Two series in total.
- **Seasonal period:** s = 144 (one day on the 10-minute grid). Weekly patterns are not captured; this is a known limit to state in the write-up.
- **From the data:** d and D from plots and stationarity tests (ADF, KPSS) on fit days only.
- **From validation:** p, q, P, Q. Time one fit first. If a fit takes more than about 2 minutes, restrict each to {0, 1} (16 fits) and fit on only the most recent 6 to 8 weeks of fit data. Otherwise use {0, 1, 2}.
- **Gaps:** mark held-out days as missing values; `statsmodels` `SARIMAX` handles missing observations. Check `statsforecast`'s ARIMA as a faster alternative if `statsmodels` is too slow.
- **Forecasting at an origin:** keep the estimated parameters fixed, apply them to the history up to the origin, and forecast to 23:50. No re-estimation per origin.
- **Context:** SARIMA needs at least a few days of history to use its daily season, so it cannot match Matt's 80 minutes. Label it as a long-context model.
- **Comparability:** because SARIMA covers one hall, every other model's MAE is also reported on Bousfield alone (see reporting).
- **Time box:** about 3 hours including the refit.

### Temporal CNN

- **One global model** across all 17 halls and both machine types, as Matt's trees are pooled.
- **Inputs:** the hall's washer and dryer fractions at the origin and the 80 minutes before it (9 values each), calendar features for the origin and the forecast steps, and a hall embedding.
- **Output:** all 143 steps directly in one pass, with the loss masked for steps past 23:50.
- **Loss:** capacity-weighted absolute error on the fraction, as Matt's trees use.
- **Training windows:** origins may be any 10-minute mark on a fit day, not only on the hour, to get more samples. (Hourly origins alone give 28,666 on fit days.) Targets must lie on fit days.
- **Search:** random search (Optuna or similar), time-boxed to about 3 hours; aim for 15 or more trials.
- **Space:** learning rate 1e-4 to 1e-2 (log scale); 16, 32 or 64 channels; kernel 3 or 5; depth and dilation set to cover the 9-step history and the calendar sequence; dropout 0 to 0.3; batch size 128, 256 or 512; hall embedding size 4 or 8.
- **Early stopping:** on validation-day loss, patience about 10 epochs. Record the best epoch.
- **Seeds:** rerun the top 3 configurations with 3 seeds and choose by mean validation MAE.
- **Refit:** retrain from random initialisation on all 364 training days for the recorded epoch count, no early stopping, 3 to 5 seeds. Report the mean and spread.

### Chronos-2, zero-shot

- **Model:** `amazon/chronos-2`, 120M parameters. Stated limits are a prediction length up to 1024 and a context up to 8192 steps (about 57 days on the 10-minute grid), so the 143-step horizon needs no chaining. Verify these limits.
- **Context:** long. Use real history up to the origin, including earlier held-out days. Halls that started recently have less history than the context length; pass what exists.
- **Context length:** chosen on validation days from a small set (see open questions). This is the only thing validation chooses for this model.
- **Setup per origin:** forecast washers and dryers of a hall jointly as a multivariate target, with calendar fields as known-future covariates and hall as a categorical input.
- **Horizon:** predict to 23:50 for each origin (variable length), or predict 143 steps and discard steps past 23:50.

### Chronos-2, fine-tuned

- **Context:** 80 minutes, to match Matt, because this model is trained on the training days as the trees are. See the open question on whether Chronos-2 can work with so short a context.
- **Tooling:** AutoGluon TimeSeries `Chronos2` model with `fine_tune=True`. Fine-tuning mode defaults to LoRA; `fine_tune_lr` (default 1e-5) and `fine_tune_steps` are the settings to search. Verify these names in the installed version.
- **Search:** 3 to 4 trials over learning rate (for example 1e-5, 5e-5, 1e-4), time-boxed to about 2 hours. Step count chosen by validation MAE.
- **Validation:** make sure fine-tuning is evaluated on Matt's 55 validation days and not on an internal split the library carves out.
- **Refit:** restart from the pretrained weights and fine-tune on all 364 training days with the chosen learning rate and step count.
- **Expectation:** fine-tuning is not guaranteed to beat zero-shot with covariates, and the two rows use different contexts. Report both whichever wins.

## Test evaluation and reporting

The test days are scored once per model, after every configuration is frozen in a commit.

- **If something breaks:** fix bugs, not hyperparameters, and note the fix.
- **Main table (all halls):** one row per model with washers MAE, dryers MAE, inputs used, context length, tuning trials, training time, and seed spread for the CNN. Includes both baselines and Matt's stacked trees.
- **Bousfield table:** the same columns restricted to Bousfield, so SARIMA is compared like for like. Matt's stacked trees score 1.75 / 1.61 there and hold last value 2.36 / 2.28. This table also has a by-horizon view; the stacked trees' row in it uses the numbers Matt is providing, with his pooled 1.75 / 1.61 as a marked placeholder until then. The placeholder must be replaced before the final write-up.
- **By horizon:** MAE at 10 min, 30 min, 1 h, 2 h, 3 h, 6 h and 12 h for each model, beside the reference tables above.
- **Split by history:** MAE for the 3 long-history halls versus the 14 short-history halls, beside the reference figures above.
- **Plot:** forecasts against actuals for a few representative test days.

## Risks and caveats

- **Random days are not a forecast of the future.** Models train on days that come after a test day. The result measures how well a model fills in an unseen day. Every contender shares this condition, so the comparison is fair, but it must be stated.
- **Context differences.** SARIMA and zero-shot Chronos-2 see far more than Matt's 80 minutes of history. The CNN and fine-tuned Chronos-2 match it. Label each row.
- **Input differences.** SARIMA sees only its own series. The CNN and Chronos-2 see calendar, hall and cross-machine information, as the trees do, but not the typical-day profile the stacked trees get (see open questions).
- **Training-grid difference.** Matt's trees train on every minute; the new models train on 10-minute marks.
- **SARIMA covers one hall.** Its row in the main table is not comparable; use the Bousfield table.
- **The pooled MAE is dominated by three halls.** Bousfield, FAR and Orchard Downs supply 62% of scored test points. A model can win overall while losing on the 14 newer halls, which is why the split by history is reported.
- **Selection is driven by the same three halls.** The 14 newer halls have only 6 to 9 validation days each.
- **Short-history halls.** They have 8 to 17 test days each, so their scores are noisy.
- **One validation set.** Selection depends on 55 days, so small validation gaps between configurations are not meaningful.
- **Unequal tuning effort.** Trial counts differ by model; reporting them keeps this visible.
- **Pretraining leakage.** Not a concern; the data is private.
- **Matt's stacked model** used its own 72 validation days. His numbers are taken from his logs as they are.

## Open questions

Resolved on Dec 10 (kept for the record):

- [x] Matt's two baseline numbers reproduce exactly from the rebuilt dataset; overall MAE is pooled over all scored points.
- [x] Capacity weighting is a per-row `sample_weight` equal to hall capacity, on an absolute-error loss over the fraction.
- [x] Matt's logs hold by-horizon MAE for the stacked trees, and overall MAE per hall.
- [x] SARIMA hall: Bousfield.
- [x] Context: 80 minutes for the trained models, long for zero-shot Chronos-2 and (by necessity) SARIMA.
- [x] The rebuilt datasets were still in the temporary folder.
- [x] Fine-tuned Chronos-2 fallback: if the 80-minute context is unworkable, it uses the same long context the zero-shot model chose on validation, and the row is labelled.
- [x] Typical-day profile as a model input: left out of the CNN and Chronos-2. Matt's stacked trees receive it, so the difference is stated in the write-up. (His construction, if ever needed: mean fraction per hall, weekday and hour, with a training row's own day left out; see `stack_features.py`.)
- [x] Bousfield by-horizon row for Matt's trees: the numbers will come from Matt (see "Waiting on Matt").

Waiting on Matt:

- [ ] **Bousfield by-horizon MAE for the stacked trees.** Joseph is asking Matt. His `meta_eval.py` already holds one row per scored point with hall, horizon and error, but summarises by horizon and by hall separately. The request is the same table grouped by machine type, hall and horizon together, saved as a CSV: one added group-by line and a rerun of the script, with no retraining. From it we use the Bousfield (hall code 1) rows at 10 min, 30 min, 1 h, 2 h, 3 h, 6 h and 12 h, 14 numbers in all. Until they arrive, any Bousfield by-horizon table shows his pooled Bousfield figure (1.75 washers / 1.61 dryers) in that row, marked as a temporary placeholder.

Check in code or docs:

- [ ] Does the project's own loader (not the Dec 10 scratch script) reproduce the baselines, origin count and scored-point count?
- [ ] How long does one SARIMA fit take at s = 144? This decides the grid size and training window.
- [ ] How much history should SARIMA be given at each origin (for example the last 7 days), and does applying fixed parameters to that window run fast enough for 91 x 23 origins per series?
- [ ] Are the Chronos-2 limits stated above (120M parameters, context 8192, prediction length 1024) correct for the installed version?
- [ ] Can Chronos-2 forecast from a 9-step context? If its input patch is longer than 9 steps, the 80-minute fine-tuned run may be unworkable or meaningless. Decided fallback: fine-tune with the same long context as zero-shot and label the row.
- [ ] Does Chronos-2 fine-tuning accept series with missing stretches (the held-out days), or must training windows be cut around them?
- [ ] Can AutoGluon be given the validation days explicitly for fine-tuning? If not, use the `chronos-forecasting` package directly.
- [ ] How is hall identity passed to Chronos-2 (categorical covariate or static feature), and is it used at all in zero-shot mode?
- [ ] Which context lengths should zero-shot Chronos-2 try on validation? Suggested: 1 day (144 steps), 1 week (1,008) and 4 weeks (4,032). The 14 newer halls have at most 29 to 63 days in total, and far less before their early test days.
- [ ] How long does zero-shot inference take for 6,164 validation origins and 9,997 test origins at each context length? This decides how many lengths can be tried.

User decision:

- None open. The last one, the one-step protocol, was decided on Dec 10: skipped (see "Why the one-step protocol is skipped").

## Order of work

All training runs locally on one laptop (RTX 5070 Ti, 12 GB). The target finish is the evening of Dec 11, with a hard deadline of 11:59 pm on Dec 13. Searches are time-boxed, not run to a fixed trial count.

- [ ] 1. Copy the rebuilt datasets into the project folder. Build one shared loader (10-minute grid, day split from `matt_day_split.csv`) and one shared rest-of-day scoring function.
- [ ] 2. Reproduce hold last value (3.048 / 3.332) and typical day (2.952 / 3.234) on test days, with 9,997 origins. Stop if they do not match.
- [ ] 3. Resolve the "check in code or docs" questions and report the answers.
- [ ] 4. Run Chronos-2 zero-shot on validation days at each candidate context length. It exercises the whole pipeline.
- [ ] 5. SARIMA on Bousfield: time one fit, choose d and D, run the grid.
- [ ] 6. CNN: run the search, then the seed reruns of the top 3.
- [ ] 7. Chronos-2: run the fine-tuning search.
- [ ] 8. Freeze every chosen configuration in a commit, then refit each on all 364 training days.
- [ ] 9. Score the test days once per model.
- [ ] 10. Write up the tables, by-horizon errors, plots and caveats. Replace the Bousfield placeholder with Matt's by-horizon numbers first.

If time runs short, drop work in this order: extra zero-shot context lengths, the CNN seed reruns, then the SARIMA grid (fall back to one hand-picked order).
