# Forecasting model comparison: handoff plan

Revised Dec 10, 2026 (third revision). The second revision folded in the check of the plan against Matt's code, logs and data, and recorded three decisions: Bousfield is the SARIMA hall, every trained model matches Matt's setup as closely as possible, and zero-shot Chronos-2 uses a long context. This revision adds the project environment and package list, replaces AutoGluon with the `chronos-forecasting` package for fine-tuning, and records what the Chronos-2 source says about several open questions. A later Dec 10 decision, recorded throughout, gives both Chronos-2 models a long context and no hall input. A further Dec 10 decision, tentative, lets each Chronos-2 model use the context length that works best for it. The environment is installed; no model code has been written yet.

**Update, Dec 12, 2026: Matt's final model.** Matt added `matts stuff/models/final_model.py`. It is his stacked trees with its choices made on this plan's split (fit 309 / validation 55 / test 91 days) and then trained again on all 364 training days. It scores 1.991 washers / 1.932 dryers on the test days and 2.084 / 2.003 on the validation days, and it is the model to compare against. The stacked-tree figures in the rest of this plan (1.953 / 1.918, and the by-horizon and by-group tables) are his earlier model, which chose its meta-model round on 72 days of its own. They are kept as written. How every model differs from his final model is in [methodology-differences.md](methodology-differences.md). All of our models are compared with his final model, and with his other models that have rest-of-day results, in [`../final-comparison/output/`](../final-comparison/output/).

## Notes for the implementing agent

- Follow the "Order of work" section step by step.
- Do not score any model on the test days before step 9. Reproducing Matt's two model-free baselines on test days (step 2) is one exception, because it only checks the loader. The other is zero-shot Chronos-2, which was scored on test days on Dec 11 at the user's request once its only setting was fixed (see step 9). Its test numbers must not inform any choice for the remaining models.
- The "Open questions" section lists things not yet known. Resolve the ones marked "check in code or docs" yourself and report what you found. Ask the user about the ones marked "user decision"; use the stated default if the user is unavailable.
- Chronos-2 argument names and limits in this plan were read from the source of the installed `chronos-forecasting` 2.3.2 and the published model config on Dec 10. Nothing has been run with them yet, so treat behaviour (as opposed to names) as unconfirmed. `statsmodels` argument names are still from memory.
- Facts about Matt's setup below were reproduced from his code, logs and the rebuilt dataset on Dec 10. If the data disagrees with this file, trust the data and say so.
- Python on this machine: the system interpreter has no packages. Run everything through the project environment with `uv run ...` from inside `josephs stuff/` (see "Environment and packages").

## Summary

Four model families are compared against a colleague's (Matt's) tree models on laundry-machine availability across residence halls. Every model uses Matt's exact day split and his rest-of-day forecast protocol, so all results sit in one table.

Decisions already made:

- **Match Matt's split and protocol.** Random held-out days, not chronological blocks. A chronological test block would mostly measure halls that training never saw, and would force Matt to rerun everything.
- **Match Matt's setup wherever a model allows it.** Same target, same loss weighting, same 80 minutes of history at the origin, same post-processing and scoring. Each place a model cannot match is listed under "Risks and caveats".
- **Fit / validation / test by day.** Fit on 309 days, choose settings on 55 validation days, refit on all 364 training days, score the 91 test days once.
- **Hyperparameters come from the data or from validation error.** AIC is not used for selection.
- **MAE is the primary metric,** computed the way Matt computes it.
- **Foundation model is Chronos-2,** not Chronos-Bolt.
- **SARIMA is dropped (decided Dec 12).** No SARIMA model was trained or scored. The search was changed on Dec 12 to choose all six settings (p, d, q, P, D, Q, each 0 or 1) on validation days, like every other model's settings. That is 128 runs, 96 of them slow. One measured training run on the whole series takes 15.3 minutes, so training alone is about 24 hours of CPU time, with the scoring passes on top, and the hard deadline is Dec 13. The contenders are now the temporal CNN and the two Chronos-2 models. The SARIMA text below is kept as a record of what was planned and measured.
- **Both Chronos-2 models use a long context** (decided Dec 10). Zero-shot Chronos-2 is never trained on this data, so its context is its only knowledge of a hall. Fine-tuned Chronos-2 also uses a long context, because at 80 minutes the model loses the time of day, the weekday and the hall (see "Why Chronos-2 does not use Matt's 80 minutes"). Of the new models, only the CNN matches Matt's 80 minutes.
- **Each Chronos-2 model uses the context length that is best for it, within what it can run** (decided Dec 10, tentative). Zero-shot takes the length with the lowest validation error among 1 day, 1 week, 4 weeks and the model's maximum. Fine-tuned Chronos-2 chooses its own length on validation between 1 day and 1 week; longer contexts cannot be fine-tuned on the 12 GB GPU. The two lengths may differ.
- **Hall is not an input to Chronos-2** (decided Dec 10). The model cannot use a hall code. Each forecast is still made from one hall's own history and keeps its hall label.
- **Chronos-2 is run and fine-tuned with the `chronos-forecasting` package directly,** pinned below version 3.0. AutoGluon is not used.

## Environment and packages

`josephs stuff/` is a `uv` project on Python 3.14 with its own `.venv`. Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

| Package | Used for | Locked version |
| --- | --- | --- |
| `numpy` | arrays, scoring | 2.5.5 |
| `pandas` | loading the data, building origins | 3.1.2 |
| `torch` | the temporal CNN; Chronos-2 runs on it | 2.15.0 (CUDA 13.2 build) |
| `chronos-forecasting` | Chronos-2, zero-shot and fine-tuned | 2.3.2 (pinned `>=2.3,<3`) |
| `peft` | LoRA fine-tuning of Chronos-2 | 0.22.0 |
| `statsmodels` | SARIMA (`SARIMAX`). Removed from the project on Dec 12 with SARIMA | was 0.15.0 |
| `matplotlib` | figures | 3.11.2 |

- **Checked on Dec 10:** all seven import under Python 3.14.7, `torch.cuda.is_available()` is true, and a matrix product runs on the RTX 5070 Ti.
- **Why Chronos is pinned below 3.0:** version 3.0.0 was released on Dec 4, 2026 and adds a new Chronos-3 model. It still contains Chronos-2, but a six-day-old major release is not worth the risk this close to the deadline. Chronos-3 is out of scope.
- **Why AutoGluon was dropped:** `chronos-forecasting` fine-tunes Chronos-2 itself (`Chronos2Pipeline.fit`), including LoRA. AutoGluon would add about 60 packages, force pandas back to 2.3, and it declares support only up to Python 3.13.
- **`peft` must stay listed.** It is an optional dependency of `chronos-forecasting`. Without it, `finetune_mode="lora"` falls back to full fine-tuning with only a warning.
- **Not installed on purpose:**
  - `statsforecast`: only a fallback if `statsmodels` is too slow. On Python 3.14 only the older 1.7.6 has a ready-built wheel.
  - `scikit-learn`: the split is read from `matt_day_split.csv`, not redrawn.
  - `xgboost`: Matt's tree numbers come from his logs.
  - A search library for the CNN (Optuna or similar): add one at step 6 if a hand-written random search is not enough.

## The data and Matt's setup

- **Source:** private export from the Facilities Department. Per-minute machine availability per hall, derived from machine-start events (a start occupies a washer for 45 minutes and a dryer for 60).
- **Series:** 17 halls x 2 machine types (washers, dryers) = 34 series. Busey-Evans and PAR are excluded because each lacks one machine type.
- **Rows:** 2,807,581 after keeping only rows where washers, dryers and all four lags (10/30/60/90 minutes ago) exist. This is `machine_counts_per_minute_v2.csv`.
- **Date range:** 2025-08-01 to 2026-10-29, 455 days with no missing days. (The last test day is 2026-10-25.)
- **History is uneven.** Bousfield, FAR and Orchard Downs have about 15 months (70% of rows). The other 14 halls start between 2026-08-28 and 2026-10-01 and have 29 to 63 days.
- **Important: a gap in Bousfield's washer data (found Dec 10).** Bousfield has almost no washer starts from about Aug 24 to Sep 27, 2026. The raw export has 1 washer start in those five weeks, against 93 to 165 dryer starts a week and 475 to 844 washer starts a week in October. The same weeks of 2025 were among the busiest. This looks like missing data, and it covers 24 fit, 4 validation and 7 test days. We are proceeding as originally planned given the time constraints: Bousfield stays the SARIMA hall, no days are removed or treated specially, and the split, training and scoring are unchanged.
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
- The rebuilt datasets are in `josephs stuff/data/` (not in the repository; the folder is ignored by git). If they are missing, rebuild them: run `machine_running_counts.py`, then `matts stuff/models/build_dataset_v2.py` in a folder that also holds `hall_capacity.csv` (about one minute in total), and copy both CSVs into `data/`.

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
| SARIMA (dropped Dec 12, not run) | Bousfield, both machine types | Long (days of that series) | None | Fit from scratch |
| Temporal CNN | All halls, one global model | 80 minutes, as Matt | Other machine type's past, calendar, hall | Trained from scratch |
| Chronos-2 (120M), zero-shot | All halls | Long: 8,192 steps (about 57 days), chosen on validation | Other machine type, calendar; no hall input | No |
| Chronos-2 (120M), fine-tuned | All halls | Long, its own length chosen on validation (1 day or 1 week) | Same as zero-shot | Pretrained weights adapted (LoRA) |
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
- **Loss, where a model is trained with one:** absolute error on the fraction, weighted by hall capacity, as Matt uses. This applies to the CNN. Fine-tuned Chronos-2 is the exception: its `fit` method trains with the model's own quantile loss and offers no way to change it (see "Risks and caveats").
- **Selection:** run the rest-of-day protocol on the 55 validation days and choose by pooled MAE (washers and dryers averaged).
- **Refit:** retrain the chosen configuration on all 364 training days.
- **Post-processing:** convert to machines, clip to [0, capacity], round with `np.round`, then score. Same function for every model.
- **Point forecast:** Chronos-2 outputs quantiles; use the median.
- **Context:** fixed per model as in the contenders table and recorded in the results table.
- **One scoring function and one loader** are used by all models.

## Model details

### SARIMA

**Dropped on Dec 12; not run.** The search was changed on Dec 12 to choose all six settings (p, d, q, P, D, Q, each 0 or 1) on validation days, like every other model's settings. That is 128 runs, 96 of them slow. One measured training run on the whole series takes 15.3 minutes, so training alone is about 24 hours of CPU time, with the scoring passes on top, and the hard deadline is Dec 13. Everything below in this section is the plan as it stood, kept for the record.

SARIMA models one series at a time. It cannot model washers and dryers jointly or share information across halls, so it is fit separately per machine type on a single hall.

- **Hall:** Bousfield (code 1, 17 washers / 22 dryers). It has all 455 days and behaves like an ordinary hall. Orchard Downs has 95 more rows but pools several laundry rooms and is the worst-scoring hall for every method. Two series in total.
- **Seasonal period:** s = 144 (one day on the 10-minute grid). Weekly patterns are not captured; this is a known limit to state in the write-up.
- **From the data:** d and D from plots and stationarity tests (ADF, KPSS) on fit days only.
- **From validation:** p, q, P, Q, each from {0, 1} (16 combinations per series). A training run takes longer than the 2-minute limit this plan set for trying {0, 1, 2}.
- **Training data:** all of Bousfield's fit days, not only the most recent 6 to 8 weeks. The recent window is much faster (1.3 minutes per run against 15.3) but is a poor one for washers, because about three and a half of its weeks fall in the washer data gap.
- **Memory:** every `fit` call must pass `return_params=True`. Otherwise `statsmodels` builds a results object of 12 GB or more and the system kills the process. The forecasting pass over the whole series must also be told not to keep its per-step tables.
- **A warning for the choice of D:** trial runs of SARIMA(1,0,1)x(0,1,1,144) on washers put the seasonal moving-average term at exactly -1.0, on 8 weeks and on the whole series. That usually means one day of differencing is too much because the daily pattern is close to fixed. Weigh D = 0 against D = 1 with this in mind.
- **Gaps:** mark held-out days as missing values; `statsmodels` `SARIMAX` handles missing observations. Check `statsforecast`'s ARIMA as a faster alternative if `statsmodels` is too slow. It is not installed; see "Environment and packages" for the version limit on Python 3.14.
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
- **Architecture (decided Dec 12):** two stages.
  - *History encoder:* convolutions over the 9 history steps (2 channels: washers, dryers), reduced to one vector.
  - *Forecast timeline:* a 143-step sequence in which each step holds its own calendar features, the history vector and the hall embedding. Convolutions run along it and give two values per step (washers, dryers). The weights are shared across steps, so a time of day is learned once whatever the origin.
  - *Considered and not chosen:* a fully connected output from the history vector with no forecast timeline, and one long sequence of the 9 past and 143 future steps (it needs a receptive field of about 150 steps, so a deeper network than the two-stage design).
- **Layers (decided Dec 12; residual connections added later that day):** each stack is made of residual blocks as in Bai, Kolter and Koltun (2018), "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", arXiv:1803.01271, section 3.4. One block is two convolutions with weight normalisation, each followed by ReLU and dropout, plus a residual connection: the block's input x is added to the output F(x) of the two convolutions (through a 1x1 convolution when the channel counts differ), and the block gives Activation(x + F(x)), the paper's equation 3, with ReLU as the activation. Block i uses dilation 2^i. An earlier decision on Dec 12 left the residual connections out; they were added to bring the network closer to the paper.
  - **Wording:** these are residual connections, not skip connections. The paper keeps the two apart: it uses residual blocks, and it states that the TCN has "no skip connections across layers" (section 3), meaning the WaveNet kind that run from every layer to the output. Our network has none of those either. Earlier notes and commit messages called the residual connections "skip connections"; that name was wrong.
  - The output layer has no activation (decided Dec 12): predictions may fall outside 0 to 1, and the scoring protocol clips them.
- **Network details (decided Dec 12), with the paper section each follows (arXiv:1803.01271):**
  - *Padding:* on the left only, with the right end trimmed, so that no step sees later steps (section 3.2, causal convolutions with zero padding of length kernel size - 1).
  - *Dropout:* spatial dropout, which zeroes a whole channel at a time (section 3.4).
  - *Output layer:* a 1x1 convolution down to 2 channels (our choice; not from the paper).
  - *Joining the inputs on the timeline:* the history vector and the hall embedding are repeated along the 143 steps and concatenated with the step features along the channel axis (23 + channels + hall embedding rows). The first timeline block takes that width directly; its residual path uses the 1x1 convolution because the widths differ. The alternative, a projection to `channels` before the first block, was not chosen: it adds a layer and narrows the input when `channels` is small.
  - *The history vector:* the history stack's output at the last of the 9 steps, the origin. With left-only padding that is the one position that has seen all 9 values. Averaging over the steps, or a linear layer over all of them, was not chosen. With kernel 3 the stack reaches back 13 steps, so that position also sees four padded zeros; with kernel 5 it reaches back exactly 9.
  - All parts of the network are now decided.
- **Depth:** the number of blocks follows from the kernel size, so that the history stack sees all 9 history steps and the timeline stack all 143 forecast steps. A stack of L blocks sees 1 + 2 (k - 1) (2^L - 1) steps: 2 and 6 blocks for kernel 3, 1 and 5 for kernel 5.
- **Features of each forecast step (decided Dec 12), 23 rows:** time of day as sine and cosine, weekday (7 indicators), month (12 indicators), day of month, and the horizon (how far the step is after the origin, 1/143 to 1). The first four are Matt's calendar fields (minute, hour, day, weekday, month) in a form a network can use. The horizon is what tells the network the origin's time.
- **Code (written Dec 12):** the network is `models/temporal_cnn/model.py`, built by hand from torch modules. Everything around it is `src/josephs_stuff/cnn.py`: the data on the GPU, the loss, the training loop, the validation scoring. `train.py` trains one configuration and `search.py` runs the random search. Checked on Dec 12 with stand-in networks: the validation scoring gives hold last value's 3.183 / 3.460 exactly, and there are 178,173 training origins on the fit days.
- **Optimiser (decided Dec 12):** AdamW with a constant learning rate and no schedule. Weight decay is the default of `torch.optim.AdamW` (0.01 in the installed `torch` 2.15.0) and is not searched, for simplicity.
- **Search:** random search (Optuna or similar), time-boxed to about 3 hours; aim for 15 or more trials.
- **Space:** learning rate 1e-4 to 1e-2 (log scale); 16, 32 or 64 channels; kernel 3 or 5; depth and dilation set to cover the 9-step history and the calendar sequence; dropout 0 to 0.3; batch size 128, 256 or 512; hall embedding size 4 or 8.
- **Early stopping:** on validation-day loss, patience about 10 epochs. Record the best epoch.
- **Seeds:** rerun the top 3 configurations with 3 seeds and choose by mean validation MAE.
- **Refit:** retrain from random initialisation on all 364 training days for the recorded epoch count, no early stopping, 3 to 5 seeds. Report the mean and spread.

### Chronos-2, zero-shot

- **Model:** `amazon/chronos-2`, loaded with `Chronos2Pipeline.from_pretrained`. The 120M parameter count is from the model card and was not counted.
- **Limits (from the published model config, read Dec 10):** context up to 8,192 steps (about 57 days on the 10-minute grid). Input and output patches are 16 steps each, with up to 64 output patches, so one pass predicts up to 1,024 steps. The 143-step horizon is 9 output patches and needs no chaining.
- **Call:** `predict(inputs, prediction_length=..., context_length=...)`. A `context_length` above the model's limit is reset to the limit. Missing values in the context are masked, not rejected.
- **Context:** long. Use real history up to the origin, including earlier held-out days. Halls that started recently have less history than the context length; pass what exists.
- **Context length:** chosen on validation days from 1 day (144 steps), 1 week (1,008), 4 weeks (4,032) and the model's maximum (8,192). The length with the lowest pooled MAE (washers and dryers averaged) is taken, with no tie-break towards shorter lengths. This is the only thing validation chooses for this model.
- **Chosen (step 4, Dec 10): 8,192 steps.** Validation MAE is 1.872 washers / 1.845 dryers. The other lengths score 2.701 / 2.908 (1 day), 1.889 / 1.874 (1 week) and 1.874 / 1.849 (4 weeks), so the three long lengths are nearly tied. The tables and charts are in `models/chronos2_zero_shot/select_history_length output/`.
- **Setup per origin:** forecast washers and dryers of a hall jointly as a multivariate target, with calendar fields as known-future covariates. Hall is not passed as an input (see the section below). The forecast is still made per hall from that hall's own history, so every forecast keeps its hall label.
- **Horizon:** predict to 23:50 for each origin (variable length), or predict 143 steps and discard steps past 23:50.

### Chronos-2, fine-tuned

- **Context:** long, and chosen on validation for this model separately from zero-shot (decided Dec 10, tentative). The candidates are 1 day (144 steps) and 1 week (1,008). Longer contexts are left out because of GPU memory: at 4 weeks a batch of 64 series needs the whole 12 GB card (smaller batches were not tried). Pass the length being tried as `context_length` to both `fit` and `predict`. The 80-minute context was dropped; see the section below.
  - Consequence: if the two Chronos-2 models end up at different lengths, the gap between them reflects the context length as well as the fine-tuning. Step 4 scores zero-shot at every length on validation days, so a like-for-like comparison at the fine-tuned model's length is available there.
  - An earlier Dec 10 version of this plan fixed the fine-tuned model at the length zero-shot chose, to isolate the effect of fine-tuning. That was replaced by this rule.
- **Tooling (changed Dec 12): a hand-written training loop,** not `Chronos2Pipeline.fit`. The loop is in `models/chronos2_fine_tuned/fine_tune.py`; everything around it is in `src/josephs_stuff/chronos_tune.py`, which takes `fit` apart into its pieces: the pretrained model with the library's default LoRA adapters, training batches drawn as `fit` draws them, the model's own quantile loss, and the shared validation scoring. The series are held on the GPU, and batches and validation scores are made there. Checked on Dec 12: a batch equals the library's batch for the same halls and positions, and the validation scoring reproduces the zero-shot scores exactly (1.889 / 1.874 at 1 week, 2.701 / 2.908 at 1 day). Measured: 0.38 s per step at a 1-week history and batch 128 (7.9 GB), and 70 s (1 week) or 17 s (1 day) to score all 6,164 validation origins. `models/chronos2_fine_tuned/select_config.py` compares the runs. The rest of this bullet describes `fit`, which the loop replaces.
  - **Optimiser (decided Dec 12, final):** AdamW with a constant learning rate (no schedule), weight decay at the `torch.optim.AdamW` default (0.01), and no gradient clipping. `fit` differs on all three: its learning rate falls linearly to zero, it uses no weight decay, and it clips gradients at norm 1.0. The constant rate is what makes the refit sound: a model kept at step N of a longer run has followed the same recipe as a fresh run of N steps, which would not hold with a rate that depends on the run's length.
  - **The loop:** each step takes one batch, computes the loss, backpropagates and updates the adapters. Every `--check-every` steps it scores the model on the validation days, records the mean training loss since the last check, and keeps the model if its validation MAE (washers and dryers averaged) is the best so far. The step count chosen for a run is the step of its kept model.
  - **Refit with the loop:** `fine_tune.py --all-training-days`, with `--steps` and `--check-every` both set to the chosen step count, so that the model at the last step is the one kept. The validation MAE printed by that run is not a held-out score.
  - `Chronos2Pipeline.fit` from `chronos-forecasting`, with `finetune_mode="lora"`. The default mode is `"full"`, so LoRA must be requested. The settings to search are `learning_rate` (default 1e-6; the docstring suggests about 1e-5 for LoRA) and `num_steps` (default 1000). `batch_size` (default 256) counts every series in a batch, covariates included. `fit` returns a new pipeline and saves a checkpoint under `output_dir`.
- **`min_past`:** the least history a training window must have. It defaults to the prediction length (143 steps, about one day), which is a reasonable floor; training windows near the start of a hall's series simply get a shorter context.
- **Training windows:** `fit` draws them itself, at a random position in each series passed in, with the following `prediction_length` steps as the target. Two consequences:
  - Training origins fall on any 10-minute mark and targets run past midnight, unlike the scored protocol, which stops at 23:50.
  - To keep targets off held-out days, set those days to missing in the training series. Missing targets are left out of the loss. This also hides those days from the training context, which is stricter than the shared rule requires but simple. With a long context it means training contexts contain gaps (about a third of days during selection) while contexts at prediction time are complete. That mismatch is a known limit.
- **Search:** 3 to 4 trials over learning rate (for example 1e-5, 5e-5, 1e-4) at each context length, time-boxed to about 2 hours per length, so about 4 hours for both. Step count chosen by validation MAE.
- **Validation:** choose the context length, learning rate and step count with the shared rest-of-day scoring on Matt's 55 validation days, as for every other model. `fit` never carves out its own split. Its optional `validation_inputs` argument is not a substitute for our scoring: it scores only the last `prediction_length` steps of each series passed, by quantile loss, every 100 steps, and keeps the best checkpoint.
- **Refit:** restart from the pretrained weights and fine-tune on all 364 training days with the chosen context length, learning rate and step count.
- **Expectation:** fine-tuning is not guaranteed to beat zero-shot with covariates. Report both whichever wins.

### Why Chronos-2 does not use Matt's 80 minutes, or a hall input

Chronos-2 standardises every series it is given, covariates included, by that series' own mean and spread over the context. Both findings follow from this and were run with the installed package on Dec 10.

- **A hall code becomes zeros.** It is constant within a hall's series, so subtracting its mean leaves nothing: hall codes 1, 5, 11 and 17 all come out as zeros. The package has no separate input for fixed per-series attributes. Fine-tuning cannot recover the hall, because the model receives the same input for every hall.
- **At 80 minutes the calendar inputs stop working.** An hour-of-day input comes out identical for origins at 08:00, 14:00 and 20:00, and weekday is constant over 80 minutes and becomes zeros. With a one-week context the same hour-of-day input differs by origin as it should.
- **The input patch is 16 steps,** so 9 values are less than one patch.
- **Consequence:** an 80-minute Chronos-2 would see only the shape of the last 9 values. A long context restores the time of day and weekday, and shows the hall's own level and daily rhythm, which is how the model tells halls apart without being told which one it is.
- **Each hall is a separate series.** Halls are never joined into one series, in training or forecasting. The code that calls the model knows which hall's history it sent, so every forecast is labelled with its hall.

## Test evaluation and reporting

- **Layout (decided Dec 12): one folder per candidate under `models/`:** `chronos2_zero_shot/`, `chronos2_fine_tuned/` and `temporal_cnn/`. A candidate's scripts live in its folder and are named for what they do, not by plan step. `scripts/` holds only the step 3 Chronos-2 check of hardware limits and timings; the SARIMA scripts were removed on Dec 12.
- **Output format (decided Dec 12): the same as Matt's scripts.** Every evaluation script writes a folder `<script> output/` next to itself with its log, CSV tables and charts, using `src/josephs_stuff/report.py`. The tables and charts are those of Matt's `meta_eval.py` and `recursive_eval.py`. These files are committed and are the record of a run. Do not write results up by hand in markdown files.

The test days are scored once per model, after every configuration is frozen in a commit.

- **If something breaks:** fix bugs, not hyperparameters, and note the fix.
- **Main table (all halls):** one row per model with washers MAE, dryers MAE, inputs used, context length, tuning trials, training time, and seed spread for the CNN. Includes both baselines and Matt's stacked trees.
- **Bousfield table:** the same columns restricted to Bousfield, so SARIMA is compared like for like. Matt's stacked trees score 1.75 / 1.61 there and hold last value 2.36 / 2.28. This table also has a by-horizon view; the stacked trees' row in it uses the numbers Matt is providing, with his pooled 1.75 / 1.61 as a marked placeholder until then. The placeholder must be replaced before the final write-up. (With SARIMA dropped on Dec 12 this table is no longer required for a like-for-like comparison; keep it only if it is cheap.)
- **By horizon:** MAE at 10 min, 30 min, 1 h, 2 h, 3 h, 6 h and 12 h for each model, beside the reference tables above.
- **Split by history:** MAE for the 3 long-history halls versus the 14 short-history halls, beside the reference figures above.
- **Plot:** forecasts against actuals for a few representative test days.

## Risks and caveats

- **Random days are not a forecast of the future.** Models train on days that come after a test day. The result measures how well a model fills in an unseen day. Every contender shares this condition, so the comparison is fair, but it must be stated.
- **Context differences.** SARIMA and both Chronos-2 models see far more than Matt's 80 minutes of history. Only the CNN matches it. Label each row. A Chronos-2 win over the trees may come partly from the longer history and not from the model.
- **The two Chronos-2 rows may use different context lengths.** Each chooses its own, and fine-tuning is limited to one week or less by GPU memory. If zero-shot chooses a longer context, the difference between the two rows mixes the effect of fine-tuning with the effect of context length. Report both lengths, and report zero-shot's validation error at the fine-tuned model's length next to it.
- **Input differences.** SARIMA sees only its own series. The CNN sees calendar, hall and cross-machine information, as the trees do. Chronos-2 sees calendar and cross-machine information but no hall code, because it cannot use one; it knows a hall only through the history in its context. Neither gets the typical-day profile the stacked trees get.
- **Training-grid difference.** Matt's trees train on every minute; the new models train on 10-minute marks.
- **Loss difference for fine-tuned Chronos-2.** It is trained with Chronos-2's own quantile loss across 21 quantile levels, not Matt's capacity-weighted absolute error. Large halls therefore do not count for more during its training, although they still dominate the pooled MAE it is scored on. The CNN matches Matt's loss.
- **Hall weighting in Chronos-2 fine-tuning.** The library draws each training window from a hall picked at random, so all 17 halls are drawn equally often. The 14 newer halls weigh far more in fine-tuning than their share of the data, while the three long-history halls supply 62% of the scored points.
- **SARIMA is not in the comparison.** It was dropped on Dec 12 because its search would not finish before the deadline. Say so in the write-up, with the measured training time.
- **Bousfield's washer data has a five-week gap** from about Aug 24 to Sep 27, 2026 (see "The data and Matt's setup"). The dataset shows every washer free in that stretch. It is left in as it is, so it affects the Bousfield washer results of every model, Matt's included, and must be stated in the write-up.
- **The pooled MAE is dominated by three halls.** Bousfield, FAR and Orchard Downs supply 62% of scored test points. A model can win overall while losing on the 14 newer halls, which is why the split by history is reported.
- **Selection is driven by the same three halls.** The 14 newer halls have only 6 to 9 validation days each.
- **Short-history halls.** They have 8 to 17 test days each, so their scores are noisy.
- **One validation set.** Selection depends on 55 days, so small validation gaps between configurations are not meaningful.
- **Unequal tuning effort.** Trial counts differ by model; reporting them keeps this visible.
- **Pretraining leakage.** Not a concern; the data is private.
- **Matt's stacked model** used its own 72 validation days. His numbers are taken from his logs as they are. (This describes his earlier model. His final model, added Dec 12, chooses its meta-model round on the 55 validation days.)

## Open questions

Resolved on Dec 10 (kept for the record):

- [x] Matt's two baseline numbers reproduce exactly from the rebuilt dataset; overall MAE is pooled over all scored points.
- [x] Capacity weighting is a per-row `sample_weight` equal to hall capacity, on an absolute-error loss over the fraction.
- [x] Matt's logs hold by-horizon MAE for the stacked trees, and overall MAE per hall.
- [x] SARIMA hall: Bousfield.
- [x] Context: 80 minutes for the CNN; long for both Chronos-2 models and (by necessity) SARIMA. An earlier version of this decision gave fine-tuned Chronos-2 80 minutes; it was changed later on Dec 10.
- [x] The rebuilt datasets were still in the temporary folder.
- [x] Fine-tuned Chronos-2 context: long, at its own length chosen on validation between 1 day and 1 week (decided Dec 10, tentative). Before that the plan gave it the same length zero-shot chose, and before that 80 minutes, which was dropped once the 80-minute context was shown to strip out the time of day, the weekday and the hall. The model itself was never run at 80 minutes.
- [x] Typical-day profile as a model input: left out of the CNN and Chronos-2 (confirmed again for Chronos-2 after the hall finding). Matt's stacked trees receive it, so the difference is stated in the write-up. (His construction, if ever needed: mean fraction per hall, weekday and hour, with a training row's own day left out; see `stack_features.py`.)
- [x] Bousfield by-horizon row for Matt's trees: the numbers will come from Matt (see "Waiting on Matt").

Resolved on Dec 10 from the installed packages, the `chronos-forecasting` 2.3.2 source and the published Chronos-2 config (read, not run, unless stated):

- [x] Packages and versions: see "Environment and packages". The GPU check was run and passed.
- [x] Fine-tuning tool: `Chronos2Pipeline.fit` in `chronos-forecasting`, not AutoGluon. The earlier question about passing validation days to AutoGluon no longer applies.
- [x] Chronos-2 limits: context 8,192 steps, prediction up to 1,024 steps (64 output patches of 16). The 120M parameter count was not checked.
- [x] Missing stretches in fine-tuning: accepted. Missing values are masked in the context and left out of the loss, so held-out days can be set to missing in the training series.
- [x] Validation days in fine-tuning: `fit` makes no internal split. Selection uses our own rest-of-day scoring (see the fine-tuned model's details).

Waiting on Matt:

- [x] **Bousfield by-horizon MAE for the stacked trees.** Joseph is asking Matt. His `meta_eval.py` already holds one row per scored point with hall, horizon and error, but summarises by horizon and by hall separately. The request is the same table grouped by machine type, hall and horizon together, saved as a CSV: one added group-by line and a rerun of the script, with no retraining. From it we use the Bousfield (hall code 1) rows at 10 min, 30 min, 1 h, 2 h, 3 h, 6 h and 12 h, 14 numbers in all. Until they arrive, any Bousfield by-horizon table shows his pooled Bousfield figure (1.75 washers / 1.61 dryers) in that row, marked as a temporary placeholder. **Resolved Dec 12:** `matts stuff/models/final_model output/by_kind_hall_horizon.csv` holds MAE by machine type, hall and horizon for his final model and both baselines, on validation and test days.

Check in code or docs:

- [x] Does the project's own loader reproduce the baselines, origin count and scored-point count? Yes, exactly. `uv run python -m josephs_stuff.check_baselines` checks 33 numbers: origins, dropped origins, scored points, both baselines on test and validation days, and hold last value at all seven reported horizons. All match.
- [x] How long does one SARIMA fit take at s = 144? Measured with `statsmodels` for SARIMA(1,0,1)x(0,1,1,144) on Bousfield washers, held-out days missing: a full training run takes 1.3 minutes on 8 weeks of data and 15.3 minutes on the whole series. One likelihood evaluation takes 1.6 to 1.9 seconds and 14 to 18 seconds respectively. Every order with a seasonal term has the same internal size, so they cost about the same per evaluation; orders without one take seconds.
  - Correction: an earlier version of this answer said 28 seconds per evaluation, 45 minutes or more per fit, and a grid out of reach. That first timing did not reproduce and was about 18 times too slow. It also said a seasonal AR term doubles the model's size, which was an assumption and is wrong.
  - The 16-combination grid on the whole series is 24 slow runs (12 per series), about 6 hours of background time in total if each takes about as long as the one measured, plus the refit.
  - `statsforecast` 1.7.6 was tried as the faster route and does not work on this data: its `CSS` method fails outright on series with missing days, and `CSS-ML` returns every coefficient as exactly zero. Its per-origin forecast is also slow (5.5 s).
  - The 8-week window used for timing is also a poor estimation window for washers, because about three and a half of those weeks fall in the washer data gap.
- [x] How much history should SARIMA be given at each origin, and is that fast enough? All of it, at almost no cost. With fixed parameters, one pass of the model's filter over the whole real series gives a state at every time step, and the forecast from an origin is that state stepped forward 143 times. This shortcut was checked against `statsmodels`' own forecast at three origins and matches exactly. It costs about a millisecond per origin, after one pass of roughly 4 to 15 minutes per series depending on the model's size.
- [x] Does the fine-tuning recipe work as read from the source? Yes. LoRA fine-tuning ran with a one-week context and with validation and test days set to missing, and the tuned model forecast a validation sample normally. Training inputs must be built with `chronos.chronos2.preprocess.from_list_of_dicts(..., known_covariates_names=[...])` so the calendar fields are treated as known in advance. A 300-step trial at learning rate 1e-5 lowered the training loss from 2.18 to 1.70 but left the error on a 512-origin validation sample unchanged (1.836 / 1.799 before, 1.830 / 1.800 after), so the search in step 7 should use more steps and higher learning rates.
  - The library picks a hall at random for every training window, so all 17 halls are drawn equally often (see "Risks and caveats").
- [x] What batch size fits in 12 GB, and how many steps fit in the 2-hour box? At a one-week context: a batch of 128 series (32 hall windows) uses 7.8 GB and takes 0.5 s per step, about 7,000 steps an hour; 256 does not fit. At a four-week context a batch of 64 series needs 11.9 GB, which is the whole card, so it needs a batch of 32 or less. Set `torch.cuda.set_per_process_memory_fraction(0.9)` in every training script: under WSL an oversized run does not fail, it spills into system memory and runs about 40 times slower.
- [x] How is hall identity passed to Chronos-2? It is not; a hall code is normalised to zeros. See "Why Chronos-2 does not use Matt's 80 minutes, or a hall input".
- [x] Which context lengths should Chronos-2 try on validation? 1 day (144 steps), 1 week (1,008), 4 weeks (4,032) and the model's maximum (8,192, about 57 days). All four are cheap enough to run on every validation origin. Zero-shot chooses among all four in step 4. Fine-tuning chooses for itself between 1 day and 1 week in step 7, because anything above one week does not fit a workable batch in 12 GB. A 1-day context loses the weekday, so one week is the likelier choice for both.
- [x] How long does zero-shot inference take? Measured on 512 validation origins and scaled up: all 6,164 validation origins take about 2 minutes at 1 day or 1 week, 7 minutes at 4 weeks and 13 minutes at the maximum context. The 9,997 test origins take 3, 3, 11 and 22 minutes. Peak GPU memory is 0.7 to 7.1 GB. The installed model has 119.5M parameters, and its limits match the published config.

User decision:

- The one-step protocol was decided on Dec 10: skipped (see "Why the one-step protocol is skipped").
- [x] Fine-tuned Chronos-2 goes straight to the long context, with no 80-minute attempt (decided Dec 10).
- [x] Hall is left out of both Chronos-2 models, and the typical-day profile is not added in its place (decided Dec 10).
- [x] How should SARIMA be estimated? With `statsmodels`, as originally planned (decided Dec 10). A hand-written faster estimator was built and tried the same day, then dropped once the corrected timings showed `statsmodels` is workable; it also gave slightly biased estimates under our split. Nothing of it remains in the project.
- None open.

## Order of work

All training runs locally on one laptop (RTX 5070 Ti, 12 GB). The target finish is the evening of Dec 11, with a hard deadline of 11:59 pm on Dec 13. Searches are time-boxed, not run to a fixed trial count.

- [x] 0. Set up the `uv` project in `josephs stuff/` and install the packages (done Dec 10; GPU check passed).
- [x] 1. Copy the rebuilt datasets into the project folder. Build one shared loader (10-minute grid, day split from `matt_day_split.csv`) and one shared rest-of-day scoring function.
- [x] 2. Reproduce hold last value (3.048 / 3.332) and typical day (2.952 / 3.234) on test days, with 9,997 origins. Stop if they do not match. (Done Dec 10: all match.)
- [x] 3. Resolve the "check in code or docs" questions and report the answers. (Done Dec 10; results are in `setup-test-results.md`.)
- [x] 4. Run Chronos-2 zero-shot on validation days at each of the four candidate context lengths and take the one with the lowest error. It exercises the whole pipeline. The per-length results are kept for the comparison with the fine-tuned model. (Done Dec 10: 8,192 steps chosen, validation MAE 1.872 / 1.845; see `models/chronos2_zero_shot/select_history_length output/`.)
- [x] 5. SARIMA on Bousfield: dropped on Dec 12, not run. The search over all six settings on validation was estimated at about 24 hours of training (128 runs, 96 of them at about 15 minutes each).
- [x] 6. CNN: run the search, then the seed reruns of the top 3. (Done Dec 12: 85 trials, then 3 more seeds for the best 3; see `models/temporal_cnn/select_config output/`.)
- [x] 7. Chronos-2: run the fine-tuning search at a 1-week context and at a 1-day context (about 2 hours each), and keep the better on validation. (Done Dec 12: six runs; 1 week at learning rate 1e-4 chosen; see `models/chronos2_fine_tuned/select_config output/`.)
- [x] 8. Freeze every chosen configuration in a commit, then refit each on all 364 training days. (Done Dec 12.)
- [x] 9. Score the test days once per model. (Done Dec 12 for all three; see each model's `test_eval output/`.)
  - [x] Chronos-2 zero-shot: scored early, on Dec 11, at the user's request, because it had nothing left to choose. Test MAE 1.703 washers / 1.695 dryers, against 1.953 / 1.918 for Matt's stacked trees; see `models/chronos2_zero_shot/test_eval output/`. Do not score it again, and do not use this number when choosing settings for the other models.
- [ ] 10. Write up the tables, by-horizon errors, plots and caveats. Replace the Bousfield placeholder with Matt's by-horizon numbers first.

If time runs short, drop work in this order: the 1-day fine-tuning search, then the CNN seed reruns. (SARIMA is already dropped.)
