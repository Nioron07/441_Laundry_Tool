# Forecasting model comparison

This folder compares four forecasting models against Matt's tree models on washer and dryer availability in the residence halls. The full plan, with Matt's setup and all reference numbers, is in [forecasting-comparison-plan.md](forecasting-comparison-plan.md).

**Status (Dec 12, 2026):** the environment is installed, the shared loader and scoring reproduce Matt's baselines exactly, and the timing checks are done; see [setup-test-results.md](setup-test-results.md). Chronos-2 zero-shot has been run on validation days and its history length chosen; see [`models/chronos2_zero_shot/select_history_length output/`](models/chronos2_zero_shot/select_history_length%20output/). Zero-shot Chronos-2 has also had its one test-day scoring: 1.703 washers / 1.695 dryers, against 1.953 / 1.918 for Matt's stacked trees; see [`models/chronos2_zero_shot/test_eval output/`](models/chronos2_zero_shot/test_eval%20output/). No other model has been trained for real or scored on test days yet. The descriptions below are what each model will be, and the evidence is what has been established so far.

**Where things live.** Each candidate model has its own folder under `models/`, holding its scripts. Every script writes its own results, in the same form as Matt's scripts: a folder named `<script> output/` next to the script, with the log, the tables as CSV files and the charts. Those files are the record of a run; nothing in them is typed in by hand.

| Candidate | Folder |
| --- | --- |
| Chronos-2, zero-shot | `models/chronos2_zero_shot/` |
| Chronos-2, fine-tuned | `models/chronos2_fine_tuned/` (scripts written Dec 12; nothing trained yet) |
| SARIMA | Dropped on Dec 12, not run (see below) |
| Temporal CNN | `models/temporal_cnn/` (scripts written Dec 12; the network itself is not written yet) |

Code shared by every candidate (loader, scoring, baselines, reporting) is in `src/josephs_stuff/`. The `scripts/` folder holds only the early checks of hardware limits and timings, written up in [setup-test-results.md](setup-test-results.md).

| Script | Output folder | What it holds |
| --- | --- | --- |
| `models/chronos2_zero_shot/select_history_length.py` | [`select_history_length output/`](models/chronos2_zero_shot/select_history_length%20output/) | Validation days: Chronos-2 zero-shot at four history lengths, and the chosen length in detail |
| `models/chronos2_zero_shot/test_eval.py` | [`test_eval output/`](models/chronos2_zero_shot/test_eval%20output/) | Test days: Chronos-2 zero-shot next to Matt's stacked trees and the two baselines |
| `models/chronos2_fine_tuned/fine_tune.py` | None in git; each run writes to `runs/chronos2_fine_tuned/<name>/` | One fine-tuning run with one set of settings. Its training loop is written by hand; the pieces around it are in `src/josephs_stuff/chronos_tune.py` |
| `models/chronos2_fine_tuned/select_config.py` | `select_config output/` (not run yet) | Validation days: every fine-tuning run next to zero-shot and the baselines, and the chosen run in detail |

The tables and charts follow Matt's `meta_eval.py` and `recursive_eval.py`: MAE, RMSE, bias, exactly right and within one machine; overall, by horizon, by horizon band, busy rows, by hall, and by forecast start hour. The shared code is `src/josephs_stuff/report.py`.

## What "model" means here

Each entry in the comparison is a full recipe: the model, the shape of the data it takes, how much history it sees, and how it is trained. These cannot be held equal across the four models, because some of them fix part of the recipe themselves. Chronos-2 in particular decides its own data format, loss and input scaling. The comparison is therefore recipe against recipe, and each recipe is written out in full so the differences are visible.

## What every model shares

- **Day split:** Matt's random split by day. 309 fit days, 55 validation days, 91 test days.
- **Task:** Matt's rest-of-day forecast. From an origin on each hour (00:00 to 22:00), forecast free machines every 10 minutes until 23:50.
- **Scoring:** predictions are converted to machines, clipped to between 0 and the hall's capacity, rounded, and scored by mean absolute error pooled over every scored point.
- **Selection:** settings are chosen on the validation days. The test days are scored once at the end.
- **Numbers to beat (test days, washers / dryers):** Matt's stacked trees 1.953 / 1.918. Hold last value 3.048 / 3.332. Typical day 2.952 / 3.234.

## Model descriptions

| | SARIMA (dropped Dec 12, not run) | Temporal CNN | Chronos-2, zero-shot | Chronos-2, fine-tuned |
| --- | --- | --- | --- | --- |
| **What it is** | Classical statistical model with a daily season | Small convolutional network, trained from scratch | Pretrained forecasting model (`amazon/chronos-2`), used as published | The same pretrained model, adapted to our data with LoRA |
| **Halls covered** | Bousfield only | All 17 | All 17 | All 17 |
| **Models fitted** | Two: washers, dryers | One, for all halls and both machine types | None | One, for all halls and both machine types |
| **Data format** | One series: one hall, one machine type, on a 10-minute grid | A fixed window per origin: 9 washer values, 9 dryer values, calendar fields, hall | One item per hall: washers and dryers as joint targets, calendar fields as known-future inputs, on a 10-minute grid | Same as zero-shot |
| **History seen at a forecast** | Long: days of that series | 80 minutes (9 values), as Matt's trees | Long: the model's maximum, 8,192 steps (about 57 days), chosen on validation from 1 day, 1 week, 4 weeks and the maximum | Long: 1 day or 1 week, chosen on validation for this model |
| **Told which hall** | Not applicable (one hall) | Yes, as a learned hall embedding | No | No |
| **Other inputs** | None | The other machine type's past, calendar | The other machine type, calendar | Same as zero-shot |
| **Target** | Fraction of machines free | Fraction of machines free | Fraction of machines free; the model rescales it itself | Same as zero-shot |
| **Training method** | Parameters estimated once on Bousfield's training days, then held fixed at every origin | Trained on windows from training days; origins at any 10-minute mark | No training | LoRA fine-tuning with a hand-written training loop built from the library's own pieces; training windows are drawn at random from each hall's series, as the library's `fit` draws them |
| **Loss** | Likelihood (the `statsmodels` default) | Absolute error on the fraction, weighted by hall capacity, as Matt's trees | None | Chronos-2's own quantile loss |
| **Held-out days in training** | Marked missing | No training target falls on one | Not applicable | Set to missing in the training series |
| **Chosen on validation** | The four orders p, q, P, Q, each 0 or 1 (16 combinations) | Network size, learning rate, dropout, batch size | Context length only | Context length, learning rate and number of steps |
| **Forecast produced** | All steps to 23:50 from fixed parameters | All 143 steps in one pass | 21 quantiles per step; the median is used | Same as zero-shot |
| **Matches Matt's setup** | Split, task and scoring only | Split, task, scoring, context, target, loss, and inputs apart from the typical-day profile | Split, task and scoring only | Split, task and scoring only |

## Why each model has this description

Each point gives the choice, the reason, and the evidence. "Forced" means the model or library left no alternative. "Chosen" means there was an alternative and this one was picked.

### SARIMA

**Dropped on Dec 12; no SARIMA model was trained or scored.** The search was changed on Dec 12 to choose all six settings (p, d, q, P, D, Q, each 0 or 1) on validation days, like every other model's settings. That is 128 runs, 96 of them slow. One measured training run on the whole series takes 15.3 minutes, so training alone is about 24 hours of CPU time, with the scoring passes on top, and the hard deadline is Dec 13. The points below describe what SARIMA would have been.

- **One hall, one machine type per model (forced).** SARIMA describes a single series. It cannot share information across halls or model washers and dryers together.
- **Bousfield (chosen).** It is one of only three halls with the full history, and it behaves like an ordinary hall.
  - *Evidence:* Bousfield has data on all 455 days (309 fit, 55 validation, 91 test). Fourteen of the 17 halls have only 29 to 63 days. Orchard Downs has slightly more data but pools several laundry rooms and is the worst-scoring hall for every method in Matt's per-hall results.
- **Long history, not Matt's 80 minutes (forced).** The model's daily season is 144 steps long. Nine values are less than one season, so the seasonal part would have nothing to work from.
- **Daily season only (chosen).** A season of 144 steps is one day on the 10-minute grid. A weekly season would be 1,008 steps, which is impractical to fit. Weekly patterns are therefore not captured.
- **Sixteen order combinations, trained on all fit days (chosen).** Each of the four orders is 0 or 1.
  - *Evidence:* a training run with `statsmodels` takes 15.3 minutes on the whole series, so 16 combinations for two series is about 6 hours, and a larger grid does not fit in the time available.
  - *Evidence:* the most recent 8 weeks are a poor training window for washers, because about three and a half of them fall in the washer data gap.
- **Not yet tested:** no orders have been chosen and nothing has been scored.

### Temporal CNN

- **Built to match Matt's setup (chosen).** Nothing in a neural network restricts the data format, so this is the one new model that can take the same information as Matt's trees. It is the like-for-like comparison.
  - *Evidence, from Matt's code:* his models are pooled across halls with hall as an input; they see the count at the origin and the 80 minutes before it (lags of 10, 30, 60 and 90 minutes, stepped in 10-minute jumps); the target is the fraction free; the loss is absolute error weighted by hall capacity (`blend_gb.py:140`, `stack_gb.py:121`).
  - *Evidence that we read his setup correctly:* his day split and both of his model-free baselines were reproduced exactly from the rebuilt dataset.
- **Three places it differs from the trees (chosen).**
  - It is one model for both machine types; Matt has one per machine type.
  - It produces all 143 steps at once; Matt's trees step forward 10 minutes at a time and feed back their own predictions.
  - It trains on 10-minute marks; Matt's trees train on every minute.
- **No typical-day profile (chosen).** Matt's stacked trees get a typical-day profile per hall as an input. The CNN does not, to keep it simple. This is stated wherever the two are compared.
- **Two-stage network (chosen, Dec 12).** Convolutions over the 9 history steps give one vector. That vector, the hall embedding and each forecast step's calendar features form a 143-step sequence, and convolutions along it give the forecast for washers and dryers.
  - *Reason:* the weights are shared across forecast steps, so a time of day is learned once whatever the origin. The alternative of one long sequence of past and future steps needs a receptive field of about 150 steps, so a deeper network than this design.
- **ReLU and weight normalisation (chosen, Dec 12),** as in Bai, Kolter and Koltun (2018), "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", arXiv:1803.01271, section 3.4.
  - *Residual connections (added Dec 12):* each stack is made of the paper's residual blocks: two convolutions, with the block's input added to their output, then ReLU (the paper's equation 3). An earlier decision that day left them out. These are not skip connections: the paper states that its network has "no skip connections across layers", and neither has ours.
  - *Also from the paper (Dec 12):* padding on the left only with the right end trimmed, so no step sees later steps (section 3.2), and spatial dropout, which zeroes a whole channel at a time (section 3.4).
  - *The history vector (chosen, Dec 12):* the history stack's output at the last of the 9 steps, the one position that has seen all 9 values.
  - *Joining the inputs (chosen, Dec 12):* the history vector and the hall embedding are repeated along the 143 forecast steps and concatenated with the step features. The output layer is a 1x1 convolution.
  - *Difference from that paper:* all forecast steps come out in one pass.
- **No activation on the output layer (chosen, Dec 12).** Predictions may fall outside 0 to 1; the scoring protocol clips them.
- **AdamW, constant learning rate, default weight decay (chosen, Dec 12).** Weight decay is left at the `torch.optim.AdamW` default (0.01) and not searched, for simplicity.
- **Not yet tested:** everything. No network has been trained.

### Chronos-2, zero-shot

- **Long history (forced in practice).** The model is never trained on our data, so the history it is shown is the only thing it knows about a hall.
- **No hall input (forced).** Chronos-2 cannot use a hall code.
  - *Evidence:* the model rescales every input series by its own average and spread. A hall code is the same at every step, so it becomes all zeros. This was run with the installed package: hall codes 1, 5, 11 and 17 all come out as zeros. The package has no separate input for fixed attributes of a series.
  - Each hall is still passed as its own series and each forecast keeps its hall label. The model is simply not told which hall it is looking at; it has to work that out from the history.
- **The maximum history, about 57 days (chosen on validation).** It has the lowest validation error of the four lengths tried.
  - *Evidence:* validation error (washers / dryers) is 2.701 / 2.908 at 1 day, 1.889 / 1.874 at 1 week, 1.874 / 1.849 at 4 weeks and 1.872 / 1.845 at the maximum. The three long lengths are nearly tied.
  - *Evidence:* one day is far worse. The model's rescaling removes any calendar input that does not change within the history shown, and weekday is constant within one day, so a 1-day history loses it.
- **No chaining of forecasts (forced, in our favour).** One pass covers the whole horizon.
  - *Evidence:* the published model config allows up to 8,192 steps of history and 1,024 steps of forecast. Our longest forecast is 143 steps.
- **Median as the forecast (chosen).** The model returns 21 quantiles per step. The median is the natural single number for an absolute-error score.
- **Tested so far:** run on every validation origin at four history lengths (plan step 4). It beats both baselines on validation days (hold last value 3.183 / 3.460, typical day 2.984 / 3.240). On test days it scores 1.703 / 1.695, ahead of Matt's stacked trees (1.953 / 1.918), with far more history than the trees see.

### Chronos-2, fine-tuned

- **Long history, not Matt's 80 minutes (forced).** The first plan gave this model 80 minutes, because it is trained on our data as the trees are. That turned out not to be workable.
  - *Evidence:* with an 80-minute history, an hour-of-day input comes out identical for origins at 08:00, 14:00 and 20:00 after the model's rescaling, so the model cannot tell what time it is. Weekday and hall come out as zeros. With a one-week history, the same hour-of-day input differs by origin as it should. This was run with the installed package.
  - *Further evidence:* the model reads its input in blocks of 16 steps. Nine values are less than one block.
  - An 80-minute Chronos-2 would see only the shape of the last 9 values, with no usable time, weekday or hall.
- **Its own history length, 1 day or 1 week (chosen, tentative; the upper limit is forced).** Each Chronos-2 model uses the length that works best for it on validation, within what it can run. An earlier version of this plan gave both the same length.
  - *Evidence:* in a fine-tuning trial at a 1-week history, a batch of 128 series used 7.8 GB of the 12 GB GPU. At a 4-week history a batch of 64 series needed the whole card. Smaller batches were not tried.
  - *Consequence:* if zero-shot chooses a longer history, the gap between the two Chronos-2 rows reflects history length as well as fine-tuning. Zero-shot is scored at every length on validation days, so its error at the fine-tuned model's length can be reported next to it.
- **AdamW, constant learning rate, default weight decay, no gradient clipping (chosen, Dec 12).** The library's `fit` differs on three points: its rate falls to zero, it uses no weight decay, and it clips gradients.
  - *Reason for the constant rate:* the step count is chosen on validation and the model is then retrained for that many steps. With a constant rate, the model kept at step N of a longer run has followed the same recipe as a fresh run of N steps.
- **Quantile loss, not Matt's capacity-weighted loss (kept).** The model is trained with its own loss, as the library's `fit` method does. Since Dec 12 the training loop is written by hand, so the loss could be replaced; it has not been.
  - *Consequence:* large halls do not count for more during its training, although they still dominate the pooled score.
- **Training windows drawn by the library (forced).** `fit` picks a random position in each series and uses the steps after it as the target. We cannot hand it a list of origins.
  - *Consequence:* held-out days are set to missing in the training series, which the library leaves out of the loss. Those days are then also missing from the history the model trains on, while the history at forecast time is complete.
- **LoRA through `chronos-forecasting`, not AutoGluon (chosen).** The package fine-tunes Chronos-2 itself.
  - *Evidence:* AutoGluon would add about 60 packages, force an older pandas, and declares support only up to Python 3.13. This project runs on 3.14.
- **Tested so far:** only a short trial (300 steps at a 1-week history), which showed the recipe runs. No real fine-tuning run has been made and no setting has been chosen.

## Important: a gap in Bousfield's washer data

Bousfield has almost no washer starts from about Aug 24 to Sep 27, 2026. The raw export has 1 washer start in those five weeks, against 93 to 165 dryer starts a week and 475 to 844 washer starts a week in October. The same weeks of 2025 were among the busiest. This looks like missing data, and it covers 24 fit, 4 validation and 7 test days.

We are proceeding as originally planned given the time constraints: Bousfield stays the SARIMA hall, no days are removed or treated specially, and the split, training and scoring are unchanged. The gap affects the Bousfield washer results of every model, Matt's included, and is stated wherever those results are reported.

## Consequences for reading the results

- **Only the CNN matches Matt's 80 minutes.** SARIMA and both Chronos-2 models see far more history. If Chronos-2 beats the trees, part of that may come from the longer history and not from the model.
- **Fine-tuning is limited to a history of one week or less** by the 12 GB GPU, while zero-shot can use up to about 57 days. The two Chronos-2 models may therefore be compared at different history lengths.
- **A 1-day history loses the weekday.** Zero-shot Chronos-2 is about 0.9 machines worse with it than with a week. It is still one of the two lengths the fine-tuned model tries.
- **SARIMA is not in the comparison.** It was dropped on Dec 12 because its search would not finish before the deadline.

## Setup

This is a `uv` project on Python 3.14.

```
uv sync
uv run python your_script.py
```

Packages: `numpy`, `pandas`, `torch`, `chronos-forecasting` (pinned below 3.0), `peft`, `matplotlib`. (`statsmodels` was removed on Dec 12 when SARIMA was dropped.) Version 3.0 of `chronos-forecasting` was released on Dec 4, 2026 with a new Chronos-3 model; it is excluded as too new to build on before the deadline. The data files and `matt_day_split.csv` are not in the repository; the plan explains how the data files are rebuilt and how the split was drawn.
