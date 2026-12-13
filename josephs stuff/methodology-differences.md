# How these models differ from Matt's method, and from each other

This file lists every place where the three models in this folder depart from the method of Matt's stacked trees, and every place where the three differ from each other. It covers the inputs (features), the training and the validation.

The three models:

- **Temporal CNN:** a small convolutional network trained from scratch on our data.
- **Chronos-2 zero-shot:** the pretrained forecasting model `amazon/chronos-2`, used as published.
- **Chronos-2 fine-tuned:** the same pretrained model, adapted to our data with LoRA adapters.

Each entry in the comparison is a full recipe: the model, the form of the data it takes, how much history it sees, and how it is trained. These cannot all be held equal, because some models fix part of the recipe themselves. Chronos-2 in particular decides its own data format, loss and input scaling. The comparison is therefore recipe against recipe, and this file writes each recipe out so the differences are visible.

Each difference is marked **forced** (the model or library leaves no alternative), **limited** (hardware ruled the alternatives out) or **chosen** (there was an alternative and this one was picked).

Results are not repeated here. Each script writes its log, tables and charts to an output folder next to it; see [Where the details are](#7-where-the-details-are).

Names used throughout:

| Name | Meaning |
| --- | --- |
| Fit days | The 309 days a model trains on while its settings are being chosen |
| Validation days | The 55 days used to choose settings |
| Training days | Fit and validation days together, 364 days, used for the final training |
| Test days | The 91 days scored once at the end |
| Origin | The time a forecast is made from |

## 1. What is the same as Matt's

Everything in this list is identical for Matt's stacked trees and all three models.

- **Data:** Matt's per-minute dataset (`machine_counts_per_minute_v2.csv`, built by his `build_dataset_v2.py`) and his `hall_capacity.csv`. 17 halls, washers and dryers.
- **Day split:** Matt's random split by whole days, read from a saved list and never redrawn. 91 test days (20% of 455), 55 validation days (15% of the remaining 364) and 309 fit days.
- **Task:** from an origin on every hour from 00:00 to 22:00, forecast the number of free machines every 10 minutes until 23:50 (up to 143 steps).
- **Origins:** an origin counts only if the hall has a row at the origin and at each 10-minute mark back to 80 minutes before it. That gives 9,997 origins on test days and 6,164 on validation days.
- **Post-processing:** convert to machines, clip to between 0 and the hall's capacity, round to whole machines.
- **Score:** mean absolute error (MAE) in whole machines, pooled over every scored point. A step is scored only if the dataset has a row for it. There are 769,319 scored points per machine type on test days.
- **Same scored points:** each test script checks that its scored points equal Matt's, overall and in every hall, and stops if they do not.
- **Final training:** the models that are scored on test days were trained on all 364 training days.
- **Target:** the fraction of machines free (count divided by capacity). Matt's meta-model is the one exception: it works in machines.

For our three models, the test days were scored once each, after the model's settings had been chosen. For the temporal CNN and fine-tuned Chronos-2 the chosen settings were committed before the scoring.

Three checks support this.

- Matt's two model-free baselines (hold the last value, and the typical day) were reproduced from this folder's loader and scoring to three decimals.
- The day list this folder's models read was compared with the split drawn by Matt's code, and with the day list his final model saved. All 455 days are in the same set.
- Matt rescored his final model's saved forecasts with this folder's loader and scoring. He reports that all 336 numbers agree with his own, with identical origin and point counts (`matts stuff/models/final_model output/comparison_with_joseph.md`).

Matt's numbers in every comparison are taken from his own output folders; his models were not run here.

## 2. Matt's stacked trees, in brief

This is the method the differences below are measured against: Matt's final model, `matts stuff/models/final_model.py`. It was read from that script, `stack_features.py`, `recursion.py`, `grid_gb_mae.py` and their logs.

- **Models:** one stack per machine type. A stack is a general XGBoost model, a second XGBoost model trained only on busy rows (30% or fewer machines free), the typical-day value, and an XGBoost meta-model that combines the three. The meta-model starts from the general model's prediction and learns corrections to it.
- **Inputs of the two base models (20):**
  - Calendar of the predicted time: minute, hour, day of month, weekday, month.
  - Hall, as a category.
  - The fraction free 10, 30, 60 and 90 minutes before the predicted time, for washers and for dryers.
  - A typical-day value for washers and for dryers: the mean fraction free for that hall, weekday and hour over the training days.
  - Two values derived from those: the 10-minute lag minus the typical value, and the 10-minute lag minus the 30-minute lag.
- **Inputs of the meta-model (11):** the three base predictions, the horizon, hour, weekday, hall, capacity, and three values describing the state at the origin.
- **How a forecast is made:** one 10-minute step at a time. From the origin the model has the real counts at the origin and the 80 minutes before it (9 values per machine type). Each step's prediction is clipped, rounded and fed back as an input to later steps. Washers and dryers step together.
- **Training of the base models:** on every per-minute row of the days they are trained on (1,795,401 rows on the 309 fit days; 2,181,321 on all 364 training days). Each row predicts the value at one time from real earlier values. The loss is absolute error on the fraction, with each row weighted by its hall's capacity.
- **Training of the meta-model:** on rest-of-day forecasts made by base models that had not seen those days (5 folds of whole days), repeated for 4 rounds. The first round feeds back the general model's predictions; each later round feeds back the previous meta-model's own outputs. The loss is absolute error in machines.
- **Selection and final training:** while choices are being made, every model is trained on the 309 fit days only, and the typical-day values come from the fit days. The chosen configuration is then trained again on all 364 training days.
- **What was chosen, and on which days:**

| Choice | Chosen by | Days used |
| --- | --- | --- |
| Tree settings of the base models | Taken from his earlier grid search: 3-fold cross-validation by day, on the error of single predictions from real earlier values | All 364 training days, which include the 55 validation days |
| Number of trees in the base models | Early stopping | The 55 validation days |
| Number of trees in the meta-model | Early stopping | 15% of the fit days that supply its training rows |
| Which round of the meta-model to use | Rest-of-day MAE, per machine type | The 55 validation days |

The settings of the meta-model itself are fixed and were not searched.

**An earlier version.** Matt's earlier stacked model (`stack_gb.py`, scored by `meta_eval.py`) is the same recipe. Its main difference is that it chose its meta-model round on 72 days of its own, drawn from the 364 training days, not on the 55 validation days. It scores 1.953 washers / 1.918 dryers on the test days; the final model scores 1.991 / 1.932. Our three per-model test reports were written before the final model existed, so the rows named "Matt's stacked trees" in them are the earlier model.

## 3. Differences at a glance

### 3.1 What a model is given for one forecast

| | Matt's stacked trees | Temporal CNN | Chronos-2 zero-shot | Chronos-2 fine-tuned |
| --- | --- | --- | --- | --- |
| **History of the hall** | 80 minutes (9 values per machine type); 4 of them are read at each step | 80 minutes (9 values per machine type), all at once | Up to 8,192 steps, about 57 days | Up to 1,008 steps, 1 week |
| **Told which hall** | Yes, as a category | Yes, as a learned vector | No | No |
| **Calendar** | Minute, hour, day of month, weekday, month | The same fields for each forecast step, re-encoded (23 values) | Time of day and weekday | Time of day and weekday |
| **Horizon** | Meta-model only | Yes, one of the 23 values | Not an input | Not an input |
| **Other machine type** | Its lags are inputs | Its history is an input | Forecast jointly | Forecast jointly |
| **Typical-day profile** | Yes, with two derived values | No | No | No |

### 3.2 How a forecast is produced

| | Matt's stacked trees | Temporal CNN | Chronos-2 zero-shot | Chronos-2 fine-tuned |
| --- | --- | --- | --- | --- |
| **Models** | One stack per machine type | One network for both machine types | One model for both machine types | One model for both machine types |
| **Steps** | One 10-minute step at a time, feeding back its own predictions | All 143 steps in one pass | All 143 steps in one pass | All 143 steps in one pass |
| **Output** | One number per step | One number per step | 21 quantiles per step; the median is used | 21 quantiles per step; the median is used |

### 3.3 Training

| | Matt's stacked trees | Temporal CNN | Chronos-2 zero-shot | Chronos-2 fine-tuned |
| --- | --- | --- | --- | --- |
| **Trained on our data** | Yes | Yes, from random weights | No | Yes: 1.2 million adapter weights; the 119.5 million pretrained weights are frozen |
| **One training sample** | Base models: one per-minute row. Meta-model: one step of a rest-of-day forecast | One rest-of-day forecast from a 10-minute mark | None | A window at a random position in a random hall's series: up to 1 week of history, then 143 steps of target |
| **Time grid** | Every minute | Every 10 minutes | None | Every 10 minutes |
| **Training targets** | Base models: the value at the row's own minute. Meta-model: steps to 23:50 | The rest of the origin's day, to 23:50 | None | The next 143 steps, which run past midnight |
| **Loss** | Absolute error on the fraction, weighted by capacity (base models); absolute error in machines (meta-model) | Absolute error on the fraction, weighted by capacity | None | The model's own quantile loss over 21 quantiles, on its normalised scale, not weighted by capacity |
| **How halls weigh in training** | By their number of rows, times capacity | By their number of origins, times capacity | Not applicable | Every hall is drawn equally often |
| **Held-out days** | Not in the training rows | No training origin or target falls on one | Not applicable | Set to missing in the training series |
| **Optimiser** | XGBoost | AdamW, constant learning rate, weight decay 0.01 | None | AdamW, constant learning rate, weight decay 0.01, no gradient clipping |

### 3.4 Validation

| | Matt's stacked trees | Temporal CNN | Chronos-2 zero-shot | Chronos-2 fine-tuned |
| --- | --- | --- | --- | --- |
| **Days** | The 55 validation days for two of its four choices (see section 2) | The 55 validation days | The 55 validation days | The 55 validation days |
| **Metric** | Rest-of-day MAE per machine type for the meta-model round; error of single predictions for the numbers of trees | Rest-of-day MAE, washers and dryers averaged | Rest-of-day MAE, washers and dryers averaged | Rest-of-day MAE, washers and dryers averaged |
| **What was chosen** | Tree settings, numbers of trees, meta-model round | Learning rate, channels, kernel size, dropout, batch size, hall vector size, number of epochs | History length | History length, learning rate, number of steps |
| **Size of the search** | 4 meta-model rounds; tree settings from an earlier grid of 36 combinations and a second stage | 85 random trials, then 3 more seeds for the best 3 | 4 history lengths | 6 runs (2 history lengths by 3 learning rates), each checked at 12 step counts |
| **Seeds in the search** | One | One per trial; three for the best 3 | Not applicable | One |
| **Final models scored on test days** | One stack per machine type | Five (seeds 1 to 5); the mean and spread are reported | One | One |

## 4. Each difference, with its reason

### 4.1 Temporal CNN

The CNN is the like-for-like comparison. Nothing in a neural network restricts the data format, so it is given the same 80 minutes of history, the hall and the calendar that the trees get, and it is trained with the same loss as the trees' base models. All of its differences are chosen.

**Features**

- **No typical-day profile (chosen).** The trees get a typical value per hall, weekday and hour, and two values derived from it. The CNN gets none of the three, to keep it simple. The hall vector and the calendar give it what it needs to learn such a profile itself; whether it does was not measured.
- **All 9 history values at once (chosen).** The trees read 4 lags at each step. The CNN reads the whole 80-minute window in one go. The information is the same 9 values per machine type.
- **Calendar re-encoded (chosen).** A network cannot use raw calendar numbers well, so Matt's fields are given in another form, for each of the 143 forecast steps: time of day as a sine and a cosine, weekday as 7 indicators, month as 12 indicators, and day of month divided by 31.
- **Horizon as an input (chosen).** Each forecast step is told how far it is from the origin (1/143 to 1). Without it the network could not tell when the origin was. The trees' base models have no horizon input; their meta-model has.

**How a forecast is produced**

- **One network for both machine types (chosen).** Matt has one stack per machine type.
- **All 143 steps in one pass (chosen).** The trees step forward and feed back their own predictions. The CNN never sees its own predictions.

**Training**

- **A training sample is a whole rest-of-day forecast (chosen).** The trees' base models learn from single rows with real earlier values. The CNN's loss covers every step from the origin to 23:50.
- **Origins on every 10-minute mark (chosen).** Training origins are every 10-minute mark from 00:00 to 23:40 where the hall has its 9 history values, not only the hourly origins that are scored. That gives 178,173 origins on the fit days and 216,497 on all training days. Hourly origins alone would give 28,666 on the fit days.
- **10-minute grid (chosen).** The trees' base models train on every minute.
- **Loss (same as Matt's base models).** Absolute error on the fraction, weighted by hall capacity, so it equals error in machines. Steps past 23:50 and steps without data are left out.
- **Number of epochs by validation loss (chosen).** Within a run, the epoch that is kept is the one with the lowest loss on the validation days, with training stopped after 10 epochs without a better one. The loss is the training loss formula, computed before rounding and clipping. The configuration itself is chosen by MAE, as for every model.

**Validation**

- **Random search, then seeds (chosen).** 85 trials in 3.1 hours, each a random draw from this space:

| Setting | Values |
| --- | --- |
| Learning rate | 0.0001 to 0.01, on a log scale |
| Channels | 16, 32, 64 |
| Kernel size | 3, 5 |
| Dropout | 0 to 0.3 |
| Batch size | 128, 256, 512 |
| Hall vector size | 4, 8 |

- **The best 3 trials were trained again with 3 more seeds, and the choice is by their mean (chosen).** The means are 1.820, 1.824 and 1.836. The first two are closer to each other than either one's spread over seeds.
- **Chosen settings:** learning rate 0.000145, 16 channels, kernel size 3, dropout 0.18, batch size 512, hall vector size 4. The network has 14,286 weights.
- **Epochs for the final training: 96,** the median of the kept epochs of the three seed runs (96, 97 and 77).
- **The 100-epoch limit cut two of those three runs short.** Trials were limited to 100 epochs. Two of the chosen configuration's seed runs were still at their best near the limit, so the 96 is partly set by it. Their validation loss had nearly stopped falling by then (for one of them, 0.0774 at epoch 75 and 0.0770 at epoch 100).
- **Five final models (chosen).** The final training is repeated with 5 seeds on all training days. The test result is their mean and spread; the detailed tables and charts are for the seed with the median test MAE.

**The network**

Two stages, built from the residual blocks of Bai, Kolter and Koltun (2018), "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", arXiv:1803.01271. The diagram is [`models/temporal_cnn/architecture.png`](models/temporal_cnn/architecture.png).

- **History stack:** convolutions over the 9 history values. Its output at the last value is one vector describing the history.
- **Timeline stack:** a sequence of the 143 forecast steps. Each step holds its 23 calendar values, the history vector and the hall vector. Convolutions along it, then a 1x1 convolution, give washers and dryers for every step.
- **From the paper:** residual blocks of two weight-normalised dilated convolutions, each followed by ReLU and spatial dropout (section 3.4); padding on the left only, so no step sees later steps (section 3.2); dilation doubling from block to block.
- **Not from the paper:** the two-stage layout, and producing every forecast step in one pass.
- **No activation on the output.** Forecasts may fall outside 0 to 1; the shared post-processing clips them.

### 4.2 Chronos-2 zero-shot

Chronos-2 fixes its own data format and input scaling, so it shares only the data, the split, the task and the scoring with Matt's method.

**Features**

- **Long history, not 80 minutes (forced in practice).** The model is never trained on our data, so the history it is shown is all it knows about a hall. It also reads its input in blocks of 16 steps, and 9 values are less than one block.
- **No hall input (forced).** The model rescales every input series by that series' own average and spread. A hall code is the same at every step, so it becomes all zeros. This was run with the installed package: hall codes 1, 5, 11 and 17 all come out as zeros. The package has no separate input for fixed attributes of a series.
  - Each hall is still passed as its own series, and every forecast keeps its hall label. The model has to recognise a hall from its history.
- **Calendar reduced to time of day and weekday (chosen).** They are given as two numbers for every past and future step. Month and day of month are not given.
- **No typical-day profile (chosen).** As for the CNN. The long history shows the model the hall's own level and daily rhythm directly.
- **History may include earlier held-out days (chosen, as Matt's lags do).** The history is the real past up to the origin, whichever set those days belong to. Matt's lags cross day boundaries in the same way; the difference is that 57 days of history reach much further back than 80 minutes.
- **Halls with less history than the length get what exists.** Fourteen of the 17 halls have only 29 to 63 days of data.

**How a forecast is produced**

- **Washers and dryers jointly (chosen).** They are passed as two targets of one task per hall.
- **One pass, no feeding back (forced, in our favour).** The model forecasts up to 1,024 steps at once; our longest forecast is 143.
- **Median as the forecast (chosen).** The model returns 21 quantiles per step. The median is the natural single number for an absolute-error score.

**Training**

- **None.** No weight is changed.

**Validation**

- **Only the history length is chosen.** Four lengths were scored on every validation origin:

| History length | Validation MAE, washers | Validation MAE, dryers |
| --- | --- | --- |
| 1 day (144 steps) | 2.701 | 2.908 |
| 1 week (1,008 steps) | 1.889 | 1.874 |
| 4 weeks (4,032 steps) | 1.874 | 1.849 |
| **The model's maximum, about 57 days (8,192 steps), chosen** | 1.872 | 1.845 |

- **The three long lengths are nearly tied.** One day is far worse: weekday does not change within one day, so the model's rescaling removes it.
- **Order of test scoring.** This model was scored on the test days before the other two were trained, because it had nothing left to choose. Its test numbers were not used for any choice for the other two.

### 4.3 Chronos-2 fine-tuned

Same model and inputs as zero-shot. The differences from zero-shot are the training and the history length.

**Features**

- **Long history, not 80 minutes (forced).** With an 80-minute history, an hour-of-day input comes out identical for origins at 08:00, 14:00 and 20:00 after the model's rescaling, and weekday and hall come out as zeros. With a one-week history the same hour-of-day input differs by origin as it should. This was run with the installed package. An 80-minute Chronos-2 would see only the shape of the last 9 values.
- **History of 1 week at most (limited by the 12 GB GPU).** At a 1-week history, a training batch of 128 series uses about 7.9 GB. At 4 weeks a batch of 64 series needs the whole card. Smaller batches were not tried. Zero-shot has no such limit.
- **No hall input, calendar of time of day and weekday, no typical-day profile.** As for zero-shot, for the same reasons. Fine-tuning cannot recover the hall, because the model receives the same input for every hall.

**Training**

- **LoRA adapters (chosen).** The pretrained weights are frozen. Small adapter layers are trained: 1,206,912 weights of 120,684,576. The adapter settings are the library's defaults (rank 8, on the attention layers and the output layer).
- **The model's own quantile loss (kept).** The model outputs 21 quantiles per step, and its built-in loss scores all of them, on the model's own normalised scale. The library's `fit` method offers no other loss. The training loop here is written by hand, so a different loss on the median alone was possible; it was not tried.
  - *The median's part of this loss is exactly absolute error.* The other 20 quantiles are trained as well and never scored.
  - *It is not weighted by capacity and not in machines.* A large hall does not count for more in training, although large halls dominate the pooled score.
- **Training windows drawn at random (chosen, as the library draws them).** A hall is picked at random, then a position in its series. The steps before it are the history and the 143 steps after it are the target.
  - *Every hall is drawn equally often.* The 14 newer halls weigh far more in training than their share of the data, while the three long-history halls supply 62% of the scored test points.
  - *Training origins fall on any 10-minute mark and targets run past midnight,* unlike the scored task, which starts on the hour and stops at 23:50.
- **Held-out days are set to missing in the training series (chosen).** Missing targets are left out of the loss, so no target falls on a held-out day. This also removes those days from the history the model trains on, which is stricter than Matt's method requires. During the search about a third of the days are missing from training histories; at forecast time the history is complete.
- **Optimiser (chosen).** AdamW with a constant learning rate, weight decay 0.01 (the `torch` default) and no gradient clipping. The library's `fit` differs on all three: its rate falls to zero, it uses no weight decay, and it clips gradients.
  - *Reason for the constant rate:* the number of steps is chosen on validation and the model is then trained again for that many steps. With a constant rate, a model kept at step N of a longer run has followed the same recipe as a fresh run of N steps.

**Validation**

- **A grid of 2 history lengths by 3 learning rates (chosen).** Each of the 6 runs trained for 3,000 steps at a batch of 128 series and was scored on every validation origin every 250 steps. The model with the lowest MAE of a run's 12 checks was kept, which also chooses the number of steps. Each cell is that MAE, washers and dryers averaged:

| History length | Learning rate 0.00001 | Learning rate 0.00005 | Learning rate 0.0001 |
| --- | --- | --- | --- |
| 1 week (1,008 steps) | 1.755 (step 2,750) | 1.737 (step 2,500) | **1.731 (step 500), chosen** |
| 1 day (144 steps) | 1.852 (step 2,750) | 1.834 (step 1,000) | 1.827 (step 2,500) |

- **One seed per run.** The three 1-week runs differ by at most 0.024, and the spread over seeds was not measured, so the ranking among them is not firmly established.
- **The chosen step is the lowest of 12 noisy checks.** After step 500 the chosen run moved between 1.734 and 1.771 without a trend.
- **No validation loss was computed.** The quantile loss is recorded for training batches only. Validation is by MAE alone.
- **Final training:** from the pretrained weights again, 500 steps on all training days with the test days set to missing, one run.

## 5. Differences between our three models

| | Temporal CNN | Chronos-2 zero-shot | Chronos-2 fine-tuned |
| --- | --- | --- | --- |
| **Starting point** | Random weights | Pretrained | Pretrained |
| **Weights trained on our data** | 14,286 | None | 1,206,912 adapter weights |
| **History length** | 80 minutes | About 57 days | 1 week |
| **Told which hall** | Yes | No | No |
| **Calendar given** | Time of day, weekday, month, day of month | Time of day, weekday | Time of day, weekday |
| **Training loss** | Absolute error weighted by capacity | None | Quantile loss, not weighted |
| **Trained on the scored task** | Yes: rest-of-day forecasts to 23:50 | Not trained | No: 143-step windows from any 10-minute mark, past midnight |
| **Settings chosen on validation** | 6 settings and the number of epochs | 1 | 2 settings and the number of steps |
| **Runs in the search** | 85, then 9 seed runs | 4 scorings, no training | 6 |
| **Seeds in the final result** | 5 | Not applicable | 1 |

- **The two Chronos-2 models use different history lengths.** Zero-shot chose about 57 days; fine-tuning could try only 1 day and 1 week. The gap between them therefore mixes the effect of fine-tuning with the effect of history length. For a like-for-like figure, zero-shot scores 1.889 washers / 1.874 dryers on validation days at the fine-tuned model's 1-week history.
- **Only the CNN has a spread over seeds.** A difference between the CNN and another model can be judged against that spread. A difference between the two Chronos-2 models cannot.
- **Tuning effort is unequal.** The CNN had 85 trials, fine-tuning 6 runs and zero-shot 4 history lengths.

## 6. What to keep in mind when reading the results

- **Only the CNN matches Matt's 80 minutes.** Both Chronos-2 models see far more history than the trees. Where Chronos-2 beats the trees, part of that may come from the longer history and not from the model.
- **Neither the CNN nor Chronos-2 gets the typical-day profile** that the trees get.
- **Matt's final model chooses on the same 55 validation days as ours,** for its meta-model round and its numbers of base-model trees. Its tree settings come from an earlier grid search over all 364 training days, which include those 55 days.
- **Matt's choices are made per machine type; ours are made on washers and dryers averaged,** because each of our models covers both machine types.
- **Random days are not a forecast of the future.** Every model, Matt's included, trains on days that come after some test days. The result measures how well a model fills in an unseen day.
- **The pooled MAE is dominated by three halls.** Bousfield, FAR and Orchard Downs have about 15 months of data and supply 62% of the scored test points. The other 14 halls have 8 to 17 test days each, so their scores are noisy.
- **Selection rests on 55 days.** Small validation differences between configurations are not meaningful.
- **Bousfield's washer data has a five-week gap** from about Aug 24 to Sep 27, 2026, in which the dataset shows almost every washer free. It is left in as it is and affects the Bousfield washer results of every model, Matt's included.
- **Matt's one-step models are not part of this comparison.** He also has models that predict the current count from real counts 10 to 90 minutes earlier, scored on every minute of the test days. Our models were built and chosen for the rest-of-day task only and were not scored on that one.

## 7. Where the details are

| What | Where |
| --- | --- |
| Temporal CNN: search, seed runs and the chosen settings | [`models/temporal_cnn/select_config output/`](models/temporal_cnn/select_config%20output/) |
| Temporal CNN: test days | [`models/temporal_cnn/test_eval output/`](models/temporal_cnn/test_eval%20output/) |
| Chronos-2 zero-shot: the four history lengths | [`models/chronos2_zero_shot/select_history_length output/`](models/chronos2_zero_shot/select_history_length%20output/) |
| Chronos-2 zero-shot: test days | [`models/chronos2_zero_shot/test_eval output/`](models/chronos2_zero_shot/test_eval%20output/) |
| Chronos-2 fine-tuned: the six runs and the chosen settings | [`models/chronos2_fine_tuned/select_config output/`](models/chronos2_fine_tuned/select_config%20output/) |
| Chronos-2 fine-tuned: test days | [`models/chronos2_fine_tuned/test_eval output/`](models/chronos2_fine_tuned/test_eval%20output/) |
| The network | [`models/temporal_cnn/model.py`](models/temporal_cnn/model.py) |
| Everything around the network: inputs, loss, training loop, validation | [`src/josephs_stuff/cnn.py`](src/josephs_stuff/cnn.py) |
| The fine-tuning loop | [`models/chronos2_fine_tuned/fine_tune.py`](models/chronos2_fine_tuned/fine_tune.py) |
| Everything around that loop: training windows, loss, validation | [`src/josephs_stuff/chronos_tune.py`](src/josephs_stuff/chronos_tune.py) |
| How Chronos-2 is given its inputs | [`src/josephs_stuff/chronos_io.py`](src/josephs_stuff/chronos_io.py) |
| The shared task and scoring | [`src/josephs_stuff/protocol.py`](src/josephs_stuff/protocol.py) |
| Matt's final stacked trees | `matts stuff/models/final_model.py`, `stack_features.py`, `recursion.py`; results in `matts stuff/models/final_model output/` |
