# Forecasting model comparison

This folder compares three forecasting models against Matt's tree models on washer and dryer availability in the residence halls: a temporal CNN, Chronos-2 used as published (zero-shot), and Chronos-2 fine-tuned on our data.

- **How the models differ from Matt's method and from each other** (inputs, training, validation, and the reason for each difference): [methodology-differences.md](methodology-differences.md).
- **The plan the work followed,** with Matt's setup and all reference numbers: [forecasting-comparison-plan.md](forecasting-comparison-plan.md).
- **The early checks of hardware limits and timings:** [setup-test-results.md](setup-test-results.md).

**Status (Dec 12, 2026):** all three models have had their settings chosen on the validation days, been trained again on all training days, and been scored once on the test days. The results are in each model's output folders, listed below. All of them are set side by side with every model of Matt's that has rest-of-day results, his final stacked trees included, in [`../final-comparison/output/`](../final-comparison/output/).

**Where things live.** Each candidate model has its own folder under `models/`, holding its scripts. Every script writes its own results, in the same form as Matt's scripts: a folder named `<script> output/` next to the script, with the log, the tables as CSV files and the charts. Those files are the record of a run; nothing in them is typed in by hand.

| Candidate | Folder |
| --- | --- |
| Temporal CNN | `models/temporal_cnn/` |
| Chronos-2, zero-shot | `models/chronos2_zero_shot/` |
| Chronos-2, fine-tuned | `models/chronos2_fine_tuned/` |
| SARIMA | Dropped on Dec 12, not run; the reason is recorded in the plan |

Code shared by every candidate (loader, scoring, baselines, reporting) is in `src/josephs_stuff/`. The `scripts/` folder holds only the early checks of hardware limits and timings.

| Script | Output | What it holds |
| --- | --- | --- |
| `models/temporal_cnn/model.py` | [`architecture.png`](models/temporal_cnn/architecture.png), drawn by `draw_architecture.py` | The network, written by hand. Everything around it is in `src/josephs_stuff/cnn.py` |
| `models/temporal_cnn/search.py`, `rerun_seeds.py`, `train.py` | None in git; each run writes to `runs/temporal_cnn/<name>/` | The random search, the seed runs of the best trials, and a single training run |
| `models/temporal_cnn/select_config.py` | [`select_config output/`](models/temporal_cnn/select_config%20output/) | Validation days: every trial and seed run, and the chosen configuration in detail |
| `models/temporal_cnn/refit.py` | None in git; `runs/temporal_cnn/final_seed<n>/` | The chosen configuration trained on all training days, once per seed |
| `models/temporal_cnn/test_eval.py` | [`test_eval output/`](models/temporal_cnn/test_eval%20output/) | Test days: the CNN over its seeds, next to Chronos-2 zero-shot, Matt's stacked trees and the two baselines |
| `models/chronos2_zero_shot/select_history_length.py` | [`select_history_length output/`](models/chronos2_zero_shot/select_history_length%20output/) | Validation days: Chronos-2 zero-shot at four history lengths, and the chosen length in detail |
| `models/chronos2_zero_shot/test_eval.py` | [`test_eval output/`](models/chronos2_zero_shot/test_eval%20output/) | Test days: Chronos-2 zero-shot next to Matt's stacked trees and the two baselines |
| `models/chronos2_fine_tuned/fine_tune.py` | None in git; each run writes to `runs/chronos2_fine_tuned/<name>/` | One fine-tuning run with one set of settings. Its training loop is written by hand; the pieces around it are in `src/josephs_stuff/chronos_tune.py` |
| `models/chronos2_fine_tuned/select_config.py` | [`select_config output/`](models/chronos2_fine_tuned/select_config%20output/) | Validation days: every fine-tuning run next to zero-shot and the baselines, and the chosen run in detail |
| `models/chronos2_fine_tuned/test_eval.py` | [`test_eval output/`](models/chronos2_fine_tuned/test_eval%20output/) | Test days: Chronos-2 fine-tuned next to zero-shot, Matt's stacked trees and the two baselines |
| `../final-comparison/compare_models.py` | [`../final-comparison/output/`](../final-comparison/output/) | Test and validation days: our three models, Matt's final stacked trees, his other models with rest-of-day results, and the two baselines, in one set of tables and charts. It reads saved results only; no model is run |

In the three `test_eval output/` folders, "Matt's stacked trees" is his earlier stacked model (`stack_gb.py`, test MAE 1.953 washers / 1.918 dryers), which was his latest when those reports were written. His final model (`final_model.py`, 1.991 / 1.932) is compared in `../final-comparison/output/`.

The tables and charts follow Matt's `meta_eval.py` and `recursive_eval.py`: MAE, RMSE, bias, exactly right and within one machine; overall, by horizon, by horizon band, busy rows, by hall, and by forecast start hour. The shared code is `src/josephs_stuff/report.py`.

## Important: a gap in Bousfield's washer data

Bousfield has almost no washer starts from about Aug 24 to Sep 27, 2026. The raw export has 1 washer start in those five weeks, against 93 to 165 dryer starts a week and 475 to 844 washer starts a week in October. The same weeks of 2025 were among the busiest. This looks like missing data, and it covers 24 fit, 4 validation and 7 test days.

No days are removed or treated specially, and the split, training and scoring are unchanged. The gap affects the Bousfield washer results of every model, Matt's included, and is stated wherever those results are reported.

## Setup

This is a `uv` project on Python 3.14.

```
uv sync
uv run python your_script.py
```

Packages: `numpy`, `pandas`, `torch`, `chronos-forecasting` (pinned below 3.0), `peft`, `matplotlib`. (`statsmodels` was removed on Dec 12 when SARIMA was dropped.) Version 3.0 of `chronos-forecasting` was released on Dec 4, 2026 with a new Chronos-3 model; it is excluded as too new to build on before the deadline. The data files and `matt_day_split.csv` are not in the repository; the plan explains how the data files are rebuilt and how the split was drawn.
