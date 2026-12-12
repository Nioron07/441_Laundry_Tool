"""Temporal CNN: random search over the settings, for a fixed amount of time.

Each trial draws one configuration at random from SPACE (the plan's search space), trains it on
the fit days with early stopping on the validation days, and saves it. Trials run one after another
until --hours have passed; the trial running at that moment is finished. No test day is scored.

Trials are numbered from where an earlier search stopped, so the search can be run again to add
trials. The draws depend only on --seed and the trial number.

Outputs: one folder per trial in runs/temporal_cnn/trial_<number>/ (not in git). Run
select_config.py afterwards for the tables and charts.

Run with:
  uv run python models/temporal_cnn/search.py --hours <h> --epochs <most epochs per trial>
Add --smoke for a fast check: two tiny trials on a few days (results meaningless).
"""
import argparse
import time

import numpy as np

from josephs_stuff import cnn
from josephs_stuff import data as D
from model import TemporalCNN

# The plan's search space ("Temporal CNN", "Space").
SPACE = {"learning_rate": ("log-uniform", 1e-4, 1e-2), "channels": (16, 32, 64), "kernel_size": (3, 5),
         "dropout": ("uniform", 0.0, 0.3), "batch_size": (128, 256, 512), "hall_embedding": (4, 8)}


def draw(seed: int, trial: int) -> dict:
    rng = np.random.default_rng([seed, trial])
    config = {}
    for name, choices in SPACE.items():
        if choices[0] == "log-uniform":
            config[name] = float(np.exp(rng.uniform(np.log(choices[1]), np.log(choices[2]))))
        elif choices[0] == "uniform":
            config[name] = float(rng.uniform(choices[1], choices[2]))
        else:
            config[name] = int(rng.choice(choices))
    config["seed"] = seed
    return config


p = argparse.ArgumentParser()
p.add_argument("--hours", type=float, required=True, help="start no new trial after this long")
p.add_argument("--epochs", type=int, required=True, help="the most epochs per trial")
p.add_argument("--patience", type=int, default=10, help="epochs without a better validation loss before a trial stops")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

data = D.load()
tensors = cnn.Tensors(data)
prefix = "smoke_trial_" if args.smoke else "trial_"
done = [int(d.name[len(prefix):]) for d in cnn.RUNS.glob(prefix + "*") if (d / "model.pt").exists()] if cnn.RUNS.exists() else []
trial, start = max(done, default=-1) + 1, time.perf_counter()
while (time.perf_counter() - start) / 3600 < args.hours and not (args.smoke and trial >= max(done, default=-1) + 3):
    config = draw(args.seed, trial)
    print("\n######## trial %d, %.2f h into the search ########" % (trial, (time.perf_counter() - start) / 3600), flush=True)
    cnn.run_one(TemporalCNN, config, "trial_%03d" % trial, data, tensors, 2 if args.smoke else args.epochs, args.patience, ("fit",), args.smoke)
    trial += 1
print("\nsearch stopped after %.2f h; %d trials in %s" % ((time.perf_counter() - start) / 3600, trial, cnn.RUNS), flush=True)
