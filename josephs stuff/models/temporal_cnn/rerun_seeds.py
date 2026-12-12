"""Temporal CNN: train the best configurations of the search again with other random seeds.

Takes the --top trials of search.py with the lowest validation MAE (washers and dryers averaged)
and trains each again --seeds times, with seeds 1, 2, ..., on the fit days with the same early
stopping. select_config.py then chooses between them by their mean over the seeds. No test day is
scored.

Outputs: runs/temporal_cnn/trial_<number>_seed<seed>/ (not in git). Runs that already exist are
skipped, so this can be run again after an interruption.

Run with:
  uv run python models/temporal_cnn/rerun_seeds.py --top <n> --seeds <n>
Add --smoke to use the smoke trials (results meaningless).
"""
import argparse
import re

from josephs_stuff import cnn
from josephs_stuff import data as D
from model import TemporalCNN

p = argparse.ArgumentParser()
p.add_argument("--top", type=int, required=True, help="how many of the best trials to train again")
p.add_argument("--seeds", type=int, required=True, help="how many seeds per trial")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

runs = cnn.finished_runs(args.smoke)
trials = sorted((r for r in runs if re.fullmatch(r"trial_\d+", r["name"])), key=lambda r: r["result"]["val_mean"])
have = {r["name"] for r in runs}
data = D.load()
tensors = cnn.Tensors(data)
for r in trials[:args.top]:
    st = r["settings"]
    print("\n######## %s: validation MAE mean %.3f in the search ########" % (r["name"], r["result"]["val_mean"]), flush=True)
    for seed in range(1, args.seeds + 1):
        name = "%s_seed%d" % (r["name"], seed)
        if name in have:
            print("%s is already there; skipped" % name, flush=True)
            continue
        cnn.run_one(TemporalCNN, {**{k: st[k] for k in cnn.CONFIG_KEYS}, "seed": seed}, name, data, tensors, st["epochs"], st["patience"], ("fit",), args.smoke)
