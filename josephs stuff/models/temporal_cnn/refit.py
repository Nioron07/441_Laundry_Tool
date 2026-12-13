"""Temporal CNN: train the chosen configuration on all 364 training days.

Reads the configuration and the number of epochs that select_config.py chose (chosen.json in its
output folder) and trains it from random weights on the fit and validation days together, for
exactly that many epochs, with no early stopping, once per seed. The test days are never seen and
are not scored here; test_eval.py does that.

Outputs: runs/temporal_cnn/final_seed<seed>/ (not in git).

Run with:
  uv run python models/temporal_cnn/refit.py --seeds <n>
Add --smoke to use the smoke choice (results meaningless).
"""
import argparse
import json
from pathlib import Path

from josephs_stuff import cnn
from josephs_stuff import data as D
from model import TemporalCNN

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, required=True, help="how many seeds to train (seeds 1, 2, ...)")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

chosen = json.loads((Path(__file__).parent / ("select_config smoke output" if args.smoke else "select_config output") / "chosen.json").read_text())
print("chosen configuration (%s): %s; %d epochs" % (chosen["trial"], chosen["config"], chosen["refit_epochs"]), flush=True)
data = D.load()
tensors = cnn.Tensors(data)
for seed in range(1, args.seeds + 1):
    cnn.run_one(TemporalCNN, {**chosen["config"], "seed": seed}, "final_seed%d" % seed, data, tensors, chosen["refit_epochs"], None,
                ("fit", "validation"), args.smoke)
