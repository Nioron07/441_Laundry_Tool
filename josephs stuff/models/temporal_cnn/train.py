"""Temporal CNN: train one configuration.

One global network for all 17 halls and both machine types. A training sample is one forecast:
from a 10-minute mark of a training day, the 80 minutes of history up to it, and the rest of that
day as the target. The loss is absolute error on the fraction, weighted by hall capacity, as
Matt's trees use. Held-out days are never targets.

Default: train on the fit days and stop early on the validation days (patience in epochs); the
weights of the best epoch are kept. With --all-training-days (the refit): train on fit and
validation days for exactly --epochs epochs, with no validation. No test day is scored.

The network is models/temporal_cnn/model.py; the rest is src/josephs_stuff/cnn.py.

Outputs, in runs/temporal_cnn/<name>/ (not in git; select_config.py reports from them):
  run.log, settings.json, history.csv (one row per epoch), result.json, model.pt.

Run with, for example:
  uv run python models/temporal_cnn/train.py --lr <rate> --channels <n> --kernel <n> --dropout <p> --batch <n> --hall-embedding <n> --epochs <n>
Add --smoke for a fast check on a few days (results meaningless).
"""
import argparse

from josephs_stuff import cnn
from josephs_stuff import data as D
from model import TemporalCNN

p = argparse.ArgumentParser()
p.add_argument("--lr", type=float, required=True, help="learning rate")
p.add_argument("--channels", type=int, required=True, help="filters per convolution")
p.add_argument("--kernel", type=int, required=True, help="kernel size")
p.add_argument("--dropout", type=float, required=True)
p.add_argument("--batch", type=int, required=True, help="forecasts per batch")
p.add_argument("--hall-embedding", type=int, required=True, help="length of the hall vector")
p.add_argument("--epochs", type=int, required=True, help="the most epochs to train (exactly this many with --all-training-days)")
p.add_argument("--patience", type=int, default=10, help="epochs without a better validation loss before stopping")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default=None, help="folder name of the run (default: made from the settings)")
p.add_argument("--all-training-days", action="store_true", help="refit: train on fit and validation days, no early stopping")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

config = {"learning_rate": args.lr, "channels": args.channels, "kernel_size": args.kernel, "dropout": args.dropout,
          "batch_size": args.batch, "hall_embedding": args.hall_embedding, "seed": args.seed}
name = args.name or "lr%g_ch%d_k%d_do%g_bs%d_he%d_seed%d%s" % (args.lr, args.channels, args.kernel, args.dropout, args.batch,
                                                              args.hall_embedding, args.seed, "_alldays" if args.all_training_days else "")
data = D.load()
cnn.run_one(TemporalCNN, config, name, data, cnn.Tensors(data), 2 if args.smoke else args.epochs, args.patience,
            ("fit", "validation") if args.all_training_days else ("fit",), args.smoke)
