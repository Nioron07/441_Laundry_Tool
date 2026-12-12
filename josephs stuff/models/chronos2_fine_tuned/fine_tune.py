"""Chronos-2 fine-tuned: one fine-tuning run with one set of settings.

Starts from the pretrained model, attaches LoRA adapters, and trains them on every hall's series
with the validation and test days hidden. Along the way the model is scored on the validation
days with the shared rest-of-day scoring, and the best model seen is kept. No test day is scored.

One run = one history length and one set of training settings. Run this once per setting to try,
then run select_config.py, which scores every run's kept model on all validation origins,
compares the runs and writes the tables and charts.

Everything except the training loop is in src/josephs_stuff/chronos_tune.py. The loop itself is
written by hand below.

Outputs, in runs/chronos2_fine_tuned/<name>/ (not in git; select_config.py reports from them):
  run.log, settings.json, history.csv (one row per run.record call), checkpoint/ (the kept adapters).

Run with, for example:
  uv run python models/chronos2_fine_tuned/fine_tune.py --context 1008 --lr <rate> --steps <n> --batch <n> --check-every <n>
Add --smoke for a fast check on a few validation days (results meaningless).
"""
import argparse
import warnings

import torch

from josephs_stuff import chronos_tune as T
from josephs_stuff import data as D

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("--context", type=int, required=True, help="history given to the model, in 10-minute steps (144 = 1 day, 1008 = 1 week)")
p.add_argument("--lr", type=float, required=True, help="learning rate")
p.add_argument("--steps", type=int, required=True, help="number of training steps")
p.add_argument("--batch", type=int, required=True, help="series per batch; a batch holds batch / 4 training windows")
p.add_argument("--check-every", type=int, required=True, help="steps between validation checks")
p.add_argument("--check-origins", type=int, default=None, help="validation origins scored at each check (default: all of them)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default=None, help="folder name of the run (default: made from the settings)")
p.add_argument("--all-training-days", action="store_true", help="refit: train on fit and validation days, hiding only the test days")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

HIDE = ("test",) if args.all_training_days else ("validation", "test")
name = args.name or "ctx%d_lr%g_bs%d_seed%d%s" % (args.context, args.lr, args.batch, args.seed, "_alldays" if args.all_training_days else "")
settings = {"context_steps": args.context, "learning_rate": args.lr, "steps": args.steps, "batch_size": args.batch,
            "check_every": args.check_every, "check_origins": args.check_origins, "seed": args.seed, "hide": list(HIDE)}

data = D.load()
run = T.Run(name, settings, args.smoke)
torch.manual_seed(args.seed)
model = T.new_model()
batches = T.training_batches(data, args.context, args.batch, HIDE, args.seed)
check = T.Validator(data, args.context, args.check_origins, days=data.days("validation")[::10] if args.smoke else None)
run.log("%d trainable parameters (LoRA adapters) of %d; a validation check scores %d origins"
        % (sum(x.numel() for x in T.trainable(model)), sum(x.numel() for x in model.parameters()), len(check.origins)))

# ==== the training loop (written by hand) =========================================================
# Ready to use here:
#   args.lr, args.steps, args.check_every      the settings of this run
#   model                                      pretrained Chronos-2 + LoRA adapters, on the GPU, in training mode
#   T.trainable(model)                         the parameters to give an optimiser
#   next(batches)                              one training batch, already on the GPU
#   T.loss(model, batch)                       the loss on that batch: a scalar GPU tensor
#   check(model)                               {"washers": MAE, "dryers": MAE, "mean": MAE} on the validation days
#   run.record(step, train_loss, val=None)     a row in history.csv (val = what check returned, or leave it out)
#   run.keep(model, step)                      save this model as the run's checkpoint (replaces the last one kept)

opt_params = T.trainable(model)
best_val_mean = float("inf")
opt = torch.optim.AdamW(opt_params, lr=args.lr)
total = 0
for step in range(1, args.steps + 1):
    _batch = next(batches)
    _loss = T.loss(model, _batch)
    total += _loss.detach()
    _loss.backward()
    opt.step()
    opt.zero_grad()

    if step % args.check_every == 0:
        ch = check(model)
        run.record(step, total / args.check_every, ch)
        total = 0

        if ch['mean'] < best_val_mean:
            best_val_mean = ch["mean"]
            run.keep(model, step)

# ==================================================================================================

run.finish()
