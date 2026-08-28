"""
backfill_state_mono.py — compute the state-space monotonicity check for models that carry a
state-space guarantee but were trained before the check was generalised.

train.py gated `state_monotonicity` on `args.model == "patinanet"`, so kineticnet -- whose state
is cumsum(softplus(.)) and therefore monotone by exactly the same kind of construction -- never
got one. That left the paper refuting kineticnet's monotonicity card on an *appearance* statistic
while arguing, for patinanet, that appearance is the wrong test. This script loads the existing
checkpoint and runs the identical check, so no retraining is needed.

  python backfill_state_mono.py --runs runs_v2 --models kineticnet,patinanet
"""
import argparse, json, os

import torch

from data import WindowDataset
from models import build_model

DEVICE = torch.device("cpu")


def state_mono(model, va_set, k, horizons):
    """Same computation as train.py: min step and count of negative state steps."""
    inner = model.inner if hasattr(model, "inner") else model
    worst, nneg, checked, refused = 0.0, 0, [], []
    with torch.no_grad():
        for K in horizons:
            ctx, _ = va_set[0]
            try:
                inner(ctx.unsqueeze(0).to(DEVICE), K)
            except RuntimeError:
                # a fixed-k direct model cannot answer this horizon in one pass; that is a
                # separate (and reportable) property from whether its state is monotone
                refused.append(K); continue
            st = getattr(inner, "last_states", None)
            if st is None:
                return None
            d = st[:, 1:] - st[:, :-1]
            worst = min(worst, float(d.min()))
            nneg += int((d < -1e-9).sum())
            checked.append(K)
    if not checked:
        return None
    return {"min_state_step": worst, "negative_state_steps": nneg,
            "horizons_checked": checked, "horizons_not_single_pass": refused}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_v2")
    ap.add_argument("--data", default="./dataset_v2")
    ap.add_argument("--models", default="kineticnet,patinanet")
    ap.add_argument("--seed-tag", default="s0")
    args = ap.parse_args()

    for name in args.models.split(","):
        run = os.path.join(args.runs, "%s_%s" % (name, args.seed_tag))
        ck = os.path.join(run, "best.pt")
        rj = os.path.join(run, "results.json")
        if not (os.path.exists(ck) and os.path.exists(rj)):
            print("skip %s (no checkpoint/results)" % name); continue
        blob = torch.load(ck, map_location=DEVICE)
        a = blob["args"]
        gray = a.get("gray", False)   # train.py stores --gray; WindowDataset takes gray=
        va = WindowDataset(args.data, "val", n=a["n"], k=a["k"], size=a["size"], gray=gray)
        model = build_model(name, 1 if gray else 3, a["n"], a["k"], a["size"])
        model.load_state_dict(blob["model"])
        model.eval()
        sm = state_mono(model, va, a["k"], (a["k"], 20, 50))
        if sm is None:
            print("%-12s exposes no last_states -- no state-space guarantee to check" % name)
            continue
        r = json.load(open(rj))
        r["state_monotonicity"] = sm
        json.dump(r, open(rj, "w"))
        print("%-12s min step %.3e, %d negative steps over horizons %s"
              % (name, sm["min_state_step"], sm["negative_state_steps"],
                 sm["horizons_checked"]))


if __name__ == "__main__":
    main()
