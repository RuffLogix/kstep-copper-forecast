"""
diagnose_rho.py — test the paper's explanation for why the learned forecaster fails to transfer.

Section 5 argues that patinanet's susceptibility map rho(x) -- "where corrosion starts" -- is a
property of the specimen it was fitted to, and is therefore actively misleading on a different
specimen. That is a claim about rho, so it should be measured on rho rather than inferred from
the error curves.

For each of the two leave-one-recording-out models we extract rho on BOTH recordings and ask:

  * within-specimen consistency: does rho computed from two different context windows of the
    SAME recording agree?  (if not, rho is just noise and the story is wrong)
  * cross-specimen agreement: does rho computed on the recording the model was trained on agree
    with rho computed on the held-out one?

If rho is a genuine, specimen-specific prior, the first correlation should be high and the second
low. That is the signature the paper claims.

  python diagnose_rho.py --runs runs_loro --out runs_loro/rho_diagnostic.json
"""
import argparse, json, os

import numpy as np
import torch

from data import WindowDataset
from models import build_model

DEVICE = torch.device("cpu")


def rho_for(model, ds, idx):
    """Run the encoder far enough to read the static susceptibility map for one window."""
    inner = model.inner if hasattr(model, "inner") else model
    ctx, _ = ds[idx]
    with torch.no_grad():
        inner(ctx.unsqueeze(0).to(DEVICE), 1)
    r = getattr(inner, "last_rho", None)
    return None if r is None else r.detach().cpu().numpy().reshape(-1)


def corr(a, b):
    if a is None or b is None or a.size != b.size:
        return float("nan")
    a = a - a.mean(); b = b - b.mean()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float("nan") if d == 0 else float((a * b).sum() / d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_loro")
    ap.add_argument("--out", default="runs_loro/rho_diagnostic.json")
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args()

    out = {}
    for d, own, other in (("A", "dataset_cu_A", "dataset_cu_A"),
                          ("B", "dataset_cu_B", "dataset_cu_B")):
        run = os.path.join(args.runs, "patinanet_cu%s" % d)
        ck = os.path.join(run, "best.pt")
        if not os.path.exists(ck):
            print("skip %s" % d); continue
        blob = torch.load(ck, map_location=DEVICE)
        a = blob["args"]
        gray = a.get("gray", False)
        model = build_model("patinanet", 1 if gray else 3, a["n"], a["k"], a["size"])
        model.load_state_dict(blob["model"]); model.eval()

        # "own" = the recording this model trained on (its val split); "held" = the other one
        ds_own = WindowDataset(own, "val", n=a["n"], k=a["k"], size=a["size"], gray=gray)
        ds_held = WindowDataset(own, "test", n=a["n"], k=a["k"], size=a["size"], gray=gray)

        own_maps = [rho_for(model, ds_own, i * max(1, len(ds_own) // args.samples))
                    for i in range(args.samples)]
        held_maps = [rho_for(model, ds_held, i * max(1, len(ds_held) // args.samples))
                     for i in range(args.samples)]
        own_maps = [m for m in own_maps if m is not None]
        held_maps = [m for m in held_maps if m is not None]
        if not own_maps or not held_maps:
            print("direction %s: model exposes no rho -- cannot run this diagnostic" % d)
            continue

        within = [corr(own_maps[i], own_maps[j])
                  for i in range(len(own_maps)) for j in range(i + 1, len(own_maps))]
        across = [corr(o, h) for o in own_maps for h in held_maps]
        out[d] = {"within_specimen_mean": float(np.nanmean(within)),
                  "cross_specimen_mean": float(np.nanmean(across)),
                  "n_within": len(within), "n_across": len(across)}
        print("direction %s: rho correlation  within-specimen %.3f   cross-specimen %.3f"
              % (d, out[d]["within_specimen_mean"], out[d]["cross_specimen_mean"]))

    if out:
        json.dump(out, open(args.out, "w"), indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
