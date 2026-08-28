"""
ablate_closed_form.py — characterise the forecaster the pipeline actually ships.

The paper recommends the closed-form global colour extrapolation for unseen specimens, but a
recommendation without a characterisation is not actionable: a practitioner needs to know how
much context to capture, and how much of the model's structure is doing work. Nothing here
trains, so the whole sweep is a few minutes of forward passes on the held-out recording.

Three axes, each isolating one design decision:

  context      how many observed frames the fit sees (n)
  family       what is fitted per context frame:
                 full      3x3 matrix + bias  (12 parameters) -- the shipped model
                 diagonal  per-channel gain + bias (6)        -- no channel mixing
                 scalar    one gain + one bias (2)            -- pure brightness drift
  order        how the fitted transform sequence is extrapolated:
                 hold      freeze the last fitted transform   (0th order)
                 linear    constant drift                     -- the shipped model
                 quadratic accelerating drift

  python ablate_closed_form.py --data dataset_cu_A dataset_cu_B --k 10
"""
import argparse, itertools, json

import numpy as np
import torch

from data import WindowDataset

DEVICE = torch.device("cpu")


def fit_transforms(ctx, family):
    """Per context frame i, least-squares transform mapping frame 0 -> frame i.

    Returns [n, C, C+1] in float64. The three families differ only in which entries are free;
    all are solved the same way so the comparison isolates the parameterisation, not the solver.
    """
    n, C, H, W = ctx.shape
    X0 = ctx[0].reshape(C, -1).double()
    ones = torch.ones(1, X0.shape[1], dtype=torch.float64)
    Ms = []
    for i in range(n):
        Y = ctx[i].reshape(C, -1).double()
        if family == "full":
            A = torch.cat([X0, ones], 0)                       # [C+1, P]
            M = Y @ torch.linalg.pinv(A)                       # [C, C+1]
        elif family == "diagonal":
            M = torch.zeros(C, C + 1, dtype=torch.float64)
            for c in range(C):
                a = torch.stack([X0[c], ones[0]], 0)           # [2, P]
                sol = Y[c:c + 1] @ torch.linalg.pinv(a)        # [1,2]
                M[c, c] = sol[0, 0]; M[c, C] = sol[0, 1]
        else:                                                   # scalar gain + bias
            a = torch.stack([X0.reshape(-1), torch.ones(X0.numel(), dtype=torch.float64)], 0)
            sol = Y.reshape(1, -1) @ torch.linalg.pinv(a)
            M = torch.zeros(C, C + 1, dtype=torch.float64)
            for c in range(C):
                M[c, c] = sol[0, 0]; M[c, C] = sol[0, 1]
        Ms.append(M)
    return torch.stack(Ms, 0)


def forecast(ctx, k, family, order, clamp=True):
    """clamp=False returns the raw extrapolation, so a caller can measure how far the linear
    drift leaves the valid range before clamping hides it. Every evaluation uses clamp=True."""
    n, C, H, W = ctx.shape
    Ms = fit_transforms(ctx, family)                            # [n,C,C+1]
    idx = torch.arange(n, dtype=torch.float64)
    flat = Ms.reshape(n, -1)
    deg = {"hold": 0, "linear": 1, "quadratic": 2}[order]
    if deg == 0:
        coef = None
    else:
        A = torch.stack([idx ** d for d in range(deg + 1)], 1)  # [n, deg+1]
        coef = torch.linalg.pinv(A) @ flat                      # [deg+1, C*(C+1)]
    last = ctx[-1].reshape(C, -1).double()
    lastX = torch.cat([last, torch.ones(1, last.shape[1], dtype=torch.float64)], 0)
    base = Ms[-1]
    preds = []
    for j in range(1, k + 1):
        if deg == 0:
            Mj = base
        else:
            tq = torch.tensor([float(n - 1 + j) ** d for d in range(deg + 1)],
                              dtype=torch.float64)
            Mj = (tq @ coef).reshape(C, C + 1)
        y = last + ((Mj - base) @ lastX)
        preds.append(y.reshape(C, H, W))
    out = torch.stack(preds, 0)
    return (out.clamp(0, 1) if clamp else out).float()


def evaluate(ds, k, family, order, mask_thr, limit):
    step = max(1, len(ds) // limit)
    num = den = numP = 0.0
    for i in range(0, len(ds), step):
        ctx, tgt = ds[i]
        p = forecast(ctx, k, family, order)
        last = ctx[-1]
        for j in range(k):
            g = tgt[j]
            mask = ((g - last).abs().mean(0, keepdim=True) > mask_thr).float()
            d = mask.sum().clamp_min(1.0) * g.shape[0]
            num += float((((p[j] - g) ** 2) * mask).sum() / d)
            numP += float((((last - g) ** 2) * mask).sum() / d)
            den += 1
    return num / den, numP / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["dataset_cu_A", "dataset_cu_B"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--mask-thr", type=float, default=0.002)
    ap.add_argument("--limit", type=int, default=60, help="windows sampled per config")
    ap.add_argument("--out", default="runs_loro/closed_form_ablation.json")
    args = ap.parse_args()

    res = {"context": {}, "family": {}, "order": {}, "persist": {}}
    for ds_name in args.data:
        tag = ds_name[-1]
        # axis 1: context length (needs its own dataset per n, since n sets the window)
        for n in (3, 5, 7, 10):
            ds = WindowDataset(ds_name, "test", n=n, k=args.k, size=args.size)
            e, p = evaluate(ds, args.k, "full", "linear", args.mask_thr, args.limit)
            res["context"].setdefault(str(n), {})[tag] = e
            res["persist"].setdefault(str(n), {})[tag] = p
            print("%s ctx n=%-2d  fg=%.3e (persist %.3e)" % (tag, n, e, p))
        ds = WindowDataset(ds_name, "test", n=args.n, k=args.k, size=args.size)
        for fam in ("full", "diagonal", "scalar"):
            e, _ = evaluate(ds, args.k, fam, "linear", args.mask_thr, args.limit)
            res["family"].setdefault(fam, {})[tag] = e
            print("%s family %-9s fg=%.3e" % (tag, fam, e))
        for order in ("hold", "linear", "quadratic"):
            e, _ = evaluate(ds, args.k, "full", order, args.mask_thr, args.limit)
            res["order"].setdefault(order, {})[tag] = e
            print("%s order  %-9s fg=%.3e" % (tag, order, e))
    json.dump(res, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
