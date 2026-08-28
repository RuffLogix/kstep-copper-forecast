"""
check_grayscale.py -- is the colour signal load-bearing, or could this pipeline run on luminance?

The shipped forecaster fits a full 3x3 colour matrix per context frame; its 12 parameters exist
to model cross-channel mixing (thin-film interference moves R, G and B along coupled,
non-proportional paths). On a single luminance channel that matrix degenerates to one gain and
one bias. This script measures what that costs, under exactly the protocol of
ablate_closed_form.py (n=5, k=10, calibrated foreground mask, 60 windows per configuration).

Expected outcome (and the reason the paper's figures are in colour): in the chamber-to-air
direction the greyscale forecaster is WORSE than copying the last frame -- the paper's headline
result does not survive the loss of hue.

  python check_grayscale.py --data dataset_cu_A dataset_cu_B
"""
import argparse

from data import WindowDataset
from ablate_closed_form import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["dataset_cu_A", "dataset_cu_B"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--mask-thr", type=float, default=0.002)
    ap.add_argument("--limit", type=int, default=60)
    args = ap.parse_args()

    for ds_name in args.data:
        for gray in (False, True):
            ds = WindowDataset(ds_name, "test", n=args.n, k=args.k, size=args.size, gray=gray)
            e, p = evaluate(ds, args.k, "full", "linear", args.mask_thr, args.limit)
            print("%s  %-6s  forecaster=%.3e  persistence=%.3e  gain vs persistence: %+.1f%%"
                  % (ds_name, "gray" if gray else "colour", e, p, 100 * (p - e) / p))


if __name__ == "__main__":
    main()
