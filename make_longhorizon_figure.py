"""
make_longhorizon_figure.py -- show the forecast over a range where the change is VISIBLE.

Over the paper's evaluated horizon (K=10 accelerated units) copper changes by roughly 1% of full
scale: measurable, which is the whole point of a noise-calibrated foreground metric, but far
below what a reader can see in a printed strip of thumbnails. The held-out recording is ~95
accelerated units long, and over that span the change is 8% and plainly visible.

This renders a context window from the held-out recording and follows it to the end of the
recording, ground truth against both forecasters. Horizons past K are EXTRAPOLATION far outside
what the models were trained and evaluated for; the figure marks them and the caption says so.
Their purpose is to make the phenomenon legible and to show, rather than assert, the long-range
crossover that the rendering table reports.

It also writes a diagnostic JSON so the paper can quote the mechanism instead of eyeballing it:
per horizon, the mean RGB of truth/closed/learned, the fraction of closed-form pixels driven
outside [0,1] by the linear drift, and the mean absolute error -- each averaged over every
window of that length in the recording, not just the one drawn.

  python make_longhorizon_figure.py --runs runs_loro --out paper_pipeline
"""
import argparse, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ablate_closed_form import forecast as closed_form_forecast
from data import WindowDataset
from models import build_model
from train import rollout

DEVICE = torch.device("cpu")


def to_img(t):
    a = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    if a.ndim == 3:
        a = np.transpose(a, (1, 2, 0))
    return np.clip(a.squeeze(), 0, 1)


def predict(direction, runs, K, size_override=None):
    """Ground truth, closed-form and learned forecasts to horizon K on the held-out recording."""
    blob = torch.load(os.path.join(runs, "patinanet_cu%s" % direction, "best.pt"),
                      map_location=DEVICE)
    a = blob["args"]
    gray, n, k_trained = a.get("gray", False), a["n"], a["k"]
    size = size_override or a["size"]
    ds = WindowDataset("dataset_cu_%s" % direction, "test", n=n, k=K, size=size, gray=gray)
    if len(ds) == 0:
        raise SystemExit("no window of %d+%d units fits the held-out recording" % (n, K))
    model = build_model("patinanet", 1 if gray else 3, n, k_trained, size)
    model.load_state_dict(blob["model"]); model.eval()
    out = []
    for i in range(len(ds)):
        ctx, truth = ds[i]
        with torch.no_grad():
            learned = rollout(model, ctx[None], K, n, k_trained)[0]
        # clamping is what a renderer would do; measure the drift BEFORE it is hidden
        closed_raw = closed_form_forecast(ctx, K, "full", "linear", clamp=False)
        out.append((ctx, truth, closed_raw, learned))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_loro")
    ap.add_argument("--out", default="paper_pipeline")
    ap.add_argument("--horizons", default="10,30,60,85",
                    help="accelerated units to display; the first must be the evaluated K")
    ap.add_argument("--window", type=int, default=0, help="index of the context window drawn")
    ap.add_argument("--diag", default="runs_loro/longhorizon_diag.json")
    args = ap.parse_args()

    hs = [int(x) for x in args.horizons.split(",")]
    K = max(hs)
    diag = {"horizons": hs, "K_evaluated": hs[0], "directions": {}}

    for direction in ("A", "B"):
        windows = predict(direction, args.runs, K)
        per_h = {h: {"clip": [], "mae_closed": [], "mae_learned": [], "change": []} for h in hs}
        for ctx, truth, closed, learned in windows:
            last = to_img(ctx[-1])
            for h in hs:
                g, c, l = truth[h - 1].numpy(), closed[h - 1].numpy(), learned[h - 1].numpy()
                per_h[h]["clip"].append(float(((c < 0.0) | (c > 1.0)).mean()))
                per_h[h]["mae_closed"].append(float(np.abs(np.clip(c, 0, 1) - g).mean()))
                per_h[h]["mae_learned"].append(float(np.abs(l - g).mean()))
                per_h[h]["change"].append(float(np.abs(to_img(truth[h - 1]) - last).mean()))
        diag["directions"][direction] = {
            "windows": len(windows),
            "per_horizon": {str(h): {k: float(np.mean(v)) for k, v in d.items()}
                            for h, d in per_h.items()}}

        # ---- the figure: one representative window, clamped the way a renderer would ----
        ctx, truth, closed, learned = windows[min(args.window, len(windows) - 1)]
        closed = closed.clamp(0, 1)
        rows = [("ground truth", truth), ("closed-form", closed), ("learned", learned)]
        cols = 1 + len(hs)
        fig, ax = plt.subplots(len(rows), cols, figsize=(0.80 * cols, 0.88 * len(rows)))
        for r in range(len(rows)):
            for c in range(cols):
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                for s in ax[r, c].spines.values():
                    s.set_visible(False)
        for r, (label, seq) in enumerate(rows):
            ax[r, 0].imshow(to_img(ctx[-1]))
            ax[r, 0].set_ylabel(label, fontsize=6, rotation=0, ha="right", va="center",
                                labelpad=3)
            for c, h in enumerate(hs, start=1):
                ax[r, c].imshow(to_img(seq[h - 1]))
        ax[0, 0].set_title("last observed", fontsize=6)
        for c, h in enumerate(hs, start=1):
            ax[0, c].set_title("$t{+}%d$%s" % (h, "" if h == hs[0] else "$^{*}$"), fontsize=6)
        fig.tight_layout(pad=0.25)
        stem = "fig_forecast" if direction == "A" else "fig_forecast_b"
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(args.out, "%s.%s" % (stem, ext)), dpi=200)
        plt.close(fig)
        print("  %s: %s.pdf (%d windows averaged for diagnostics)"
              % (direction, stem, len(windows)))

    json.dump(diag, open(args.diag, "w"), indent=1)
    for d, v in diag["directions"].items():
        hi = v["per_horizon"][str(K)]
        print("  direction %s  t+%d: change=%.1f%%  closed-form out of gamut=%.1f%%  "
              "MAE closed=%.3f learned=%.3f"
              % (d, K, 100 * hi["change"], 100 * hi["clip"],
                 hi["mae_closed"], hi["mae_learned"]))


if __name__ == "__main__":
    main()
