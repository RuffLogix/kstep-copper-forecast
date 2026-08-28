"""
make_rho_figure.py — visual evidence for the transfer-failure explanation (reviewer request).

The pipeline paper argues that patinanet's susceptibility map rho(x) encodes nucleation sites
belonging to the TRAINING specimen, and is therefore misleading on a held-out one. The rho
correlation numbers support that, but a reader should be able to see it.

This figure puts side by side, for one model:

  rho on the training specimen  |  where that specimen actually corroded
  rho on the held-out specimen  |  where the held-out specimen actually corroded

"Where it actually corroded" is the observed change map: |last frame - first frame| over the
recording's own frames, which needs no model. If the explanation is right, the top row should
agree and the bottom row should not.

  python make_rho_figure.py --runs runs_loro --direction A --out paper_pipeline
"""
import argparse, os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import WindowDataset
from models import build_model

DEVICE = torch.device("cpu")


def rho_map(model, ds, idx):
    inner = model.inner if hasattr(model, "inner") else model
    ctx, _ = ds[idx]
    with torch.no_grad():
        inner(ctx.unsqueeze(0).to(DEVICE), 1)
    r = getattr(inner, "last_rho", None)
    return None if r is None else r[0, 0].cpu().numpy()


def change_map(ds, idx):
    """Observed aging of this window: how much each pixel moved from context start to target end."""
    ctx, tgt = ds[idx]
    a = ctx[0].numpy().transpose(1, 2, 0)
    b = tgt[-1].numpy().transpose(1, 2, 0)
    return np.abs(b - a).mean(-1)


def norm(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-8), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_loro")
    ap.add_argument("--direction", default="A")
    ap.add_argument("--out", default="paper_pipeline")
    args = ap.parse_args()

    run = os.path.join(args.runs, "patinanet_cu%s" % args.direction)
    blob = torch.load(os.path.join(run, "best.pt"), map_location=DEVICE)
    a = blob["args"]
    gray = a.get("gray", False)
    model = build_model("patinanet", 1 if gray else 3, a["n"], a["k"], a["size"])
    model.load_state_dict(blob["model"]); model.eval()

    ds = "dataset_cu_%s" % args.direction
    own = WindowDataset(ds, "val", n=a["n"], k=a["k"], size=a["size"], gray=gray)
    held = WindowDataset(ds, "test", n=a["n"], k=a["k"], size=a["size"], gray=gray)

    rows = []
    for name, d in (("training specimen", own), ("held-out specimen", held)):
        i = len(d) // 2
        r, c = rho_map(model, d, i), change_map(d, i)
        if r is None:
            print("model exposes no rho"); return
        # rho lives in the encoder's downsampled grid; put it on the image grid to compare
        r = np.asarray(torch.nn.functional.interpolate(
            torch.from_numpy(r)[None, None], size=c.shape, mode="bilinear",
            align_corners=False)[0, 0])
        rows.append((name, norm(r), norm(c),
                     float(np.corrcoef(norm(r).ravel(), norm(c).ravel())[0, 1])))

    fig, ax = plt.subplots(2, 2, figsize=(3.5, 3.6))
    for i, (name, r, c, cc) in enumerate(rows):
        ax[i, 0].imshow(r, cmap="magma")
        ax[i, 1].imshow(c, cmap="magma")
        ax[i, 0].set_ylabel(name, fontsize=6)
        # annotate inside the axes: a title on row 0 would be overwritten by the column header
        ax[i, 1].text(0.02, 0.02, "$r=%.2f$" % cc, transform=ax[i, 1].transAxes,
                      fontsize=6, color="w", va="bottom", ha="left")
    ax[0, 0].set_title(r"learned $\rho(x)$", fontsize=7)
    ax[0, 1].set_title("observed change", fontsize=7)
    for a_ in ax.ravel():
        a_.set_xticks([]); a_.set_yticks([])
        for s in a_.spines.values():
            s.set_visible(False)
    fig.tight_layout(pad=0.25)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, "fig_rho.%s" % ext))
    plt.close(fig)
    for name, _, _, cc in rows:
        print("%-20s rho vs observed change: r=%.3f" % (name, cc))
    print("wrote %s/fig_rho.pdf" % args.out)


if __name__ == "__main__":
    main()
