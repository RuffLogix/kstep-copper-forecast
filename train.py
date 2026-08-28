"""
train.py — one trainer for all models, identical data / losses / budget so comparisons are fair.

  python train.py --data ./dataset_v2 --model simvp2 --n 5 --k 5 --epochs 20 --size 128
  python train.py --data ./dataset_v2 --model ensemble --ensemble-runs runs_v2
  python train.py --data ./dataset_v2 --model kineticnet --long-k 10,20,50 --eval-test

Per run (runs/<model>_<tag>/):
  best.pt, metrics.csv (per epoch), horizon_table.txt, results.json (machine-readable, this is
  what the paper's tables are generated from), viz/*.png, viz/*_preds.npz

Evaluation is per horizon: MSE / fg-MSE / PSNR / SSIM / LPIPS / FLIP, temporal LPIPS and warping
error, all reported next to the copy-last-frame PERSISTENCE baseline, which on slowly-evolving
fixed-camera scenes is the number that actually matters.
"""
import argparse, csv, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import WindowDataset
from models import (build_model, build_ensemble, ALL_MODELS, ALL_MODELS_PLUS,
                    ENSEMBLE_DEFAULT_MEMBERS)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LONG_WINDOWS = 80   # caps the cost of the K in {10,20,50} rollouts; set by --long-max-windows


def stratified_subset(dataset, max_windows):
    """Evenly-spaced subset of a WindowDataset, so a capped evaluation still covers EVERY clip.

    Capping a long-horizon evaluation by "stop after N batches" silently restricts it to the
    first clip, because windows are enumerated clip by clip and the loader is unshuffled. That
    made our K=10 numbers a single-recording measurement while K=5 and K=20 averaged over all
    three, so the two were not comparable and long-horizon error appeared to DECREASE with
    horizon. Sampling evenly over the whole index range fixes it deterministically."""
    from torch.utils.data import Subset
    n = len(dataset)
    if not max_windows or n <= max_windows:
        return dataset
    idx = np.unique(np.linspace(0, n - 1, max_windows).astype(int))
    return Subset(dataset, idx.tolist())


# ------------------------------ SSIM (kept identical to the preliminary study) ------------
def gaussian_window(ch, ks=11, sigma=1.5, device="cpu"):
    x = torch.arange(ks, dtype=torch.float32, device=device) - ks // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2)); g = (g / g.sum()).unsqueeze(1)
    return (g @ g.t()).expand(ch, 1, ks, ks).contiguous()


def ssim(a, b, win):
    C = a.shape[1]; pad = win.shape[-1] // 2
    mu_a = F.conv2d(a, win, padding=pad, groups=C); mu_b = F.conv2d(b, win, padding=pad, groups=C)
    va = F.conv2d(a * a, win, padding=pad, groups=C) - mu_a ** 2
    vb = F.conv2d(b * b, win, padding=pad, groups=C) - mu_b ** 2
    vab = F.conv2d(a * b, win, padding=pad, groups=C) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * vab + c2)) /
            ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))).mean()


# ------------------------------ loss ------------------------------
def forecast_loss(preds, target, last_ctx, args, win, model=None, lpips_fn=None, rng=None):
    """L1 (+SSIM +LPIPS +temporal consistency) with foreground weighting;
    beta-NLL for probabilistic models. Returns (total, dict of parts) for logging."""
    parts = {}
    k = target.shape[1]
    if model is not None and getattr(model, "prob", False):
        logvar = model.last_logvar; var = logvar.exp()
        nll = 0.5 * (logvar + (preds - target) ** 2 / var)
        total = (nll * var.detach() ** 0.5).mean()                 # beta-NLL, beta=0.5
        parts["nll"] = float(total.detach())
    else:
        total = 0.0
        for j in range(k):
            p, g = preds[:, j], target[:, j]
            if args.fg_weight > 0:
                w = 1.0 + args.fg_weight * (g - last_ctx).abs().mean(1, keepdim=True)
                l1 = ((p - g).abs() * w).sum() / w.sum().clamp_min(1e-8) / p.shape[1]
            else:
                l1 = F.l1_loss(p, g)
            total = total + l1 + (args.ssim_weight * (1.0 - ssim(p, g, win))
                                  if args.ssim_weight > 0 else 0.0)
        total = total / k
        parts["recon"] = float(total.detach())

    # temporal consistency: match the ground-truth frame-to-frame increment, which penalises
    # flicker and drift without penalising the aging trend itself
    if args.temporal_weight > 0 and k > 1:
        dt = (preds[:, 1:] - preds[:, :-1]) - (target[:, 1:] - target[:, :-1])
        tl = dt.abs().mean()
        total = total + args.temporal_weight * tl
        parts["temporal"] = float(tl.detach())

    # perceptual term on ONE randomly chosen horizon per step (full-k LPIPS costs more than the
    # rest of the step put together on CPU; the expectation over steps is the same objective)
    if args.lpips_weight > 0 and lpips_fn is not None:
        j = int(rng.integers(0, k)) if rng is not None else 0
        lp = lpips_fn(preds[:, j] * 2 - 1, target[:, j] * 2 - 1).mean()
        total = total + args.lpips_weight * lp
        parts["lpips"] = float(lp.detach())
    return total, parts


# ------------------------------ rollout for long horizons ------------------------------
@torch.no_grad()
def rollout(model, ctx, K, n, k):
    """Predict K frames. Recurrent and horizon-conditioned models extend natively; fixed-k
    direct models are rolled out BLOCK-WISE, re-seeding the context with their own output."""
    if getattr(model, "kind", "direct") == "recurrent":
        return model(ctx, K)
    try:                                                  # horizonnet answers any k directly
        out = model(ctx, K)
        if out.shape[1] == K:
            return out
    except Exception:
        pass
    outs, cur = [], ctx
    while sum(o.shape[1] for o in outs) < K:
        blk = model(cur, k)
        outs.append(blk)
        cat = torch.cat([cur, blk], 1)
        cur = cat[:, -n:]
    return torch.cat(outs, 1)[:, :K]


# ------------------------------ eval ------------------------------
@torch.no_grad()
def evaluate(model, loader, k, win, bank=None, mask_thr=0.02, n=5, long_k=None):
    """Per-horizon metrics + the persistence baseline. If `long_k` is given, `k` frames are
    predicted by rollout instead of a single forward pass."""
    model.eval()
    keys = ("mse", "psnr", "ssim", "mse_fg", "mse_persist", "psnr_persist",
            "ssim_persist", "mse_persist_fg")
    M = {m: np.zeros(k) for m in keys}
    nb = 0
    mono = {"mean_neg_step": 0.0, "frac_neg_px": 0.0, "max_backslide": 0.0}
    if bank is not None:
        bank.reset()
    for ctx, tgt in loader:
        ctx, tgt = ctx.to(DEVICE), tgt.to(DEVICE)
        preds = rollout(model, ctx, k, n, long_k) if long_k else model(ctx, k)
        last = ctx[:, -1]
        for j in range(k):
            p, g = preds[:, j], tgt[:, j]
            mask = ((g - last).abs().mean(1, keepdim=True) > mask_thr).float()
            denom = mask.sum().clamp_min(1.0) * p.shape[1]
            mse = F.mse_loss(p, g).item(); msep = F.mse_loss(last, g).item()
            M["mse"][j] += mse
            M["psnr"][j] += 10 * math.log10(1.0 / max(mse, 1e-10))
            M["ssim"][j] += ssim(p, g, win).item()
            M["mse_fg"][j] += (((p - g) ** 2) * mask).sum().item() / denom.item()
            M["mse_persist"][j] += msep
            M["psnr_persist"][j] += 10 * math.log10(1.0 / max(msep, 1e-10))
            M["ssim_persist"][j] += ssim(last, g, win).item()
            M["mse_persist_fg"][j] += (((last - g) ** 2) * mask).sum().item() / denom.item()
        if bank is not None:
            bank.update(preds, tgt, last)
        try:
            from metrics import monotonicity_violation
            mv = monotonicity_violation(preds)
            for key in mono:
                mono[key] += float(mv[key])
        except Exception:
            pass
        nb += 1
    for m in M:
        M[m] /= max(nb, 1)
    for key in mono:
        mono[key] /= max(nb, 1)
    out = {k_: v for k_, v in M.items()}
    out["_mono"] = mono
    if bank is not None:
        try:
            out.update({k_: v for k_, v in bank.compute().items() if k_ not in out})
        except Exception as e:
            print("  (metric bank unavailable: %s)" % e)
    return out


@torch.no_grad()
def stability_eval(model, loader, K, n, k):
    """Ground-truth-FREE long-horizon diagnostics.

    A recording of T stored frames can only supply ground truth for K <= (T - n*stride)/stride
    steps. Our longest validation slice supports K=20 accelerated units; K=50 -- the horizon the
    rendering application actually wants -- has no ground truth anywhere in the corpus. Rather
    than quietly dropping it or evaluating on training frames, we report what CAN be measured
    without ground truth: does the forecast stay monotone, stay stable, and keep moving?"""
    from metrics import monotonicity_violation
    model.eval()
    acc = {"mean_neg_step": 0.0, "frac_neg_px": 0.0, "max_backslide": 0.0,
           "mean_step_change": 0.0, "final_drift": 0.0, "flicker": 0.0,
           "saturated_frac": 0.0}
    nb = 0
    for ctx, _ in loader:
        ctx = ctx.to(DEVICE)
        p = rollout(model, ctx, K, n, k)
        mv = monotonicity_violation(p)
        for key in ("mean_neg_step", "frac_neg_px", "max_backslide"):
            acc[key] += float(mv[key])
        d = (p[:, 1:] - p[:, :-1]).abs()
        acc["mean_step_change"] += float(d.mean())
        acc["final_drift"] += float((p[:, -1] - ctx[:, -1]).abs().mean())
        # flicker = how much the per-step increment reverses direction (non-smooth trajectory)
        acc["flicker"] += float((p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]).abs().mean())
        acc["saturated_frac"] += float(((p <= 1e-3) | (p >= 1 - 1e-3)).float().mean())
        nb += 1
    for key in acc:
        acc[key] /= max(nb, 1)
    return acc


def horizon_table(M):
    k = len(M["mse"]); lines = []
    lines.append(" horizon |   MSE    | fg-MSE   |  PSNR  |  SSIM  | persist MSE | persist fg-MSE")
    lines.append(" --------+----------+----------+--------+--------+-------------+---------------")
    for j in range(k):
        lines.append("   t+%-3d | %.5f  | %.5f  | %5.2f  | %.4f |   %.5f   |   %.5f"
                     % (j + 1, M["mse"][j], M["mse_fg"][j], M["psnr"][j], M["ssim"][j],
                        M["mse_persist"][j], M["mse_persist_fg"][j]))
    beat = np.mean(M["mse_fg"] < M["mse_persist_fg"]) * 100
    lines.append("\n beats persistence on foreground at %.0f%% of horizons "
                 "(fg-MSE %.5f vs %.5f)" % (beat, M["mse_fg"].mean(), M["mse_persist_fg"].mean()))
    return "\n".join(lines)


def jsonable(M):
    out = {}
    for key, v in M.items():
        if isinstance(v, np.ndarray):
            out[key] = [None if (isinstance(x, float) and math.isnan(x)) else float(x) for x in v]
        elif isinstance(v, dict):
            out[key] = {a: float(b) for a, b in v.items()}
        else:
            out[key] = float(v)
    return out


@torch.no_grad()
def save_visualizations(model, dataset, k, n, out_dir, num_samples=8, tag="val"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model.eval()
    viz_dir = os.path.join(out_dir, "viz"); os.makedirs(viz_dir, exist_ok=True)
    idxs = np.linspace(0, len(dataset) - 1, num_samples).astype(int)
    all_p, all_g, all_c = [], [], []
    for si, di in enumerate(idxs):
        ctx, tgt = dataset[int(di)]
        ctx, tgt = ctx.unsqueeze(0).to(DEVICE), tgt.unsqueeze(0).to(DEVICE)
        preds = model(ctx, k)
        is_prob = getattr(model, "prob", False)
        sigma = (model.last_logvar / 2).exp()[0] if is_prob else None
        def disp(t):
            a = t.cpu().numpy()
            return a[:, 0] if a.shape[1] == 1 else a.transpose(0, 2, 3, 1)
        c = disp(ctx[0]); g = disp(tgt[0]); p = disp(preds[0].clamp(0, 1))
        e = np.abs(p - g); e = e if e.ndim == 3 else e.mean(-1)
        all_p.append(p); all_g.append(g); all_c.append(c)
        rows = 5 if is_prob else 4
        fig, ax = plt.subplots(rows, max(n, k), figsize=(1.6 * max(n, k), 1.7 * rows))
        for j in range(max(n, k)):
            for r in range(rows): ax[r, j].axis("off")
        for j in range(n):
            im = dict(cmap="gray", vmin=0, vmax=1) if c[j].ndim == 2 else {}
            ax[0, j].imshow(np.clip(c[j], 0, 1), **im)
            ax[0, j].set_title(("t-%d" % (n - 1 - j)) if j < n - 1 else "t", fontsize=8)
        for j in range(k):
            im = dict(cmap="gray", vmin=0, vmax=1) if g[j].ndim == 2 else {}
            ax[1, j].imshow(np.clip(g[j], 0, 1), **im); ax[1, j].set_title("t+%d" % (j + 1), fontsize=8)
            ax[2, j].imshow(np.clip(p[j], 0, 1), **im)
            ax[3, j].imshow(e[j], cmap="inferno", vmin=0, vmax=max(1e-6, e.max()))
            if is_prob: ax[4, j].imshow(sigma[j].cpu().numpy().mean(0), cmap="viridis")
        labels = ["context", "truth", "pred", "|error|"] + (["sigma"] if is_prob else [])
        for r, lab in enumerate(labels):
            ax[r, 0].set_ylabel(lab, fontsize=9); ax[r, 0].axis("on")
            ax[r, 0].set_xticks([]); ax[r, 0].set_yticks([])
        fig.suptitle("%s — %s sample %d (dataset idx %d)" % (os.path.basename(out_dir), tag, si, di),
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(viz_dir, "%s_sample%02d.png" % (tag, si)), dpi=110)
        plt.close(fig)
    np.savez_compressed(os.path.join(viz_dir, "%s_preds.npz" % tag),
                        preds=np.stack(all_p), truth=np.stack(all_g),
                        context=np.stack(all_c), indices=idxs)
    print("saved %d visualization figures + npz to %s/" % (num_samples, viz_dir))


# ------------------------------ main ------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="simvp2", choices=ALL_MODELS_PLUS)
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--size", type=int, default=128,
                    help="frames are RESIZED to this; the model is built for it too")
    ap.add_argument("--gray", action="store_true", default=False)
    ap.add_argument("--color", dest="gray", action="store_false")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--ssim-weight", type=float, default=0.15)
    ap.add_argument("--fg-weight", type=float, default=8.0)
    ap.add_argument("--temporal-weight", type=float, default=0.10)
    ap.add_argument("--lpips-weight", type=float, default=0.05)
    ap.add_argument("--ss-anneal", type=int, default=15)
    ap.add_argument("--no-hflip", action="store_true")
    ap.add_argument("--photometric", type=float, default=0.06)
    ap.add_argument("--data-fraction", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=None, help="override the manifest stride")
    ap.add_argument("--mask-thr", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default=""); ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--viz-samples", type=int, default=6)
    ap.add_argument("--long-k", default="", help="comma list, e.g. 10,20,50")
    ap.add_argument("--no-lpips-metric", action="store_true")
    ap.add_argument("--long-max-windows", type=int, default=80)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--ensemble-runs", default="runs_v2",
                    help="where the frozen ensemble members' best.pt live")
    ap.add_argument("--ensemble-members", default=",".join(ENSEMBLE_DEFAULT_MEMBERS))
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    global MAX_LONG_WINDOWS
    MAX_LONG_WINDOWS = args.long_max_windows
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = os.path.join(args.runs_root, args.model + (("_" + args.tag) if args.tag else ""))
    os.makedirs(out, exist_ok=True)
    print("device=%s  run=%s  threads=%d" % (DEVICE, out, torch.get_num_threads()))

    mk = lambda split, frac: WindowDataset(args.data, split, args.n, args.k, gray=args.gray,
                                           stride=args.stride, hflip=not args.no_hflip,
                                           fraction=frac, seed=args.seed, size=args.size,
                                           photometric=args.photometric)
    tr_set = mk("train", args.data_fraction); va_set = mk("val", 1.0)
    tr = DataLoader(tr_set, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True)
    va = DataLoader(va_set, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    print("train windows=%d (independent ~%d)  val windows=%d (independent ~%d)"
          % (len(tr_set), tr_set.independent_windows(), len(va_set), va_set.independent_windows()))

    channels = 1 if args.gray else 3
    if args.model == "ensemble":
        names = [m for m in args.ensemble_members.split(",") if m]
        ck = [os.path.join(args.ensemble_runs, m, "best.pt") for m in names]
        missing = [c for c in ck if not os.path.exists(c)]
        if missing:
            raise SystemExit("ensemble members not trained yet: %s" % missing)
        model = build_ensemble(names, ck, channels, args.n, args.k, args.size, DEVICE).to(DEVICE)
        print("ensemble members: %s" % names)
    else:
        model = build_model(args.model, channels, args.n, args.k, args.size).to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters())
    n_train_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("model=%s (%s, %.3fM params, %.4fM trainable)"
          % (args.model, model.kind, n_par / 1e6, n_train_par / 1e6))

    bank, lpips_fn = None, None
    try:
        from metrics import MetricBank
        bank = MetricBank(device=str(DEVICE), use_lpips=not args.no_lpips_metric,
                          channels=channels)
    except Exception as e:
        print("metrics.py not available (%s) — falling back to MSE/PSNR/SSIM only" % e)
    if args.lpips_weight > 0:
        try:
            import lpips as _lp
            lpips_fn = _lp.LPIPS(net="alex").to(DEVICE)
            for p in lpips_fn.parameters():
                p.requires_grad_(False)
        except Exception as e:
            print("LPIPS loss unavailable (%s) — setting lpips_weight=0" % e)
            args.lpips_weight = 0.0

    params = [p for p in model.parameters() if p.requires_grad]
    # Closed-form baselines (extraplin / extrapquad / affinergb) have no parameters at all.
    # They are evaluated under exactly the same protocol as the trained models, but the
    # training loop and optimiser are skipped rather than run vacuously.
    train_free = (len(params) == 0) or (getattr(model, "trainable", True) is False)
    if train_free:
        print("parameter-free baseline: skipping training, evaluating directly")
        args.epochs = 0
    opt = (torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
           if params else None)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
             if opt is not None else None)
    win = gaussian_window(channels, device=DEVICE)

    csv_path = os.path.join(out, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "tf_prob", "val_mse", "val_mse_fg",
                                "val_ssim", "sec"])

    best, t_start = float("inf"), time.time()
    for ep in range(args.epochs):
        model.train()
        tf = max(0.0, 1.0 - ep / max(1, args.ss_anneal)) if model.kind == "recurrent" else 0.0
        run, t0 = 0.0, time.time()
        for ctx, tgt in tr:
            ctx, tgt = ctx.to(DEVICE), tgt.to(DEVICE)
            preds = model(ctx, args.k, target=tgt, tf_prob=tf)
            loss, _ = forecast_loss(preds, tgt, ctx[:, -1], args, win, model, lpips_fn, rng)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); run += loss.item()
        sched.step()
        tr_loss = run / max(1, len(tr))
        M = evaluate(model, va, args.k, win, bank=None, mask_thr=args.mask_thr, n=args.n)
        v_mse, v_fg, v_ssim = M["mse"].mean(), M["mse_fg"].mean(), M["ssim"].mean()
        dt = time.time() - t0
        print("ep %02d/%d loss %.4f tf %.2f | val MSE %.5f fg-MSE %.5f SSIM %.4f (%.0fs)"
              % (ep + 1, args.epochs, tr_loss, tf, v_mse, v_fg, v_ssim, dt), flush=True)
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([ep + 1, "%.5f" % tr_loss, "%.2f" % tf, "%.6f" % v_mse,
                                    "%.6f" % v_fg, "%.5f" % v_ssim, "%.0f" % dt])
        if v_fg < best:
            best = v_fg
            torch.save({"model": model.state_dict(), "args": vars(args)},
                       os.path.join(out, "best.pt"))

    ck = os.path.join(out, "best.pt")
    if os.path.exists(ck):
        model.load_state_dict(torch.load(ck, map_location=DEVICE)["model"])
    else:                                   # parameter-free baseline: nothing was checkpointed
        torch.save({"model": model.state_dict(), "args": vars(args)}, ck)
    results = {"model": args.model, "seed": args.seed, "params": n_par,
               "trainable_params": n_train_par, "kind": model.kind,
               "train_windows": len(tr_set), "val_windows": len(va_set),
               "train_windows_independent": tr_set.independent_windows(),
               "epochs": args.epochs, "train_seconds": time.time() - t_start,
               "args": {k_: v for k_, v in vars(args).items()}}

    Mv = evaluate(model, va, args.k, win, bank=bank, mask_thr=args.mask_thr, n=args.n)
    table = horizon_table(Mv)
    print("\nVAL (best checkpoint):\n" + table)
    results["val"] = jsonable(Mv)
    with open(os.path.join(out, "horizon_table.txt"), "w") as f:
        f.write("VAL\n" + table + "\n")
    save_visualizations(model, va_set, args.k, args.n, out, args.viz_samples, tag="val")

    # ---- interpretability read-outs the paper asks for ----
    inner = getattr(model, "model", model)
    if hasattr(inner, "logD"):
        results["learned_diffusivity"] = {
            "per_channel": F.softplus(inner.logD).detach().cpu().numpy().tolist(),
            "mean": float(F.softplus(inner.logD).mean())}
    if args.model in ("palettenet", "patinanet"):
        with torch.no_grad():
            alphas = []
            for i in range(0, min(len(va_set), 64)):
                ctx, _ = va_set[i]
                inner(ctx.unsqueeze(0).to(DEVICE), args.k)
                alphas.append(float(inner.last_alpha.mean()))
            results["alpha_final"] = alphas
    if args.model == "patinanet":
        # the architecture's guarantee is in STATE space, so verify it empirically at every
        # horizon rather than asserting it in prose
        with torch.no_grad():
            worst, nneg = 0.0, 0
            for K in (args.k, 20, 50):
                ctx, _ = va_set[0]
                inner(ctx.unsqueeze(0).to(DEVICE), K)
                st = inner.last_states
                d = (st[:, 1:] - st[:, :-1])
                worst = min(worst, float(d.min())); nneg += int((d < -1e-9).sum())
            results["state_monotonicity"] = {"min_state_step": worst,
                                             "negative_state_steps": nneg}
            print("state monotonicity: min step %.3e, %d negative steps" % (worst, nneg))
    if args.model == "ensemble":
        results["ensemble_weights"] = torch.softmax(model.logits, -1).detach().cpu().numpy().tolist()
        results["ensemble_members"] = model.member_names
        results["ensemble_mix_lambda"] = float(torch.sigmoid(model.mix))

    # ---- long-horizon rollouts ----
    longs = [int(x) for x in args.long_k.split(",") if x.strip()]
    if longs:
        results["long"] = {}
        for K in longs:
            try:
                ls = stratified_subset(
                    WindowDataset(args.data, "val", args.n, K, gray=args.gray,
                                  stride=args.stride, hflip=False, seed=args.seed,
                                  size=args.size, augment=False), MAX_LONG_WINDOWS)
                ld = DataLoader(ls, batch_size=max(1, args.batch // 2), shuffle=False,
                                num_workers=args.workers)
                ML = evaluate(model, ld, K, win, bank=None, mask_thr=args.mask_thr,
                              n=args.n, long_k=args.k)
                ML["_stability"] = stability_eval(model, ld, K, args.n, args.k)
                results["long"][str(K)] = jsonable(ML)
                results["long"][str(K)]["ground_truth"] = True
                results["long"][str(K)]["windows"] = len(ls)
                print("\nLONG K=%d: fg-MSE %.5f (persistence %.5f), monotonicity backslide "
                      "%.2e over %d windows" % (K, ML["mse_fg"].mean(),
                                                ML["mse_persist_fg"].mean(),
                                                ML["_mono"]["mean_neg_step"], len(ls)))
            except RuntimeError as e:
                # No ground truth exists this far ahead in any split -- report the
                # ground-truth-free stability diagnostics instead of nothing.
                ls = stratified_subset(
                    WindowDataset(args.data, "val", args.n, args.k, gray=args.gray,
                                  stride=args.stride, hflip=False, seed=args.seed,
                                  size=args.size, augment=False), MAX_LONG_WINDOWS)
                ld = DataLoader(ls, batch_size=max(1, args.batch // 2), shuffle=False,
                                num_workers=args.workers)
                st = stability_eval(model, ld, K, args.n, args.k)
                results["long"][str(K)] = {"ground_truth": False,
                                           "reason": "recordings are too short for %d-step "
                                                     "ground truth (%s)" % (K, e),
                                           "stability": {a: float(b) for a, b in st.items()},
                                           "windows": len(ls)}
                print("\nLONG K=%d: NO ground truth in the corpus -- stability only: "
                      "backslide %.2e, flicker %.2e, drift %.4f"
                      % (K, st["mean_neg_step"], st["flicker"], st["final_drift"]))

    if args.eval_test:
        te_set = mk("test", 1.0)
        te = DataLoader(te_set, batch_size=args.batch, shuffle=False, num_workers=args.workers)
        Mt = evaluate(model, te, args.k, win, bank=bank, mask_thr=args.mask_thr, n=args.n)
        tt = horizon_table(Mt)
        print("\nTEST (touch once, report honestly):\n" + tt)
        results["test"] = jsonable(Mt)
        with open(os.path.join(out, "horizon_table.txt"), "a") as f:
            f.write("\nTEST\n" + tt + "\n")
        save_visualizations(model, te_set, args.k, args.n, out, args.viz_samples, tag="test")

    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nartifacts in %s: best.pt, metrics.csv, horizon_table.txt, results.json, viz/" % out)


if __name__ == "__main__":
    main()
