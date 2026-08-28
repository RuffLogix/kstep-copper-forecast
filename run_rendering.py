"""
run_rendering.py — experiment E3: does better prediction give better *rendered* patina?

For each held-out test recording we build three material sequences on identical geometry and
lighting and compare them in image space:

  (a) GROUND TRUTH   — the real future frames drive the PBR maps
  (b) PREDICTED      — a model's forecast drives the PBR maps
  (c) STATIC CONTROL — the canvas (temporal median of the context) drives them, i.e. the
                       conventional "materials do not change" assumption

FLIP and LPIPS between the (a)- and (b)-renders, with the (c)-render as the do-nothing bar, are
the objective half of the paper's contribution (iv). The subjective half needs human observers and
is prepared, not fabricated, in user_study/.

  python run_rendering.py --runs runs_v2 --data dataset_v2 --out render_out --models canvasnet_s0,kineticnet_s0

Horizons +5 / +10 / +20 / +50 accelerated units are rendered. Ground truth exists only where the
test slices are long enough: they support +10 but not +20, so the longer horizons are genuine
extrapolations rendered from the prediction alone -- which is exactly the authoring use case.
"""
import argparse, json, os
import numpy as np
import torch

import render_pbr as R
from data import WindowDataset
from models import build_model, build_ensemble
from train import rollout

DEVICE = torch.device("cpu")


def load_model(run_dir, channels, n, k, size):
    ck = os.path.join(run_dir, "best.pt")
    blob = torch.load(ck, map_location=DEVICE)
    name = blob["args"]["model"]
    if name == "ensemble":
        mem = blob["args"]["ensemble_members"].split(",")
        root = blob["args"]["ensemble_runs"]
        m = build_ensemble(mem, [os.path.join(root, x, "best.pt") for x in mem],
                           channels, n, k, size, DEVICE)
    else:
        m = build_model(name, channels, n, k, size)
    m.load_state_dict(blob["model"])
    m.eval()
    return m, name


def to_hwc(t):
    return t.detach().cpu().numpy().transpose(1, 2, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_v2")
    ap.add_argument("--data", default="dataset_v2")
    ap.add_argument("--out", default="render_out")
    ap.add_argument("--models", default="", help="comma list of run dir names; default = top-3")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--horizons", default="5,10,20,50")
    ap.add_argument("--geometry", default="sphere")
    ap.add_argument("--env", default="studio")
    ap.add_argument("--render-size", type=int, default=384)
    ap.add_argument("--scenes", type=int, default=3, help="test windows to render")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--patina-deadzone", type=float, default=None,
                    help="default: the dataset's calibrated foreground threshold")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    # The patina map's dead-zone must be the SAME noise-calibrated threshold as the foreground
    # mask. render_pbr's 0.02 default is the motion-benchmark value; on this data the five-step
    # appearance change is ~3e-3, so a 0.02 dead-zone yields an all-zero patina map and the PBR
    # material collapses to the bare-metal canvas at every short horizon.
    dz = args.patina_deadzone
    if dz is None:
        try:
            dz = float(json.load(open(os.path.join(args.data, "manifest.json")))
                       .get("mask_thr_calibrated", 0.002))
        except Exception:
            dz = 0.002
    CFG = {"patina_deadzone": dz}
    print("patina dead-zone tau = %.4f" % dz)

    # ---- choose models ----
    if args.models:
        run_names = [m for m in args.models.split(",") if m]
    else:
        scored = []
        for d in sorted(os.listdir(args.runs)):
            rj = os.path.join(args.runs, d, "results.json")
            if not os.path.exists(rj) or not d.endswith("_s0"):
                continue
            r = json.load(open(rj))
            if "val" in r:
                scored.append((float(np.mean(r["val"]["mse_fg"])), d))
        scored.sort()
        run_names = [d for _, d in scored[:args.top]]
    print("rendering with: %s" % run_names)

    ds = WindowDataset(args.data, "test", args.n, args.k, gray=False, size=args.size,
                       augment=False, hflip=False)
    horizons = [int(h) for h in args.horizons.split(",")]
    Kmax = max(horizons)

    models = {}
    for rn in run_names:
        m, base = load_model(os.path.join(args.runs, rn), 3, args.n, args.k, args.size)
        models[rn] = m

    # ---- ground truth availability: how far ahead can the test slices actually see? ----
    gt_avail = {}
    for K in horizons:
        try:
            g = WindowDataset(args.data, "test", args.n, K, gray=False, size=args.size,
                              augment=False, hflip=False)
            gt_avail[K] = len(g)
        except RuntimeError:
            gt_avail[K] = 0
    print("ground-truth windows available per horizon: %s" % gt_avail)

    idxs = np.linspace(0, len(ds) - 1, args.scenes).astype(int)
    from metrics import flip as flip_metric, MetricBank
    bank = MetricBank(device="cpu", use_lpips=True)

    records = []
    for si, di in enumerate(idxs):
        ctx, _ = ds[int(di)]
        ctxb = ctx.unsqueeze(0)
        canvas = to_hwc(ctx.median(dim=0).values)
        scene_dir = os.path.join(args.out, "scene%02d" % si)
        os.makedirs(scene_dir, exist_ok=True)

        # long ground truth for this window, where it exists
        gt_long = None
        for K in sorted(horizons, reverse=True):
            if gt_avail.get(K, 0) > 0:
                try:
                    g = WindowDataset(args.data, "test", args.n, K, gray=False, size=args.size,
                                      augment=False, hflip=False)
                    j = min(int(di), len(g) - 1)
                    _, tgt = g[j]
                    gt_long = tgt.numpy().transpose(0, 2, 3, 1)
                    break
                except Exception:
                    pass

        # ---- static control ----
        static_maps = R.pbr_maps(canvas, canvas, CFG)
        static_img = R.render(static_maps, geometry=args.geometry, width=args.render_size,
                              height=args.render_size, env=args.env)
        R._save_png(os.path.join(scene_dir, "static_control.png"), static_img)
        R.make_maps_figure(canvas, canvas, os.path.join(scene_dir, "maps_static.png"),
                           title="static control (canvas only)", geometry=args.geometry,
                           env=args.env, cfg=CFG)

        preds = {}
        for rn, m in models.items():
            with torch.no_grad():
                p = rollout(m, ctxb, Kmax, args.n, args.k)[0]
            preds[rn] = p.numpy().transpose(0, 2, 3, 1)

        for K in horizons:
            gt_frame = None
            if gt_long is not None and len(gt_long) >= K:
                gt_frame = gt_long[K - 1]
                gm = R.pbr_maps(gt_frame, canvas, CFG)
                gi = R.render(gm, geometry=args.geometry, width=args.render_size,
                              height=args.render_size, env=args.env)
                R._save_png(os.path.join(scene_dir, "gt_k%02d.png" % K), gi)
                R.make_maps_figure(gt_frame, canvas,
                                   os.path.join(scene_dir, "maps_gt_k%02d.png" % K),
                                   title="ground truth, +%d accelerated units" % K,
                                   geometry=args.geometry, env=args.env, cfg=CFG)
            for rn in run_names:
                pf = preds[rn][K - 1]
                pm = R.pbr_maps(pf, canvas, CFG)
                pi = R.render(pm, geometry=args.geometry, width=args.render_size,
                              height=args.render_size, env=args.env)
                R._save_png(os.path.join(scene_dir, "%s_k%02d.png" % (rn, K)), pi)
                rec = {"scene": si, "horizon": K, "model": rn,
                       "texture_mse_vs_gt": None, "render_flip_vs_gt": None,
                       "render_lpips_vs_gt": None, "patina_coverage": float(pm["patina"].mean()),
                       "mean_roughness": float(pm["roughness"].mean()),
                       "mean_metallic": float(pm["metallic"].mean())}
                if gt_frame is not None:
                    a = torch.from_numpy(gi.transpose(2, 0, 1))[None].float()
                    b = torch.from_numpy(pi.transpose(2, 0, 1))[None].float()
                    rec["render_flip_vs_gt"] = float(flip_metric(a, b).mean())
                    rec["render_lpips_vs_gt"] = float(bank.lpips(b * 2 - 1, a * 2 - 1).mean())
                    rec["texture_mse_vs_gt"] = float(((pf - gt_frame) ** 2).mean())
                records.append(rec)
            if gt_frame is not None:
                a = torch.from_numpy(gi.transpose(2, 0, 1))[None].float()
                s = torch.from_numpy(static_img.transpose(2, 0, 1))[None].float()
                records.append({"scene": si, "horizon": K, "model": "static-control",
                                "render_flip_vs_gt": float(flip_metric(a, s).mean()),
                                "render_lpips_vs_gt": float(bank.lpips(s * 2 - 1, a * 2 - 1).mean()),
                                "texture_mse_vs_gt": float(((canvas - gt_frame) ** 2).mean()),
                                "patina_coverage": float(static_maps["patina"].mean()),
                                "mean_roughness": float(static_maps["roughness"].mean()),
                                "mean_metallic": float(static_maps["metallic"].mean())})
        print("scene %d done (%s)" % (si, scene_dir))

    with open(os.path.join(args.out, "render_metrics.json"), "w") as f:
        json.dump({"records": records, "gt_available": gt_avail, "models": run_names,
                   "geometry": args.geometry, "env": args.env,
                   "render_size": args.render_size, "texture_size": args.size,
                   "patina_deadzone": dz}, f, indent=2)
    print("\nwrote %s/render_metrics.json (%d records)" % (args.out, len(records)))


if __name__ == "__main__":
    main()
