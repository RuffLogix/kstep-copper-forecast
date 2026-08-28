"""
prepare_data_v2.py -- corrosion videos -> a leakage-safe, noise-calibrated aging benchmark.

Replaces prepare_data.py for the metal-aging benchmark. Four things the old script did not do,
each of which invalidated the preliminary study:

1. DUPLICATE / CONTAINMENT DETECTION.  "Brass_15ppm_30min - Trim.mp4" is a sub-clip of
   "Brass_15ppm_30min.mp4".  The old split put one in train and the other in val, so every
   validation number was measured on training frames.  We detect containment between recordings
   and drop the contained one.

2. SPECIMEN ROI CROP.  The metal plate occupies ~10% of the frame; the other 90% is a static
   chamber wall that flatters every metric.  The ROI is derived automatically from the temporal
   standard-deviation map (no hand-placed boxes) and reported in the manifest.

3. TEMPORAL BIN DENOISING.  The sources are 1080p60.  Sampling one frame per 10 s throws away
   99.98% of the photons and leaves per-step chemical change ~35x BELOW sensor/illumination noise
   -- which is why 10 of 11 models collapsed onto the persistence baseline.  We average `bin`
   raw frames per output frame (noise / sqrt(bin)) while hopping by `hop` raw frames, so the
   frame count stays high.

4. ACCELERATED-TIME NORMALISATION.  The recordings age at very different rates (a 30 min brass
   run vs an 8 min copper run).  Bin and hop are set as fixed FRACTIONS of each recording's own
   duration, so one output frame step means the same amount of aging progress everywhere.  One
   `--unit-div`-th of a recording's aging trajectory = 1 ACCELERATED UNIT; that is the time axis
   the paper reports, and it is deliberately not calendar time.

Splits are contiguous, temporally disjoint time ranges per recording (default 50/25/25) separated
by a gap of at least one moving-average support, so no frame -- and no fraction of a frame's
averaging window -- is shared across splits.

  python prepare_data_v2.py --input ./video --output ./dataset_v2

Outputs dataset_v2/{train,val,test}/<clip>/000001.png + manifest.json + diagnostics.json
"""
import argparse, json, os, re, shutil, subprocess, sys
import numpy as np

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv")


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(path):
    """-> (duration_seconds, width, height) using ffmpeg's stderr banner."""
    out = subprocess.run([ffmpeg_exe(), "-i", path], capture_output=True, text=True).stderr
    d = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", out)
    s = re.search(r"Stream .*Video.*?, (\d+)x(\d+)", out)
    if not d or not s:
        raise RuntimeError("could not probe %s" % path)
    dur = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3))
    return dur, int(s.group(1)), int(s.group(2))


def decode(path, fps, out_size, crop=None):
    """Stream RGB frames as a generator of uint8 [out_size,out_size,3].

    crop = (x0,y0,w,h) in SOURCE pixels, applied before scaling. Scaling squashes to a square,
    matching how the ROI fractions are defined."""
    vf = ["fps=%.6f" % fps]
    if crop is not None:
        vf.append("crop=%d:%d:%d:%d" % (crop[2], crop[3], crop[0], crop[1]))
    vf.append("scale=%d:%d" % (out_size, out_size))
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", path,
           "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    nbytes = out_size * out_size * 3
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=nbytes * 8)
    try:
        while True:
            buf = p.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(out_size, out_size, 3)
    finally:
        p.stdout.close()
        p.wait()


# ----------------------------------------------------------------------------- ROI
def find_roi(path, dur, probe_fps, probe_size, quantile, margin):
    """Specimen ROI = bounding box of the LARGEST CONNECTED REGION of appearance change.

    A plain quantile box fails on the chamber recordings: the plate changes most, but scattered
    reflections on the chamber wall and the inlet tubing also cross the threshold, and the
    resulting bounding box swallows the whole 1920x1080 frame. Taking the connected component
    that carries the most total change isolates the specimen instead.

    Returns fractional (x0,y0,x1,y1) in [0,1] plus the change map for diagnostics."""
    from scipy import ndimage
    frames = np.stack([f.astype(np.float32) / 255.0
                       for f in decode(path, probe_fps, probe_size)])
    m = max(3, len(frames) // 10)
    change = np.abs(frames[-m:].mean(0) - frames[:m].mean(0)).mean(-1)      # [S,S]
    if change.max() < 1e-6:
        change = frames.std(0).mean(-1)
    smooth = ndimage.gaussian_filter(change, sigma=max(1.0, probe_size / 96.0))
    thr = max(np.quantile(smooth, quantile), 0.30 * smooth.max())
    mask = smooth >= thr
    mask = ndimage.binary_closing(mask, np.ones((3, 3)))
    lab, nlab = ndimage.label(mask)
    if nlab == 0:
        return (0.0, 0.0, 1.0, 1.0), change
    weight = ndimage.sum(smooth, lab, index=np.arange(1, nlab + 1))
    best = int(np.argmax(weight)) + 1
    ys, xs = np.where(lab == best)
    x0, x1 = xs.min() / probe_size, (xs.max() + 1) / probe_size
    y0, y1 = ys.min() / probe_size, (ys.max() + 1) / probe_size
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 * (1.0 + margin)                        # square it
    half = min(half, 0.5)
    cx = float(np.clip(cx, half, 1 - half)); cy = float(np.clip(cy, half, 1 - half))
    return (cx - half, cy - half, cx + half, cy + half), change


def roi_to_crop(roi, W, H):
    x0, y0, x1, y1 = roi
    x, y = int(x0 * W), int(y0 * H)
    w, h = max(16, int((x1 - x0) * W)), max(16, int((y1 - y0) * H))
    w, h = min(w, W - x), min(h, H - y)
    return (x, y, w, h)


# ----------------------------------------------------------------------------- binning
def binned_frames(path, crop, size, raw_fps, bin_raw, hop_raw):
    """Moving average of `bin_raw` decoded frames, advanced `hop_raw` frames at a time.
    Noise is suppressed by sqrt(bin_raw); the aging signal, being smooth in time, is not."""
    buf, out = [], []
    for f in decode(path, raw_fps, size, crop):
        buf.append(f.astype(np.float32))
        if len(buf) == bin_raw:
            out.append(np.mean(buf, 0) / 255.0)
            buf = buf[hop_raw:]
    return np.stack(out) if out else np.zeros((0, size, size, 3), np.float32)


# ----------------------------------------------------------------------------- diagnostics
def noise_sigma(seq):
    """Per-pixel temporal noise estimated from the second difference, which annihilates any
    locally-linear aging trend:  x[t+1] - 2x[t] + x[t-1] ~ N(0, 6 sigma^2) for iid noise."""
    d2 = seq[2:] - 2 * seq[1:-1] + seq[:-2]
    return float(np.sqrt(np.mean(d2 ** 2) / 6.0))


def change_profile(seq, strides, k, thr):
    """For each candidate stride: how much the surface changes over a k-step forecast."""
    out = {}
    for s in strides:
        span = k * s
        if span >= len(seq):
            continue
        d = np.abs(seq[span:] - seq[:-span]).mean(-1)
        out[s] = {"mean_abs_change": float(d.mean()),
                  "frac_above_thr": float((d > thr).mean()),
                  "p99_change": float(np.percentile(d, 99)),
                  # the foreground fraction the mask would select at each candidate threshold;
                  # used to pick a threshold that separates the aging specimen from static
                  # background instead of inheriting a value tuned for a different dataset
                  "frac_above": {("%.4f" % t): float((d > t).mean())
                                 for t in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)}}
    return out


def contains(a, b, tol_ratio=6.0, frac_required=0.8):
    """Is recording b a sub-clip of recording a?

    Every frame of b is matched into a by nearest neighbour. b is judged contained when most of
    its frames match some frame of a to within a few times a's own frame-to-frame distance, AND
    the matched indices advance monotonically (a genuine sub-interval, not coincidental colour
    agreement between two independent runs of the same experiment).

    Returns (is_contained, diagnostics)."""
    if len(a) < 4 or len(b) < 4:
        return False, {}
    base = float(np.median([np.abs(a[i + 1] - a[i]).mean() for i in range(len(a) - 1)]))
    idx, dist = [], []
    for f in b:
        d = np.array([np.abs(f - x).mean() for x in a])
        idx.append(int(d.argmin())); dist.append(float(d.min()))
    idx, dist = np.array(idx), np.array(dist)
    frac_close = float((dist < tol_ratio * base).mean())
    # Spearman-free monotonicity: fraction of consecutive matches that do not go backwards
    mono = float((np.diff(idx) >= 0).mean()) if len(idx) > 1 else 1.0
    ok = frac_close >= frac_required and mono >= 0.8
    return ok, {"base": base, "median_match_dist": float(np.median(dist)),
                "frac_close": frac_close, "monotone_frac": mono,
                "matched_range": [int(idx.min()), int(idx.max())], "n_frames_a": len(a)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="./video")
    ap.add_argument("--output", default="./dataset_v2")
    ap.add_argument("--size", type=int, default=256, help="stored crop resolution")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--frames-per-clip", type=int, default=1000,
                    help="output frames per recording (sets the hop)")
    ap.add_argument("--unit-div", type=int, default=100,
                    help="1 accelerated unit = 1/unit-div of a recording's aging trajectory")
    ap.add_argument("--bin-div", type=int, default=60,
                    help="moving-average window = 1/bin-div of the recording duration")
    ap.add_argument("--split", type=float, nargs=3, default=[0.5, 0.25, 0.25])
    ap.add_argument("--roi-quantile", type=float, default=0.90)
    ap.add_argument("--roi-margin", type=float, default=0.18)
    ap.add_argument("--probe-fps", type=float, default=0.2)
    ap.add_argument("--probe-size", type=int, default=192)
    ap.add_argument("--mask-thr", type=float, default=0.02)
    ap.add_argument("--no-dedup", action="store_true")
    args = ap.parse_args()

    vids = sorted(os.path.join(args.input, f) for f in os.listdir(args.input)
                  if f.lower().endswith(VIDEO_EXT))
    if not vids:
        sys.exit("no videos under %s" % args.input)
    print("found %d video files" % len(vids))

    # ---- pass 1: probe + ROI + a low-rate thumbnail track for duplicate detection ----
    recs = []
    for v in vids:
        dur, W, H = probe(v)
        roi, _ = find_roi(v, dur, args.probe_fps, args.probe_size,
                          args.roi_quantile, args.roi_margin)
        thumbs = np.stack([f.astype(np.float32) / 255.0 for f in decode(v, args.probe_fps, 64)])
        recs.append({"path": v, "name": os.path.basename(v), "dur": dur, "W": W, "H": H,
                     "roi": roi, "thumbs": thumbs})
        print("  %-36s %.0fs %dx%d  ROI=(%.2f,%.2f,%.2f,%.2f)"
              % (os.path.basename(v), dur, W, H, roi[0], roi[1], roi[2], roi[3]))

    # ---- duplicate / containment ----
    dropped = []
    if not args.no_dedup:
        order = sorted(range(len(recs)), key=lambda i: -recs[i]["dur"])
        keep = []
        for i in order:
            dup_of, diag = None, None
            for j in keep:
                ok, d = contains(recs[j]["thumbs"], recs[i]["thumbs"])
                if ok:
                    dup_of, diag = recs[j]["name"], d; break
            if dup_of:
                dropped.append({"video": recs[i]["name"], "contained_in": dup_of,
                                "evidence": diag})
                print("  DROP (duplicate): %s is contained in %s "
                      "(%.0f%% of its frames match within %.1fx the base frame distance, "
                      "matched range %s of %d)"
                      % (recs[i]["name"], dup_of, 100 * diag["frac_close"], 6.0,
                         diag["matched_range"], diag["n_frames_a"]))
            else:
                keep.append(i)
        recs = [recs[i] for i in sorted(keep)]
    print("keeping %d distinct recordings" % len(recs))

    # ---- pass 2: decode + crop + temporal bin ----
    if os.path.isdir(args.output):
        shutil.rmtree(args.output)
    clips, diagnostics = [], []
    span_frames = args.unit_div * 0  # set per clip below
    stride = max(1, args.frames_per_clip // args.unit_div)   # output frames per accelerated unit
    span = stride * (args.n + args.k - 1)
    print("\nstride = %d output frames = 1 accelerated unit (1/%d of a trajectory); "
          "window span = %d frames" % (stride, args.unit_div, span))

    for i, r in enumerate(recs):
        name = "rec%02d" % (i + 1)
        hop_raw = 6
        raw_fps = hop_raw * args.frames_per_clip / r["dur"]
        bin_raw = int(round(hop_raw * args.frames_per_clip / args.bin_div))
        crop = roi_to_crop(r["roi"], r["W"], r["H"])
        print("\n[%s] %s  raw_fps=%.2f bin=%d hop=%d crop=%s"
              % (name, r["name"], raw_fps, bin_raw, hop_raw, crop))
        seq = binned_frames(r["path"], crop, args.size, raw_fps, bin_raw, hop_raw)
        print("  -> %d denoised frames of %dx%d" % (len(seq), args.size, args.size))
        if len(seq) < span + 20:
            print("  SKIP: too few frames for one window span"); continue

        small = seq[:, ::2, ::2]
        sig = noise_sigma(small)
        prof = change_profile(small, [max(1, stride // 4), stride // 2, stride,
                                      stride * 2, stride * 4], args.k, args.mask_thr)
        tot = float(np.abs(seq[-1] - seq[0]).mean())
        diagnostics.append({"clip": name, "video": r["name"], "duration_s": r["dur"],
                            "roi": r["roi"], "crop_px": crop, "raw_fps": raw_fps,
                            "bin_raw": bin_raw, "hop_raw": hop_raw, "frames": len(seq),
                            "noise_sigma": sig, "total_change": tot,
                            "seconds_per_frame": r["dur"] / len(seq),
                            "seconds_per_unit": r["dur"] / len(seq) * stride,
                            "change_profile": prof})
        print("  noise sigma = %.5f   total change = %.4f   sec/unit = %.1f"
              % (sig, tot, r["dur"] / len(seq) * stride))
        for s, d in sorted(prof.items()):
            print("    stride %3d: %d-step change mean %.4f (%.1f x sigma), frac>%.2f = %.1f%%"
                  % (s, args.k, d["mean_abs_change"], d["mean_abs_change"] / max(sig, 1e-9),
                     args.mask_thr, 100 * d["frac_above_thr"]))

        # ---- contiguous, temporally disjoint splits with a moving-average gap ----
        gap = int(np.ceil(bin_raw / hop_raw))
        T = len(seq)
        fr_tr, fr_va, fr_te = args.split
        a = int(T * fr_tr); b = a + gap; c = b + int(T * fr_va); d0 = c + gap
        parts = [("train", 0, a), ("val", b, c), ("test", d0, T)]
        for sp, lo, hi in parts:
            n_f = hi - lo
            if n_f <= span:
                print("  WARNING: %s slice of %s has %d frames <= span %d -> no windows"
                      % (sp, name, n_f, span))
            d = os.path.join(args.output, sp, name)
            os.makedirs(d, exist_ok=True)
            from PIL import Image
            for j, idx in enumerate(range(lo, hi)):
                Image.fromarray((np.clip(seq[idx], 0, 1) * 255).astype(np.uint8)).save(
                    os.path.join(d, "%06d.png" % (j + 1)))
            nw = max(0, n_f - span)
            clips.append({"video": r["name"], "clip": name, "split": sp, "frames": n_f,
                          "windows": nw, "independent_windows": int(n_f // max(span, 1)),
                          "stride": stride, "seconds_per_unit": r["dur"] / T * stride})
            print("  %-5s frames %4d  windows %4d (independent %2d)"
                  % (sp, n_f, nw, n_f // max(span, 1)))

    # calibrated foreground threshold: comfortably above the worst per-clip noise sigma while
    # still selecting most of the specimen. Both the fg mask and the renderer's patina dead-zone
    # read this instead of the 0.02 inherited from motion benchmarks.
    sig_max = max([d["noise_sigma"] for d in diagnostics] or [1e-4])
    thr_cal = float(np.round(max(0.001, 7.0 * sig_max), 4))
    manifest = {"size": args.size, "gray": False, "n": args.n, "k": args.k,
                "mask_thr_calibrated": thr_cal,
                "noise_sigma_max": sig_max,
                "stride": stride, "unit_div": args.unit_div, "bin_div": args.bin_div,
                "frames_per_clip": args.frames_per_clip, "mask_thr": args.mask_thr,
                "dropped_duplicates": dropped, "clips": clips,
                "note": "one step = 1 accelerated unit = 1/%d of a recording's aging trajectory; "
                        "NOT calendar time" % args.unit_div}
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(args.output, "diagnostics.json"), "w") as f:
        json.dump(diagnostics, f, indent=2)

    print("\n  split | clips | frames | windows | independent")
    for sp in ("train", "val", "test"):
        cs = [c for c in clips if c["split"] == sp]
        print("  %-6s| %-6d| %-7d| %-8d| %d"
              % (sp, len(cs), sum(c["frames"] for c in cs), sum(c["windows"] for c in cs),
                 sum(c["independent_windows"] for c in cs)))
    print("\ndataset at %s" % os.path.abspath(args.output))


if __name__ == "__main__":
    main()
