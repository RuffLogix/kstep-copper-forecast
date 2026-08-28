"""
make_loro_dataset.py — build a leave-one-recording-out dataset for a single metal.

Why this exists. dataset_v2 splits each recording into contiguous time ranges, so every
recording appears in train, val AND test. That is the right design for measuring temporal
extrapolation, but it cannot answer "does this generalise to another image of the same metal":
the test frames come from the same specimen, camera and lighting as the training frames, a few
accelerated units later.

This script instead holds out an ENTIRE recording:

    train : the source recording's train range
    val   : the source recording's val range      <- checkpoint selection stays inside the
                                                     source recording, so the held-out
                                                     recording is never used for selection
    test  : the held-out recording, ALL frames    <- a different specimen of the same metal

Frames are symlinked, not copied, so the new dataset costs nothing on disk.

  python make_loro_dataset.py --src dataset_v2 --train-clip rec02 --test-clip rec03 \
      --out dataset_cu_rec02to03
"""
import argparse, json, os


def link_split(src_root, out_root, split_out, clip, src_splits):
    """Symlink every frame of `clip` from the given source splits into out/<split_out>/<clip>."""
    dst = os.path.join(out_root, split_out, clip)
    os.makedirs(dst, exist_ok=True)
    n = 0
    for sp in src_splits:
        d = os.path.join(src_root, sp, clip)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            # keep global frame order across concatenated ranges
            link = os.path.join(dst, "%06d.png" % n)
            if not os.path.exists(link):
                os.symlink(os.path.abspath(os.path.join(d, f)), link)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset_v2")
    ap.add_argument("--train-clip", required=True)
    ap.add_argument("--test-clip", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.src, "manifest.json")))
    by = {}
    for c in man["clips"]:
        by.setdefault(c["clip"], {})[c["split"]] = c

    if args.train_clip not in by or args.test_clip not in by:
        raise SystemExit("unknown clip; have %s" % sorted(by))

    os.makedirs(args.out, exist_ok=True)
    n_tr = link_split(args.src, args.out, "train", args.train_clip, ["train"])
    n_va = link_split(args.src, args.out, "val", args.train_clip, ["val"])
    # the held-out recording contributes every frame it has, and only to test
    n_te = link_split(args.src, args.out, "test", args.test_clip, ["train", "val", "test"])

    src_meta = by[args.train_clip]["train"]
    te_meta = by[args.test_clip]["train"]
    out_man = {k: man[k] for k in ("size", "gray", "n", "k", "stride", "unit_div", "bin_div",
                                   "frames_per_clip", "mask_thr") if k in man}
    out_man["clips"] = [
        {"video": src_meta["video"], "clip": args.train_clip, "split": "train",
         "frames": n_tr, "stride": src_meta["stride"],
         "seconds_per_unit": src_meta["seconds_per_unit"]},
        {"video": src_meta["video"], "clip": args.train_clip, "split": "val",
         "frames": n_va, "stride": src_meta["stride"],
         "seconds_per_unit": src_meta["seconds_per_unit"]},
        {"video": te_meta["video"], "clip": args.test_clip, "split": "test",
         "frames": n_te, "stride": te_meta["stride"],
         "seconds_per_unit": te_meta["seconds_per_unit"]},
    ]
    out_man["note"] = (
        "Leave-one-recording-out. train/val come from %s (%s); test is the WHOLE of %s (%s), "
        "a different specimen of the same metal, never seen in training or checkpoint "
        "selection. Test therefore measures generalisation across images, not temporal "
        "extrapolation within one recording."
        % (args.train_clip, src_meta["video"], args.test_clip, te_meta["video"]))
    json.dump(out_man, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)

    print("%s: train %d (%s), val %d (%s), test %d (%s)"
          % (args.out, n_tr, args.train_clip, n_va, args.train_clip, n_te, args.test_clip))
    print("  " + out_man["note"])


if __name__ == "__main__":
    main()
