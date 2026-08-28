"""
audit_new_dataset.py — leakage and size audit for a prepared dataset directory.

Section 6.1(a) of the benchmark paper documents a defect that cost an entire experimental run:
two files that were different exports of the same footage landed in different splits, so every
validation number was measured on training frames. The defect is invisible in aggregate metrics
and cheap to test for, so any new corpus should be tested before it is trained on.

This runs three checks:

  1. near-duplicate clips ACROSS splits, by mean absolute difference of sampled frames. Two
     clips whose frames agree to within roughly the foreground threshold are the same footage
     however they are named.
  2. specimen groups spanning splits, using the filename stem (M_264_1/2/3 -> M_264). Different
     takes of one physical specimen are not independent samples of "a new specimen".
  3. split sizes in frames and usable windows, since a test split too small to contain windows
     cannot support any claim at all.

  python audit_new_dataset.py --data new-dataset --n 5 --k 10
"""
import argparse, json, os, re, itertools
from collections import defaultdict

import numpy as np
from PIL import Image

IMG = (".png", ".jpg", ".jpeg")


def frames(root, split, clip, take=6):
    d = os.path.join(root, split, clip)
    fs = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG))
    if not fs:
        return None, 0
    idx = np.linspace(0, len(fs) - 1, min(take, len(fs))).astype(int)
    ims = [np.asarray(Image.open(os.path.join(d, fs[i])).convert("RGB"),
                      dtype=np.float32) / 255.0 for i in idx]
    return np.stack(ims), len(fs)


def stem(video):
    m = re.match(r"(.+?)[_-]?\d*\s*(?:-\s*Trim)?\.\w+$", video)
    base = re.sub(r"_\d+$", "", os.path.splitext(video)[0])
    return re.sub(r"\s*-\s*Trim$", "", base).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="new-dataset")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--dup-thr", type=float, default=0.005,
                    help="mean |diff| below this = same footage")
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.data, "manifest.json")))
    clips = man["clips"]
    split_of = {c["clip"]: c["split"] for c in clips}
    video_of = {c["clip"]: c["video"] for c in clips}

    print("=" * 68)
    print("SPLIT SIZES  (window needs n+k = %d frames)" % (args.n + args.k))
    bad_size = []
    for s in ("train", "val", "test"):
        cs = [c for c in clips if c["split"] == s]
        fr = sum(c["frames"] for c in cs)
        usable = sum(max(0, c["frames"] - (args.n + args.k) + 1) for c in cs)
        print("  %-6s clips=%-3d frames=%-6d usable windows at k=%d: %d"
              % (s, len(cs), fr, args.k, usable))
        if usable < 30:
            bad_size.append((s, usable))

    print("=" * 68)
    print("SPECIMEN GROUPS SPANNING SPLITS")
    g = defaultdict(set)
    for c in clips:
        g[stem(c["video"])].add(c["split"])
    span = {k: v for k, v in g.items() if len(v) > 1}
    if span:
        for k, v in sorted(span.items()):
            members = [(c["video"], c["split"]) for c in clips if stem(c["video"]) == k]
            print("  %-16s %s" % (k, sorted(v)))
            for vv, ss in sorted(members):
                print("      %-28s %s" % (vv, ss))
    else:
        print("  none")

    print("=" * 68)
    print("NEAR-DUPLICATE CLIPS ACROSS SPLITS (mean |diff| < %.3f)" % args.dup_thr)
    cache = {}
    for c in clips:
        a, n = frames(args.data, c["split"], c["clip"])
        if a is not None:
            cache[c["clip"]] = a
    hits = []
    keys = sorted(cache)
    for a, b in itertools.combinations(keys, 2):
        if split_of[a] == split_of[b]:
            continue
        A, B = cache[a], cache[b]
        m = min(len(A), len(B))
        d = float(np.abs(A[:m] - B[:m]).mean())
        if d < args.dup_thr:
            hits.append((d, a, b))
    for d, a, b in sorted(hits):
        print("  %.4f  %s (%s, %s)  <->  %s (%s, %s)"
              % (d, a, video_of[a], split_of[a], b, video_of[b], split_of[b]))
    if not hits:
        print("  none")

    print("=" * 68)
    verdict = []
    if span:
        verdict.append("%d specimen group(s) span splits" % len(span))
    if hits:
        verdict.append("%d near-duplicate clip pair(s) across splits" % len(hits))
    if bad_size:
        verdict.append("undersized split(s): %s" % ", ".join("%s=%d windows" % x for x in bad_size))
    print("VERDICT: " + ("; ".join(verdict) if verdict else "no leakage or size problems found"))


if __name__ == "__main__":
    main()
