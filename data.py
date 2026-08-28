"""Frame-window datasets over the folder layout written by prepare_data.py / prepare_data_v2.py.

Two things prepare_data_v2 needs that the original loader did not provide:

*  PER-CLIP STRIDE.  Recordings age at different rates, so one "accelerated unit" is a different
   number of stored frames in each clip.  The stride is read from manifest.json (global `stride`,
   optionally overridden per clip) instead of being a single command-line number.

*  RESIZE.  Frames are stored at 256px so the rendering pipeline has resolution to work with, but
   training runs at 128px.  The dataset resizes on load, so `--size` can no longer silently
   disagree with the data (the bug that crashed swinlstm/predformer/spectralnet).
"""
import json, os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


def augment_window(win, rng, hflip=True, photometric=0.06, shift=4, zoom=True):
    """win [L,C,H,W] in [0,1] — the SAME transform on every frame, so the temporal signal
    (which is the entire learning target here) is preserved."""
    if hflip and rng.random() < 0.5:
        win = torch.flip(win, dims=[3])
    if shift and rng.random() < 0.5:
        win = torch.roll(win, shifts=(int(rng.integers(-shift, shift + 1)),
                                      int(rng.integers(-shift, shift + 1))), dims=(2, 3))
    if photometric > 0 and rng.random() < 0.5:
        # gentle, window-consistent gain/bias: guards against illumination drift without
        # drowning the colour trajectory that the models are supposed to forecast
        win = (win * (1 + float(rng.uniform(-photometric, photometric)))
               + float(rng.uniform(-photometric / 3, photometric / 3))).clamp(0, 1)
    if zoom and rng.random() < 0.4:
        L, C, H, W = win.shape
        s = float(rng.uniform(0.85, 1.0)); ch, cw = int(H * s), int(W * s)
        t, l = int(rng.integers(0, H - ch + 1)), int(rng.integers(0, W - cw + 1))
        win = F.interpolate(win[:, :, t:t + ch, l:l + cw], size=(H, W),
                            mode="bilinear", align_corners=False)
    return win


class WindowDataset(Dataset):
    """Sliding (context, target) windows over dataset/<split>/<clip>/*.png."""

    def __init__(self, root, split, n, k, gray=False, stride=None, augment=None, hflip=True,
                 fraction=1.0, seed=0, size=None, photometric=0.06):
        self.n, self.k, self.gray, self.size = n, k, gray, size
        self.augment = (split == "train") if augment is None else augment
        self.hflip, self.seed, self.photometric = hflip, seed, photometric

        man_path = os.path.join(root, "manifest.json")
        self.manifest = None
        if os.path.exists(man_path):
            with open(man_path) as f:
                self.manifest = json.load(f)
        man_stride = (self.manifest or {}).get("stride")
        per_clip = {c["clip"]: c.get("stride") for c in (self.manifest or {}).get("clips", [])}

        d = os.path.join(root, split)
        if not os.path.isdir(d):
            raise RuntimeError("missing split folder: %s (run prepare_data_v2.py first)" % d)
        self.windows = []
        for clip in sorted(os.listdir(d)):
            cd = os.path.join(d, clip)
            if not os.path.isdir(cd):
                continue
            st = stride or per_clip.get(clip) or man_stride or 1
            fs = [os.path.join(cd, f) for f in sorted(os.listdir(cd))
                  if f.lower().endswith(IMG_EXT)]
            span = st * (n + k - 1)
            for s in range(0, len(fs) - span):
                self.windows.append((fs, s, st))
        if not self.windows:
            raise RuntimeError("no usable windows in %s" % d)
        self.strides = sorted(set(w[2] for w in self.windows))
        if fraction < 1.0:
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(self.windows))[: max(1, int(fraction * len(self.windows)))]
            self.windows = [self.windows[i] for i in sorted(idx)]

    def independent_windows(self):
        """Windows that share no frame with another — the honest sample count for a benchmark
        built from a handful of long recordings with heavily overlapping sliding windows."""
        by_clip = {}
        for fs, s, st in self.windows:
            by_clip.setdefault(id(fs), []).append((s, st))
        tot = 0
        for v in by_clip.values():
            st = v[0][1]
            tot += int(np.ceil(len(v) / max(1, st * (self.n + self.k - 1))))
        return tot

    def _load(self, p):
        from PIL import Image
        img = Image.open(p).convert("L" if self.gray else "RGB")
        if self.size and img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BILINEAR)
        a = np.asarray(img, np.float32) / 255.0
        a = a[None] if a.ndim == 2 else a.transpose(2, 0, 1)
        return torch.from_numpy(a)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        fs, s, st = self.windows[i]
        picks = [fs[s + j * st] for j in range(self.n + self.k)]
        win = torch.stack([self._load(p) for p in picks], 0)
        if self.augment:
            win = augment_window(win, np.random.default_rng(self.seed * 7919 + i),
                                 self.hflip, self.photometric)
        return win[: self.n].contiguous(), win[self.n:].contiguous()


class LongHorizonDataset(WindowDataset):
    """Same windows but with a long target: n context frames + K future frames (K >> k).
    Used for the k in {10,20,50} rollout experiment."""

    def __init__(self, root, split, n, K, **kw):
        super().__init__(root, split, n, K, **kw)
