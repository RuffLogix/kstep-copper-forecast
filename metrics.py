"""
metrics.py — the single evaluation module for the k-step patina-forecasting pipeline.

Imported by train.py (per-epoch / final validation) and by collect_results.py (paper tables).
Everything here works on CPU, float32, tensors in [0, 1], shape [B, k, C, H, W].

What is measured, and why
-------------------------
Fixed camera, static geometry, one-way chemical ageing.  The background does not move, so plain
full-frame MSE/PSNR/SSIM are dominated by pixels that never change and every model looks good.
Three families of numbers therefore appear side by side:

  1. fidelity            mse, psnr, ssim, mse_fg, lpips, flip
  2. the same for the    *_persist  keys  (persistence = copy the last context frame, x_hat = x_t).
     persistence baseline  A model that does not beat these has not learned ageing at all.
  3. temporal behaviour  tlpips / twarp  (flicker of the PREDICTED sequence) reported next to
                         tlpips_gt / twarp_gt (flicker of the REAL sequence).  Distance from the
                         ground-truth value is the quantity of interest in both directions:
                         >> gt means the model hallucinates flicker, << gt means it froze.

Public API (contract — do not rename):
    MetricBank(device, use_lpips, channels) with .reset() / .update() / .compute()
    ssim(a, b, win=None, channels=3, device='cpu') -> scalar tensor
    flip(a, b) -> tensor [B]
    monotonicity_violation(seq) -> dict

Run  `python metrics.py`  for the self-test.
"""
from typing import Dict, Tuple

import math

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "MetricBank", "ssim", "flip", "monotonicity_violation",
    "gaussian_window", "flip_pixels_per_degree",
    "FG_THRESH", "SSIM_WIN_SIZE", "SSIM_SIGMA", "SSIM_C1", "SSIM_C2",
]

# --------------------------------------------------------------------------------------------
# project-wide conventions
# --------------------------------------------------------------------------------------------
# "foreground" = the pixels that actually change between the last context frame and the target.
# Same threshold as train.py's evaluate(); keep the two in sync or the tables stop comparing.
FG_THRESH = 0.02

# SSIM — identical to the gaussian-window SSIM in train.py (11x11, sigma 1.5, Wang et al. 2004).
SSIM_WIN_SIZE = 11
SSIM_SIGMA = 1.5
SSIM_C1 = 0.01 ** 2
SSIM_C2 = 0.03 ** 2


# --------------------------------------------------------------------------------------------
# SSIM  (numerically identical to train.py)
# --------------------------------------------------------------------------------------------
_WIN_CACHE = {}  # type: Dict[Tuple, torch.Tensor]


def gaussian_window(ch=3, ks=SSIM_WIN_SIZE, sigma=SSIM_SIGMA, device="cpu", dtype=torch.float32):
    """Separable-gaussian SSIM window, [ch, 1, ks, ks], normalised to sum 1 per channel.

    Byte-for-byte the same construction as train.py's gaussian_window(); cached because the
    trainer calls ssim() once per horizon per batch.
    """
    key = (ch, ks, float(sigma), str(device), dtype)
    win = _WIN_CACHE.get(key)
    if win is None:
        x = torch.arange(ks, dtype=dtype, device=device) - ks // 2
        g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
        g = (g / g.sum()).unsqueeze(1)
        win = (g @ g.t()).expand(ch, 1, ks, ks).contiguous()
        _WIN_CACHE[key] = win
    return win


def ssim(a, b, win=None, channels=3, device="cpu"):
    """Mean SSIM of two batches [B, C, H, W] in [0, 1] -> scalar tensor.

    Identical maths to train.py: 11x11 gaussian window (sigma 1.5), zero padding, C1 = 0.01^2,
    C2 = 0.03^2, mean over batch / channels / pixels (so it is a *global* mean, not a per-image
    mean averaged afterwards).

    `channels` and `device` exist for API compatibility and are used only to build the default
    window; when they disagree with the input tensor the input wins, so a caller can never
    trigger a device/shape mismatch by passing stale defaults.
    """
    C = a.shape[1]
    if win is None:
        win = gaussian_window(C, SSIM_WIN_SIZE, SSIM_SIGMA, a.device, a.dtype)
    if win.device != a.device or win.dtype != a.dtype:
        win = win.to(device=a.device, dtype=a.dtype)
    pad = win.shape[-1] // 2
    mu_a = F.conv2d(a, win, padding=pad, groups=C)
    mu_b = F.conv2d(b, win, padding=pad, groups=C)
    va = F.conv2d(a * a, win, padding=pad, groups=C) - mu_a ** 2
    vb = F.conv2d(b * b, win, padding=pad, groups=C) - mu_b ** 2
    vab = F.conv2d(a * b, win, padding=pad, groups=C) - mu_a * mu_b
    c1, c2 = SSIM_C1, SSIM_C2
    return (((2 * mu_a * mu_b + c1) * (2 * vab + c2)) /
            ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))).mean()


# --------------------------------------------------------------------------------------------
# ꟻLIP  —  "FLIP: A Difference Evaluator for Alternating Images",
#          Andersson, Nilsson, Akenine-Moller, Oskarsson, Kim, Fairchild,
#          Proc. ACM Comput. Graph. Interact. Tech. (HPG) 3(2), 2020.
#
# This is the LDR variant.  Every constant below is the value published with the paper / its
# reference implementation; none of them are invented here.  Pipeline:
#
#     sRGB -> linear RGB -> XYZ -> YCxCz          (opponent space, linear Lab)
#     spatial CSF filtering (sum-of-gaussians, per opponent channel)
#     -> clamp to displayable linear RGB -> CIELab -> Hunt adjustment
#     colour term   dE_c = redistribute( HyAB(ref, test)^qc )
#     feature term  dE_f = ( |edge/point response difference| / sqrt(2) )^qf
#     FLIP          = dE_c ^ (1 - dE_f)
# --------------------------------------------------------------------------------------------

# Viewing setup fixed by this project's task statement (paper Sec. 3: ppd = d * (r_x / w) * pi/180).
FLIP_MONITOR_DISTANCE_M = 0.7      # observer distance, metres
FLIP_MONITOR_WIDTH_M = 0.3         # physical monitor width, metres
FLIP_MONITOR_RESOLUTION_X = 1920   # horizontal resolution, pixels


def flip_pixels_per_degree(distance_m=FLIP_MONITOR_DISTANCE_M,
                           width_m=FLIP_MONITOR_WIDTH_M,
                           resolution_x=FLIP_MONITOR_RESOLUTION_X):
    """Pixels per degree of visual angle (paper eq. 'ppd = d * (r_x / w) * pi / 180')."""
    return distance_m * (resolution_x / width_m) * (math.pi / 180.0)


FLIP_PPD = flip_pixels_per_degree()   # 78.19 px/deg for 0.7 m / 0.3 m / 1920 px

# Contrast sensitivity functions, paper eq. (2)-(3): S(nu) = a1*sqrt(pi/b1)*exp(-pi^2 nu^2 / b1)
#                                                          + a2*sqrt(pi/b2)*exp(-pi^2 nu^2 / b2)
# (a1, b1, a2, b2) per opponent channel.  Achromatic and red-green are single gaussians
# (a2 = 0; b2 = 1e-5 is the reference implementation's placeholder, it contributes nothing).
FLIP_CSF_PARAMS = {
    "A":  (1.0, 0.0047, 0.0, 1e-5),    # achromatic
    "RG": (1.0, 0.0053, 0.0, 1e-5),    # red-green
    "BY": (34.1, 0.04, 13.5, 0.025),   # blue-yellow
}

FLIP_QC = 0.7        # colour-difference exponent   (paper Sec. 3.1)
FLIP_QF = 0.5        # feature-difference exponent  (paper Sec. 3.2)
FLIP_PC = 0.4        # error-redistribution knee    (paper Sec. 3.1: 40 % of cmax ...)
FLIP_PT = 0.95       # ... is mapped to 95 % of the output range
FLIP_FEATURE_WIDTH = 0.082   # deg; peak-to-trough width of the human edge/point detector

# D65 white point used by the reference implementation (and its exact reciprocal).
FLIP_D65 = (0.950428545, 1.000000000, 1.088900371)
FLIP_D65_INV = (1.052156925, 1.000000000, 0.918357670)

# linear sRGB -> CIE XYZ (D65).  Exact rationals from the FLIP reference implementation.
FLIP_LINRGB2XYZ = (
    (10135552.0 / 24577794.0, 8788810.0 / 24577794.0, 4435075.0 / 24577794.0),
    (2613072.0 / 12288897.0, 8788810.0 / 12288897.0, 887015.0 / 12288897.0),
    (1425312.0 / 73733382.0, 8788810.0 / 73733382.0, 70074185.0 / 73733382.0),
)

_FLIP_CACHE = {}  # type: Dict[Tuple, torch.Tensor]


def _mat(device, dtype, inverse=False):
    key = ("mat", str(device), dtype, inverse)
    m = _FLIP_CACHE.get(key)
    if m is None:
        m = torch.tensor(FLIP_LINRGB2XYZ, device=device, dtype=torch.float64)
        if inverse:
            m = torch.inverse(m)
        m = m.to(dtype)
        _FLIP_CACHE[key] = m
    return m


def _chan(vals, device, dtype):
    return torch.tensor(vals, device=device, dtype=dtype).view(1, 3, 1, 1)


def _srgb2linrgb(x):
    return torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)


def _linrgb2xyz(x):
    return torch.einsum("ij,bjhw->bihw", _mat(x.device, x.dtype, False), x)


def _xyz2linrgb(x):
    return torch.einsum("ij,bjhw->bihw", _mat(x.device, x.dtype, True), x)


def _xyz2ycxcz(x):
    x = x * _chan(FLIP_D65_INV, x.device, x.dtype)
    y = 116.0 * x[:, 1:2] - 16.0
    cx = 500.0 * (x[:, 0:1] - x[:, 1:2])
    cz = 200.0 * (x[:, 1:2] - x[:, 2:3])
    return torch.cat((y, cx, cz), 1)


def _ycxcz2xyz(x):
    y = (x[:, 0:1] + 16.0) / 116.0
    cx = x[:, 1:2] / 500.0
    cz = x[:, 2:3] / 200.0
    out = torch.cat((y + cx, y, y - cz), 1)
    return out * _chan(FLIP_D65, x.device, x.dtype)


def _xyz2lab(x):
    x = x * _chan(FLIP_D65_INV, x.device, x.dtype)
    delta = 6.0 / 29.0
    d3 = delta ** 3
    x = torch.where(x > d3, x.clamp_min(0.0) ** (1.0 / 3.0), x / (3 * delta * delta) + 4.0 / 29.0)
    L = 116.0 * x[:, 1:2] - 16.0
    a = 500.0 * (x[:, 0:1] - x[:, 1:2])
    b = 200.0 * (x[:, 1:2] - x[:, 2:3])
    return torch.cat((L, a, b), 1)


def _hunt(lab):
    """Hunt adjustment: chroma is scaled by lightness (paper Sec. 3.1)."""
    return torch.cat((lab[:, 0:1], 0.01 * lab[:, 0:1] * lab[:, 1:3]), 1)


def _hyab(ref, test):
    """HyAB colour distance: |dL| + ||(da, db)||_2  (Abasi et al., used by FLIP)."""
    d = ref - test
    return d[:, 0].abs() + torch.sqrt(d[:, 1] ** 2 + d[:, 2] ** 2)


def _flip_radius(ppd):
    """Half-width of the CSF kernel: 3 standard deviations of the widest gaussian, in pixels.
    Same rule as the reference implementation, so all three channel kernels share a size."""
    max_b = max(max(p[1], p[3]) for p in FLIP_CSF_PARAMS.values())
    return int(math.ceil(3.0 * math.sqrt(max_b / (2.0 * math.pi ** 2)) * ppd))


def flip_csf_kernels_2d(ppd=None, device="cpu", dtype=torch.float32):
    """The paper's spatial CSF kernels in literal 2-D form: [3, 1, K, K] for (A, RG, BY),
    each normalised to sum 1.

    This is the readable reference — a reader can check it line by line against eq. (2)-(3) of
    Andersson et al. 2020.  The runtime path (_csf_filter) is an exact separable factorisation
    of these very kernels (each gaussian term is a product of a row and a column gaussian); the
    self-test asserts the two agree to float precision.
    """
    ppd = FLIP_PPD if ppd is None else ppd
    r = _flip_radius(ppd)
    dx = 1.0 / ppd
    ax = torch.arange(-r, r + 1, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    z = (xx * dx) ** 2 + (yy * dx) ** 2            # squared distance from centre, in degrees^2
    ks = []
    for name in ("A", "RG", "BY"):
        a1, b1, a2, b2 = FLIP_CSF_PARAMS[name]
        g = (a1 * math.sqrt(math.pi / b1) * torch.exp(-(math.pi ** 2) * z / b1) +
             a2 * math.sqrt(math.pi / b2) * torch.exp(-(math.pi ** 2) * z / b2))
        ks.append(g / g.sum())
    return torch.stack(ks, 0).unsqueeze(1).contiguous()


def _flip_csf_separable(ppd, device, dtype):
    """Separable form of flip_csf_kernels_2d(): a list of (row_kernel [3,1,1,K], weight [1,3,1,1]),
    one entry per gaussian term, such that summing weight * (row (x) col) convolutions reproduces
    the normalised 2-D kernels exactly."""
    key = ("csf_sep", round(float(ppd), 6), str(device), dtype)
    got = _FLIP_CACHE.get(key)
    if got is not None:
        return got
    r = _flip_radius(ppd)
    dx = 1.0 / ppd
    ax = torch.arange(-r, r + 1, device=device, dtype=dtype) * dx
    rows, coefs, norms = [], [], []
    for name in ("A", "RG", "BY"):
        a1, b1, a2, b2 = FLIP_CSF_PARAMS[name]
        u = [torch.exp(-(math.pi ** 2) * ax ** 2 / b) for b in (b1, b2)]
        c = [a1 * math.sqrt(math.pi / b1), a2 * math.sqrt(math.pi / b2)]
        rows.append(u)
        coefs.append(c)
        # sum of the full 2-D kernel = sum_i c_i * (sum_x u_i(x))^2
        norms.append(float(sum(c[i] * float(u[i].sum()) ** 2 for i in (0, 1))))
    out = []
    for i in (0, 1):
        row = torch.stack([rows[ch][i] for ch in range(3)], 0).view(3, 1, 1, -1).contiguous()
        w = torch.tensor([coefs[ch][i] / norms[ch] for ch in range(3)],
                         device=device, dtype=dtype).view(1, 3, 1, 1)
        out.append((row, w))
    _FLIP_CACHE[key] = out
    return out


def flip_feature_kernels_2d(ppd=None, device="cpu", dtype=torch.float32):
    """The paper's feature detectors in literal 2-D form: (edge, point), [1, 1, K, K] each.

    Gaussian first derivative and gaussian laplacian in x, with positive weights summing to +1
    and negative weights to -1 (paper Sec. 3.2).  The y-detector is the transpose.  As with the
    CSF kernels this is the readable reference; the runtime path uses the separable form.
    """
    ppd = FLIP_PPD if ppd is None else ppd
    sd = 0.5 * FLIP_FEATURE_WIDTH * ppd
    r = int(math.ceil(3.0 * sd))
    ax = torch.arange(-r, r + 1, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    g = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sd * sd))
    out = []
    for kind in ("edge", "point"):
        gx = (-xx * g) if kind == "edge" else ((xx ** 2 / (sd * sd) - 1.0) * g)
        neg = -gx[gx < 0].sum()
        pos = gx[gx > 0].sum()
        gx = torch.where(gx < 0, gx / neg.clamp_min(1e-12), gx / pos.clamp_min(1e-12))
        out.append(gx.view(1, 1, 2 * r + 1, 2 * r + 1).contiguous())
    return out[0], out[1]


def _flip_feature_separable(ppd, device, dtype):
    """Separable form of flip_feature_kernels_2d(): for each of (edge, point) a pair
    (u [1,1,1,K], v [1,1,1,K]) with kernel_2d(x, y) = u(x) * v(y).

    Valid because the sign of the 2-D kernel depends on x only (v > 0 everywhere), so the
    paper's sign-dependent normalisation folds into u.
    """
    key = ("feat_sep", round(float(ppd), 6), str(device), dtype)
    got = _FLIP_CACHE.get(key)
    if got is not None:
        return got
    sd = 0.5 * FLIP_FEATURE_WIDTH * ppd
    r = int(math.ceil(3.0 * sd))
    ax = torch.arange(-r, r + 1, device=device, dtype=dtype)
    v = torch.exp(-(ax ** 2) / (2.0 * sd * sd))
    vsum = float(v.sum())
    out = []
    for kind in ("edge", "point"):
        u = (-ax * v) if kind == "edge" else ((ax ** 2 / (sd * sd) - 1.0) * v)
        neg = float(-u[u < 0].sum()) * vsum          # = -sum of negative 2-D weights
        pos = float(u[u > 0].sum()) * vsum           # =  sum of positive 2-D weights
        u = torch.where(u < 0, u / max(neg, 1e-12), u / max(pos, 1e-12))
        out.append((u.view(1, 1, 1, -1).contiguous(), v.view(1, 1, 1, -1).contiguous()))
    _FLIP_CACHE[key] = out
    return out


def _conv_replicate(x, w, groups=1):
    """conv2d with 'nearest'/replicate boundary handling, matching the reference implementation.

    The CSF kernels are symmetric, so correlation (torch) == convolution (scipy).  The feature
    kernels are anti-symmetric in x, so torch's correlation flips their sign — irrelevant,
    because only the L2 norm of the (x, y) response pair is ever used.
    """
    pad = w.shape[-1] // 2
    return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), w, groups=groups)


def _conv_sep_replicate(x, row, col, groups=1):
    """Separable convolution with replicate padding: `row` is applied along x, `col` along y.

    Replicate padding commutes with a separable convolution (padding a row with its own edge
    value and then filtering gives the same thing as filtering and then replicating), so this
    is bit-comparable with _conv_replicate on the equivalent 2-D kernel.
    """
    pr = row.shape[-1] // 2
    x = F.conv2d(F.pad(x, (pr, pr, 0, 0), mode="replicate"), row, groups=groups)
    pc = col.shape[-1] // 2
    colw = col.reshape(col.shape[0], col.shape[1], col.shape[-1], 1)
    return F.conv2d(F.pad(x, (0, 0, pc, pc), mode="replicate"), colw, groups=groups)


def _csf_filter(img, ppd):
    """Apply the per-channel spatial CSF to a YCxCz image [B, 3, H, W]."""
    out = None
    for row, w in _flip_csf_separable(ppd, img.device, img.dtype):
        t = w * _conv_sep_replicate(img, row, row, groups=3)
        out = t if out is None else out + t
    return out


def _flip_cmax(device, dtype):
    """Normalisation constant: HyAB distance between the most distant displayable colours
    (fully saturated green and blue), raised to qc.  Paper Sec. 3.1."""
    key = ("cmax", str(device), dtype)
    c = _FLIP_CACHE.get(key)
    if c is None:
        gb = torch.tensor([[[[0.0]], [[1.0]], [[0.0]]],
                           [[[0.0]], [[0.0]], [[1.0]]]], device=device, dtype=dtype)
        lab = _hunt(_xyz2lab(_linrgb2xyz(gb)))
        c = float(_hyab(lab[0:1], lab[1:2]).item()) ** FLIP_QC
        _FLIP_CACHE[key] = c
    return c


def flip(a, b, pixels_per_degree=None):
    """LDR ꟻLIP perceptual difference (Andersson et al. 2020) -> tensor [B].

    a, b: [B, C, H, W] sRGB in [0, 1] (C = 1 is replicated to 3).  Inputs are clamped to [0, 1]
    because ꟻLIP is defined on displayable LDR colours.  Returned value is the MEAN of the
    per-pixel ꟻLIP error map for each image, in [0, 1]; 0 = indistinguishable, 1 = maximally
    different.  (The paper also reports the weighted median of the map; the mean is used here
    because it is the value the per-horizon tables average.)

    Requires H, W > the CSF kernel radius (12 px at the default 0.7 m / 1920 px viewing setup),
    which every image in this project satisfies by a wide margin.
    """
    ppd = FLIP_PPD if pixels_per_degree is None else float(pixels_per_degree)
    r = _flip_radius(ppd)
    if min(a.shape[-2], a.shape[-1]) <= r:
        raise ValueError("ꟻLIP needs images larger than the CSF kernel radius (%d px at %.1f "
                         "pixels/degree); got %dx%d" % (r, ppd, a.shape[-2], a.shape[-1]))
    a = _to_three_channels(a).clamp(0.0, 1.0).float()
    b = _to_three_channels(b).clamp(0.0, 1.0).float()
    dev, dt = a.device, a.dtype

    ref = _xyz2ycxcz(_linrgb2xyz(_srgb2linrgb(a)))
    tst = _xyz2ycxcz(_linrgb2xyz(_srgb2linrgb(b)))

    # ---- colour pipeline ----  (ref and test filtered together, one conv per term)
    n = ref.shape[0]
    filt = _csf_filter(torch.cat((ref, tst), 0), ppd)
    pre = _hunt(_xyz2lab(_linrgb2xyz(_xyz2linrgb(_ycxcz2xyz(filt)).clamp(0.0, 1.0))))
    p_ref, p_tst = pre[:n], pre[n:]

    de = _hyab(p_ref, p_tst) ** FLIP_QC                       # [B, H, W]
    cmax = _flip_cmax(dev, dt)
    knee = FLIP_PC * cmax
    de_c = torch.where(de < knee,
                       (FLIP_PT / knee) * de,
                       FLIP_PT + ((de - knee) / (cmax - knee)) * (1.0 - FLIP_PT))

    # ---- feature pipeline (on the *unfiltered* normalised achromatic channel) ----
    y_both = (torch.cat((ref[:, 0:1], tst[:, 0:1]), 0) + 16.0) / 116.0
    resp = []
    for u, v in _flip_feature_separable(ppd, dev, dt):
        fx = _conv_sep_replicate(y_both, u, v)        # response to the x-detector
        fy = _conv_sep_replicate(y_both, v, u)        # ... and to its transpose
        mag = torch.sqrt(fx ** 2 + fy ** 2)[:, 0]     # [2B, H, W]
        resp.append((mag[:n] - mag[n:]).abs())
    de_f = torch.max(resp[0], resp[1]).clamp_min(0.0)
    # the 1/sqrt(2) is what keeps the feature difference inside [0, 1]; the clamp is therefore a
    # no-op for valid LDR input and is kept only so the exponent below can never go negative
    de_f = (((1.0 / math.sqrt(2.0)) * de_f) ** FLIP_QF).clamp(0.0, 1.0)

    err = de_c ** (1.0 - de_f)                                 # [B, H, W]
    return err.flatten(1).mean(1)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def _to_three_channels(x):
    """[B, C, H, W] -> [B, 3, H, W]; grayscale is replicated (LPIPS and ꟻLIP are RGB metrics)."""
    if x.shape[1] == 3:
        return x
    if x.shape[1] == 1:
        return x.expand(-1, 3, -1, -1)
    raise ValueError("expected 1 or 3 channels, got %d" % x.shape[1])


def _fg_mask(target_frame, last_ctx, thr=FG_THRESH):
    """[B, 1, H, W] float mask of pixels the ground truth actually changed (project definition)."""
    return ((target_frame - last_ctx).abs().mean(1, keepdim=True) > thr).float()


def _masked_mse(x, y, mask):
    """Scalar: mean squared error over the masked pixels only, averaged over channels.
    Aggregated over the whole batch (same convention as train.py's fg-MSE)."""
    denom = mask.sum().clamp_min(1.0) * x.shape[1]
    return float((((x - y) ** 2) * mask).sum().item() / denom.item())


def _psnr(x, y):
    """Per-image PSNR (dB) averaged over the batch.

    NOTE: this differs slightly from train.py's legacy evaluate(), which takes 10*log10(1/MSE)
    of the *batch* MSE.  Per-image-then-average is the convention used in the video-prediction
    literature and is what the paper reports.
    """
    mse = ((x - y) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return float((10.0 * torch.log10(1.0 / mse)).mean().item())


# --------------------------------------------------------------------------------------------
# MetricBank
# --------------------------------------------------------------------------------------------
_FIDELITY = ("mse", "psnr", "ssim", "mse_fg", "lpips", "flip")
_TEMPORAL = ("tlpips", "twarp", "tlpips_gt", "twarp_gt")
_ALL_KEYS = tuple(list(_FIDELITY) + [m + "_persist" for m in _FIDELITY] + list(_TEMPORAL))


class MetricBank:
    """Streaming accumulator for every number the paper reports, per forecast horizon.

    Usage:
        bank = MetricBank(device='cpu', use_lpips=True, channels=3)
        for ctx, tgt in loader:
            bank.update(model(ctx, k), tgt, ctx[:, -1])
        M = bank.compute()          # dict of str -> np.ndarray shape [k]

    Every metric is accumulated per horizon j = 0 .. k-1 and weighted by batch size, so batches
    of unequal size average correctly.  Nothing here raises: if LPIPS cannot be constructed the
    lpips/tlpips keys come back as nan and the trainer keeps going.
    """

    def __init__(self, device="cpu", use_lpips=True, channels=3):
        self.device = torch.device(device)
        self.channels = int(channels)
        self.use_lpips = bool(use_lpips)
        self.lpips_ok = bool(use_lpips)   # flipped to False if construction fails
        self.fg_thresh = FG_THRESH
        self._lpips_net = None
        self._lpips_warned = False
        self.reset()

    # ---------------- lpips ----------------
    def _get_lpips(self):
        """Lazily build lpips.LPIPS(net='alex').  Returns None (and disables itself) on failure."""
        if not self.lpips_ok:
            return None
        if self._lpips_net is None:
            try:
                import warnings
                import lpips as _lpips_mod
                with warnings.catch_warnings():          # torchvision deprecation noise
                    warnings.simplefilter("ignore")
                    net = _lpips_mod.LPIPS(net="alex", verbose=False)
                net.eval().to(self.device)
                for p in net.parameters():
                    p.requires_grad_(False)
                self._lpips_net = net
            except Exception as e:                                   # noqa: BLE001 - never crash
                self.lpips_ok = False
                if not self._lpips_warned:
                    self._lpips_warned = True
                    print("[metrics] LPIPS unavailable (%s: %s) -> lpips/tlpips will be nan"
                          % (type(e).__name__, e))
                return None
        return self._lpips_net

    def lpips(self, a, b):
        """LPIPS(alex) between two batches [B, C, H, W] in [0, 1] -> tensor [B].

        Inputs are clamped to [0, 1] and rescaled to [-1, 1] as the network expects; grayscale
        is replicated to 3 channels.  Returns a tensor of float('nan') if LPIPS is unavailable.
        """
        n = a.shape[0]
        net = self._get_lpips()
        if net is None:
            return torch.full((n,), float("nan"))
        a3 = _to_three_channels(a.clamp(0.0, 1.0)).to(self.device)
        b3 = _to_three_channels(b.clamp(0.0, 1.0)).to(self.device)
        with torch.no_grad():
            d = net(a3 * 2.0 - 1.0, b3 * 2.0 - 1.0)
        return d.reshape(n).detach().cpu()

    # ---------------- accumulation ----------------
    def reset(self):
        """Forget every accumulated batch."""
        self._k = None
        self._acc = None
        self._n = 0.0        # total number of samples (sum of batch sizes)

    def _alloc(self, k):
        self._k = int(k)
        self._acc = dict((key, np.zeros(int(k), dtype=np.float64)) for key in _ALL_KEYS)

    @torch.no_grad()
    def update(self, preds, target, last_ctx):
        """Accumulate one batch.

        preds, target : [B, k, C, H, W] float in [0, 1]
        last_ctx      : [B, C, H, W]  — the final context frame x_t, i.e. the persistence
                        prediction and the reference for the foreground mask.

        Metrics are computed per horizon j and weighted by B.  preds are NOT clamped for
        mse/psnr/ssim (so an out-of-range model is penalised honestly); they are clamped inside
        the LPIPS and ꟻLIP wrappers, which are only defined on displayable values.
        """
        if preds.dim() != 5 or target.dim() != 5:
            raise ValueError("preds/target must be [B,k,C,H,W], got %s / %s"
                             % (tuple(preds.shape), tuple(target.shape)))
        preds = preds.detach().to(self.device).float()
        target = target.detach().to(self.device).float()
        last_ctx = last_ctx.detach().to(self.device).float()
        B, k = preds.shape[0], preds.shape[1]
        if self._acc is None:
            self._alloc(k)
        elif k != self._k:
            raise ValueError("horizon changed between updates (%d -> %d); call reset()"
                             % (self._k, k))
        acc = self._acc
        w = float(B)

        for j in range(k):
            p, g = preds[:, j], target[:, j]
            mask = _fg_mask(g, last_ctx, self.fg_thresh)
            for name, pred in (("", p), ("_persist", last_ctx)):
                acc["mse" + name][j] += w * float(F.mse_loss(pred, g).item())
                acc["psnr" + name][j] += w * _psnr(pred, g)
                acc["ssim" + name][j] += w * float(ssim(pred, g).item())
                acc["mse_fg" + name][j] += w * _masked_mse(pred, g, mask)
                acc["lpips" + name][j] += w * float(self.lpips(pred, g).mean().item())
                acc["flip" + name][j] += w * float(flip(pred, g).mean().item())

        # ---- temporal terms, defined on consecutive frames j -> j+1 (see compute() docstring)
        for j in range(k - 1):
            mask = _fg_mask(target[:, j + 1], last_ctx, self.fg_thresh)
            acc["tlpips"][j] += w * float(self.lpips(preds[:, j], preds[:, j + 1]).mean().item())
            acc["tlpips_gt"][j] += w * float(self.lpips(target[:, j], target[:, j + 1]).mean().item())
            acc["twarp"][j] += w * _masked_mse(preds[:, j + 1], preds[:, j], mask)
            acc["twarp_gt"][j] += w * _masked_mse(target[:, j + 1], target[:, j], mask)

        self._n += w

    # ---------------- readout ----------------
    def compute(self):
        """Return every accumulated metric as a dict of str -> np.ndarray of shape [k].

        Fidelity, per horizon j (t+j+1), against the ground-truth frame:
          'mse'      full-frame mean squared error
          'psnr'     per-image PSNR in dB (averaged over images), data range 1.0
          'ssim'     gaussian-window SSIM, identical to train.py
          'mse_fg'   MSE restricted to the foreground mask
                     M_j = [ mean_c |y_j - x_t| > 0.02 ], i.e. the pixels that actually age
          'lpips'    LPIPS(AlexNet), inputs mapped to [-1, 1]; nan if LPIPS is unavailable
          'flip'     mean of the LDR ꟻLIP error map (Andersson et al. 2020)

        The same six keys with the suffix '_persist' hold the copy-last-frame baseline, i.e.
        the identical metric computed with x_hat_{t+j} = x_t.  Any model that does not beat
        these has not learned anything about ageing.

        Temporal terms (length k-1, padded to length k with nan in the last slot):

          'twarp'    temporal warping error.  No optical flow is estimated: the camera is fixed
                     and the geometry static, so the only legitimate frame-to-frame change is
                     appearance.  Exactly:

                         twarp[j] = ( SUM_p M_{j+1}(p) * mean_c ( x_{j+1}(p,c) - x_j(p,c) )^2 )
                                    / ( SUM_p M_{j+1}(p) ),     j = 0 .. k-2

                     where x is the evaluated sequence (the prediction), p ranges over pixels,
                     c over colour channels, and

                         M_{j+1}(p) = 1 if mean_c |y_{j+1}(p,c) - x_t(p,c)| > 0.02, else 0

                     is the ground-truth foreground mask of horizon j+1 (y = ground truth,
                     x_t = last context frame).  It is a pure magnitude of frame-to-frame change
                     over the region that really ages; on its own it does not separate genuine
                     ageing from flicker, which is why 'twarp_gt' below is always reported with
                     it.  |twarp - twarp_gt| is the flicker error.

          'tlpips'   temporal LPIPS: LPIPS(x_j, x_{j+1}) between consecutive PREDICTED frames,
                     averaged over the batch, j = 0 .. k-2.  Perceptual counterpart of twarp.

          'twarp_gt', 'tlpips_gt'
                     the same two quantities computed on the ground-truth sequence with the
                     identical mask, so model flicker can be reported as a distance from real
                     flicker rather than as an absolute number.

        Also present (scalar, not an array): 'n' = number of samples accumulated.
        If no batch was ever seen, all arrays are nan of length 1.
        """
        if self._acc is None or self._n <= 0:
            out = dict((key, np.full(1, np.nan)) for key in _ALL_KEYS)
            out["n"] = 0.0
            return out
        k = self._k
        out = {}
        for key in _ALL_KEYS:
            out[key] = self._acc[key] / self._n
        for key in _TEMPORAL:                 # length k-1, padded to k
            out[key] = out[key].copy()
            out[key][k - 1] = np.nan
        out["n"] = float(self._n)
        return out


# --------------------------------------------------------------------------------------------
# monotonicity
# --------------------------------------------------------------------------------------------
def monotonicity_violation(seq):
    """How much a predicted sequence moves BACK toward the un-aged state.

    seq: [B, k, C, H, W] in [0, 1].  Chemical ageing in this data is one-way: a plate never
    un-corrodes.  Define the per-pixel distance from the un-aged state as the mean absolute
    channel difference from the first frame of the sequence,

        d_j(p) = mean_c | seq_j(p,c) - seq_0(p,c) |,      j = 0 .. k-1

    and the per-pixel step s_j(p) = d_{j+1}(p) - d_j(p).  A "negative step" is s_j(p) < 0: that
    pixel moved back toward the starting appearance.  Returns

      'mean_neg_step'  mean over all pixels and all k-1 steps of max(0, -s_j(p)).  0.0 for a
                       perfectly one-way sequence; units are the same as the image ([0, 1]).
      'frac_neg_px'    fraction of (pixel, step) pairs with s_j(p) < 0, in [0, 1].
      'max_backslide'  worst single-pixel drawdown, max_p max_j ( max_{i<=j} d_i(p) - d_j(p) ):
                       the largest amount any pixel ever retreats from its own running peak.

    RAW BACKSLIDE IS OPTIMISED BY INACTION.  A model that predicts the last context frame k times
    scores exactly 0 on all three, because it never moves at all -- so on the raw statistic the
    do-nothing baseline ranks first, which makes it useless on its own as evidence for a
    monotonicity prior.  We therefore also return

      'forward_progress' mean over pixels of the total forward motion, sum_j max(0, s_j(p)):
                         how far the forecast actually travels away from its starting appearance.
      'backslide_ratio'  mean_neg_step summed over steps divided by forward_progress, i.e. how
                         much ground is given back per unit of ground gained.  A frozen forecast
                         has forward_progress ~ 0 and is reported as NaN rather than 0, so it
                         cannot masquerade as the winner.

    Report 'backslide_ratio' ALONGSIDE 'forward_progress': "zero backslide with substantial
    forward progress" is a real claim, "zero backslide because the model is frozen" is not, and
    the pair distinguishes them.  k < 2 returns zeros.
    """
    if seq.dim() != 5:
        raise ValueError("seq must be [B,k,C,H,W], got %s" % (tuple(seq.shape),))
    seq = seq.detach().float()
    k = seq.shape[1]
    if k < 2:
        return {"mean_neg_step": 0.0, "frac_neg_px": 0.0, "max_backslide": 0.0,
                "forward_progress": 0.0, "backslide_ratio": float("nan")}
    d = (seq - seq[:, :1]).abs().mean(2)                     # [B, k, H, W]
    step = d[:, 1:] - d[:, :-1]                              # [B, k-1, H, W]
    running_peak = torch.cummax(d, dim=1).values
    back_total = torch.clamp(-step, min=0).sum(1).mean()     # ground given back, per pixel
    fwd_total = torch.clamp(step, min=0).sum(1).mean()       # ground gained, per pixel
    ratio = float(back_total / fwd_total) if float(fwd_total) > 1e-9 else float("nan")
    return {
        "mean_neg_step": float((-step).clamp_min(0.0).mean().item()),
        "frac_neg_px": float((step < 0).float().mean().item()),
        "max_backslide": float((running_peak - d).max().item()),
        "forward_progress": float(fwd_total.item()),
        "backslide_ratio": ratio,
    }


# --------------------------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------------------------
def _blur(x, ks=5, sigma=1.5):
    """Gaussian blur of [B, C, H, W] (self-test helper only)."""
    C = x.shape[1]
    ax = torch.arange(ks, dtype=x.dtype, device=x.device) - ks // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] @ g[None, :]).expand(C, 1, ks, ks).contiguous()
    return F.conv2d(F.pad(x, (ks // 2,) * 4, mode="replicate"), w, groups=C)


def _synthetic(B, k, H, W, seed=0):
    """A crude brass plate that grows a patina blob: returns (last_ctx [B,C,H,W],
    target [B,k,C,H,W]).  Appearance-only change, fixed camera, one-way."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    plate = torch.stack([0.72 + 0.06 * xx, 0.55 + 0.05 * yy, 0.24 + 0.03 * xx], 0)  # brass-ish
    grain = 0.03 * torch.randn(1, 3, H, W, generator=g)
    ctx = (plate.unsqueeze(0) + grain).expand(B, -1, -1, -1).clamp(0, 1).contiguous()
    patina = torch.tensor([0.30, 0.55, 0.45]).view(1, 3, 1, 1)                       # verdigris
    tgt = []
    for j in range(k):
        alpha = torch.zeros(B, 1, H, W)
        for b in range(B):
            cy = -0.3 + 0.15 * b
            blob = torch.exp(-(((xx - 0.2) ** 2 + (yy - cy) ** 2) / (0.25 + 0.10 * j)))
            alpha[b, 0] = blob * (0.15 + 0.16 * j)          # strictly growing coverage
        tgt.append((ctx * (1 - alpha) + patina * alpha).clamp(0, 1))
    return ctx, torch.stack(tgt, 1)


def _fmt(name, arr):
    cell = lambda v: ("%9.5f" % v) if (np.isnan(v) or abs(v) >= 1e-4 or v == 0) else ("%9.2e" % v)
    return "%-18s" % name + " ".join(cell(v) for v in arr)


def _main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)

    B, k, H, W = 4, 4, 128, 128
    ctx, tgt = _synthetic(B, k, H, W, seed=0)
    print("synthetic batch: ctx %s  target %s" % (tuple(ctx.shape), tuple(tgt.shape)))

    # ---------- 0. ꟻLIP internals ----------
    dev, dt = torch.device("cpu"), torch.float32
    csf2d = flip_csf_kernels_2d(FLIP_PPD, dev, dt)
    e2d, p2d = flip_feature_kernels_2d(FLIP_PPD, dev, dt)
    probe = torch.rand(2, 3, 48, 48)
    d_csf = (_csf_filter(probe, FLIP_PPD) - _conv_replicate(probe, csf2d, groups=3)).abs().max()
    d_e = max(float((_conv_sep_replicate(probe[:, :1], u, v)
                     - _conv_replicate(probe[:, :1], k2)).abs().max())
              for (u, v), k2 in zip(_flip_feature_separable(FLIP_PPD, dev, dt), (e2d, p2d)))
    # CIELab of the sRGB primaries — an independent check on the whole colour pipeline
    lab = _xyz2lab(_linrgb2xyz(torch.tensor([[[[0.]], [[1.]], [[0.]]],
                                             [[[0.]], [[0.]], [[1.]]]])))
    print("\n[0] FLIP: ppd=%.2f  cmax=%.3f  csf kernel %dx%d  feature kernel %dx%d"
          % (FLIP_PPD, _flip_cmax(dev, dt), csf2d.shape[-1], csf2d.shape[-1],
             e2d.shape[-1], e2d.shape[-1]))
    print("    separable == literal 2-D:  csf %.2e   features %.2e" % (d_csf, d_e))
    print("    Lab(green)=(%.2f,%.2f,%.2f) Lab(blue)=(%.2f,%.2f,%.2f)  [refs (87.74,-86.18,83.18)"
          " / (32.30,79.19,-107.86)]" % tuple(lab[0, :, 0, 0].tolist() + lab[1, :, 0, 0].tolist()))
    assert abs(FLIP_PPD - 78.19) < 0.01, "0.7 m / 0.3 m / 1920 px must give 78.19 px per degree"
    assert abs(_flip_cmax(dev, dt) - 41.276) < 0.01, "HyAB(green, blue)^qc must be 41.28"
    assert float(d_csf) < 1e-5 and d_e < 1e-5, "fast separable path diverged from the paper kernel"
    assert abs(lab[0, 0, 0, 0] - 87.74) < 0.02 and abs(lab[1, 2, 0, 0] + 107.86) < 0.02
    assert torch.allclose(csf2d.sum((-1, -2)), torch.ones(3, 1), atol=1e-5)

    # ---------- 1. identity ----------
    bank = MetricBank(device="cpu", use_lpips=True, channels=3)
    bank.update(tgt.clone(), tgt, ctx)
    I = bank.compute()
    print("\n[1] identical prediction == ground truth")
    print("    mse=%.3e  ssim=%.6f  lpips=%.3e  flip=%.3e  psnr=%.1f"
          % (I["mse"].mean(), I["ssim"].mean(), I["lpips"].mean(), I["flip"].mean(),
             I["psnr"].mean()))
    assert I["mse"].max() == 0.0, "identical images must give mse exactly 0"
    assert I["mse_fg"].max() == 0.0, "identical images must give fg-mse exactly 0"
    assert I["ssim"].min() > 0.9999, "identical images must give ssim ~1"
    assert abs(float(ssim(tgt[:, 0], tgt[:, 0]).item()) - 1.0) < 1e-4
    assert float(flip(tgt[:, 0], tgt[:, 0]).abs().max().item()) < 1e-6, "flip(a,a) must be ~0"
    if bank.lpips_ok:
        assert I["lpips"].max() < 1e-5, "identical images must give lpips ~0"
    else:
        assert np.isnan(I["lpips"]).all(), "lpips must degrade to nan, never raise"

    # ---------- 2. clean vs blurred+noisier ----------
    good = (tgt + 0.004 * torch.randn(tgt.shape)).clamp(0, 1)
    bad = torch.stack([_blur(tgt[:, j], 7, 2.0) for j in range(k)], 1)
    bad = (bad + 0.030 * torch.randn(tgt.shape)).clamp(0, 1)

    bg, bb = MetricBank(), MetricBank()
    bg.update(good, tgt, ctx)
    bb.update(bad, tgt, ctx)
    G, Bd = bg.compute(), bb.compute()

    hdr = "%-18s" % "metric" + " ".join("     t+%-3d" % (j + 1) for j in range(k))
    print("\n[2] per-horizon table  (clean prediction / blurred+noisy / persistence)")
    print(hdr)
    print("-" * len(hdr))
    for key in _FIDELITY:
        print(_fmt(key + " clean", G[key]))
        print(_fmt(key + " blurred", Bd[key]))
        print(_fmt(key + " persist", G[key + "_persist"]))
    print("-" * len(hdr))
    for key in _TEMPORAL:
        print(_fmt(key, G[key]))

    lower_better = ("mse", "mse_fg", "lpips", "flip")
    higher_better = ("psnr", "ssim")
    for key in lower_better:
        if np.isnan(G[key]).all():
            continue
        assert (Bd[key] > G[key]).all(), "%s: blurred must be strictly worse (%s vs %s)" % (
            key, Bd[key], G[key])
    for key in higher_better:
        assert (Bd[key] < G[key]).all(), "%s: blurred must be strictly worse (%s vs %s)" % (
            key, Bd[key], G[key])

    # persistence sanity: identical to feeding the repeated last context frame
    pb = MetricBank(use_lpips=False)
    pb.update(ctx.unsqueeze(1).expand(-1, k, -1, -1, -1).contiguous(), tgt, ctx)
    P = pb.compute()
    for key in ("mse", "psnr", "ssim", "mse_fg", "flip"):
        assert np.allclose(P[key], G[key + "_persist"], atol=1e-6), "persistence mismatch: " + key
    assert np.isnan(P["lpips"]).all(), "use_lpips=False must yield nan, not a crash"

    # a real model should at least beat persistence on the foreground here
    assert (G["mse_fg"] < G["mse_fg_persist"]).all()

    # temporal keys: length k, last slot nan, gt versions finite
    for key in _TEMPORAL:
        assert G[key].shape == (k,) and np.isnan(G[key][k - 1])
        assert np.isfinite(G[key][:k - 1]).all() or key.startswith("tlpips") and not bg.lpips_ok
    print("\n[3] flicker: pred twarp %.5f vs gt %.5f   |   pred tlpips %.4f vs gt %.4f"
          % (np.nanmean(G["twarp"]), np.nanmean(G["twarp_gt"]),
             np.nanmean(G["tlpips"]), np.nanmean(G["tlpips_gt"])))
    assert np.nanmean(Bd["twarp"]) > np.nanmean(G["twarp"]), "noisier preds must flicker more"

    # ---------- 3. monotonicity ----------
    base = ctx.clone()
    mono = torch.stack([(base - 0.05 * j).clamp(0, 1) for j in range(6)], 1)   # one-way darkening
    osc = torch.stack([(base - 0.05 * j + (0.06 if j % 2 else 0.0)).clamp(0, 1)
                       for j in range(6)], 1)                                  # oscillating
    real = monotonicity_violation(tgt)
    mv_m = monotonicity_violation(mono)
    mv_o = monotonicity_violation(osc)
    print("\n[4] monotonicity_violation")
    print("    %-14s %-14s %-14s %s" % ("sequence", "mean_neg_step", "frac_neg_px", "max_backslide"))
    for nm, mv in (("monotone", mv_m), ("oscillating", mv_o), ("synthetic gt", real)):
        print("    %-14s %-14.6f %-14.4f %.6f"
              % (nm, mv["mean_neg_step"], mv["frac_neg_px"], mv["max_backslide"]))
    assert mv_m["mean_neg_step"] < 1e-6 and mv_m["frac_neg_px"] < 1e-6 \
        and mv_m["max_backslide"] < 1e-6, "monotone sequence must score ~0"
    assert mv_o["mean_neg_step"] > 1e-3 and mv_o["frac_neg_px"] > 0.2 \
        and mv_o["max_backslide"] > 1e-2, "oscillating sequence must score clearly > 0"
    assert real["mean_neg_step"] < 1e-6, "the synthetic ground truth ages one-way"

    # ---------- 4. random data / robustness ----------
    rb = MetricBank()
    r_pred = torch.rand(2, 3, 3, 64, 64)
    r_tgt = torch.rand(2, 3, 3, 64, 64)
    rb.update(r_pred, r_tgt, torch.rand(2, 3, 64, 64))
    rb.update(r_pred[:1], r_tgt[:1], torch.rand(1, 3, 64, 64))   # ragged last batch
    R = rb.compute()
    assert R["n"] == 3.0
    for key in _FIDELITY:
        assert np.isfinite(R[key]).all(), "random data produced non-finite %s" % key
    gray = MetricBank(channels=1)
    gray.update(torch.rand(2, 2, 1, 64, 64), torch.rand(2, 2, 1, 64, 64), torch.rand(2, 1, 64, 64))
    assert np.isfinite(gray.compute()["flip"][0])
    assert np.isfinite(MetricBank().compute()["mse"]).sum() == 0   # empty bank -> nan, no crash
    print("\n[5] robustness: ragged batches, grayscale, empty bank, use_lpips=False — all OK")

    import time
    t0 = time.time(); bg.update(good, tgt, ctx); dt_up = time.time() - t0
    t0 = time.time(); flip(good[:, 0], tgt[:, 0]); dt_fl = time.time() - t0
    print("    cost: update() B=%d k=%d %dpx %.2fs   flip() B=%d %.3fs   (2 torch threads)"
          % (B, k, H, dt_up, B, dt_fl))
    print("\nALL ASSERTIONS PASSED")


if __name__ == "__main__":
    _main()
