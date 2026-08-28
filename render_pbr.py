"""
render_pbr.py — prediction -> patina -> PBR -> rendered image (paper Section 5 / Figure 1).

The k-step models forecast *appearance evolution* of a corroding metal plate under a fixed
camera.  This module turns one predicted future frame into a material and shows it on a 3-D
object, so "age this material by N units" becomes an authoring operation.

Six steps, in the order Section 5 enumerates them:

  1. canvas          temporal median of the context frames (the "un-aged" reference)
  2. patina_map      |pred - canvas| -> robustly normalised change magnitude in [0,1]
  3. pbr_maps        albedo / patina / normal / roughness / metallic
  4. render          own Cook-Torrance GGX ray tracer (Blender is not available here)
  5. render_sequence a whole predicted horizon -> a strip of renders (an aging sweep)
  6. make_maps_figure  the Figure-1 panel

Everything is numpy; no Blender, no OpenCV, no OpenGL.  torch tensors are accepted as input
and converted.  Conventions match the rest of the pipeline: images are float32 in [0,1],
prediction tensors are [B,k,C,H,W] or [k,H,W,3]; both layouts are auto-detected.

Colour management: the predicted frames are camera-sRGB, so albedo is linearised with the
sRGB EOTF before lighting; roughness/metallic/normal are linear data and are not.  The
render is tone mapped with the ACES filmic approximation (Narkowicz 2015) and then encoded
back to sRGB.

CLI:
    python render_pbr.py --demo                 # procedural aged-copper demo -> render_demo/
    python render_pbr.py --npz runs/canvasnet/viz/val_preds.npz --sample 0 --out render_real
"""
import argparse
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "patina_map", "pbr_maps", "render", "render_sequence", "make_maps_figure",
    "temporal_median_canvas", "DEFAULT_CFG", "ENVIRONMENTS",
]

EPS = 1e-8

# --------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------
DEFAULT_CFG = dict(
    # ---- patina ----------------------------------------------------------------------
    patina_deadzone=0.02,      # tau: same threshold as the paper's foreground mask
    patina_percentile=99.0,    # robust normaliser (high percentile of the change map)
    patina_blur=1.0,           # px, kills sensor noise before normalising
    patina_gamma=0.85,         # <1 spreads faint patina, >1 keeps only strong patina

    # ---- height -> normal ------------------------------------------------------------
    height_blur=0.8,           # px, smoothing of the luminance before differentiating
    height_patina_weight=0.45, # h = (1-w)*luma + w*patina   (oxide crust sits proud)
    height_scale=2.6,          # s in n = normalize(-s*dh/dx, +s*dh/dy, 1)
    normal_blur=0.6,           # px, de-facets the normals under strong magnification
    normal_strength=1.0,       # extra xy gain applied at shading time

    # ---- roughness / metallic --------------------------------------------------------
    rough_metal=0.16,          # r0 : polished bare metal
    rough_oxide=0.88,          # r1 : powdery oxide
    rough_gamma=0.75,          # gamma_r
    rough_detail=0.06,         # eta : micro-detail from the high-pass of the height
    metal_bare=0.97,           # m1 : bare metal
    metal_oxide=0.03,          # m0 : oxide floor (oxides are dielectric)
    metal_gamma=1.25,          # gamma_m

    # ---- renderer --------------------------------------------------------------------
    ssaa=2,                    # supersampling factor (linear-space box downsample)
    exposure=1.0,
    fov_deg=None,              # None -> per-geometry default
    eye=None,
    target=(0.0, 0.0, 0.0),
    up=(0.0, 1.0, 0.0),
    uv_repeat=None,            # None -> per-geometry default (u,v) tiling
    uv_rotate=False,
    ao_strength=0.55,          # cavity AO from the height map
    ao_blur=3.0,
    backdrop_gain=0.55,        # background = blurred environment * gain
    backdrop_blur=0.85,
    env_intensity=1.0,
    diffuse_ibl=1.0,
    specular_ibl=1.0,
    min_roughness=0.045,       # keeps the GGX lobe band-limited
    tonemap="aces",            # "aces" | "reinhard" | "none"
    # ---- geometry knobs --------------------------------------------------------------
    sphere_radius=1.0,
    plate_pitch_deg=44.0,      # lean-back of the flat specimen (chosen so the key light's
                               # mirror direction sweeps the quad: polished metal flares,
                               # oxide stays matte -- the money shot for Section 5)
    plate_yaw_deg=18.0,
    plate_half=(1.00, 1.00),
    cylinder_radius=0.72,
    cylinder_half_height=0.95,
)

# per-geometry camera / uv defaults ------------------------------------------------------
GEOMETRY_DEFAULTS = {
    "sphere":   dict(eye=(0.30, 0.55, 3.35), fov_deg=26.0, uv_repeat=(2.0, 1.0)),
    "plate":    dict(eye=(0.15, 1.90, 3.30), fov_deg=38.0, uv_repeat=(1.0, 1.0)),
    "cylinder": dict(eye=(0.30, 0.40, 3.95), fov_deg=32.0, uv_repeat=(2.0, 1.0)),
}

# Light rig.  "power" is radiant intensity (radiance = power / d^2 for point lights);
# "radius" turns a point light into a disc area light sampled with "samples" points;
# "blob"/"blob_power" is the same softbox written into the environment so that smooth
# metal has something to mirror (amplitude * max(0, R.L)^blob_power).
ENVIRONMENTS = {
    # neutral three-point product-shot rig: warm key, cool fill, hard rim
    "studio": dict(
        sky=(0.34, 0.38, 0.46), ground=(0.13, 0.12, 0.11), intensity=1.0,
        lights=[
            dict(name="key",  type="point", pos=(2.60, 2.30, 2.50), color=(1.00, 0.96, 0.90),
                 power=18.0, radius=0.60, samples=7, blob=3.2, blob_power=110.0),
            dict(name="fill", type="point", pos=(-2.90, 0.55, 2.20), color=(0.80, 0.87, 1.00),
                 power=9.0, radius=1.30, samples=4, blob=1.1, blob_power=28.0),
            dict(name="rim",  type="dir",   dir=(-0.55, 0.70, -1.00), color=(1.00, 0.98, 0.95),
                 power=0.85, radius=0.0, samples=1, blob=2.2, blob_power=260.0),
        ]),
    # dim warm vitrine light, for the heritage / museum figure
    "museum": dict(
        sky=(0.13, 0.12, 0.13), ground=(0.05, 0.045, 0.045), intensity=0.85,
        lights=[
            dict(name="key",  type="point", pos=(1.60, 3.00, 1.90), color=(1.00, 0.84, 0.62),
                 power=16.0, radius=0.40, samples=7, blob=4.2, blob_power=220.0),
            dict(name="fill", type="point", pos=(-2.40, 0.30, 2.60), color=(0.72, 0.78, 0.95),
                 power=3.4, radius=1.50, samples=4, blob=0.5, blob_power=20.0),
            dict(name="rim",  type="dir",   dir=(-0.90, 0.35, -0.90), color=(1.00, 0.95, 0.88),
                 power=0.45, radius=0.0, samples=1, blob=1.4, blob_power=300.0),
        ]),
    # bright overcast sky + ground bounce, for outdoor-architecture patina shots
    "outdoor": dict(
        sky=(0.55, 0.62, 0.78), ground=(0.20, 0.18, 0.15), intensity=1.15,
        lights=[
            dict(name="sun",  type="dir",   dir=(0.55, 0.80, 0.60), color=(1.00, 0.94, 0.82),
                 power=1.35, radius=0.0, samples=1, blob=4.0, blob_power=400.0),
            dict(name="sky",  type="point", pos=(-1.60, 3.20, 1.20), color=(0.72, 0.82, 1.00),
                 power=8.0, radius=1.80, samples=4, blob=0.8, blob_power=14.0),
            dict(name="bnc",  type="point", pos=(0.60, -2.40, 2.40), color=(0.80, 0.72, 0.58),
                 power=4.0, radius=1.60, samples=4, blob=0.4, blob_power=10.0),
        ]),
}


def _merge_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(DEFAULT_CFG)
    if cfg:
        for k, v in cfg.items():
            out[k] = v          # py3.8: no dict | dict
    return out


# --------------------------------------------------------------------------------------
# small array utilities
# --------------------------------------------------------------------------------------
def _to_numpy(x) -> np.ndarray:
    """torch tensor / list / ndarray -> float32 ndarray (no torch import unless needed)."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def _to_hwc(x) -> np.ndarray:
    """Accept [H,W], [H,W,3], [3,H,W], [1,H,W] (and singleton leading dims) -> [H,W,3]."""
    a = _to_numpy(x)
    while a.ndim > 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3:
        raise ValueError("expected an image with 2 or 3 dims, got shape %s" % (a.shape,))
    if a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):     # CHW
        a = np.transpose(a, (1, 2, 0))
    elif a.shape[0] in (1, 3) and a.shape[-1] in (1, 3) and a.shape[1] == a.shape[2]:
        a = np.transpose(a, (1, 2, 0))                         # ambiguous 3xHxW square -> CHW
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    if a.shape[-1] != 3:
        raise ValueError("expected 1 or 3 channels, got shape %s" % (a.shape,))
    return np.ascontiguousarray(a.astype(np.float32))


def temporal_median_canvas(context) -> np.ndarray:
    """canvas = temporal median of the context frames.

    context: [n,H,W,3] / [n,3,H,W] / [B,n,...]; a single frame is passed through.
    The median (not the mean) is used so that a few already-oxidised frames or a bubble
    drifting through the tank cannot drag the reference away from the un-aged surface.
    """
    a = _to_numpy(context)
    while a.ndim > 4 and a.shape[0] == 1:
        a = a[0]
    if a.ndim <= 3:
        return _to_hwc(a)
    if a.ndim == 5:                       # [B,n,C,H,W] -> use the first batch element
        a = a[0]
    frames = np.stack([_to_hwc(a[i]) for i in range(a.shape[0])], axis=0)
    return np.median(frames, axis=0).astype(np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luminance of an [H,W,3] image."""
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def _gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with reflect padding; works on [H,W] and [H,W,C]."""
    out = np.asarray(a, np.float32)
    if sigma is None or sigma <= 0:
        return out.copy()
    r = max(1, int(round(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    k /= k.sum()
    single = (out.ndim == 2)
    if single:
        out = out[..., None]
    pad = np.pad(out, ((r, r), (0, 0), (0, 0)), mode="reflect")
    acc = np.zeros_like(out)
    for i in range(k.shape[0]):
        acc += k[i] * pad[i:i + out.shape[0]]
    pad = np.pad(acc, ((0, 0), (r, r), (0, 0)), mode="reflect")
    acc = np.zeros_like(out)
    for i in range(k.shape[0]):
        acc += k[i] * pad[:, i:i + out.shape[1]]
    return acc[..., 0] if single else acc


def _sobel(h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """3x3 Sobel gradients of a height map. Returns (dh/dx, dh/drow); row index grows down."""
    p = np.pad(h.astype(np.float32), 1, mode="edge")
    gx = (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]
          - p[:-2, :-2] - 2.0 * p[1:-1, :-2] - p[2:, :-2]) / 8.0
    gy = (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
          - p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]) / 8.0
    return gx.astype(np.float32), gy.astype(np.float32)


def _normalize(v: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.sqrt(np.maximum(np.sum(v * v, axis=axis, keepdims=True), EPS))
    return v / n


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92,
                    1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# --------------------------------------------------------------------------------------
# 2. patina map
# --------------------------------------------------------------------------------------
def patina_map(pred_frame, canvas, cfg: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Where (and how strongly) patina developed between the canvas and the prediction.

        d(x)  = mean_c |pred_c(x) - canvas_c(x)|           (channel-mean absolute change)
        d~(x) = G_sigma * d                                 (sigma = cfg['patina_blur'] px)
        p(x)  = clip( (d~(x) - tau) / (Q_q(d~) - tau), 0, 1 ) ** gamma

    tau = cfg['patina_deadzone'] = 0.02 is exactly the threshold the paper uses for the
    foreground mask, so p > 0 iff the pixel is foreground.  Q_q is the q-th percentile
    (default 99) taken over the pixels above tau only, which makes the normaliser robust:
    a specular glint or a single hot pixel cannot rescale the whole map.

    Returns [H,W] float32 in [0,1].
    """
    c = _merge_cfg(cfg)
    pred = _to_hwc(pred_frame)
    can = _to_hwc(canvas) if np.ndim(canvas) <= 3 else temporal_median_canvas(canvas)
    if can.shape != pred.shape:
        raise ValueError("pred_frame %s and canvas %s must have the same shape"
                         % (pred.shape, can.shape))
    d = np.abs(pred - can).mean(axis=-1)
    d = _gaussian_blur(d, float(c["patina_blur"]))
    tau = float(c["patina_deadzone"])
    above = d[d > tau]
    hi = float(np.percentile(above, float(c["patina_percentile"]))) if above.size >= 16 \
        else float(d.max())
    p = np.clip((d - tau) / max(hi - tau, 1e-4), 0.0, 1.0)
    g = float(c["patina_gamma"])
    if abs(g - 1.0) > 1e-6:
        p = np.power(p, g)
    return np.clip(p, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------------------
# 3. PBR maps
# --------------------------------------------------------------------------------------
def _height_from_texture(pred: np.ndarray, patina: np.ndarray,
                         c: Dict[str, Any]) -> np.ndarray:
    """height-from-texture: luminance (dark pits / bright crests) blended with the patina.

        h = (1 - w) * G_sigma*luma(pred) + w * patina,     w = cfg['height_patina_weight']

    The patina term makes the oxide crust sit proud of the polished metal, which is what
    a real corrosion layer does; w=0 recovers pure photometric height-from-shading.
    """
    lum = _gaussian_blur(_luma(pred), float(c["height_blur"]))
    lo, hi = float(lum.min()), float(lum.max())
    lum = (lum - lo) / max(hi - lo, 1e-4)
    w = float(c["height_patina_weight"])
    return np.clip((1.0 - w) * lum + w * patina, 0.0, 1.0).astype(np.float32)


def _normal_from_height(h: np.ndarray, c: Dict[str, Any]) -> np.ndarray:
    """Sobel gradients -> tangent-space normal, +Z up, encoded to [0,1].

        n = normalize(-s*dh/dx, +s*dh/dy_up, 1),   s = cfg['height_scale']
    dh/dy_up = -dh/drow because the image row index grows downwards; the sign convention
    is therefore OpenGL-style (+Y of the normal map points towards the top of the image).
    """
    gx, gy = _sobel(h)
    s = float(c["height_scale"])
    n = np.stack([-s * gx, s * gy, np.ones_like(gx)], axis=-1)
    n = _normalize(n)
    if float(c.get("normal_blur", 0.0)) > 0:
        n = _normalize(_gaussian_blur(n, float(c["normal_blur"])))
    return np.clip(0.5 * n + 0.5, 0.0, 1.0).astype(np.float32)


def pbr_maps(pred_frame, canvas, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
    """One predicted frame + its canvas -> a metallic-roughness PBR material.

    Returns dict:
        'albedo'    [H,W,3] in [0,1]  (the predicted frame, still sRGB-encoded)
        'patina'    [H,W]   in [0,1]
        'normal'    [H,W,3] tangent-space, +Z up, encoded in [0,1]
        'roughness' [H,W]   in [0,1]  monotonically increasing in patina
        'metallic'  [H,W]   in [0,1]  monotonically decreasing in patina
        'height'    [H,W]   in [0,1]  (kept: the renderer reuses it for cavity AO)

    Mapping functions (verbatim, these are the ones in Section 5):

        roughness r(x) = clip( r0 + (r1 - r0) * p(x)^gamma_r + eta * hp(x),  r_min, 1 )
                         r0 = 0.16 (polished metal), r1 = 0.88 (powdery oxide),
                         gamma_r = 0.75, eta = 0.06,
                         hp = zero-mean high-pass of the height map, scaled to +-1
                              (micro-roughness so the highlight is not glassy-uniform)

        metallic  m(x) = m0 + (m1 - m0) * (1 - p(x))^gamma_m
                         m0 = 0.03 (oxide floor, oxides are dielectric),
                         m1 = 0.97 (bare metal), gamma_m = 1.25

    Both are strictly monotone in p (eta only adds a fixed texture-dependent offset).
    """
    c = _merge_cfg(cfg)
    pred = _to_hwc(pred_frame)
    can = _to_hwc(canvas) if np.ndim(canvas) <= 3 else temporal_median_canvas(canvas)
    p = patina_map(pred, can, c)

    height = _height_from_texture(pred, p, c)
    normal = _normal_from_height(height, c)

    # micro-detail: high-pass of the height, normalised to roughly [-1,1]
    hp = height - _gaussian_blur(height, 2.0)
    hp = hp / max(float(np.abs(hp).max()), 1e-4)

    r0, r1 = float(c["rough_metal"]), float(c["rough_oxide"])
    rough = r0 + (r1 - r0) * np.power(p, float(c["rough_gamma"])) + float(c["rough_detail"]) * hp
    rough = np.clip(rough, float(c["min_roughness"]), 1.0).astype(np.float32)

    m0, m1 = float(c["metal_oxide"]), float(c["metal_bare"])
    metal = m0 + (m1 - m0) * np.power(1.0 - p, float(c["metal_gamma"]))
    metal = np.clip(metal, 0.0, 1.0).astype(np.float32)

    return {
        "albedo": np.clip(pred, 0.0, 1.0).astype(np.float32),
        "patina": p,
        "normal": normal,
        "roughness": rough,
        "metallic": metal,
        "height": height,
    }


# --------------------------------------------------------------------------------------
# 4. the renderer
# --------------------------------------------------------------------------------------
def _camera_rays(width: int, height: int, eye, target, up, fov_deg: float):
    """Pinhole camera -> (origin [3], directions [H,W,3])."""
    eye = np.asarray(eye, np.float32)
    fwd = _normalize(np.asarray(target, np.float32) - eye)
    right = _normalize(np.cross(fwd, np.asarray(up, np.float32)))
    upv = np.cross(right, fwd)
    th = math.tan(math.radians(fov_deg) * 0.5)
    aspect = float(width) / float(height)
    xs = (np.arange(width, dtype=np.float32) + 0.5) / width * 2.0 - 1.0
    ys = 1.0 - (np.arange(height, dtype=np.float32) + 0.5) / height * 2.0
    gx, gy = np.meshgrid(xs, ys)
    d = (fwd[None, None, :]
         + (gx * th * aspect)[..., None] * right[None, None, :]
         + (gy * th)[..., None] * upv[None, None, :])
    return eye, _normalize(d)


def _rot_x(v, deg):
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    x, y, z = v
    return np.array([x, y * ca - z * sa, y * sa + z * ca], np.float32)


def _rot_y(v, deg):
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    x, y, z = v
    return np.array([x * ca + z * sa, y, -x * sa + z * ca], np.float32)


def _intersect(geometry: str, o: np.ndarray, d: np.ndarray, c: Dict[str, Any]):
    """Analytic ray-geometry intersection.

    Returns (hit [H,W] bool, P [H,W,3], N [H,W,3] geometric normal,
             T [H,W,3] dP/du, u [H,W], v [H,W]).  v grows downwards in texture space, so
    the bitangent is always B = cross(T, N).
    """
    H, W = d.shape[:2]
    hit = np.zeros((H, W), bool)
    P = np.zeros((H, W, 3), np.float32)
    N = np.zeros((H, W, 3), np.float32)
    T = np.zeros((H, W, 3), np.float32)
    u = np.zeros((H, W), np.float32)
    v = np.zeros((H, W), np.float32)
    g = geometry.lower()

    if g == "sphere":
        R = float(c["sphere_radius"])
        oc = o[None, None, :] - 0.0
        b = np.sum(oc * d, axis=-1)
        cc = float(np.dot(o, o)) - R * R
        disc = b * b - cc
        hit = disc > 0.0
        t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), 0.0)
        hit = np.logical_and(hit, t > 1e-4)
        P = o[None, None, :] + t[..., None] * d
        N = _normalize(P)
        phi = np.arctan2(N[..., 0], N[..., 2])                  # 0 at +Z, grows towards +X
        lat = np.arcsin(np.clip(N[..., 1], -1.0, 1.0))
        # +0.75 offset: with the default 2x1 tiling and mirror wrapping this puts both
        # mirror seams on the left/right silhouette, where they are invisible.
        u = (0.75 + phi / (2.0 * math.pi)) % 1.0
        v = 0.5 - lat / math.pi                                  # 0 at north pole
        T = _normalize(np.stack([N[..., 2], np.zeros_like(u), -N[..., 0]], axis=-1))

    elif g == "plate":
        n0 = _rot_y(_rot_x(np.array([0, 0, 1], np.float32), -float(c["plate_pitch_deg"])),
                    float(c["plate_yaw_deg"]))
        u0 = _rot_y(_rot_x(np.array([1, 0, 0], np.float32), -float(c["plate_pitch_deg"])),
                    float(c["plate_yaw_deg"]))
        v0 = np.cross(n0, u0)                                    # in-plane "up" of the quad
        hu, hv = [float(x) for x in c["plate_half"]]
        denom = np.sum(d * n0[None, None, :], axis=-1)
        ok = np.abs(denom) > 1e-6
        t = np.where(ok, np.sum((-o)[None, None, :] * n0[None, None, :], axis=-1) /
                     np.where(ok, denom, 1.0), -1.0)
        Ph = o[None, None, :] + t[..., None] * d
        a = np.sum(Ph * u0[None, None, :], axis=-1) / hu
        b2 = np.sum(Ph * v0[None, None, :], axis=-1) / hv
        hit = ok & (t > 1e-4) & (np.abs(a) <= 1.0) & (np.abs(b2) <= 1.0)
        P = Ph
        # flip both N and T when the back of the quad is visible: cross(T,N) is then
        # unchanged, so v still runs downwards in the image
        face = np.sign(-np.sum(d * n0[None, None, :], axis=-1))[..., None]
        face = np.where(face == 0.0, 1.0, face)
        N = n0[None, None, :] * face
        T = u0[None, None, :] * face
        u = 0.5 * (a + 1.0)
        v = 0.5 * (1.0 - b2)                                     # v grows downwards

    elif g == "cylinder":
        R, hh = float(c["cylinder_radius"]), float(c["cylinder_half_height"])
        best = np.full((H, W), np.inf, np.float32)
        # lateral surface
        a2 = d[..., 0] ** 2 + d[..., 2] ** 2
        b = 2.0 * (o[0] * d[..., 0] + o[2] * d[..., 2])
        c2 = o[0] ** 2 + o[2] ** 2 - R * R
        disc = b * b - 4.0 * a2 * c2
        okl = (disc > 0.0) & (a2 > 1e-9)
        sq = np.sqrt(np.maximum(disc, 0.0))
        tl = np.where(okl, (-b - sq) / np.where(a2 > 1e-9, 2.0 * a2, 1.0), np.inf)
        yl = o[1] + tl * d[..., 1]
        okl = okl & (tl > 1e-4) & (np.abs(yl) <= hh)
        tl = np.where(okl, tl, np.inf)
        best = np.minimum(best, tl)
        # caps
        for sgn in (1.0, -1.0):
            dy = d[..., 1]
            okc = np.abs(dy) > 1e-6
            tc = np.where(okc, (sgn * hh - o[1]) / np.where(okc, dy, 1.0), np.inf)
            Pc = o[None, None, :] + tc[..., None] * d
            rad2 = Pc[..., 0] ** 2 + Pc[..., 2] ** 2
            okc = okc & (tc > 1e-4) & (rad2 <= R * R)
            tc = np.where(okc, tc, np.inf)
            best = np.minimum(best, tc)
        hit = np.isfinite(best)
        t = np.where(hit, best, 0.0)
        P = o[None, None, :] + t[..., None] * d
        on_cap = np.abs(np.abs(P[..., 1]) - hh) < 1e-4
        radial = _normalize(np.stack([P[..., 0], np.zeros_like(P[..., 1]), P[..., 2]], -1))
        Ncap = np.stack([np.zeros_like(P[..., 1]), np.sign(P[..., 1] + 1e-9),
                         np.zeros_like(P[..., 1])], -1)
        N = np.where(on_cap[..., None], Ncap, radial)
        phi = np.arctan2(P[..., 0], P[..., 2])
        u = (0.75 + phi / (2.0 * math.pi)) % 1.0                 # seams on the silhouette
        vlat = 0.5 * (1.0 - P[..., 1] / hh)                      # 0 at the top
        vcap = np.sqrt(np.maximum(P[..., 0] ** 2 + P[..., 2] ** 2, 0.0)) / R
        v = np.where(on_cap, vcap, vlat)
        T = _normalize(np.stack([radial[..., 2], np.zeros_like(u), -radial[..., 0]], axis=-1))
    else:
        raise ValueError("geometry must be one of 'sphere', 'plate', 'cylinder' (got %r)"
                         % (geometry,))

    return hit, P, N, T, np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)


def _wrap_idx(i: np.ndarray, n: int, mode: str) -> np.ndarray:
    if mode == "mirror":
        p = 2 * n
        i = np.mod(i, p)
        return np.where(i >= n, p - 1 - i, i)
    if mode == "repeat":
        return np.mod(i, n)
    return np.clip(i, 0, n - 1)


def _sample_tex(tex: np.ndarray, u: np.ndarray, v: np.ndarray,
                repeat=(1.0, 1.0), wrap=("mirror", "clamp")) -> np.ndarray:
    """Bilinear texture fetch; tex is [H,W] or [H,W,C], u/v are flat [M] in [0,1]."""
    h, w = tex.shape[:2]
    x = u * float(repeat[0]) * w - 0.5
    y = v * float(repeat[1]) * h - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    i0 = _wrap_idx(x0, w, wrap[0]); i1 = _wrap_idx(x0 + 1, w, wrap[0])
    j0 = _wrap_idx(y0, h, wrap[1]); j1 = _wrap_idx(y0 + 1, h, wrap[1])
    if tex.ndim == 3:
        fx = fx[:, None]; fy = fy[:, None]
    return (tex[j0, i0] * (1 - fx) * (1 - fy) + tex[j0, i1] * fx * (1 - fy)
            + tex[j1, i0] * (1 - fx) * fy + tex[j1, i1] * fx * fy).astype(np.float32)


def _env_lights(env) -> Dict[str, Any]:
    if isinstance(env, dict):
        return env
    if env not in ENVIRONMENTS:
        raise ValueError("unknown env %r, expected one of %s" % (env, sorted(ENVIRONMENTS)))
    return ENVIRONMENTS[env]


def _light_samples(L: Dict[str, Any]) -> List[Tuple[np.ndarray, np.ndarray, str, float]]:
    """Area-ish light -> a small set of point/directional samples.

    Each entry is (position-or-direction, colour, kind, sub-radius).  A disc light of
    radius R sampled with n points is split into n sub-discs of radius R/sqrt(n); the
    sub-radius is fed to the sphere-light GGX widening in the shader (Karis 2013), so the
    n samples merge into one continuous soft highlight instead of n separate specks.
    """
    n = max(1, int(L.get("samples", 1)))
    col = np.asarray(L["color"], np.float32) * float(L["power"]) / float(n)
    if L.get("type", "point") == "dir":
        return [(_normalize(np.asarray(L["dir"], np.float32)), col, "dir", 0.0)]
    pos = np.asarray(L["pos"], np.float32)
    r = float(L.get("radius", 0.0))
    if n == 1 or r <= 0:
        return [(pos, col, "point", r)]
    sub = r / math.sqrt(float(n))
    # disc of radius r facing the origin, sampled at the centre + a ring
    axis = _normalize(-pos)
    tmp = np.array([0, 1, 0], np.float32)
    if abs(float(np.dot(axis, tmp))) > 0.9:
        tmp = np.array([1, 0, 0], np.float32)
    e1 = _normalize(np.cross(axis, tmp))
    e2 = np.cross(axis, e1)
    out = [(pos, col, "point", sub)]
    for i in range(n - 1):
        a = 2.0 * math.pi * (i + 0.5) / float(n - 1)
        out.append((pos + 0.72 * r * (math.cos(a) * e1 + math.sin(a) * e2), col, "point", sub))
    return out


def _env_radiance(dirs: np.ndarray, envd: Dict[str, Any], blur: np.ndarray,
                  intensity: float) -> np.ndarray:
    """Cheap analytic environment: hemispheric sky/ground gradient + one lobe per softbox.

    `blur` in [0,1] stands in for prefiltering: it widens each softbox lobe (and lowers its
    amplitude so the lobe's total energy is preserved), so blur=roughness gives a plausible
    prefiltered specular probe and blur=1 gives the diffuse irradiance.
    """
    sky = np.asarray(envd["sky"], np.float32) * intensity
    ground = np.asarray(envd["ground"], np.float32) * intensity
    t = _smoothstep(0.5 + 0.5 * dirs[..., 1])[..., None]
    out = ground + (sky - ground) * t
    b = np.clip(blur, 0.0, 1.0)
    if b.ndim == dirs.ndim - 1:
        b = b[..., None]
    for L in envd["lights"]:
        amp = float(L.get("blob", 0.0))
        if amp <= 0.0:
            continue
        p = float(L.get("blob_power", 60.0))
        ldir = (_normalize(np.asarray(L["dir"], np.float32)) if L.get("type") == "dir"
                else _normalize(np.asarray(L["pos"], np.float32)))
        cosv = np.clip(np.sum(dirs * ldir[None, :], axis=-1), 0.0, 1.0)[..., None]
        p_eff = 1.0 + (p - 1.0) * (1.0 - b) ** 3          # widen with blur
        amp_eff = amp * (p_eff + 1.0) / (p + 1.0)         # keep integral roughly constant
        col = np.asarray(L["color"], np.float32) * intensity
        out = out + amp_eff * col * np.power(cosv, p_eff)
    return out.astype(np.float32)


def _env_brdf(NoV: np.ndarray, rough: np.ndarray, F0: np.ndarray) -> np.ndarray:
    """Analytic split-sum DFG approximation (Lazarov 2013) for the specular IBL term."""
    c0 = np.array([-1.0, -0.0275, -0.572, 0.022], np.float32)
    c1 = np.array([1.0, 0.0425, 1.04, -0.04], np.float32)
    r = rough[:, None] * c0[None, :] + c1[None, :]
    a004 = np.minimum(r[:, 0] * r[:, 0], np.exp2(-9.28 * NoV)) * r[:, 0] + r[:, 1]
    A = -1.04 * a004 + r[:, 2]
    B = 1.04 * a004 + r[:, 3]
    return F0 * A[:, None] + B[:, None]


def _tonemap(x: np.ndarray, mode: str) -> np.ndarray:
    """ACES filmic tone mapping (Narkowicz 2015 fit) -- this is the one used in the paper.
    'reinhard' (x/(1+x)) is kept as an alternative; 'none' clips."""
    if mode == "none":
        return np.clip(x, 0.0, 1.0)
    if mode == "reinhard":
        return np.clip(x / (1.0 + x), 0.0, 1.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def render(maps: Dict[str, np.ndarray], geometry: str = "sphere", width: int = 384,
           height: int = 384, env: str = "studio",
           cfg: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Physically based render of a PBR material set on an analytic surface.

    BRDF: Cook-Torrance with Trowbridge-Reitz (GGX) D, Smith height-correlated visibility
    (Heitz 2014) and Schlick Fresnel, over a Lambertian diffuse lobe; metallic-roughness
    workflow with F0 = lerp(0.04, albedo, metallic) and diffuse weighted by
    (1 - F)(1 - metallic).  Direct lighting from the studio rig (each area light expanded
    into a few point samples), plus a cheap analytic environment for diffuse irradiance and
    prefiltered specular (split-sum with the Lazarov DFG approximation) and cavity AO from
    the height map.  Linear-space supersampling, ACES tone map, sRGB encode.

    Returns [height,width,3] float32 in [0,1] (sRGB-encoded, display ready).
    """
    c = _merge_cfg(cfg)
    gd = GEOMETRY_DEFAULTS.get(geometry.lower(), GEOMETRY_DEFAULTS["sphere"])
    eye = c["eye"] if c["eye"] is not None else gd["eye"]
    fov = c["fov_deg"] if c["fov_deg"] is not None else gd["fov_deg"]
    repeat = c["uv_repeat"] if c["uv_repeat"] is not None else gd["uv_repeat"]
    envd = _env_lights(env)
    ei = float(c["env_intensity"]) * float(envd.get("intensity", 1.0))

    albedo_tex = _srgb_to_linear(_to_hwc(maps["albedo"]))        # camera sRGB -> linear
    rough_tex = np.clip(_to_numpy(maps["roughness"]), 0.0, 1.0)
    metal_tex = np.clip(_to_numpy(maps["metallic"]), 0.0, 1.0)
    normal_tex = _to_hwc(maps["normal"])
    if "height" in maps:
        h = np.clip(_to_numpy(maps["height"]), 0.0, 1.0)
    else:
        h = _luma(_to_hwc(maps["albedo"]))
    # cavity AO: pixels that sit below their local neighbourhood receive less ambient
    ao_tex = np.clip(1.0 - float(c["ao_strength"]) *
                     np.clip(_gaussian_blur(h, float(c["ao_blur"])) - h, 0.0, 1.0) * 4.0,
                     0.15, 1.0).astype(np.float32)

    ss = max(1, int(c["ssaa"]))
    Wp, Hp = int(width) * ss, int(height) * ss
    o, d = _camera_rays(Wp, Hp, eye, c["target"], c["up"], fov)
    hit, P, Ng, Tg, u, v = _intersect(geometry, o, d, c)

    # ---- background: heavily blurred environment, dimmed --------------------------------
    img = _env_radiance(d, envd, np.full(d.shape[:-1], float(c["backdrop_blur"]), np.float32),
                        ei) * float(c["backdrop_gain"])
    img = np.ascontiguousarray(img, dtype=np.float32)

    m = hit.reshape(-1)
    if m.any():
        idx = np.nonzero(m)[0]
        Pm = P.reshape(-1, 3)[idx]
        Nm = Ng.reshape(-1, 3)[idx]
        Tm = Tg.reshape(-1, 3)[idx]
        Vm = _normalize(o[None, :] - Pm)
        um = u.reshape(-1)[idx]
        vm = v.reshape(-1)[idx]

        alb = _sample_tex(albedo_tex, um, vm, repeat)
        rgh = np.clip(_sample_tex(rough_tex, um, vm, repeat), float(c["min_roughness"]), 1.0)
        met = _sample_tex(metal_tex, um, vm, repeat)
        ao = _sample_tex(ao_tex, um, vm, repeat)
        nts = _sample_tex(normal_tex, um, vm, repeat) * 2.0 - 1.0
        nts[:, :2] *= float(c["normal_strength"])
        nts = _normalize(nts)

        # TBN: T = dP/du (texture right), B = cross(T,N) = dP/dv (texture down).
        # The normal map is OpenGL-style (+Y = image up), hence the minus on the B term.
        Tm = _normalize(Tm - Nm * np.sum(Tm * Nm, axis=-1, keepdims=True))
        Bm = np.cross(Tm, Nm)
        N = _normalize(nts[:, 0:1] * Tm - nts[:, 1:2] * Bm + nts[:, 2:3] * Nm)
        N = np.where(np.sum(N * Vm, -1, keepdims=True) < 0.0, Nm, N)   # no back-facing normals

        NoV = np.clip(np.sum(N * Vm, axis=-1), 1e-4, 1.0)
        a = rgh * rgh
        a2 = a * a
        F0 = 0.04 * (1.0 - met[:, None]) + alb * met[:, None]

        Lo = np.zeros_like(alb)
        for L in envd["lights"]:
            for pos_or_dir, col, kind, srad in _light_samples(L):
                if kind == "dir":
                    Ld = np.broadcast_to(pos_or_dir[None, :], Pm.shape)
                    rad = np.broadcast_to(col[None, :] * ei, Pm.shape)
                    aw, energy = a, 1.0
                else:
                    dv = pos_or_dir[None, :] - Pm
                    dist2 = np.maximum(np.sum(dv * dv, axis=-1, keepdims=True), 1e-4)
                    Ld = dv / np.sqrt(dist2)
                    rad = col[None, :] * ei / dist2
                    # sphere-light approximation: widen the GGX lobe by the light's
                    # angular radius and renormalise so total energy is preserved
                    aw = np.clip(a + srad / (2.0 * np.sqrt(dist2[:, 0])), a, 1.0)
                    energy = (a / np.maximum(aw, 1e-6)) ** 2
                aw2 = aw * aw
                NoL = np.sum(N * Ld, axis=-1)
                lit = NoL > 0.0
                if not lit.any():
                    continue
                NoL = np.clip(NoL, 0.0, 1.0)
                Hv = _normalize(Ld + Vm)
                NoH = np.clip(np.sum(N * Hv, axis=-1), 0.0, 1.0)
                VoH = np.clip(np.sum(Vm * Hv, axis=-1), 0.0, 1.0)
                # D: Trowbridge-Reitz (GGX)
                den = NoH * NoH * (aw2 - 1.0) + 1.0
                D = aw2 / np.maximum(math.pi * den * den, 1e-9) * energy
                # V: Smith height-correlated visibility (already contains 1/(4 NoL NoV))
                gv = NoL * np.sqrt(NoV * NoV * (1.0 - a2) + a2)
                gl = NoV * np.sqrt(NoL * NoL * (1.0 - a2) + a2)
                Vis = 0.5 / np.maximum(gv + gl, 1e-9)
                # F: Schlick
                F = F0 + (1.0 - F0) * np.power(1.0 - VoH, 5.0)[:, None]
                spec = (D * Vis)[:, None] * F
                kd = (1.0 - F) * (1.0 - met[:, None])
                diff = kd * alb / math.pi
                Lo += (diff + spec) * rad * (NoL * lit)[:, None]

        # ---- ambient / image-based term --------------------------------------------------
        irr = _env_radiance(N, envd, np.ones_like(rgh), ei)
        Fr = np.maximum(1.0 - rgh[:, None], F0)
        kd_a = (1.0 - (F0 + (Fr - F0) * np.power(1.0 - NoV, 5.0)[:, None])) * (1.0 - met[:, None])
        Lo += float(c["diffuse_ibl"]) * kd_a * alb * irr * ao[:, None]

        R = _normalize(2.0 * np.sum(N * Vm, axis=-1, keepdims=True) * N - Vm)
        pre = _env_radiance(R, envd, rgh, ei)
        Lo += float(c["specular_ibl"]) * pre * _env_brdf(NoV, rgh, F0) * \
            (0.5 + 0.5 * ao)[:, None]

        img.reshape(-1, 3)[idx] = Lo

    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    img = np.maximum(img, 0.0) * float(c["exposure"])
    if ss > 1:                                   # box downsample in *linear* space
        img = img.reshape(int(height), ss, int(width), ss, 3).mean(axis=(1, 3))
    img = _tonemap(img, str(c["tonemap"]))
    return np.clip(_linear_to_srgb(img), 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------------------
# 5. sequences
# --------------------------------------------------------------------------------------
class RenderedSequence(list):
    """A plain list of PNG paths that also carries the rendered stack in `.images`."""
    images = None      # ndarray [T,h,w,3] float32 in [0,1]


def _save_png(path: str, img: np.ndarray) -> str:
    from PIL import Image
    arr = np.clip(np.nan_to_num(np.asarray(img, np.float32)), 0.0, 1.0)
    Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8)).save(path)
    return path


def render_sequence(frames, canvas, out_dir: str, prefix: str, geometry: str = "sphere",
                    **kw) -> "RenderedSequence":
    """Render a whole predicted horizon: the aging sweep of Figure 1.

    frames : [T,H,W,3] (also accepts [T,3,H,W] / [1,T,...]); canvas as in pbr_maps.
    Writes <out_dir>/<prefix>_t{j:02d}.png for j = 0..T-1 and returns the list of paths.
    The returned object is a list subclass whose `.images` attribute is the [T,h,w,3] stack.

    kw: width, height, env, cfg (forwarded to render), plus mp4=True to also mux an
    <out_dir>/<prefix>.mp4 with imageio-ffmpeg (silently skipped if it fails).
    """
    os.makedirs(out_dir, exist_ok=True)
    a = _to_numpy(frames)
    while a.ndim > 4 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 3:
        a = a[None]
    if a.ndim != 4:
        raise ValueError("frames must be [T,H,W,3] or [T,3,H,W], got %s" % (a.shape,))
    seq = [_to_hwc(a[i]) for i in range(a.shape[0])]
    can = _to_hwc(canvas) if np.ndim(canvas) <= 3 else temporal_median_canvas(canvas)

    width = int(kw.pop("width", 384))
    height = int(kw.pop("height", 384))
    env = kw.pop("env", "studio")
    cfg = kw.pop("cfg", None)
    want_mp4 = bool(kw.pop("mp4", False))
    fps = float(kw.pop("fps", 6))
    if kw:
        raise TypeError("unexpected kwargs: %s" % sorted(kw))

    paths, imgs = RenderedSequence(), []
    for j, f in enumerate(seq):
        mp = pbr_maps(f, can, cfg)
        img = render(mp, geometry=geometry, width=width, height=height, env=env, cfg=cfg)
        imgs.append(img)
        paths.append(_save_png(os.path.join(out_dir, "%s_t%02d.png" % (prefix, j)), img))
    paths.images = np.stack(imgs, 0).astype(np.float32)

    if want_mp4 and len(imgs) > 1:
        try:
            import imageio_ffmpeg, imageio
            os.environ.setdefault("IMAGEIO_FFMPEG_EXE", imageio_ffmpeg.get_ffmpeg_exe())
            mp4 = os.path.join(out_dir, "%s.mp4" % prefix)
            w = imageio.get_writer(mp4, fps=fps, macro_block_size=1)
            for img in imgs:
                w.append_data((np.clip(img, 0, 1) * 255).astype(np.uint8))
            w.close()
            paths.append(mp4)
        except Exception as e:                                    # pragma: no cover
            print("  [warn] mp4 muxing skipped: %s" % e)
    return paths


# --------------------------------------------------------------------------------------
# 6. the figure
# --------------------------------------------------------------------------------------
def make_maps_figure(pred_frame, canvas, out_path: str, title: Optional[str] = None,
                     geometry: str = "sphere", env: str = "studio",
                     cfg: Optional[Dict[str, Any]] = None) -> str:
    """albedo | patina | normal | roughness | metallic | rendered  -> one PNG (Figure 1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mp = pbr_maps(pred_frame, canvas, cfg)
    img = render(mp, geometry=geometry, width=384, height=384, env=env, cfg=cfg)

    panels = [
        ("albedo (predicted frame)", mp["albedo"], None, None),
        ("patina  $p$", mp["patina"], "magma", (0, 1)),
        ("normal (tangent space)", mp["normal"], None, None),
        ("roughness  $r$", mp["roughness"], "viridis", (0, 1)),
        ("metallic  $m$", mp["metallic"], "cividis", (0, 1)),
        ("PBR render (%s, %s)" % (geometry, env), img, None, None),
    ]
    fig, axes = plt.subplots(1, 6, figsize=(19.2, 3.5))
    for ax, (name, data, cmap, lim) in zip(axes, panels):
        if cmap is None:
            ax.imshow(np.clip(data, 0, 1))
        else:
            im = ax.imshow(data, cmap=cmap, vmin=lim[0], vmax=lim[1])
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=7)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94 if title else 1.0))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------------------
# demo: procedural aged copper
# --------------------------------------------------------------------------------------
def _value_noise(rng, H: int, W: int, cells: int) -> np.ndarray:
    """Smooth value noise: random grid -> bilinear upsample -> Gaussian smooth, in [0,1]."""
    g = rng.random((cells + 1, cells + 1)).astype(np.float32)
    ys = np.linspace(0, cells, H, dtype=np.float32)
    xs = np.linspace(0, cells, W, dtype=np.float32)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, cells); x1 = np.minimum(x0 + 1, cells)
    fy = _smoothstep(ys - y0)[:, None]; fx = _smoothstep(xs - x0)[None, :]
    top = g[np.ix_(y0, x0)] * (1 - fx) + g[np.ix_(y0, x1)] * fx
    bot = g[np.ix_(y1, x0)] * (1 - fx) + g[np.ix_(y1, x1)] * fx
    return (top * (1 - fy) + bot * fy).astype(np.float32)


def _fbm(rng, H: int, W: int, octaves: int = 5, base: int = 3) -> np.ndarray:
    out = np.zeros((H, W), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += amp * _value_noise(rng, H, W, base * (2 ** o))
        tot += amp
        amp *= 0.52
    out /= tot
    out -= out.min()
    return (out / max(out.max(), 1e-6)).astype(np.float32)


def synth_corrosion_sequence(H: int = 128, W: int = 128, n_context: int = 5, k: int = 6,
                             seed: int = 7):
    """Procedural stand-in for the real data: aged copper under a fixed camera.

    Base metal colour + brushed anisotropic streaks, then a blotchy oxide layer whose
    coverage grows monotonically with time (fBm field thresholded with a falling
    threshold), coloured from dark cuprite brown at the rim to malachite green in the core.
    Returns (context [n,H,W,3], future [k,H,W,3]) as sRGB float32 in [0,1].
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yy /= H; xx /= W

    copper = np.array([0.80, 0.50, 0.30], np.float32)
    shade = 0.86 + 0.20 * _fbm(rng, H, W, 3, 2)                      # rolled-sheet unevenness
    brush = 1.0 + 0.05 * (_value_noise(rng, H, W, 96) - 0.5)         # fine brushed streaks
    brush = _gaussian_blur(brush, 0.6)
    base = copper[None, None, :] * (shade * brush)[..., None]
    base *= (1.0 - 0.20 * ((xx - 0.42) ** 2 + (yy - 0.35) ** 2))[..., None]  # soft falloff
    scratch = (_value_noise(rng, H, W, 40) > 0.86).astype(np.float32)
    base += 0.06 * _gaussian_blur(scratch, 0.7)[..., None]

    field = _fbm(rng, H, W, 6, 3)
    nucl = _fbm(rng, H, W, 3, 2)
    field = np.clip(0.72 * field + 0.28 * nucl, 0, 1)
    malachite = np.array([0.36, 0.63, 0.50], np.float32)
    cuprite = np.array([0.29, 0.16, 0.11], np.float32)

    frames = []
    T = n_context + k
    for t in range(T):
        # coverage grows from ~4% to ~62%: threshold falls, transition softens
        thr = 0.82 - 0.030 * t
        soft = 0.06 + 0.006 * t
        cov = _smoothstep((field - (thr - soft)) / (2.0 * soft))
        core = _smoothstep((field - (thr + 0.02)) / 0.16)
        oxide = cuprite[None, None, :] * (1.0 - core[..., None]) + \
            malachite[None, None, :] * core[..., None]
        oxide = oxide * (0.82 + 0.35 * _value_noise(rng, H, W, 60))[..., None]
        alpha = np.clip(cov * (0.55 + 0.45 * field), 0, 1)[..., None]
        f = base * (1.0 - alpha) + oxide * alpha
        f *= (1.0 - 0.05 * alpha[..., 0])[..., None]                 # oxide dulls the sheet
        f += rng.normal(0, 0.004, f.shape).astype(np.float32)        # sensor noise
        frames.append(np.clip(f, 0, 1).astype(np.float32))
    frames = np.stack(frames, 0)
    return frames[:n_context], frames[n_context:]


def _contact_sheet(paths_or_imgs, out_path: str, titles=None, suptitle=None, cols=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imgs = []
    for p in paths_or_imgs:
        if isinstance(p, str):
            from PIL import Image
            imgs.append(np.asarray(Image.open(p), np.float32) / 255.0)
        else:
            imgs.append(np.asarray(p, np.float32))
    n = len(imgs)
    cols = cols or n
    rows = int(math.ceil(n / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(2.9 * cols, 3.05 * rows), squeeze=False)
    for i, ax in enumerate(axes.reshape(-1)):
        ax.set_xticks([]); ax.set_yticks([]); ax.axis("off")
        if i < n:
            ax.imshow(np.clip(imgs[i][..., :3], 0, 1))
            if titles:
                ax.set_title(titles[i], fontsize=10)
    if suptitle:
        fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if suptitle else 1.0))
    fig.savefig(out_path, dpi=125)
    plt.close(fig)
    return out_path


def _roughness_sweep(maps, out_path, values=(0.05, 0.12, 0.25, 0.45, 0.70, 0.95), env="studio"):
    """Sanity figure: the highlight must tighten monotonically as roughness drops."""
    imgs, titles = [], []
    for r in values:
        m = dict(maps)
        m["roughness"] = np.full_like(maps["roughness"], float(r))
        m["metallic"] = np.full_like(maps["metallic"], 0.9)
        imgs.append(render(m, geometry="sphere", width=288, height=288, env=env))
        titles.append("r = %.2f" % r)
    return _contact_sheet(imgs, out_path, titles,
                          "highlight vs roughness (metallic fixed at 0.9)")


def run_demo(out_dir: str, geometry_list=("sphere", "plate", "cylinder"), env="studio"):
    os.makedirs(out_dir, exist_ok=True)
    ctx, fut = synth_corrosion_sequence(H=128, W=128, n_context=5, k=6, seed=7)
    canvas = temporal_median_canvas(ctx)
    pred = fut[-1]
    written = []

    # inputs
    written.append(_contact_sheet(
        [canvas, fut[0], fut[len(fut) // 2], pred], os.path.join(out_dir, "demo_inputs.png"),
        ["canvas (median of context)", "pred t+1", "pred t+3", "pred t+6"],
        "synthetic aged-copper demo: input frames (128x128, sRGB)"))

    # Figure 1
    written.append(make_maps_figure(
        pred, canvas, os.path.join(out_dir, "demo_maps_figure.png"),
        title="prediction -> patina -> PBR -> render   (synthetic aged copper, t+6)",
        geometry="sphere", env=env))

    maps = pbr_maps(pred, canvas)
    for g in geometry_list:
        img = render(maps, geometry=g, width=512, height=512, env=env)
        written.append(_save_png(os.path.join(out_dir, "demo_render_%s.png" % g), img))
        print("  %-9s render: mean=%.3f  p99=%.3f  frac>0.99=%.4f  nan=%d"
              % (g, img.mean(), np.percentile(img, 99), float((img > 0.99).mean()),
                 int(np.isnan(img).sum())))

    for e in ("studio", "museum", "outdoor"):
        written.append(_save_png(os.path.join(out_dir, "demo_env_%s.png" % e),
                                 render(maps, "sphere", 384, 384, env=e)))
    written.append(_contact_sheet(
        [os.path.join(out_dir, "demo_env_%s.png" % e) for e in ("studio", "museum", "outdoor")],
        os.path.join(out_dir, "demo_envs.png"), ["studio", "museum", "outdoor"],
        "same material, three light rigs"))

    written.append(_roughness_sweep(maps, os.path.join(out_dir, "demo_roughness_sweep.png"),
                                    env=env))

    # aging sweep: the whole predicted horizon
    seq = render_sequence(fut, canvas, out_dir, "demo_seq", geometry="sphere",
                          width=320, height=320, env=env, mp4=True)
    written.extend(list(seq))
    written.append(_contact_sheet(
        [p for p in seq if p.endswith(".png")], os.path.join(out_dir, "demo_sequence.png"),
        ["t+%d" % (i + 1) for i in range(len(fut))],
        "aging sweep: one render per predicted horizon step", cols=6))

    # a strip of the material maps themselves over the horizon
    pm = np.stack([patina_map(f, canvas) for f in fut], 0)
    print("  patina coverage over horizon (mean p): "
          + ", ".join("%.3f" % x for x in pm.mean(axis=(1, 2))))
    return written


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _load_npz(path: str, sample: int):
    z = np.load(path)
    preds, ctx = z["preds"], z["context"]
    if sample >= preds.shape[0]:
        raise SystemExit("sample %d out of range (npz has %d)" % (sample, preds.shape[0]))
    return preds[sample], temporal_median_canvas(ctx[sample])


def _load_images(spec: str) -> np.ndarray:
    """'a.png' or 'a.png,b.png,...' -> [T,H,W,3] float32 in [0,1]."""
    from PIL import Image
    out = []
    for p in str(spec).split(","):
        p = p.strip()
        if p:
            out.append(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0)
    if not out:
        raise SystemExit("no images in %r" % spec)
    return np.stack(out, 0).astype(np.float32)


def _crop(a: np.ndarray, box: Optional[str]) -> np.ndarray:
    if not box:
        return a
    x0, y0, x1, y1 = [int(v) for v in box.split(",")]
    return a[..., y0:y1, x0:x1, :]


def selftest() -> bool:
    """Fast correctness check (~6 s, CPU): shapes, layouts, monotonicity, no NaNs."""
    ok = [True]

    def chk(name, cond, extra=""):
        ok[0] = ok[0] and bool(cond)
        print(("  OK   " if cond else "  FAIL ") + name + (("  " + extra) if extra else ""))

    ctx, fut = synth_corrosion_sequence(H=64, W=64, n_context=5, k=3, seed=3)
    can = temporal_median_canvas(ctx)
    p = patina_map(fut[-1], can)
    chk("patina [H,W] in [0,1]", p.shape == (64, 64) and 0 <= p.min() and p.max() <= 1)
    chw = np.transpose(fut[-1], (2, 0, 1))
    chk("CHW input == HWC input",
        np.allclose(p, patina_map(chw, np.transpose(can, (2, 0, 1))), atol=1e-6))
    chk("zero change -> empty patina",
        patina_map(np.full((32, 32, 3), .5, np.float32),
                   np.full((32, 32, 3), .5, np.float32)).max() == 0.0)

    m = pbr_maps(fut[-1], can)
    for k, shp in [("albedo", (64, 64, 3)), ("patina", (64, 64)), ("normal", (64, 64, 3)),
                   ("roughness", (64, 64)), ("metallic", (64, 64))]:
        chk("map %-9s %s in [0,1]" % (k, shp), m[k].shape == shp and not np.isnan(m[k]).any()
            and m[k].min() >= -1e-6 and m[k].max() <= 1 + 1e-6)
    nv = m["normal"] * 2.0 - 1.0
    chk("normal unit-length, +Z up",
        np.allclose(np.linalg.norm(nv, axis=-1), 1.0, atol=2e-2) and (nv[..., 2] > 0).all())

    c = _merge_cfg(None)
    q = np.linspace(0, 1, 128)
    chk("roughness increasing in p",
        np.all(np.diff(c["rough_metal"] + (c["rough_oxide"] - c["rough_metal"])
                       * q ** c["rough_gamma"]) > 0))
    chk("metallic decreasing in p",
        np.all(np.diff(c["metal_oxide"] + (c["metal_bare"] - c["metal_oxide"])
                       * (1 - q) ** c["metal_gamma"]) < 0))

    for g in ("sphere", "plate", "cylinder"):
        im = render(m, g, 160, 160, cfg=dict(ssaa=1))
        chk("render %-8s finite, no white-out" % g,
            im.shape == (160, 160, 3) and np.isfinite(im).all()
            and float((im > 0.995).mean()) < 0.02 and im.max() > 0.3,
            "mean=%.3f max=%.3f" % (im.mean(), im.max()))
    ar = []
    for rr in (0.10, 0.40, 0.80):
        m2 = dict(m)
        m2["roughness"] = np.full_like(m["roughness"], rr)
        m2["metallic"] = np.full_like(m["metallic"], 0.9)
        im = render(m2, "sphere", 200, 200, cfg=dict(ssaa=1)).mean(-1)
        ar.append(float((im > 0.5 * im.max()).mean()))
    chk("highlight footprint grows with roughness", ar[0] < ar[1] < ar[2],
        "areas=%s" % ["%.3f" % a for a in ar])
    print("ALL PASSED" if ok[0] else "FAILURES ABOVE")
    return ok[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    ap.add_argument("--demo", action="store_true", help="procedural aged-copper demo")
    ap.add_argument("--selftest", action="store_true", help="fast correctness check")
    ap.add_argument("--npz", default=None,
                    help="runs/<model>/viz/val_preds.npz written by train.py")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--pred", default=None,
                    help="predicted frame(s), comma-separated image files")
    ap.add_argument("--canvas", default=None,
                    help="canvas image(s), comma-separated (median is taken); "
                         "defaults to --pred")
    ap.add_argument("--crop", default=None,
                    help="x0,y0,x1,y1 specimen ROI applied to every input frame")
    ap.add_argument("--deadzone", type=float, default=None,
                    help="patina threshold tau (default %.3f = the paper's fg threshold)"
                         % DEFAULT_CFG["patina_deadzone"])
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--geometry", default="sphere", choices=["sphere", "plate", "cylinder"])
    ap.add_argument("--env", default="studio", choices=sorted(ENVIRONMENTS))
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()
    cfg = {"patina_deadzone": args.deadzone} if args.deadzone is not None else None

    if args.selftest:
        raise SystemExit(0 if selftest() else 1)

    if args.demo or (args.npz is None and args.pred is None):
        out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "render_demo")
        print("demo -> %s" % out)
        w = run_demo(out, env=args.env)
        print("wrote %d files" % len(w))
        return

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "render_out")
    os.makedirs(out, exist_ok=True)
    if args.npz:
        frames, canvas = _load_npz(args.npz, args.sample)
        tag = "%s_s%d" % (os.path.basename(os.path.dirname(os.path.dirname(args.npz))),
                          args.sample)
    else:
        frames = _load_images(args.pred)
        canvas = np.median(_load_images(args.canvas or args.pred), axis=0)
        tag = os.path.splitext(os.path.basename(args.pred.split(",")[0]))[0]
    frames, canvas = _crop(frames, args.crop), _crop(canvas, args.crop)

    p = patina_map(frames[-1], canvas, cfg)
    print("patina at the last predicted frame: mean=%.3f  coverage(p>0)=%.3f"
          % (p.mean(), float((p > 0).mean())))
    if float((p > 0).mean()) < 0.005:
        print("  [note] almost nothing crossed the tau=%.3f foreground threshold: over this "
              "horizon the prediction contains no visible aging. Lower --deadzone only if "
              "you mean to visualise sub-threshold change."
              % _merge_cfg(cfg)["patina_deadzone"])
    make_maps_figure(frames[-1], canvas, os.path.join(out, "%s_maps.png" % tag),
                     title="%s — prediction -> patina -> PBR -> render" % tag,
                     geometry=args.geometry, env=args.env, cfg=cfg)
    paths = render_sequence(frames, canvas, out, tag, geometry=args.geometry,
                            width=args.size, height=args.size, env=args.env, cfg=cfg,
                            mp4=True)
    print("wrote %s_maps.png and %d renders in %s" % (tag, len(paths), out))


if __name__ == "__main__":
    main()
