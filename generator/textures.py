#!/usr/bin/env python3
"""Procedural PBR texture library for the derelict golden-hour scene (written from scratch).

Every texture is synthesised here with numpy / scipy / Pillow: tileable spectral (FFT) noise,
domain warping, periodic Voronoi (crack networks, flakes, gravel), distance fields (strokes,
spray paint, chipped paint rims) and hand-built structural patterns (board-formed concrete, brick
courses, tile grids, plank grain).  Height fields drive normals (wrap-aware Sobel) and AO.

Outputs go to content/textures/:
    <name>_albedo.jpg|png   sRGB (png = RGBA straight alpha for decals / atlases / glass)
    <name>_normal.jpg       tangent space, OpenGL (+Y green up)
    <name>_orm.jpg          R = AO, G = roughness, B = metallic (linear)
    _preview.jpg            labelled contact sheet of all albedos

Usage:  python3 generator/textures.py [--only a,b,c] [--quick]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFile, ImageFont
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.special import erf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "content" / "textures"
F32 = np.float32
ImageFile.MAXBLOCK = 1 << 26   # allow optimised JPEG encoding of large maps
QS = 1.0          # resolution scale (0.5 with --quick)
TEX = {}          # name -> generator


def tex(name):
    def deco(fn):
        TEX[name] = fn
        return fn
    return deco


def RES(n):
    return max(32, int(round(n * QS)))


# ============================================================================================ basics
def C(r, g, b):
    return np.array([r, g, b], F32)


def mix(a, b, t):
    """Lerp colours/arrays.  t is (h, w) or scalar; a, b are (3,) or (h, w, 3)."""
    t = np.asarray(t, F32)
    if t.ndim == 2:
        t = t[..., None]
    return a + (b - a) * t


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def cdf(x):
    """Gaussian field -> approximately uniform [0, 1] (so thresholds mean coverage)."""
    return (0.5 * (1.0 + erf(x / math.sqrt(2.0)))).astype(F32)


def grid(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(F32)
    return yy, xx


def table(seed, n, lo=0.0, hi=1.0):
    return np.random.default_rng(seed).uniform(lo, hi, n).astype(F32)


def noise(shape, freq, seed, rough=1.5, aniso=(1.0, 1.0), angle=0.0, lowcut=0.0):
    """Tileable Gaussian random field (zero mean, unit std) by spectral synthesis.

    freq  : corner frequency in cycles per texture width; the spectrum is flat below it and falls
            off as f^-rough above it (rough ~1 = gritty, 1.5 = fbm, 3+ = smooth blobs).
    aniso : (ax, ay) frequency weights; ax > 1 stretches features along x.
    """
    h, w = shape
    rng = np.random.default_rng(seed)
    fy = (np.fft.fftfreq(h) * w).astype(F32)[:, None]
    fx = (np.fft.rfftfreq(w) * w).astype(F32)[None, :]
    if angle:
        c, s = math.cos(angle), math.sin(angle)
        fx, fy = fx * c + fy * s, -fx * s + fy * c
    f = np.sqrt((fx * aniso[0]) ** 2 + (fy * aniso[1]) ** 2)
    amp = (1.0 + (f / freq) ** 2) ** (-rough / 2.0)
    if lowcut:
        amp *= 1.0 - np.exp(-(f / lowcut) ** 2)
    amp[0, 0] = 0.0
    spec = (rng.standard_normal(amp.shape, F32) + 1j * rng.standard_normal(amp.shape, F32)) * amp
    n = np.fft.irfft2(spec, s=(h, w)).astype(F32)
    n -= n.mean()
    n /= n.std() + 1e-8
    return n


def blur(x, s, wrap=True):
    """Gaussian blur; periodic FFT blur when wrap (any sigma), else reflect/nearest spatial."""
    if s <= 0:
        return x
    if wrap is True:
        h, w = x.shape[:2]
        fy = np.fft.fftfreq(h).astype(F32)[:, None]
        fx = np.fft.rfftfreq(w).astype(F32)[None, :]
        g = np.exp(-2.0 * (math.pi * s) ** 2 * (fx ** 2 + fy ** 2)).astype(F32)
        if x.ndim == 3:
            return np.stack([blur(x[..., i], s) for i in range(x.shape[2])], -1)
        return np.fft.irfft2(np.fft.rfft2(x) * g, s=(h, w)).astype(F32)
    if wrap == "x":
        mode = ("nearest", "wrap") if x.ndim == 2 else ("nearest", "wrap", "nearest")
        sig = (s, s) if x.ndim == 2 else (s, s, 0)
        return ndi.gaussian_filter(x, sig, mode=mode).astype(F32)
    sig = (s, s) if x.ndim == 2 else (s, s, 0)
    return ndi.gaussian_filter(x, sig, mode="nearest").astype(F32)


def warp(img, dx, dy, wrap=True):
    h, w = img.shape
    yy, xx = grid(h, w)
    mode = "grid-wrap" if wrap else "nearest"
    return ndi.map_coordinates(img, [yy + dy, xx + dx], order=1, mode=mode).astype(F32)


def run_down(m, length, wrap=True):
    """Smear a mask downward (rows increasing) with an exponential tail: drips, streaks, bleed."""
    L = max(2, int(length * 3))
    k = np.exp(-np.arange(L, dtype=F32) / max(length, 1e-3))     # peak 1 (a 1-px source -> 1)
    # convolve1d centres the kernel; a one-sided kernel (zeros in the first half) carries every
    # source pixel to the rows below it
    kern = np.concatenate([np.zeros(L - 1, F32), k])
    return ndi.convolve1d(m.astype(F32), kern, axis=0, mode="wrap" if wrap else "constant")


def dist_to(mask, wrap=True, pad=96):
    """Euclidean distance from every pixel to the nearest True pixel (periodic padding)."""
    m = mask.astype(bool)
    if wrap:
        pw = ((pad, pad), (pad, pad)) if wrap is True else ((0, 0), (pad, pad))
        mp = np.pad(m, pw, mode="wrap")
        d = ndi.distance_transform_edt(~mp)
        return d[pw[0][0]:pw[0][0] + m.shape[0], pw[1][0]:pw[1][0] + m.shape[1]].astype(F32)
    return ndi.distance_transform_edt(~m).astype(F32)


def voronoi(shape, n, seed, dx=None, dy=None, pts=None):
    """Periodic Voronoi.  Returns (F1, edge distance to the cell border, cell id, points)."""
    h, w = shape
    rng = np.random.default_rng(seed)
    if pts is None:
        pts = rng.random((n, 2)) * [w, h]
    tree = cKDTree(pts, boxsize=[w, h])
    yy, xx = grid(h, w)
    if dx is not None:
        xx = xx + dx
        yy = yy + dy
    q = np.stack([np.mod(xx.ravel(), w), np.mod(yy.ravel(), h)], 1)
    q = np.minimum(q, np.array([w, h]) - 1e-3)
    d, idx = tree.query(q, k=2, workers=-1)
    p1 = pts[idx[:, 0]]
    p2 = pts[idx[:, 1]]
    dd = p2 - p1
    dd -= np.round(dd / [w, h]) * [w, h]
    qq = q - p1
    qq -= np.round(qq / [w, h]) * [w, h]
    ln = np.linalg.norm(dd, axis=1) + 1e-6
    # distance from q to the perpendicular bisector of p1-p2
    edge = (0.5 * ln - (qq * dd).sum(1) / ln)
    return (d[:, 0].reshape(h, w).astype(F32), edge.reshape(h, w).astype(F32),
            idx[:, 0].reshape(h, w), pts)


def wrapdist(a, b, period):
    d = np.abs(a - b) % period
    return np.minimum(d, period - d)


def height_to_normal(hgt, strength, wrap=(True, True)):
    """wrap = (wrap_x, wrap_y).  OpenGL convention: +Y (green) points up the image."""
    mode = ["wrap" if wrap[1] else "nearest", "wrap" if wrap[0] else "nearest"]
    dx = ndi.sobel(hgt, axis=1, mode=mode) / 8.0
    dy = ndi.sobel(hgt, axis=0, mode=mode) / 8.0
    n = np.stack([-dx * strength, dy * strength, np.ones_like(hgt)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n * 0.5 + 0.5).astype(F32)


def ao_from_height(hgt, k=1.0, scales=((3, 1.0), (12, 0.6), (40, 0.35)), wrap=True, lo=0.3):
    occ = np.zeros_like(hgt)
    for s, wgt in scales:
        occ += wgt * np.clip(blur(hgt, s, wrap) - hgt, 0, None)
    return np.clip(1.0 - k * occ, lo, 1.0).astype(F32)


def to8(a):
    return (np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def save_jpg(fname, rgb, q=90, sub=2):
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to8(rgb), "RGB").save(OUT / fname, quality=q, subsampling=sub, optimize=True)


def save_png(fname, rgba):
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to8(rgba), "RGBA").save(OUT / fname, optimize=True, compress_level=9)


def finish(name, albedo, height=None, rough=None, ao=None, metal=None, nstrength=1.0,
           wrap=(True, True), ao_k=1.0, alpha=None, normal=None, maps=("normal", "orm")):
    """Write the three PBR maps (albedo clamped to a physically plausible range)."""
    albedo = np.clip(albedo, 0.035, 0.93)
    h, w = albedo.shape[:2]
    if alpha is not None:
        save_png(f"{name}_albedo.png", np.dstack([albedo, np.clip(alpha, 0, 1)]))
    else:
        save_jpg(f"{name}_albedo.jpg", albedo, 90)
    wmode = True if all(wrap) else ("x" if wrap[0] else False)
    if normal is None:
        normal = height_to_normal(height, nstrength, wrap) if height is not None else \
            np.dstack([np.full((h, w), 0.5), np.full((h, w), 0.5), np.ones((h, w))])
    if "normal" in maps:
        save_jpg(f"{name}_normal.jpg", normal, 95, 0)
    if ao is None:
        ao = ao_from_height(height, ao_k, wrap=wmode) if height is not None else np.ones((h, w), F32)
    if rough is None:
        rough = np.full((h, w), 0.8, F32)
    if metal is None:
        metal = np.zeros((h, w), F32)
    if "orm" in maps:
        save_jpg(f"{name}_orm.jpg", np.dstack([ao, np.clip(rough, 0.03, 1), metal]), 90, 0)


# ================================================================================ shared structures
def bricks(shape, course_px, brick_px, mortar_px, nbx, seed, y_offset=0.0, nrows=None):
    """Running-bond brick layout in pixel units.  Returns dict with signed edge distance 'e'
    (>0 inside a brick, in px), brick id, per-brick random, local coords."""
    h, w = shape
    yy, xx = grid(h, w)
    cy = (yy + y_offset) / course_px
    row = np.floor(cy)
    fy = cy - row
    cx = xx / brick_px + 0.5 * (row % 2)
    col = np.floor(cx)
    fx = cx - col
    col = np.mod(col, nbx)
    if nrows:
        row = np.mod(row, nrows)
    bid = (row.astype(np.int64) + 1000) * 97 + col.astype(np.int64)
    ex = np.minimum(fx, 1 - fx) * brick_px
    ey = np.minimum(fy, 1 - fy) * course_px
    e = np.minimum(ex, ey) - mortar_px * 0.5
    r = np.random.default_rng(seed).random((4, 400000)).astype(F32)
    bidm = np.mod(bid, 400000)
    return dict(e=e.astype(F32), id=bidm, r0=r[0][bidm], r1=r[1][bidm], r2=r[2][bidm],
                r3=r[3][bidm], fx=fx.astype(F32), fy=fy.astype(F32), row=row)


def brick_material(shape, layout, k, seed, wrap=True):
    """Weathered red brick colours/height from a brick layout (used by brick_exposed + plaster)."""
    h, w = shape
    e = layout["e"]
    crumble = noise(shape, w / 24, seed + 1, rough=1.2) * 1.6 * k + noise(shape, w / 6, seed + 2, 1.0) * 0.6 * k
    chip = sstep(1.2, 2.6, noise(shape, w / 18, seed + 3, rough=1.4)) * 6 * k   # chipped corners
    ee = e + crumble - chip
    inside = sstep(-0.6, 0.8, ee)
    bevel = sstep(0.0, 4.0 * k, ee)
    # brick body colour: reds, browns, some dark over-fired, some orange
    pal = np.array([[0.56, 0.27, 0.18], [0.48, 0.22, 0.15], [0.62, 0.33, 0.21],
                    [0.40, 0.21, 0.16], [0.58, 0.38, 0.27], [0.33, 0.17, 0.13]], F32)
    pi = np.minimum((layout["r0"] * 6).astype(int), 5)
    base = pal[pi] * (0.88 + 0.24 * layout["r1"])[..., None]
    base = mix(base, base.mean(-1, keepdims=True) * C(1.1, 0.95, 0.9), 0.18)
    fine = noise(shape, w / 3, seed + 4, rough=1.0)
    mott = noise(shape, w / 30, seed + 5, rough=1.8)
    body = base * (1 + 0.07 * fine + 0.08 * mott)[..., None]
    # dark fire-flash on brick ends
    flash = sstep(0.3, 0.0, np.minimum(layout["fx"], 1 - layout["fx"])) * (layout["r2"] > 0.6)
    body = mix(body, body * 0.6, flash * 0.6)
    # pitting / sand inclusions
    pits = sstep(2.3, 3.2, noise(shape, w / 2.5, seed + 6, rough=2.5))
    body = mix(body, body * 0.55, pits)
    mortar_col = C(0.60, 0.58, 0.53) * (1 + 0.08 * noise(shape, w / 2, seed + 7, 1.0))[..., None]
    mortar_col = mix(mortar_col, C(0.45, 0.43, 0.40), sstep(0.5, 2.5, noise(shape, w / 10, seed + 8, 1.5)) * 0.6)
    col = mix(mortar_col, body, inside)
    hgt = (-0.9 + 0.35 * noise(shape, w / 3, seed + 9, 1.0) * 0.3) * (1 - inside) \
        + inside * (bevel * 0.9 + 0.12 * mott + 0.05 * fine - pits * 0.5)
    rough = np.where(inside > 0.5, 0.82 + 0.08 * fine, 0.95).astype(F32)
    return col.astype(F32), hgt.astype(F32), rough, inside


# ====================================================================================== stroke font
def arc(cx, cy, rx, ry, a0, a1, n=14):
    a = np.radians(np.linspace(a0, a1, n))
    return [(cx + rx * math.cos(t), cy - ry * math.sin(t)) for t in a]


FONT = {
    "A": [[(0, 1), (0.35, 0), (0.7, 1)], [(0.14, 0.62), (0.56, 0.62)]],
    "B": [[(0, 1), (0, 0), (0.42, 0), (0.58, 0.12), (0.58, 0.34), (0.42, 0.47), (0, 0.47)],
          [(0.42, 0.47), (0.64, 0.6), (0.64, 0.86), (0.48, 1), (0, 1)]],
    "C": [arc(0.38, 0.5, 0.38, 0.5, 50, 310)],
    "D": [[(0, 0), (0, 1)], [(0, 0), (0.25, 0)] + arc(0.25, 0.5, 0.42, 0.5, 90, -90) + [(0, 1)]],
    "E": [[(0.6, 0), (0, 0), (0, 1), (0.6, 1)], [(0, 0.5), (0.45, 0.5)]],
    "F": [[(0.6, 0), (0, 0), (0, 1)], [(0, 0.5), (0.45, 0.5)]],
    "G": [arc(0.38, 0.5, 0.38, 0.5, 50, 330) + [(0.74, 0.56), (0.42, 0.56)]],
    "H": [[(0, 0), (0, 1)], [(0.6, 0), (0.6, 1)], [(0, 0.5), (0.6, 0.5)]],
    "I": [[(0.08, 0), (0.08, 1)]],
    "J": [[(0.55, 0), (0.55, 0.72)] + arc(0.3, 0.72, 0.25, 0.28, 0, -180, 10)],
    "K": [[(0, 0), (0, 1)], [(0.6, 0), (0, 0.6)], [(0.2, 0.45), (0.64, 1)]],
    "L": [[(0, 0), (0, 1), (0.55, 1)]],
    "M": [[(0, 1), (0, 0), (0.4, 0.6), (0.8, 0), (0.8, 1)]],
    "N": [[(0, 1), (0, 0), (0.6, 1), (0.6, 0)]],
    "O": [arc(0.38, 0.5, 0.38, 0.5, 90, 450, 24)],
    "P": [[(0, 1), (0, 0), (0.4, 0), (0.6, 0.14), (0.6, 0.38), (0.4, 0.52), (0, 0.52)]],
    "Q": [arc(0.38, 0.5, 0.38, 0.5, 90, 450, 24), [(0.42, 0.7), (0.78, 1.05)]],
    "R": [[(0, 1), (0, 0), (0.4, 0), (0.6, 0.14), (0.6, 0.38), (0.4, 0.52), (0, 0.52)],
          [(0.3, 0.52), (0.64, 1)]],
    "S": [[(0.6, 0.12), (0.45, 0), (0.15, 0), (0, 0.15), (0, 0.33), (0.15, 0.46), (0.45, 0.54),
           (0.62, 0.66), (0.62, 0.87), (0.47, 1), (0.15, 1), (0, 0.88)]],
    "T": [[(0, 0), (0.7, 0)], [(0.35, 0), (0.35, 1)]],
    "U": [[(0, 0), (0, 0.68)] + arc(0.3, 0.68, 0.3, 0.32, 180, 360, 12) + [(0.6, 0)]],
    "V": [[(0, 0), (0.35, 1), (0.7, 0)]],
    "W": [[(0, 0), (0.2, 1), (0.45, 0.35), (0.7, 1), (0.9, 0)]],
    "X": [[(0, 0), (0.65, 1)], [(0.65, 0), (0, 1)]],
    "Y": [[(0, 0), (0.35, 0.5), (0.7, 0)], [(0.35, 0.5), (0.35, 1)]],
    "Z": [[(0, 0), (0.65, 0), (0, 1), (0.65, 1)]],
}


def letter_width(ch):
    return max(x for s in FONT[ch] for x, _ in s)


def chaikin(p, it=2):
    p = np.asarray(p, F32)
    for _ in range(it):
        if len(p) < 3:
            return p
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        mid = np.empty((2 * len(q), 2), F32)
        mid[0::2] = q
        mid[1::2] = r
        p = np.vstack([p[:1], mid, p[-1:]])
    return p


def layout_word(word, x0, y0, hgt, rng, spacing=0.18, slant=0.0, jitter=0.0, rot=0.0,
                scale_var=0.0, base_var=0.0):
    """Return a list of letters, each a list of strokes (np arrays of pixel coords)."""
    letters = []
    x = 0.0
    for ch in word:
        if ch == " ":
            x += 0.45
            continue
        sc = 1.0 + rng.uniform(-scale_var, scale_var)
        by = rng.uniform(-base_var, base_var)
        strokes = []
        for s in FONT[ch]:
            p = np.array(s, F32).copy()
            p *= sc
            p[:, 1] += (1 - sc) + by
            p[:, 0] += x + slant * (1 - p[:, 1])
            if jitter:
                p += rng.normal(0, jitter, p.shape)
            strokes.append(p)
        letters.append(strokes)
        x += letter_width(ch) * sc + spacing
    # centre-ish anchor, rotate, scale to pixels
    total = x - spacing
    ca, sa = math.cos(rot), math.sin(rot)
    out = []
    for strokes in letters:
        o = []
        for p in strokes:
            px = (p[:, 0] - total / 2) * hgt
            py = (p[:, 1] - 0.5) * hgt
            o.append(np.stack([x0 + px * ca - py * sa, y0 + px * sa + py * ca], 1))
        out.append(o)
    return out, total * hgt


# ============================================================================ spray paint machinery
def skel_sd(S, polys, attr=False):
    """polys: list of (points (n,2), radius scalar or (n,) array[, attribute (n,)]).  Returns the
    signed distance to the union of round-capped variable-width strokes (negative inside), via EDT
    nearest-skeleton lookup; with attr=True also the attribute of the nearest skeleton pixel."""
    rad = np.zeros((S, S), F32)
    att = np.zeros((S, S), F32)
    any_px = False
    for poly in polys:
        pts, r = poly[0], poly[1]
        av = np.broadcast_to(np.asarray(poly[2] if len(poly) > 2 else 0.0, F32), (max(len(pts), 2),))
        pts = np.asarray(pts, F32)
        if len(pts) == 1:
            pts = np.vstack([pts, pts + 0.01])
        r = np.broadcast_to(np.asarray(r, F32), (len(pts),))
        seg = pts[1:] - pts[:-1]
        ln = np.linalg.norm(seg, axis=1)
        for i in range(len(seg)):
            n = max(2, int(ln[i] * 2) + 1)
            t = np.linspace(0, 1, n, dtype=F32)[:, None]
            q = pts[i] + seg[i] * t
            rr = r[i] + (r[i + 1] - r[i]) * t[:, 0]
            ix = np.clip(np.round(q[:, 0]).astype(int), 0, S - 1)
            iy = np.clip(np.round(q[:, 1]).astype(int), 0, S - 1)
            np.maximum.at(rad, (iy, ix), rr)
            if attr:
                att[iy, ix] = av[i] + (av[i + 1] - av[i]) * t[:, 0]
            any_px = True
    if not any_px:
        return (np.full((S, S), 1e4, F32), att) if attr else np.full((S, S), 1e4, F32)
    d, (iy, ix) = ndi.distance_transform_edt(rad == 0, return_indices=True)
    sd = (d - rad[iy, ix]).astype(F32)
    return (sd, att[iy, ix]) if attr else sd


def mask_sd(mask):
    m = mask.astype(bool)
    return (ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)).astype(F32)


class Canvas:
    """Premultiplied RGBA float canvas for spray painting one atlas cell."""

    def __init__(self, S, seed):
        self.S = S
        self.rgb = np.zeros((S, S, 3), F32)
        self.a = np.zeros((S, S), F32)
        self.rng = np.random.default_rng(seed)
        self.seed = seed

    def paint(self, alpha, color):
        alpha = np.clip(alpha, 0, 1)
        col = np.broadcast_to(np.asarray(color, F32), self.rgb.shape)
        self.rgb = self.rgb * (1 - alpha[..., None]) + col * alpha[..., None]
        self.a = self.a * (1 - alpha) + alpha

    def spray(self, sd, color, soft=0.9, halo=5.0, halo_amt=0.22, speck=0.22, cover=0.12,
              cover_freq=6.0, offset=0.0):
        """Spray-paint coverage from a signed distance (px): soft core edge, overspray haze and
        droplet speckle outside, uneven coverage inside."""
        S = self.S
        self.seed += 1
        sd = sd - offset
        core = np.clip(0.5 - sd / (2 * soft), 0, 1)
        if cover:
            un = noise((S, S), cover_freq, self.seed, rough=1.4)
            streak = noise((S, S), cover_freq * 1.5, self.seed + 7, rough=1.2, aniso=(4, 1),
                           angle=self.rng.uniform(0, math.pi))
            core = core * np.clip(1 - cover * (0.6 * cdf(un) + 0.6 * cdf(streak)), 0.35, 1)
        out = np.clip(sd, 0, None)
        haze = halo_amt * np.exp(-out / max(halo, 0.1))
        dots = (self.rng.random((S, S)) < speck * np.exp(-out / max(halo * 0.8, 0.1))).astype(F32)
        dots *= self.rng.uniform(0.25, 0.85, (S, S)).astype(F32)
        outside = (sd > 0).astype(F32)
        alpha = np.maximum(core, outside * np.clip(haze + dots * (1 - haze), 0, 1))
        self.paint(alpha, color)
        return core

    def result(self):
        a = np.clip(self.a, 0, 1)
        rgb = np.where(a[..., None] > 1e-4, self.rgb / np.maximum(a, 1e-4)[..., None], 0.5)
        return np.clip(rgb, 0, 1), a


def drips_from(mask, rng, n, r_base, length, S, y_bias=None):
    """Pick points on the bottom edge of a paint mask and return drip polylines (pts, radii)."""
    m = mask > 0.5
    below = np.zeros_like(m)
    below[:-3] = m[3:]
    edge = m & ~below
    ys, xs = np.nonzero(edge)
    if len(ys) == 0:
        return []
    wgt = (ys.astype(F32) + 1) ** 2    # prefer lower edges
    wgt /= wgt.sum()
    polys = []
    sel = rng.choice(len(ys), size=min(n, len(ys)), replace=False, p=wgt)
    for i in sel:
        x, y = float(xs[i]), float(ys[i]) - 1.5
        L = length * rng.uniform(0.25, 1.0) ** 1.3 * rng.uniform(0.6, 1.4)
        L = min(L, S - 4 - y)
        if L < 4:
            continue
        r = r_base * rng.uniform(0.55, 1.0)
        nn = max(3, int(L / 3))
        t = np.linspace(0, 1, nn, dtype=F32)
        px = x + np.cumsum(rng.normal(0, 0.12, nn)).astype(F32)
        py = y + t * L
        rr = r * (1.0 - 0.35 * t)
        rr[-1] = r * 1.25          # bead at the end
        polys.append((np.stack([px, py], 1), rr))
    return polys


def tag_path(word, S, rng, cx, cy, hgt, slant=0.45, spacing=0.02, rot=0.0, flourish=True):
    """Connected handstyle path: all strokes of all letters joined, smoothed, with a flourish."""
    letters, width = layout_word(word, cx, cy, hgt, rng, spacing=spacing, slant=slant,
                                 jitter=0.02, rot=rot, scale_var=0.15, base_var=0.1)
    pts = []
    for strokes in letters:
        for s in strokes:
            pts.extend(list(s))
    pts = np.array(pts, F32)
    if flourish:
        # underline swoosh from the last point back under the word
        x_end, y_end = pts[-1]
        x_start = pts[:, 0].min() - hgt * 0.15
        ybase = pts[:, 1].max() + hgt * 0.12
        sw = np.array([[x_end + hgt * 0.15, ybase - hgt * 0.05],
                       [(x_end + x_start) / 2, ybase + hgt * 0.08],
                       [x_start, ybase - hgt * 0.02],
                       [x_start - hgt * 0.1, ybase - hgt * 0.25]], F32)
        pts = np.vstack([pts, sw])
    pts = chaikin(pts, 3)
    return pts


def fit_points(pts_list, S, margin=0.08):
    """Uniformly scale/translate a set of point arrays to fit the cell with a margin."""
    allp = np.vstack([p for p in pts_list])
    lo, hi = allp.min(0), allp.max(0)
    span = (hi - lo).max()
    sc = S * (1 - 2 * margin) / max(span, 1)
    c = (lo + hi) / 2
    return [(p - c) * sc + S / 2 for p in pts_list], sc


# ======================================================================================== materials
@tex("concrete_raw")
def concrete_raw():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    # --- formwork boards: 13 horizontal boards per 2 m
    nb = 13
    bp = S / nb
    bpos = yy / bp
    brow = np.floor(bpos).astype(int) % nb
    bfy = bpos - np.floor(bpos)
    btone = table(11, nb, -1, 1)[brow]
    bsign = np.where(table(12, nb) > 0.5, 1.0, -1.0)[brow]
    seam_d = np.minimum(bfy, 1 - bfy) * bp
    seam = np.exp(-(seam_d / (1.1 * k)) ** 2)
    jx = table(13, nb, 0, S)[brow]
    jon = table(14, nb)[brow] > 0.35
    joint = np.exp(-(wrapdist(xx, jx, S) / (1.0 * k)) ** 2) * jon
    grain = noise(sh, S / 12, 15, rough=1.3, aniso=(14, 1)) * bsign
    grain2 = noise(sh, S / 40, 16, rough=1.6, aniso=(6, 1))
    # --- concrete body
    big = noise(sh, 3, 17, rough=2.6) * 0.7
    mid = noise(sh, 14, 18, rough=1.8) * 0.7
    fine = noise(sh, 300, 19, rough=1.0)
    sand = noise(sh, 700, 20, rough=0.6)
    pits_s = sstep(2.5, 3.3, noise(sh, 420 * 1.0, 21, rough=3.0))
    pits_l = sstep(2.9, 3.6, noise(sh, 160, 22, rough=3.0))
    pits = np.maximum(pits_s, pits_l)
    # --- form-tie holes: 3 x 3 per tile
    tie_h = np.zeros(sh, F32)
    tie_ring = np.zeros(sh, F32)
    rust = np.zeros(sh, F32)
    rng = np.random.default_rng(23)
    for i in range(3):
        for j in range(3):
            cx = (i + 0.5) / 3 * S + rng.normal(0, 3 * k)
            cy = (j + 0.5) / 3 * S + rng.normal(0, 3 * k)
            dx = (xx - cx + S / 2) % S - S / 2
            dy = (yy - cy + S / 2) % S - S / 2
            d = np.sqrt(dx ** 2 + dy ** 2)
            r = 7.5 * k
            plugged = rng.random() < 0.4
            tie_h += sstep(r, r * 0.55, d) * (0.4 if plugged else 1.0)
            tie_ring += np.exp(-((d - r) / (1.5 * k)) ** 2)
            if rng.random() < 0.75:
                L = rng.uniform(40, 160) * k
                wid = r * (0.8 + 1.2 * np.clip(dy / L, 0, 3))
                streak = np.exp(-np.clip(dy, 0, None) / L) * np.exp(-(dx / wid) ** 2) * (dy > -r)
                rust += streak * rng.uniform(0.5, 1.0)
    rust *= 0.55 + 0.45 * cdf(noise(sh, 30, 24, rough=1.2, aniso=(1, 6)))
    rust = np.clip(rust, 0, 1)
    # --- efflorescence: white lime running down from board seams + blooms
    eff_src = seam * (cdf(noise(sh, 8, 25, rough=2.0)) > 0.62)
    eff = np.clip(run_down(eff_src, 40 * k) * 0.35, 0, 1)
    eff = np.clip(eff * cdf(noise(sh, 25, 26, rough=1.3, aniso=(1, 8))) * 1.3, 0, 1)
    eff = np.maximum(eff, 0.55 * sstep(0.75, 0.95, cdf(noise(sh, 5, 27, rough=1.8)) * cdf(mid)))
    # --- grime streaks
    streak = cdf(noise(sh, 18, 28, rough=1.3, aniso=(1, 10)))
    grime = np.clip(sstep(0.62, 1.0, streak) * (0.4 + 0.6 * cdf(noise(sh, 3, 29, 2.0))), 0, 1)

    hgt = (0.25 * big * 0.2 + 0.12 * mid + 0.05 * fine + 0.04 * sand
           + 0.12 * btone + 0.07 * grain + 0.03 * grain2
           + 0.35 * seam + 0.25 * joint - 1.2 * pits - 1.6 * tie_h + 0.2 * tie_ring)
    base = C(0.565, 0.555, 0.525)
    col = base * (1 + 0.06 * big + 0.04 * mid + 0.035 * fine + 0.03 * sand + 0.04 * btone
                  + 0.025 * grain + 0.035 * btone)[..., None]
    col = mix(col, col * C(0.92, 0.95, 1.0), sstep(-0.5, 1.5, noise(sh, 6, 30, 2.0)) * 0.4)
    col = mix(col, col * 0.78, seam * 0.5)
    col = mix(col, C(0.30, 0.29, 0.27), pits * 0.75)
    col = mix(col, C(0.33, 0.31, 0.29), tie_h * 0.85)
    col = mix(col, C(0.30, 0.28, 0.26), grime * 0.2)
    col = mix(col, C(0.48, 0.28, 0.14), rust * 0.65)
    col = mix(col, C(0.84, 0.83, 0.79), eff * 0.55)
    ao = ao_from_height(hgt, 1.0)
    col *= (0.75 + 0.25 * ao)[..., None]
    rough = 0.86 + 0.05 * mid + 0.03 * fine + 0.08 * eff + 0.1 * pits - 0.06 * rust
    finish("concrete_raw", col, hgt, rough, ao=ao, nstrength=2.2 * k)


@tex("concrete_floor")
def concrete_floor():
    S = RES(2048)
    k = S / 2048
    sh = (S, S)
    pxm = S / 4.0
    yy, xx = grid(S, S)
    big = noise(sh, 4, 101, rough=2.2)
    mid = noise(sh, 22, 102, rough=1.6)
    fine = noise(sh, 500, 103, rough=1.0)
    sand = noise(sh, 1400, 104, rough=0.5)
    # trowel swirl marks: warped ridged bands
    wx = noise(sh, 6, 105, 2.0) * 60 * k
    wy = noise(sh, 6, 106, 2.0) * 60 * k
    trowel = warp(1 - np.abs(noise(sh, 30, 107, rough=2.5, aniso=(1, 3), angle=0.6)), wx, wy)
    # --- saw-cut joints along the tile border (4 m grid)
    dj = np.minimum(np.minimum(xx, S - xx), np.minimum(yy, S - yy))
    spall_n = noise(sh, 70, 108, rough=1.2)
    jw = 2.2 * k + np.clip(spall_n, 0, None) * 3.5 * k * (cdf(noise(sh, 8, 109, 2)) > 0.6)
    joint = sstep(jw + 1.0 * k, jw - 0.5 * k, dj)
    spall = sstep(jw + 6 * k, jw, dj) * sstep(0.6, 1.4, spall_n) * 0.8
    # --- crack network: primary (warped Voronoi), secondary hairlines
    cwx = noise(sh, 5, 110, 2.0) * 70 * k + noise(sh, 160, 111, 2.0) * 1.6 * k
    cwy = noise(sh, 5, 112, 2.0) * 70 * k + noise(sh, 160, 113, 2.0) * 1.6 * k
    _, e1, _, _ = voronoi(sh, 16, 114, cwx, cwy)
    width1 = (0.9 + 2.2 * cdf(noise(sh, 10, 115, 2.2)) ** 2) * k
    act1 = sstep(-0.6, -0.2, noise(sh, 5, 116, 2.0))
    crack1 = sstep(width1 + 0.8 * k, width1 * 0.3, e1) * act1
    _, e2, _, _ = voronoi(sh, 70, 117, cwx * 0.7 + noise(sh, 12, 118, 2.2) * 12 * k,
                          cwy * 0.7 + noise(sh, 12, 119, 2.2) * 12 * k)
    act2 = sstep(0.8, 0.92, cdf(noise(sh, 9, 120, 2.0)))
    crack2 = sstep(1.0 * k, 0.2 * k, e2) * act2 * 0.6
    cracks = np.clip(np.maximum(crack1, crack2), 0, 1)
    crack_dirt = np.clip(blur(cracks, 4 * k) * 3.0, 0, 1)
    crack_spall = sstep(1.0, 1.8, spall_n) * np.clip(blur(crack1, 4 * k) * 4, 0, 1)
    # --- footpath wear (periodic winding band)
    py = S * (0.55 + 0.11 * np.sin(2 * math.pi * xx / S) + 0.04 * np.sin(4 * math.pi * xx / S + 1.3))
    dpath = wrapdist(yy, py, S)
    path = sstep(0.55 * pxm, 0.12 * pxm, dpath + noise(sh, 12, 121, 1.6) * 0.12 * pxm)
    path *= 0.55 + 0.45 * cdf(noise(sh, 20, 122, 1.5))
    # --- dust build-up
    dust = cdf(noise(sh, 5, 123, 2.0)) * 0.7 + 0.3 * cdf(mid)
    dust = sstep(0.35, 0.85, dust) * (1 - path * 0.9)
    dust = np.clip(dust + crack_dirt * 0.3 + sstep(10 * k, 0, dj) * 0.4, 0, 1)
    # --- oil / liquid stains with darker rims
    rng = np.random.default_rng(124)
    oil = np.zeros(sh, F32)
    oil_rim = np.zeros(sh, F32)
    wn = noise(sh, 10, 125, 3.0) + 0.15 * noise(sh, 40, 1125, 2.4)
    for _ in range(6):
        cx, cy = rng.uniform(0, S, 2)
        r = rng.uniform(0.12, 0.45) * pxm
        dx = (xx - cx + S / 2) % S - S / 2
        dy = (yy - cy + S / 2) % S - S / 2
        f = np.sqrt((dx / rng.uniform(0.6, 1.4)) ** 2 + dy ** 2) / r + wn * 0.18
        oil = np.maximum(oil, sstep(1.0, 0.9, f) * rng.uniform(0.45, 0.85) * (0.8 + 0.2 * sstep(0.3, 0.95, f)))
        oil_rim = np.maximum(oil_rim, np.exp(-((f - 0.96) / 0.035) ** 2) * 0.3)
    # paint splatter (old white / rust-red drops)
    splat_w = sstep(2.9, 3.4, noise(sh, 200, 126, 3.0)) * (cdf(noise(sh, 3, 127, 2)) > 0.75)
    splat_r = sstep(2.9, 3.4, noise(sh, 200, 128, 3.0)) * (cdf(noise(sh, 3, 129, 2)) > 0.8)
    # --- faded yellow floor line (vertical, at u = 0.72)
    lx = 0.72 * S + noise(sh, 3, 130, 2.0, aniso=(1, 5)) * 2 * k
    ld = np.abs(xx - lx) + noise(sh, 150, 131, 1.2) * 1.5 * k
    line = sstep(0.045 * pxm + 1, 0.045 * pxm - 1, ld)
    line *= sstep(0.25, 0.75, cdf(noise(sh, 40, 132, 1.3)) - path * 0.5 + 0.15)
    # --- tyre / shoe scuff marks
    scuff = np.zeros(sh, F32)
    for i, ang in enumerate([0.3, 1.9, 2.6]):
        sn = noise(sh, 60, 133 + i, rough=2.0, aniso=(12, 1), angle=ang)
        scuff = np.maximum(scuff, sstep(2.4, 3.2, sn))
    scuff *= 0.5 + path * 0.5
    # --- grit
    grit_n = noise(sh, 900 * k + 1, 136, rough=3.0)
    grit = sstep(2.8, 3.4, grit_n) * (0.4 + dust)
    grit_tone = cdf(noise(sh, 900, 137, 0.5))
    # --- power-trowel swirl arcs (faint sheen + tone) and aggregate pop-outs
    arcs = np.zeros(sh, F32)
    for _ in range(36):
        cx, cy = rng.uniform(0, S, 2)
        R = rng.uniform(0.3, 0.7) * pxm
        ax = (xx - cx + S / 2) % S - S / 2
        ay = (yy - cy + S / 2) % S - S / 2
        d = np.sqrt(ax * ax + ay * ay)
        sel = np.cos(np.arctan2(ay, ax) - rng.uniform(0, 2 * math.pi)) > rng.uniform(-0.2, 0.5)
        arcs += np.exp(-((d - R) / (0.025 * pxm)) ** 2) * sel * rng.uniform(0.3, 1.0)
    arcs = np.clip(arcs, 0, 1) * (1 - path * 0.6)
    popout = sstep(3.1, 3.6, noise(sh, 220, 1138, 3.0))
    # --- exposed aggregate in worn path
    agg = sstep(0.8, 1.6, noise(sh, 260, 138, 2.6)) * path * 0.8

    hgt = (0.1 * big * 0.3 + 0.08 * mid + 0.05 * fine + 0.03 * sand + 0.05 * trowel
           - 1.6 * cracks - 0.5 * crack_spall - 2.0 * joint - 0.6 * spall
           + 0.5 * grit + 0.15 * agg + 0.06 * dust - 0.8 * popout + 0.04 * arcs)
    base = C(0.52, 0.50, 0.465)
    col = base * (1 + 0.06 * big + 0.025 * mid + 0.025 * fine + 0.035 * sand + 0.02 * trowel + 0.03 * arcs)[..., None]
    col = mix(col, col * C(1.03, 0.98, 0.92), cdf(noise(sh, 3, 139, 2)) * 0.5)
    col = mix(col, col * 0.8 * C(0.95, 0.97, 1.0), path * 0.55)                  # polished/darker
    col = mix(col, C(0.60, 0.59, 0.56), agg)
    col = mix(col, C(0.64, 0.61, 0.55) * (1 + 0.05 * fine)[..., None], dust * 0.45)
    col = mix(col, C(0.28, 0.27, 0.25), popout * 0.8)
    col = mix(col, C(0.73, 0.60, 0.24) * (1 + 0.05 * fine)[..., None], line * 0.75)
    col = mix(col, C(0.80, 0.79, 0.74), splat_w * 0.8)
    col = mix(col, C(0.50, 0.24, 0.17), splat_r * 0.8)
    col = mix(col, C(0.20, 0.19, 0.18), oil * 0.7)
    col = mix(col, C(0.16, 0.15, 0.14), oil_rim * oil.clip(0.3, 1))
    col = mix(col, C(0.20, 0.19, 0.18), scuff * 0.35)
    col = mix(col, C(0.30, 0.28, 0.25), crack_dirt * 0.45)
    col = mix(col, C(0.12, 0.11, 0.10), cracks * 0.95)
    col = mix(col, C(0.18, 0.16, 0.14), joint * 0.9)
    col = mix(col, C(0.6, 0.58, 0.54), spall * 0.4 + crack_spall * 0.25)
    col = mix(col, mix(C(0.3, 0.28, 0.26), C(0.75, 0.72, 0.66), grit_tone), grit * 0.9)
    ao = ao_from_height(hgt, 0.8)
    col *= (0.78 + 0.22 * ao)[..., None]
    rough = (0.80 + 0.05 * mid + 0.03 * fine + 0.04 * trowel
             - 0.22 * path + 0.14 * dust - 0.3 * oil + 0.1 * cracks - 0.08 * line - 0.07 * arcs
             + 0.05 * crack_dirt)
    rough = np.clip(rough, 0.5, 0.97)
    finish("concrete_floor", col, hgt, rough, ao=ao, nstrength=2.0 * k)


def handprint(draw, cx, cy, s, ang, val):
    """Draw a rough hand (palm + fingers) into a PIL 'L' image."""
    ca, sa = math.cos(ang), math.sin(ang)

    def P(x, y):
        return (cx + (x * ca - y * sa) * s, cy + (x * sa + y * ca) * s)
    pts = [P(math.cos(t) * 0.42, math.sin(t) * 0.5 + 0.2) for t in np.linspace(0, 2 * math.pi, 20)]
    draw.polygon(pts, fill=val)
    fingers = [(-0.3, -0.25, -0.38, -0.8), (-0.1, -0.3, -0.12, -1.0), (0.1, -0.3, 0.12, -1.05),
               (0.28, -0.25, 0.36, -0.85), (0.4, 0.15, 0.85, -0.2)]
    for x0, y0, x1, y1 in fingers:
        w = int(max(1, 0.2 * s))
        draw.line([P(x0, y0), P(x1, y1)], fill=val, width=w)
        ex, ey = P(x1, y1)
        draw.ellipse([ex - w / 2, ey - w / 2, ex + w / 2, ey + w / 2], fill=val)


@tex("plaster_wall")
def plaster_wall():
    S = RES(2048)
    k = S / 2048
    H = W = S
    sh = (H, W)
    pxm_x = W / 4.0
    pxm_y = H / 4.2
    yy, xx = grid(H, W)
    ym = 4.2 * (1.0 - (yy + 0.5) / H)       # metres above floor
    ytop = 4.2 - ym                           # metres below ceiling
    rng = np.random.default_rng(201)

    # ------------------------------------------------------------------ layer stack masks
    n1 = noise(sh, 3, 202, rough=2.0)
    n2 = noise(sh, 11, 203, rough=1.6)
    n3 = noise(sh, 70, 204, rough=1.1)
    n4 = noise(sh, 260, 205, rough=0.9)
    dx = noise(sh, 7, 206, 2.0) * 28 * k
    dy = noise(sh, 7, 207, 2.0) * 28 * k
    D = warp(0.65 * n1 + 0.4 * n2, dx, dy) + 0.09 * n3 + 0.03 * n4
    D += 1.0 * np.exp(-ym / 0.45) + 0.55 * np.exp(-ytop / 0.7) - 0.25 * sstep(1.2, 2.2, ym) * sstep(3.4, 2.6, ym)
    t1 = np.quantile(D, 0.79)
    t2 = np.quantile(D, 0.875)
    # flakes: polygonal paint chips near the damage front
    nflake = int((W / (11 * k)) * (H / (11 * k)))
    _, fe, fid, fpts = voronoi(sh, nflake, 208)
    pix = np.clip(fpts.astype(int), 0, [W - 1, H - 1])
    Dc = D[pix[:, 1], pix[:, 0]]
    frand = np.random.default_rng(209).random(len(fpts)).astype(F32)
    pr = np.clip((Dc - (t1 - 0.25)) / 0.25, 0, 1) ** 1.8 * 0.65
    flake_lost = (frand < pr)[fid]
    lost1 = (D > t1) | flake_lost
    lost1 = ndi.binary_opening(lost1, iterations=1)
    lost0 = D > t2
    D2 = D + 1.1 * noise(sh, 2.5, 210, rough=3.0)
    brick_zone = ndi.binary_dilation(lost0, iterations=3) & (D2 > np.quantile(D2, 0.95))
    brick_zone = ndi.binary_closing(brick_zone, iterations=4)
    # rendering-friendly soft masks (thin antialias, keep edges sharp)
    P1 = blur((~lost1).astype(F32), 0.6 * k, "x")     # top paint present
    P0 = blur((~lost0).astype(F32), 0.6 * k, "x")     # old paint layer present
    RB = blur(brick_zone.astype(F32), 0.8 * k, "x")   # brick exposed
    # craquelure in paint close to damage
    craq = sstep(1.2 * k, 0.2 * k, fe) * sstep(t1 - 0.55, t1 - 0.1, D) * (cdf(n2) > 0.35)
    # curled rims (paint side) and shadow gap (exposed side)
    d_in = dist_to(lost1, wrap="x", pad=24)          # distance from paint px to lost region
    d_out = dist_to(~lost1, wrap="x", pad=24)
    curl = cdf(noise(sh, 40, 211, 1.4))
    rim = np.exp(-d_in / (2.2 * k)) * (~lost1) * sstep(0.35, 0.8, curl)
    gap = np.exp(-d_out / (3.0 * k)) * lost1 * sstep(0.35, 0.8, curl)

    # ------------------------------------------------------------------ layer colours
    # bricks (18 per 4 m horizontally, 7.5 cm courses, in physical pixels)
    lay = bricks(sh, 0.075 * pxm_y, W / 18, 0.011 * pxm_x, 18, 212, y_offset=0.0)
    bcol, bh, brough, binside = brick_material(sh, lay, k, 213)
    # render: grey sand-cement, coarse
    rfine = noise(sh, 600, 214, rough=0.7)
    rmid = noise(sh, 40, 215, rough=1.5)
    render = C(0.56, 0.545, 0.51) * (1 + 0.06 * rfine + 0.05 * rmid + 0.05 * n1)[..., None]
    render = mix(render, C(0.45, 0.43, 0.40), sstep(0.5, 2.0, n3) * 0.3)
    # old under-layer paint: pale blue-grey
    oldp = C(0.68, 0.69, 0.655) * (1 + 0.03 * rfine + 0.04 * rmid)[..., None]
    # top paint: green dado below 1.25 m, cream above, dark line at the top of the dado
    edge = 1.25 + 0.004 * noise(sh, 30, 216, 2.0, aniso=(1, 50))
    dado = sstep(edge + 0.002, edge - 0.002, ym)
    dline = sstep(edge + 0.017, edge + 0.013, ym) * (1 - dado)
    cream = C(0.80, 0.765, 0.65)
    green = C(0.52, 0.62, 0.51)
    line_c = C(0.22, 0.33, 0.26)
    pv = (1 + 0.025 * rmid + 0.012 * rfine + 0.04 * n1)[..., None]
    top = mix(cream * pv, green * pv, dado)
    top = mix(top, line_c * pv, dline)
    # yellowing of cream toward ceiling (nicotine/age) and fading of green
    top = mix(top, top * C(0.96, 0.9, 0.75), sstep(1.3, 4.2, ym)[..., None] * (1 - dado)[..., None] * 0.6)
    top = mix(top, top * C(1.05, 1.03, 0.98), cdf(noise(sh, 4, 217, 2.0)) * dado * 0.5)
    rimcol = top * 1.1 + 0.05
    top = mix(top, np.clip(rimcol, 0, 1), rim * 0.9)
    top = mix(top, top * 0.62, craq * 0.6)

    bcol = mix(bcol, bcol * C(0.82, 0.86, 0.9) + 0.04, 0.35)              # dusty, render residue
    bcol = mix(bcol, render, sstep(0.55, 0.95, cdf(noise(sh, 60, 1213, 1.4))) * 0.7)
    col = mix(bcol, render, 1 - RB)
    col = mix(col, oldp, P0 * (1 - RB))
    col = mix(col, top, P1 * (1 - RB))
    col = mix(col, col * 0.55, gap * 0.8)
    # render in recently exposed places shows paint stain/fresh lighter areas
    hgt = (0.08 * rmid + 0.04 * rfine + 0.02 * n3) * (1 - RB) \
        + (-0.75 + 0.55 * bh) * RB + 0.22 * P0 * (1 - RB) + 0.28 * P1 * (1 - RB) \
        + 0.45 * rim - 0.15 * craq + 0.02 * (1 - dado) * dline

    # ------------------------------------------------------------------ dirt & water
    # rising damp band with salt tide line
    dn = noise(sh, 5, 218, 3.0)[:1]          # 1-D (along u) smooth scalloped tide height
    damp_top = 0.36 + 0.09 * dn + 0.012 * noise(sh, 40, 219, 2.5)[:1]
    damp = sstep(damp_top + 0.02, damp_top - 0.12, ym)
    tide = np.exp(-((ym - damp_top) / 0.02) ** 2) * (0.6 + 0.4 * cdf(noise(sh, 30, 1219, 1.6)))
    salt = np.exp(-((ym - damp_top - 0.035) / 0.025) ** 2) * cdf(noise(sh, 40, 220, 1.3))
    floor_grime = sstep(0.12, 0.0, ym)
    col = mix(col, col * C(0.72, 0.68, 0.62), damp * 0.8)
    col = mix(col, col * C(0.66, 0.62, 0.55), tide * 0.5)
    col = mix(col, C(0.82, 0.80, 0.74), salt * 0.35)
    col = mix(col, C(0.24, 0.22, 0.19), floor_grime * 0.6)
    # water stains from the ceiling with tide lines + drip runs
    wn = noise(sh, 12, 221, 1.6)
    stain = np.zeros(sh, F32)
    tides = np.zeros(sh, F32)
    for i in range(4):
        sx = rng.uniform(0, W)
        swd = rng.uniform(0.22, 0.55) * pxm_x
        L = rng.uniform(0.9, 2.6)
        ddx = ((xx - sx + W / 2) % W - W / 2) / swd
        lev = ytop / L + 0.7 * ddx ** 2 + wn * 0.12
        inside = sstep(1.02, 0.96, lev)
        stain = np.maximum(stain, inside * (0.55 + 0.45 * cdf(noise(sh, 20, 222 + i, 1.4))))
        for lv, a in ((1.0, 1.0), (0.82, 0.55), (0.64, 0.35)):
            tides = np.maximum(tides, np.exp(-((lev - lv) / 0.012) ** 2) * a * (1 - 0.5 * (lv < 1)))
    cols_ = sstep(0.86, 0.95, cdf(noise(sh, 90, 226, 1.6, aniso=(1, 40))))
    runs = np.clip(run_down(cols_ * sstep(0.3, 0.8, tides) * stain.clip(0.5, 1), 0.5 * pxm_y) * 0.35, 0, 1)
    runs *= sstep(0.3, 0.7, cdf(noise(sh, 60, 227, 1.2, aniso=(1, 12))))
    col = mix(col, col * C(0.86, 0.78, 0.62), stain * 0.55)
    col = mix(col, col * C(0.55, 0.45, 0.32), tides * 0.9)
    col = mix(col, col * C(0.75, 0.68, 0.55), runs * 0.6)
    # vertical grime streaks over the whole wall
    vs = cdf(noise(sh, 20, 228, 1.3, aniso=(1, 14)))
    col = mix(col, col * C(0.80, 0.77, 0.72), sstep(0.7, 1.0, vs) * 0.4)
    # soot near the ceiling
    soot = np.exp(-ytop / 0.45) * (0.5 + 0.5 * cdf(noise(sh, 5, 229, 2.0, aniso=(1, 3))))
    soot += 0.5 * np.exp(-ytop / 1.4) * sstep(0.6, 0.95, cdf(noise(sh, 3, 230, 2.2, aniso=(1, 2))))
    soot = np.clip(soot, 0, 1)
    col = mix(col, C(0.16, 0.15, 0.14), soot * 0.6)
    # handprints and scuffs (0.8 - 1.6 m), shoe scuffs low
    img = Image.new("L", (W * 3, H), 0)
    dr = ImageDraw.Draw(img)
    for _ in range(8):
        hx = rng.uniform(0, W)
        hy = (4.2 - rng.uniform(0.85, 1.65)) * pxm_y
        for off in (0, W, 2 * W):
            handprint(dr, hx + off, hy, rng.uniform(0.085, 0.1) * pxm_x, rng.uniform(-0.7, 0.7), int(rng.uniform(70, 170)))
    hp = np.asarray(img, F32) / 255.0
    hp = np.maximum(np.maximum(hp[:, :W], hp[:, W:2 * W]), hp[:, 2 * W:])
    hp = blur(hp, 1.2 * k, "x") * sstep(0.25, 0.7, cdf(noise(sh, 70, 231, 1.6)))
    sc = sstep(2.7, 3.4, noise(sh, 30, 232, 2.2, aniso=(10, 1))) * sstep(0.7, 0.9, ym) * sstep(1.7, 1.5, ym)
    shoe = sstep(2.2, 3.0, noise(sh, 40, 233, 2.2, aniso=(8, 1), angle=0.1)) * sstep(0.55, 0.3, ym)
    col = mix(col, C(0.17, 0.15, 0.13), np.clip(hp * 0.8 + sc * 0.4 + shoe * 0.6, 0, 1))
    # dust settled on the dado line ledge
    col = mix(col, C(0.48, 0.45, 0.40), dline * 0.2)

    ao = ao_from_height(hgt, 1.0, wrap="x")
    col *= (0.72 + 0.28 * ao)[..., None]
    rough = np.where(dado > 0.5, 0.6, 0.84).astype(F32) + 0.03 * rmid
    rough = rough * P1 + (1 - P1) * 0.93
    rough = np.where(dline > 0.5, 0.52, rough)
    rough = mix(rough[..., None], brough[..., None], RB[..., None])[..., 0]
    rough = rough + 0.1 * soot + 0.08 * damp - 0.2 * hp + 0.04 * stain
    rough = np.clip(rough, 0.45, 0.98)
    finish("plaster_wall", col, hgt, rough, ao=ao, nstrength=4.0 * k, wrap=(True, False))


@tex("brick_exposed")
def brick_exposed():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    lay = bricks(sh, S / 26, S / 9, 2.6 * k * 2.0, 9, 301, nrows=26)
    col, hgt, rough, inside = brick_material(sh, lay, k * 1.0, 302)
    # deeper, crumbly recessed mortar
    mort = 1 - inside
    mgrain = noise(sh, 500, 303, rough=0.8)
    hgt = hgt - mort * (0.4 + 0.3 * cdf(noise(sh, 40, 304, 1.4))) + mort * 0.12 * mgrain
    # soot from above (dark plume-like regions)
    soot = sstep(0.45, 0.95, cdf(noise(sh, 3, 305, 2.4, aniso=(1, 2.5))) * 0.75 + 0.25 * cdf(noise(sh, 12, 306, 1.6)))
    col = mix(col, C(0.14, 0.12, 0.11), soot * 0.55)
    # lime streaks running down from mortar joints
    src = mort * sstep(0.9, 0.98, cdf(noise(sh, 30, 307, 1.4)))
    lime = np.clip(run_down(src, 40 * k) * 0.15, 0, 1) * cdf(noise(sh, 40, 308, 1.2, aniso=(1, 10)))
    lime = np.maximum(lime, 0.6 * sstep(0.82, 0.97, cdf(noise(sh, 6, 309, 1.8))) * cdf(noise(sh, 60, 310, 1.0)))
    col = mix(col, C(0.82, 0.80, 0.75), lime * 0.55)
    # general grime + green-black algae low spots
    grime = cdf(noise(sh, 5, 311, 2.0))
    col = mix(col, col * C(0.75, 0.72, 0.68), grime * 0.5)
    ao = ao_from_height(hgt, 1.2)
    col *= (0.65 + 0.35 * ao)[..., None]
    rough = np.clip(rough + 0.05 * lime + 0.05 * soot, 0.6, 1)
    finish("brick_exposed", col, hgt, rough, ao=ao, nstrength=3.5 * k)


@tex("tiles_wall")
def tiles_wall():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    n = 10
    T = S / n
    tx = np.floor(xx / T).astype(int) % n
    ty = np.floor(yy / T).astype(int) % n
    fx = xx / T - np.floor(xx / T)
    fy = yy / T - np.floor(yy / T)
    e = np.minimum(np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy)) * T - 1.4 * k
    tid = ty * n + tx
    rng = np.random.default_rng(401)
    trnd = rng.random((6, n * n)).astype(F32)
    missing_t = trnd[0] < 0.04
    missing_t[[23, 24, 34, 67]] = True       # a cluster of missing tiles + a single one
    cracked_t = (trnd[1] < 0.14) & ~missing_t
    shard_n = noise(sh, 40, 402, 1.3)
    missing = missing_t[tid] & ~((e < (5 + 9 * cdf(shard_n)) * k) & (shard_n > 0.4))
    tile_in = sstep(-0.3, 0.7, e) * ~missing
    bevel = sstep(0, 3.5 * k, e)
    # cracks via jagged PIL lines
    img = Image.new("L", (S, S), 0)
    dr = ImageDraw.Draw(img)
    for t in np.nonzero(cracked_t)[0]:
        x0, y0 = (t % n) * T, (t // n) * T
        for _ in range(rng.integers(1, 3)):
            a = rng.uniform(0, T, 2)
            side = rng.integers(0, 4)
            p0 = [(x0 + a[0], y0), (x0 + a[0], y0 + T), (x0, y0 + a[1]), (x0 + T, y0 + a[1])][side]
            p1 = [(x0 + a[1], y0 + T), (x0 + a[1], y0), (x0 + T, y0 + a[0]), (x0, y0 + a[0])][side]
            pts = [p0]
            for s in np.linspace(0, 1, 9)[1:]:
                pts.append((p0[0] + (p1[0] - p0[0]) * s + rng.normal(0, 2.5 * k),
                            p0[1] + (p1[1] - p0[1]) * s + rng.normal(0, 2.5 * k)))
            dr.line(pts, fill=255, width=max(1, int(1.3 * k)))
    crack = blur(np.asarray(img, F32) / 255.0, 0.6 * k) * (tile_in > 0.5)
    # adhesive with notched trowel ridges in missing spots
    ang = (trnd[2] * math.pi)[tid]
    comb = 0.5 + 0.5 * np.sin((xx * np.cos(ang) + yy * np.sin(ang)) / (2.2 * k) + noise(sh, 20, 415, 2.0) * 0.8)
    adh_n = noise(sh, 60, 403, 1.3)
    adhesive = sstep(0.45, 0.6, comb + 0.15 * adh_n) * sstep(0.2, 0.3, cdf(noise(sh, 6, 404, 2.0)))
    concrete = C(0.50, 0.49, 0.46) * (1 + 0.08 * noise(sh, 400, 405, 0.8))[..., None]
    adh_col = C(0.66, 0.64, 0.58) * (1 + 0.05 * adh_n)[..., None]
    hole = mix(concrete, adh_col, adhesive)
    # tile glaze colour, slight per-tile variation, crazing
    glaze = C(0.86, 0.85, 0.80) * (0.95 + 0.07 * trnd[3])[tid][..., None]
    glaze = mix(glaze, glaze * C(0.97, 0.95, 0.88), trnd[4][tid] * 0.6)
    _, ce, _, _ = voronoi(sh, 2200, 406)
    craze = sstep(0.8 * k, 0.0, ce) * 0.3 * (cdf(noise(sh, 6, 407, 2)) > 0.4)
    grout = C(0.42, 0.40, 0.36) * (1 + 0.08 * noise(sh, 300, 408, 1.0))[..., None]
    grout = mix(grout, C(0.28, 0.26, 0.23), cdf(noise(sh, 8, 409, 2.0)) * 0.6)
    col = mix(hole, grout, (e > -T) & ~missing)
    col = mix(col, glaze, tile_in)
    col = mix(col, col * 0.75, craze * tile_in)
    col = mix(col, C(0.22, 0.2, 0.18), crack * 0.9)
    # grime: patches, vertical drips, dirt near bevel/grout
    grime = sstep(0.3, 0.95, cdf(noise(sh, 4, 410, 2.0)) * 0.6 + 0.4 * cdf(noise(sh, 20, 411, 1.5)))
    drips = sstep(0.6, 1.0, cdf(noise(sh, 30, 412, 1.4, aniso=(1, 12)))) * cdf(noise(sh, 3, 413, 2))
    edge_dirt = (1 - bevel) * tile_in
    col = mix(col, col * C(0.70, 0.64, 0.55), grime * 0.55 * tile_in)
    col = mix(col, col * C(0.66, 0.62, 0.56), drips * 0.35)
    col = mix(col, col * C(0.75, 0.72, 0.66), edge_dirt * 0.5)
    hgt = tile_in * (0.6 + 0.4 * bevel) - 0.2 * (1 - tile_in) - missing * (0.6 - 0.25 * adhesive) - crack * 0.5
    hgt = hgt + 0.02 * noise(sh, 6, 414, 2.0) * tile_in
    ao = ao_from_height(hgt, 1.0)
    col *= (0.72 + 0.28 * ao)[..., None]
    rough = tile_in * (0.16 + 0.32 * grime + 0.25 * drips) + (1 - tile_in) * 0.92
    rough = np.clip(rough + crack * 0.4, 0.08, 1)
    finish("tiles_wall", col, hgt, rough, ao=ao, nstrength=4.0 * k)


@tex("steel_rusty")
def steel_rusty():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    n1 = noise(sh, 4, 501, 2.0)
    n2 = noise(sh, 16, 502, 1.5)
    n3 = noise(sh, 90, 503, 1.1)
    wx = noise(sh, 6, 504, 2.0) * 25 * k
    wy = noise(sh, 6, 505, 2.0) * 25 * k
    D = warp(0.6 * n1 + 0.5 * n2, wx, wy) + 0.18 * n3
    t1, t2 = np.quantile(D, 0.66), np.quantile(D, 0.76)
    lost = D > t1                        # top paint lost
    lost_p = D > t2                      # primer lost
    P = blur((~lost).astype(F32), 0.6 * k)
    PP = blur((~lost_p).astype(F32), 0.6 * k)
    d_in = dist_to(lost, pad=24)
    rim = np.exp(-d_in / (2.0 * k)) * (~lost)
    # blisters: rust bubbling under paint near chips
    blist = sstep(1.0, 2.2, noise(sh, 70, 506, 2.4)) * sstep(t1 - 0.5, t1 - 0.05, D) * (~lost)
    # rust colour field
    rn = noise(sh, 60, 507, 1.2)
    rf = noise(sh, 400, 508, 0.8)
    rust = mix(C(0.42, 0.20, 0.09), C(0.62, 0.34, 0.14), cdf(rn))
    rust = mix(rust, C(0.25, 0.13, 0.08), sstep(0.5, 2.0, noise(sh, 25, 509, 1.5)) * 0.8)
    rust = mix(rust, C(0.70, 0.45, 0.22), sstep(1.2, 2.5, rf) * 0.6)
    pits = sstep(2.0, 3.0, noise(sh, 350, 510, 2.8)) * (1 - PP)
    bare = sstep(0.6, 1.4, noise(sh, 30, 511, 1.6)) * lost_p * (D < t2 + 0.25)
    steel = C(0.55, 0.56, 0.57) * (1 + 0.06 * noise(sh, 200, 512, 1.0, aniso=(6, 1)))[..., None]
    primer = C(0.46, 0.21, 0.14) * (1 + 0.05 * n3)[..., None]
    paint = mix(C(0.20, 0.29, 0.24), C(0.33, 0.35, 0.33), sstep(-0.5, 1.0, noise(sh, 3, 513, 2.2)))
    paint = paint * (1 + 0.04 * n3 + 0.03 * n2)[..., None]
    paint = mix(paint, paint * C(1.15, 1.12, 1.05) + 0.03, sstep(0.3, 1.0, cdf(n1)) * 0.3)  # chalky fade
    col = mix(rust, steel, bare)
    col = mix(col, primer, PP * (1 - P))
    col = mix(col, paint, P)
    col = mix(col, paint * 1.12, rim * 0.5)
    col = mix(col, rust, blist * 0.7)
    # rust bleed staining below chips
    bleed = np.clip(run_down(1 - P, 60 * k) / (25 * k), 0, 1) * cdf(noise(sh, 40, 514, 1.2, aniso=(1, 10)))
    halo = np.clip(blur(1 - P, 6 * k) * 2, 0, 1) * P
    col = mix(col, col * C(0.95, 0.70, 0.5), np.clip(bleed * P * 0.8 + halo * 0.5, 0, 1))
    col = mix(col, C(0.15, 0.09, 0.06), pits * 0.8)
    hgt = (0.5 * P + 0.25 * PP + 0.3 * rim + 0.6 * blist
           + (1 - PP) * (0.15 * rn + 0.08 * rf) - pits * 0.8 + 0.02 * n2)
    metal = np.clip(bare * (1 - P) * 0.95, 0, 1)
    rough = P * (0.55 + 0.1 * n3) + (1 - P) * (0.88 + 0.06 * rf)
    rough = mix(rough[..., None], np.full_like(rough, 0.42)[..., None], bare[..., None] * (1 - P[..., None]))[..., 0]
    ao = ao_from_height(hgt, 1.0)
    col *= (0.75 + 0.25 * ao)[..., None]
    finish("steel_rusty", col, hgt, rough, ao=ao, metal=metal, nstrength=3.0 * k)


@tex("wood_plank")
def wood_plank():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    n = 8
    pw = S / n
    pid = (np.floor(yy / pw).astype(int)) % n
    fy = yy / pw - np.floor(yy / pw)
    rng = np.random.default_rng(601)
    pr = rng.random((8, n)).astype(F32)
    gap_w = (2.0 + 3.0 * pr[0]) * k
    dgap = np.minimum(fy, 1 - fy) * pw
    gap = sstep(gap_w[pid] * 0.5 + 1.0, gap_w[pid] * 0.5 - 0.5, dgap)
    # grain rings flowing along x
    W1 = noise(sh, 3, 602, 2.2, aniso=(6, 1)) * 18 * k + noise(sh, 15, 603, 1.6, aniso=(5, 1)) * 4 * k
    period = (9 + 8 * pr[1])[pid] * k
    ring = (yy + W1 + pr[2][pid] * 100) / period
    rf = ring - np.floor(ring)
    late = sstep(0.75, 0.92, rf) * sstep(1.0, 0.94, rf)
    fibers = noise(sh, S / 6, 604, 1.2, aniso=(25, 1))
    # butt joints: one per plank at a random x
    jx = pr[3] * S
    djx = wrapdist(xx, jx[pid], S)
    has_j = pr[4] > 0.25
    joint = sstep(2.5 * k, 1.0 * k, djx) * has_j[pid]
    # cracks along grain + end checks near joints
    crk_n = noise(sh, 30, 605, 1.6, aniso=(30, 1))
    cracks = sstep(2.4, 2.9, crk_n) * (1 - gap)
    checks = sstep(2.0, 2.6, noise(sh, 60, 606, 1.4, aniso=(10, 1))) * sstep(70 * k, 10 * k, djx) * has_j[pid]
    cracks = np.clip(cracks + checks, 0, 1)
    # nails: 2 near each joint + 2 per plank elsewhere
    nails = np.zeros(sh, F32)
    stain = np.zeros(sh, F32)
    for p in range(n):
        xs = [rng.uniform(0, S), rng.uniform(0, S)]
        if has_j[p]:
            xs += [jx[p] - 12 * k, jx[p] + 12 * k]
        for x in xs:
            for yo in (0.28, 0.72):
                cy = (p + yo + rng.normal(0, 0.03)) * pw
                d = np.sqrt(wrapdist(xx, x, S) ** 2 + wrapdist(yy, cy, S) ** 2)
                nails = np.maximum(nails, sstep(4.2 * k, 3.0 * k, d))
                stain = np.maximum(stain, np.exp(-(wrapdist(xx, x, S) / (14 * k)) ** 2 - (wrapdist(yy, cy, S) / (8 * k)) ** 2))
    stain *= 0.6 + 0.4 * cdf(fibers)
    # colours: weathered silver-grey to brown per plank
    tone = pr[5][pid]
    brown = C(0.50, 0.40, 0.30)
    grey = C(0.56, 0.54, 0.50)
    base = mix(brown, grey, np.clip(0.3 + 0.7 * tone + 0.2 * noise(sh, 4, 607, 2.0), 0, 1))
    base = base * (0.85 + 0.25 * pr[6][pid])[..., None]
    col = base * (1 + 0.07 * fibers - 0.22 * late + 0.04 * noise(sh, 40, 608, 1.4))[..., None]
    dirt = sstep(0.4, 1.0, cdf(noise(sh, 5, 609, 2.0)))
    col = mix(col, col * C(0.7, 0.66, 0.6), dirt * 0.5)
    col = mix(col, C(0.18, 0.15, 0.13), stain * 0.6)
    col = mix(col, C(0.30, 0.30, 0.30), nails)
    col = mix(col, C(0.12, 0.10, 0.09), np.maximum(gap, joint) * 0.9)
    col = mix(col, C(0.17, 0.14, 0.12), cracks * 0.85)
    # edge darkening along plank sides
    side = sstep(9 * k, 0, dgap - gap_w[pid] * 0.5)
    col = mix(col, col * 0.75, side * 0.6)
    hgt = (0.35 * late * -1 + 0.08 * fibers) * (1 - gap) - 1.5 * np.maximum(gap, joint) - 0.8 * cracks \
        - side * 0.25 + nails * 0.2
    ao = ao_from_height(hgt, 1.0)
    col *= (0.72 + 0.28 * ao)[..., None]
    rough = np.clip(0.86 + 0.06 * fibers + 0.06 * dirt - 0.25 * nails, 0.4, 1)
    finish("wood_plank", col, hgt, rough, ao=ao, nstrength=3.0 * k)


def paint_word_mask(word, S, cx, cy, hgt, r, rng, slant=0.0, rot=0.0):
    letters, _ = layout_word(word, cx, cy, hgt, rng, spacing=0.25, slant=slant, jitter=0.01, rot=rot)
    polys = [(chaikin(s, 1), r) for L in letters for s in L]
    return skel_sd(S, polys)


@tex("plywood")
def plywood():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    rng = np.random.default_rng(701)
    # rotary-cut face veneer: contour lines of a warped field, grain runs vertically
    G = noise(sh, 2.0, 702, 2.5, aniso=(1, 3.5)) + 0.25 * noise(sh, 8, 703, 2.0, aniso=(1, 4))
    contour = G * 7
    cf = contour - np.floor(contour)
    figure = sstep(0.0, 0.08, cf) * sstep(0.35, 0.1, cf)
    fibers = noise(sh, S / 5, 704, 1.2, aniso=(1, 25))
    face = C(0.60, 0.50, 0.37) * (1 + 0.06 * fibers - 0.12 * figure)[..., None]
    face = mix(face, C(0.55, 0.53, 0.49), sstep(-1, 1.5, noise(sh, 3, 705, 2.0)) * 0.6)  # greyed weathering
    # football patches
    patch = np.zeros(sh, F32)
    for _ in range(3):
        cx, cy = rng.uniform(0, S, 2)
        dx = (xx - cx + S / 2) % S - S / 2
        dy = (yy - cy + S / 2) % S - S / 2
        f = np.abs(dx) / (16 * k) + (dy / (55 * k)) ** 2
        patch = np.maximum(patch, sstep(1.05, 0.95, f + np.abs(dx / (16 * k)) * 0.0))
    patch_edge = np.clip(blur(patch, 1.0 * k) * (1 - patch) * 4, 0, 1)
    face = mix(face, face * C(1.08, 1.06, 1.02), patch)
    # delamination: face ply peeled -> inner ply with cross grain
    dl = noise(sh, 5, 706, 1.8) + 0.35 * noise(sh, 40, 707, 1.3)
    dl += 1.2 * sstep(0.18 * S, 0, np.minimum(xx, S - xx))     # worse at the sheet edge
    delam = dl > np.quantile(dl, 0.86)
    DL = blur(delam.astype(F32), 0.7 * k)
    inner_f = noise(sh, S / 5, 708, 1.2, aniso=(25, 1))
    inner = C(0.42, 0.33, 0.24) * (1 + 0.1 * inner_f)[..., None]
    d_in = dist_to(delam, pad=16)
    torn = np.exp(-d_in / (2.5 * k)) * (~delam) * cdf(noise(sh, 80, 709, 1.2))
    col = mix(face, inner, DL)
    col = mix(col, col * 1.12 + 0.02, torn * 0.6)
    col = mix(col, col * 0.7, patch_edge * 0.6)
    # water-darkened sheet edges (vertical edges at u = 0) + tide lines + run-down
    de = np.minimum(xx, S - xx) / (S / 1.2)       # metres from edge
    wl = 0.10 + 0.04 * noise(sh, 8, 710, 2.0, aniso=(1, 4))
    wet = sstep(wl, wl * 0.3, de)
    tide = np.exp(-((de - wl) / 0.006) ** 2)
    streaks = sstep(0.55, 1.0, cdf(noise(sh, 25, 711, 1.3, aniso=(1, 12)))) * cdf(noise(sh, 3, 712, 2))
    col = mix(col, col * C(0.62, 0.56, 0.5), wet * 0.8)
    col = mix(col, col * C(0.55, 0.48, 0.42), tide * 0.6)
    col = mix(col, col * C(0.72, 0.68, 0.62), streaks * 0.55)
    gap = sstep(2.5 * k, 1.0 * k, np.minimum(xx, S - xx))
    col = mix(col, C(0.1, 0.09, 0.08), gap)
    # spray-painted marks: faded red X and white word
    sdX = skel_sd(S, [(np.array([[0.42 * S, 0.18 * S], [0.82 * S, 0.62 * S]]), 9 * k),
                      (np.array([[0.80 * S, 0.16 * S], [0.45 * S, 0.66 * S]]), 9 * k)])
    sdW = paint_word_mask("OUT", S, 0.36 * S, 0.80 * S, 0.12 * S, 5 * k, rng, slant=0.1, rot=-0.05)
    cX = np.clip(0.5 - sdX / 2.5, 0, 1) + 0.3 * np.exp(-np.clip(sdX, 0, None) / (5 * k)) * (sdX > 0)
    cW = np.clip(0.5 - sdW / 2.0, 0, 1) + 0.25 * np.exp(-np.clip(sdW, 0, None) / (4 * k)) * (sdW > 0)
    fade = 0.55 + 0.35 * cdf(noise(sh, 30, 713, 1.3))
    col = mix(col, C(0.55, 0.14, 0.11), np.clip(cX * fade, 0, 1) * 0.85)
    col = mix(col, C(0.82, 0.80, 0.76), np.clip(cW * fade, 0, 1) * 0.8)
    hgt = 0.06 * fibers - 0.08 * figure - 0.6 * DL + 0.1 * DL * inner_f + 0.3 * torn \
        - 0.3 * patch_edge - 1.2 * gap + 0.15 * wet * noise(sh, 30, 714, 1.4)
    ao = ao_from_height(hgt, 1.0)
    col *= (0.75 + 0.25 * ao)[..., None]
    rough = np.clip(0.84 + 0.05 * fibers + 0.06 * DL - 0.1 * wet - 0.25 * np.maximum(cX, cW).clip(0, 1) * 0.6, 0.5, 1)
    finish("plywood", col, hgt, rough, ao=ao, nstrength=2.5 * k)


@tex("glass_dirty")
def glass_dirty():
    S = RES(512)
    k = S / 512
    sh = (S, S)
    yy, xx = grid(S, S)
    de = np.minimum(np.minimum(xx, S - xx), np.minimum(yy, S - yy)) / S   # 0..0.5 (1 m pane)
    db = (S - yy) / S                                                     # distance from bottom
    edge = np.exp(-de / 0.07)
    bottom = np.exp(-np.minimum(db, yy / S + 0.6) / 0.18)
    n1 = noise(sh, 4, 801, 2.0)
    streak = cdf(noise(sh, 30, 802, 1.3, aniso=(1, 14)))
    drips = sstep(0.75, 1.0, cdf(noise(sh, 60, 803, 1.2, aniso=(1, 20))))
    smear = sstep(0.4, 0.9, cdf(noise(sh, 10, 804, 1.8, aniso=(3, 1), angle=0.7)))
    dots = sstep(2.4, 3.0, noise(sh, 300, 805, 2.8))
    grime = 0.25 * cdf(n1) + 0.55 * edge + 0.45 * bottom + 0.25 * streak * (0.5 + bottom) \
        + 0.25 * drips + 0.2 * smear + 0.5 * dots
    grime = np.clip(grime, 0, 1)
    alpha = 0.13 + 0.45 * grime
    col = mix(C(0.62, 0.68, 0.66), C(0.42, 0.39, 0.34), sstep(0.1, 0.6, grime))
    col = col * (1 + 0.05 * noise(sh, 80, 806, 1.2))[..., None]
    rough = np.clip(0.06 + 0.6 * grime ** 1.3, 0.04, 0.8)
    # old float glass waviness: very gentle
    hgt = 0.6 * noise(sh, 3, 807, 2.5, aniso=(1, 4)) + 0.4 * grime
    finish("glass_dirty", col, hgt, rough, ao=np.ones(sh, F32), nstrength=0.4 * k, alpha=alpha)


def wrapped_lines(draw, pts, fill, width, S):
    for ox in (-S, 0, S):
        for oy in (-S, 0, S):
            draw.line([(x + ox, y + oy) for x, y in pts], fill=fill, width=width)


@tex("ground_dirt")
def ground_dirt():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    rng = np.random.default_rng(901)
    n1 = noise(sh, 4, 902, 2.0)
    n2 = noise(sh, 20, 903, 1.5)
    nf = noise(sh, 400, 904, 0.8)
    soil = mix(C(0.47, 0.37, 0.27), C(0.56, 0.47, 0.36), cdf(n1))
    soil = mix(soil, C(0.36, 0.29, 0.22), sstep(0.4, 1.8, n2) * 0.5)
    soil = soil * (1 + 0.08 * nf)[..., None]
    # dry cracked mud patches
    _, me, _, _ = voronoi(sh, 500, 905, noise(sh, 30, 906, 1.5) * 4 * k, noise(sh, 30, 907, 1.5) * 4 * k)
    mud_zone = sstep(0.6, 0.8, cdf(noise(sh, 5, 908, 2.0)))
    mudcrack = sstep(1.2 * k, 0.2 * k, me) * mud_zone
    # gravel stones (cells with rounded tops)
    gd = sstep(0.3, 0.8, cdf(noise(sh, 6, 909, 2.0)))
    f1, ge, gid, gpts = voronoi(sh, int(9000 * k * k), 910)
    gr = np.random.default_rng(911).random((4, len(gpts))).astype(F32)
    keep = (gr[0] < 0.08 + 0.45 * gd[np.clip(gpts[:, 1].astype(int), 0, S - 1), np.clip(gpts[:, 0].astype(int), 0, S - 1)])[gid]
    rad = (2.0 + 4.0 * gr[1][gid]) * k
    stone_h = np.sqrt(np.clip(1 - (f1 / rad) ** 2, 0, 1)) * keep * sstep(0, 1.5 * k, ge)
    stone = stone_h > 0.02
    spal = np.array([[0.52, 0.49, 0.45], [0.58, 0.53, 0.46], [0.42, 0.39, 0.36], [0.55, 0.46, 0.38],
                     [0.62, 0.59, 0.54], [0.36, 0.33, 0.30]], F32)
    scol = spal[np.minimum((gr[2] * 6).astype(int), 5)][gid] * (0.85 + 0.3 * gr[3][gid])[..., None]
    # broken asphalt chunks (angular)
    _, ae, aid, apts = voronoi(sh, int(160), 912, noise(sh, 60, 913, 2.0) * 1.5 * k, noise(sh, 60, 914, 2.0) * 1.5 * k)
    ar = np.random.default_rng(915).random(len(apts)).astype(F32)
    achunk = (ar < 0.1)[aid] & (ae > (2 + 4 * cdf(noise(sh, 80, 916, 1.6))) * k)
    AS = blur(achunk.astype(F32), 0.7 * k)
    acol = C(0.27, 0.265, 0.26) * (1 + 0.25 * sstep(1.5, 2.5, noise(sh, 300, 917, 2.0)) + 0.06 * nf)[..., None]
    # grass blades in patches
    patch = cdf(noise(sh, 6, 918, 2.0) + 0.4 * noise(sh, 30, 919, 1.5))
    gimg = Image.new("RGB", (S, S), (0, 0, 0))
    gmask = Image.new("L", (S, S), 0)
    dg = ImageDraw.Draw(gimg)
    dm = ImageDraw.Draw(gmask)
    nclump = int(2200 * k * k)
    pal = [(150, 140, 72), (170, 150, 90), (118, 120, 58), (190, 170, 110), (105, 110, 52), (160, 128, 80)]
    for _ in range(nclump):
        cx, cy = rng.uniform(0, S, 2)
        if patch[int(cy), int(cx)] < rng.uniform(0.55, 0.85):
            continue
        for _ in range(rng.integers(8, 26)):
            a = rng.uniform(0, 2 * math.pi)
            L = rng.uniform(5, 20) * k
            bx = cx + rng.normal(0, 2.5 * k)
            by = cy + rng.normal(0, 2.5 * k)
            bend = rng.normal(0, 0.4)
            pts = [(bx + math.cos(a + bend * t) * L * t, by + math.sin(a + bend * t) * L * t) for t in (0, 0.5, 1)]
            c = pal[rng.integers(0, len(pal))]
            sh_ = rng.uniform(0.75, 1.1)
            c = tuple(int(min(255, v * sh_)) for v in c)
            wrapped_lines(dg, pts, c, max(1, int(round(2.0 * k))), S)
            wrapped_lines(dm, pts, int(rng.uniform(150, 255)), max(1, int(round(2.0 * k))), S)
    gcol = np.asarray(gimg, F32) / 255.0
    gm = np.asarray(gmask, F32) / 255.0
    gshadow = np.clip(blur(gm, 2.0 * k) * 1.5, 0, 1)
    col = soil
    col = mix(col, col * 0.6, mudcrack)
    col = mix(col, col * 0.7, gshadow * 0.6)
    col = mix(col, acol, AS)
    col = mix(col, scol, stone.astype(F32))
    col = mix(col, gcol, gm)
    hgt = 0.15 * n2 * 0.4 + 0.05 * nf - 0.5 * mudcrack + 0.9 * stone_h + 0.6 * AS + 0.8 * gm
    ao = ao_from_height(hgt, 1.2)
    col *= (0.7 + 0.3 * ao)[..., None]
    rough = np.clip(0.92 - 0.12 * stone_h - 0.08 * AS + 0.03 * nf, 0.6, 1)
    finish("ground_dirt", col, hgt, rough, ao=ao, nstrength=3.0 * k)


def stain_field(sh, cx, cy, r, seed, k, aspect=1.0, wn_amp=0.3):
    h, w = sh
    yy, xx = grid(h, w)
    dx = (xx - cx + w / 2) % w - w / 2
    dy = (yy - cy + h / 2) % h - h / 2
    wn = noise(sh, w / r * 1.2, seed, 1.6)
    return np.sqrt((dx * aspect) ** 2 + dy ** 2) / r + wn * wn_amp


@tex("mattress_fabric")
def mattress_fabric():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    rng = np.random.default_rng(1001)
    P = S / 32
    u = (xx % P) / P
    stripe = sstep(0.02, 0.05, u) * sstep(0.24, 0.21, u) + sstep(0.36, 0.38, u) * sstep(0.44, 0.42, u)
    twill = 0.5 + 0.5 * np.sin((xx + yy) * (2 * math.pi / (3.0 * k)))
    thread = noise(sh, S / 4, 1002, 1.0, aniso=(1, 6))
    white = C(0.82, 0.80, 0.73)
    blue = C(0.36, 0.43, 0.58)
    col = mix(white, blue, stripe * 0.9)
    col = col * (1 + 0.035 * (twill - 0.5) + 0.03 * thread)[..., None]
    col = mix(col, col * C(1.04, 1.02, 0.95), cdf(noise(sh, 3, 1003, 2.0)) * 0.5)   # sun fade/yellow
    # quilt stitch diamond grid (10 cm)
    q = S / 10
    a1 = wrapdist((xx + yy) % q, q / 2, q)
    a2 = wrapdist((xx - yy) % q, q / 2, q)
    stitch_line = np.minimum(np.abs(a1 - q / 2), np.abs(a2 - q / 2))
    stitch = sstep(1.6 * k, 0.3 * k, stitch_line)
    puff = 1 - np.clip(1 - np.minimum(a1, a2) / (q / 2) * 0.0, 0, 1)
    quilt_h = sstep(0, q * 0.35, stitch_line)
    # stains: yellow-brown with dark tide lines
    stain = np.zeros(sh, F32)
    tide = np.zeros(sh, F32)
    for i in range(4):
        f = stain_field(sh, *rng.uniform(0, S, 2), rng.uniform(0.05, 0.14) * S, 1004 + i, k,
                        aspect=rng.uniform(0.7, 1.3))
        stain = np.maximum(stain, sstep(1.0, 0.9, f) * rng.uniform(0.35, 0.7) * (0.6 + 0.4 * sstep(0.4, 1.0, f)))
        tide = np.maximum(tide, np.exp(-((f - 1.0) / 0.025) ** 2) + 0.5 * np.exp(-((f - 0.72) / 0.02) ** 2))
    scol = C(0.62, 0.48, 0.25)
    col = mix(col, col * scol * 1.25, stain * 0.75)
    col = mix(col, col * C(0.55, 0.42, 0.25), tide * 0.6)
    # dirt
    dirt = sstep(0.35, 1.0, cdf(noise(sh, 6, 1010, 2.0)))
    col = mix(col, col * C(0.7, 0.66, 0.6), dirt * 0.5 + stitch * 0.25)
    # tears with foam
    tear = np.zeros(sh, F32)
    for i in range(2):
        cx, cy = rng.uniform(0.2, 0.8, 2) * S
        ang = rng.uniform(0, math.pi)
        dx = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        dy = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
        f = (dx / (0.07 * S)) ** 2 + (dy / (0.012 * S)) ** 2 + noise(sh, 60, 1011 + i, 2.0) * 0.3
        tear = np.maximum(tear, sstep(1.0, 0.9, f))
    foam = C(0.82, 0.74, 0.46) * (1 - 0.25 * sstep(1.5, 2.5, noise(sh, 300, 1013, 2.5)))[..., None]
    fray = np.clip(blur(tear, 2 * k) * (1 - tear) * 3, 0, 1)
    col = mix(col, foam, tear)
    col = mix(col, col * 0.6, fray * 0.6)
    hgt = 0.6 * quilt_h + 0.05 * twill + 0.05 * thread - 0.8 * tear + 0.2 * fray
    ao = ao_from_height(hgt, 1.0)
    col *= (0.75 + 0.25 * ao)[..., None]
    rough = np.clip(0.9 + 0.05 * tear - 0.05 * stain, 0.6, 1)
    finish("mattress_fabric", col, hgt, rough, ao=ao, nstrength=2.0 * k)


@tex("blanket_wool")
def blanket_wool():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    period = S / 4            # plaid repeat 25 cm

    def bands(t):
        t = (t % period) / period
        c = np.zeros(t.shape + (3,), F32) + C(0.47, 0.42, 0.37)
        c = mix(c, C(0.32, 0.26, 0.22), (sstep(0.0, 0.01, t) * sstep(0.22, 0.21, t)))
        c = mix(c, C(0.50, 0.30, 0.26), (sstep(0.30, 0.31, t) * sstep(0.34, 0.33, t)))
        c = mix(c, C(0.36, 0.40, 0.34), (sstep(0.55, 0.56, t) * sstep(0.65, 0.64, t)))
        c = mix(c, C(0.58, 0.54, 0.47), (sstep(0.78, 0.785, t) * sstep(0.80, 0.795, t)))
        return c
    warp_c = bands(xx)
    weft_c = bands(yy)
    tp = 5.0 * k     # twill thread period
    tw = ((np.floor(xx / tp) + np.floor(yy / tp)) % 4) < 2
    col = np.where(tw[..., None], warp_c, weft_c)
    col = 0.5 * col + 0.5 * blur(col, 1.5 * k)
    weave_h = 0.5 + 0.5 * np.sin(xx * 2 * math.pi / tp) * np.sin(yy * 2 * math.pi / tp) * np.where(tw, 1, -1)
    fuzz = noise(sh, S / 3, 1101, 0.9)
    pills = sstep(2.0, 2.7, noise(sh, 220, 1102, 2.6))
    col = col * (1 + 0.07 * fuzz + 0.06 * (weave_h - 0.5))[..., None]
    col = mix(col, col * 1.15 + 0.03, pills * 0.6)
    dirt = sstep(0.3, 1.0, cdf(noise(sh, 5, 1103, 2.0)))
    col = mix(col, col * C(0.72, 0.68, 0.62), dirt * 0.6)
    rng = np.random.default_rng(1104)
    for i in range(3):
        f = stain_field(sh, *rng.uniform(0, S, 2), rng.uniform(0.06, 0.15) * S, 1105 + i, k)
        col = mix(col, col * C(0.7, 0.62, 0.5), sstep(1.0, 0.85, f) * 0.6)
    hgt = 0.4 * weave_h + 0.2 * fuzz + 0.6 * pills + 0.15 * noise(sh, 8, 1110, 2.0)
    ao = ao_from_height(hgt, 1.0)
    col *= (0.75 + 0.25 * ao)[..., None]
    finish("blanket_wool", col, hgt, np.full(sh, 0.96, F32), ao=ao, nstrength=1.6 * k)


@tex("sleeping_bag")
def sleeping_bag():
    S = RES(512)
    k = S / 512
    sh = (S, S)
    yy, xx = grid(S, S)
    nbaf = 5
    bp = S / nbaf
    fy = (yy / bp) % 1.0
    puff = np.sin(math.pi * fy) ** 0.6
    sd = np.minimum(fy, 1 - fy) * bp
    seam = sstep(1.5 * k, 0.3 * k, sd)
    stitches = seam * (((xx / (3 * k)) % 2) < 1.3)
    rip = ((xx % (6 * k) < 0.8 * k) | (yy % (6 * k) < 0.8 * k)).astype(F32)
    n1 = noise(sh, 4, 1201, 2.0)
    red = C(0.62, 0.17, 0.14)
    col = mix(red * 0.8, red, puff)
    col = mix(col, C(0.72, 0.35, 0.30), puff ** 3 * sstep(-0.5, 1.5, n1) * 0.6)   # sun-faded crests
    col = col * (1 + 0.04 * rip + 0.03 * noise(sh, 200, 1202, 1.0))[..., None]
    wrinkles = noise(sh, 25, 1203, 2.2, aniso=(1, 3))
    dirt = sstep(0.6, 1.0, cdf(noise(sh, 3, 1204, 2.6))) * 0.35 + seam * 0.3
    col = mix(col, col * C(0.62, 0.6, 0.55), np.clip(dirt, 0, 1))
    col = mix(col, C(0.25, 0.1, 0.08), stitches * 0.6)
    hgt = 1.2 * puff + 0.1 * wrinkles * puff + 0.03 * rip - 0.3 * seam
    ao = ao_from_height(hgt, 1.0)
    col *= (0.7 + 0.3 * ao)[..., None]
    rough = np.clip(0.48 + 0.12 * (1 - puff) + 0.3 * dirt, 0.35, 0.95)
    finish("sleeping_bag", col, hgt, rough, ao=ao, nstrength=4.0 * k)


def shoe_print(sh, cx, cy, ang, L, seed):
    h, w = sh
    yy, xx = grid(h, w)
    dx = xx - cx
    dy = yy - cy
    u = dx * math.cos(ang) + dy * math.sin(ang)
    v = -dx * math.sin(ang) + dy * math.cos(ang)
    fore = ((u - 0.18 * L) / (0.34 * L)) ** 2 + (v / (0.19 * L)) ** 2
    heel = ((u + 0.32 * L) / (0.17 * L)) ** 2 + (v / (0.15 * L)) ** 2
    sole = np.maximum(sstep(1.0, 0.9, fore), sstep(1.0, 0.9, heel))
    tread = (np.sin(u / (0.025 * L) + np.sin(v / (0.04 * L)) * 1.5) > 0.0).astype(F32)
    part = cdf(noise(sh, w / L * 3, seed, 1.5))
    return sole * tread * sstep(0.25, 0.65, part)


@tex("cardboard")
def cardboard():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    rng = np.random.default_rng(1301)
    fib = noise(sh, S / 4, 1302, 0.9)
    fib2 = noise(sh, S / 20, 1303, 1.2, aniso=(1, 4))
    kraft = C(0.62, 0.48, 0.32) * (1 + 0.05 * fib + 0.04 * fib2 + 0.04 * noise(sh, 4, 1304, 2.0))[..., None]
    flute = 0.5 + 0.5 * np.cos(xx * 2 * math.pi / (8.0 * k))
    soggy = noise(sh, 6, 1305, 2.2)
    col = kraft
    # crease across
    crease_d = np.abs(yy - 0.63 * S - 4 * k * noise(sh, 6, 1306, 2.0, aniso=(1, 30)))
    crease = np.exp(-(crease_d / (2.5 * k)) ** 2)
    # printed tape strip with remnants
    tape_d = np.abs(yy - 0.3 * S)
    tape = sstep(26 * k, 24 * k, tape_d) * sstep(0.35, 0.55, cdf(noise(sh, 6, 1307, 1.8, aniso=(3, 1)) + 0.25 * noise(sh, 80, 1308, 1.0)))
    tp = ((xx % (110 * k)) / (110 * k))
    tprint = (tp > 0.1) & (tp < 0.7) & (np.abs(yy - 0.3 * S) < 10 * k) & (((xx / (7 * k)) % 1.0) < 0.75)
    tape_col = mix(C(0.78, 0.68, 0.50), C(0.60, 0.18, 0.14), tprint.astype(F32) * 0.85)
    col = mix(col, tape_col, tape * 0.9)
    # printed box marks: two up-arrows and a block of fake text
    marks = np.zeros(sh, F32)
    for ax in (0.15, 0.27):
        cx, cy = ax * S, 0.78 * S
        shaft = (np.abs(xx - cx) < 5 * k) & (yy > cy - 20 * k) & (yy < cy + 40 * k)
        head = (yy > cy - 45 * k) & (yy < cy - 18 * k) & (np.abs(xx - cx) < (yy - (cy - 45 * k)) * 0.75)
        marks = np.maximum(marks, (shaft | head).astype(F32))
    tx0, ty0 = 0.55 * S, 0.74 * S
    rowi = np.floor((yy - ty0) / (12 * k))
    inrow = ((yy - ty0) % (12 * k) < 6 * k) & (rowi >= 0) & (rowi < 6) & (xx > tx0) & (xx < tx0 + 0.3 * S)
    word = (np.sin(xx / (9 * k) + rowi * 7.3) + np.sin(xx / (23 * k) + rowi * 3.1)) > -0.6
    marks = np.maximum(marks, (inrow & word).astype(F32))
    big = paint_word_mask("KZM", S, 0.72 * S, 0.88 * S, 0.06 * S, 3.5 * k, rng)
    marks = np.maximum(marks, np.clip(0.5 - big / 1.5, 0, 1))
    marks *= sstep(0.15, 0.5, cdf(noise(sh, 40, 1309, 1.3)))
    col = mix(col, C(0.18, 0.15, 0.13), marks * 0.75)
    # water stains with tide lines
    for i in range(3):
        f = stain_field(sh, *rng.uniform(0, S, 2), rng.uniform(0.12, 0.3) * S, 1310 + i, k)
        inside = sstep(1.02, 0.92, f)
        col = mix(col, col * C(0.72, 0.62, 0.5), inside * 0.7)
        col = mix(col, col * C(0.6, 0.5, 0.38), np.exp(-((f - 1.0) / 0.018) ** 2) * 0.7)
    # footprints
    fp = np.zeros(sh, F32)
    for i in range(3):
        fp = np.maximum(fp, shoe_print(sh, rng.uniform(0.15, 0.85) * S, rng.uniform(0.15, 0.85) * S,
                                       rng.uniform(0, 2 * math.pi), 0.28 * S, 1320 + i))
    col = mix(col, C(0.30, 0.27, 0.23), fp * 0.55)
    dirt = sstep(0.4, 1.0, cdf(noise(sh, 5, 1330, 2.0)))
    col = mix(col, col * C(0.75, 0.7, 0.65), dirt * 0.5)
    col = mix(col, col * 0.8, crease * 0.5)
    hgt = 0.12 * flute + 0.1 * fib2 + 0.04 * fib + 0.35 * soggy * 0.3 - 0.6 * crease + 0.05 * tape
    ao = ao_from_height(hgt, 1.0)
    col *= (0.78 + 0.22 * ao)[..., None]
    rough = np.clip(0.9 - 0.45 * tape + 0.04 * fib, 0.35, 1)
    finish("cardboard", col, hgt, rough, ao=ao, nstrength=2.0 * k)


@tex("trash_bag")
def trash_bag():
    S = RES(512)
    k = S / 512
    sh = (S, S)
    h = np.zeros(sh, F32)
    for i, (f, ang, an, w) in enumerate([(6, 0.4, 6, 1.0), (10, 1.2, 5, 0.6), (14, 2.3, 4, 0.5),
                                         (25, 0.9, 3, 0.25), (40, 2.8, 3, 0.15)]):
        n = noise(sh, f, 1401 + i, 2.0, aniso=(1, an), angle=ang)
        h += w * blur((1 - np.abs(n)) ** 2, 1.2 * k)
    h += 0.4 * noise(sh, 3, 1410, 2.5)
    micro = noise(sh, 120, 1411, 1.5)
    h += 0.04 * micro
    stretch = sstep(0.3, 1.0, cdf(noise(sh, 8, 1412, 2.0)))
    ridge = np.clip(h - blur(h, 6 * k), 0, None)
    col = C(0.13, 0.13, 0.14) * (1 + 0.25 * stretch + 0.5 * np.clip(blur(ridge, 1.5 * k), 0, 0.6))[..., None]
    dust = sstep(0.5, 1.0, cdf(noise(sh, 5, 1413, 2.0))) * 0.35
    col = mix(col, C(0.36, 0.34, 0.31), dust)
    rough = np.clip(0.36 + 0.1 * (1 - stretch) + 0.4 * dust - 0.1 * ridge, 0.25, 0.85)
    finish("trash_bag", col, h, rough, nstrength=4.0 * k, ao_k=0.6)


@tex("metal_can")
def metal_can():
    S = RES(512)
    k = S / 512
    sh = (S, S)
    yy, xx = grid(S, S)
    rng = np.random.default_rng(1501)
    v = yy / S
    silver = C(0.75, 0.76, 0.78)
    red = C(0.66, 0.12, 0.12)
    cream = C(0.86, 0.82, 0.70)
    navy = C(0.12, 0.18, 0.38)
    col = np.zeros((S, S, 3), F32) + red
    band = lambda a, b: (sstep(a - 0.002, a + 0.002, v) * sstep(b + 0.002, b - 0.002, v))
    col = mix(col, silver, band(0.0, 0.07) + band(0.93, 1.01))
    col = mix(col, cream, band(0.52, 0.72))
    col = mix(col, navy, band(0.49, 0.52) + band(0.72, 0.745))
    metal = (band(0.0, 0.07) + band(0.93, 1.01)).astype(F32)
    # logo word (fictional) + fake text blocks
    sdw = paint_word_mask("ZUBA", S, 0.5 * S, 0.30 * S, 0.17 * S, 7 * k, rng, slant=0.25)
    logo = np.clip(0.5 - sdw / 1.2, 0, 1)
    col = mix(col, cream, logo)
    rowi = np.floor((yy - 0.56 * S) / (10 * k))
    inrow = ((yy - 0.56 * S) % (10 * k) < 5 * k) & (rowi >= 0) & (rowi < 4)
    word = (np.sin(xx / (7 * k) + rowi * 5.1) + np.sin(xx / (19 * k) + rowi * 2.3)) > -0.4
    col = mix(col, navy, (inrow & word & ((xx % (S / 2)) < 0.3 * S)).astype(F32) * 0.85)
    circ = np.sqrt((xx - 0.75 * S) ** 2 + (yy - 0.62 * S) ** 2)
    col = mix(col, red, sstep(32 * k, 30 * k, circ))
    # scuffs exposing aluminium
    img = Image.new("L", (S, S), 0)
    dr = ImageDraw.Draw(img)
    for _ in range(60):
        x0, y0 = rng.uniform(0, S, 2)
        a = rng.normal(0.0, 0.5)
        L = rng.uniform(5, 50) * k
        dr.line([(x0, y0), (x0 + math.cos(a) * L, y0 + math.sin(a) * L)], fill=int(rng.uniform(120, 255)), width=1)
    scr = np.asarray(img, F32) / 255.0
    scuff = np.clip(scr + sstep(2.8, 3.4, noise(sh, 30, 1502, 2.0)) * 0.6, 0, 1)
    col = mix(col, silver * 0.95, scuff)
    metal = np.clip(metal + scuff, 0, 1)
    dirt = sstep(0.4, 1.0, cdf(noise(sh, 5, 1503, 2.0)))
    col = mix(col, col * C(0.7, 0.66, 0.6), dirt * 0.5)
    dents = noise(sh, 6, 1504, 2.0) + 0.3 * (1 - np.abs(noise(sh, 12, 1505, 2.0, aniso=(1, 3))))
    hgt = 0.6 * dents - 0.2 * scuff + 0.4 * band(0.0, 0.03) + 0.4 * band(0.97, 1.01)
    rough = np.clip(0.28 + 0.25 * dirt + 0.1 * scuff, 0.15, 0.8)
    finish("metal_can", col, hgt, rough, ao=np.ones(sh, F32) * (1 - 0.2 * dirt), metal=metal * 0.9 + 0.0,
           nstrength=2.5 * k)


@tex("cloth_clothes")
def cloth_clothes():
    S = RES(1024)
    k = S / 1024
    sh = (S, S)
    yy, xx = grid(S, S)
    left = (xx < S / 2)
    # denim twill
    tp = 4.0 * k
    diag = ((np.floor((xx + yy) / tp)) % 3) < 2
    slub = noise(sh, S / 30, 1601, 1.2, aniso=(1, 15))
    indigo = C(0.24, 0.32, 0.47) * (1 + 0.12 * slub)[..., None]
    weft = C(0.70, 0.72, 0.74)
    denim = mix(weft, indigo, np.where(diag, 0.9, 0.35))
    denim = 0.6 * denim + 0.4 * blur(denim, 0.8 * k)
    fade = sstep(0.4, 1.0, cdf(noise(sh, 3, 1602, 3.0))) * 0.6
    whisk = sstep(2.0, 2.8, noise(sh, 12, 1603, 2.0, aniso=(5, 1), angle=0.2))
    denim = mix(denim, denim * 1.3 + C(0.08, 0.1, 0.12), np.clip(fade * 0.6 + whisk * 0.5, 0, 1))
    # heather grey jersey knit
    kp = 4.0 * k
    kx = (xx % kp) / kp
    ky = ((yy + np.where(kx < 0.5, kx, 1 - kx) * kp * 1.2) % (kp * 1.2)) / (kp * 1.2)
    knit = sstep(0.0, 0.3, ky) * sstep(1.0, 0.7, ky) * (0.6 + 0.4 * np.abs(np.sin(kx * math.pi)))
    heather = cdf(noise(sh, S / 2, 1604, 0.7))
    jersey = mix(C(0.42, 0.42, 0.43), C(0.62, 0.61, 0.60), heather) * (0.88 + 0.16 * knit)[..., None]
    col = np.where(left[..., None], denim, jersey)
    hgt = np.where(left, diag * 0.4 + 0.1 * slub, knit * 0.5 + 0.1 * heather)
    # seams at u = 0 and 0.5 with stitch rows
    sd = np.minimum(np.minimum(xx, S - xx), np.abs(xx - S / 2))
    seam = sstep(6 * k, 2 * k, sd)
    stitch = ((np.abs(sd - 9 * k) < 1.2 * k) & ((yy / (6 * k)) % 1.0 < 0.65)).astype(F32)
    col = mix(col, col * 0.7, seam * 0.6)
    col = mix(col, C(0.72, 0.55, 0.30), stitch * left * 0.8 + stitch * (~left) * 0.0)
    hgt = hgt + 0.6 * seam - 0.3 * sstep(2 * k, 0, sd) + 0.2 * stitch
    # dirt and stains
    rng = np.random.default_rng(1605)
    dirt = sstep(0.4, 1.0, cdf(noise(sh, 5, 1606, 2.0)))
    col = mix(col, col * C(0.7, 0.66, 0.6), dirt * 0.6)
    for i in range(4):
        f = stain_field(sh, *rng.uniform(0, S, 2), rng.uniform(0.04, 0.12) * S, 1607 + i, k)
        col = mix(col, col * C(0.62, 0.55, 0.45), sstep(1.0, 0.85, f) * 0.6)
    wr = noise(sh, 8, 1615, 2.2, aniso=(1, 2.5))
    hgt = hgt + 0.5 * wr
    ao = ao_from_height(hgt, 1.0)
    col *= (0.75 + 0.25 * ao)[..., None]
    finish("cloth_clothes", col, hgt, np.full(sh, 0.93, F32), ao=ao, nstrength=1.6 * k)


# ============================================================================= atlases & decals
@tex("paper_litter")
def paper_litter():
    S = RES(1024)
    cs = S // 4
    k = cs / 256
    rgba = np.zeros((S, S, 4), F32)
    hgt_all = np.zeros((S, S), F32)
    rough_all = np.full((S, S), 0.85, F32)
    metal_all = np.zeros((S, S), F32)
    rng = np.random.default_rng(1701)
    kinds = ["news", "news", "news", "news", "flyer", "flyer", "flyer", "receipt", "receipt",
             "receipt", "wrapper", "wrapper", "wrapper", "napkin", "notebook", "card"]
    sh = (cs, cs)
    yy, xx = grid(cs, cs)
    for i, kind in enumerate(kinds):
        cy0, cx0 = (i // 4) * cs, (i % 4) * cs
        ang = rng.uniform(-0.6, 0.6)
        if kind == "receipt":
            hw, hh = rng.uniform(0.12, 0.17) * cs, rng.uniform(0.38, 0.45) * cs
        elif kind in ("wrapper", "napkin"):
            hw, hh = rng.uniform(0.3, 0.4) * cs, rng.uniform(0.28, 0.38) * cs
        else:
            hw, hh = rng.uniform(0.28, 0.42) * cs, rng.uniform(0.3, 0.42) * cs
        dx, dy = xx - cs / 2, yy - cs / 2
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        box = np.maximum(np.abs(u) - hw, np.abs(v) - hh)
        torn = noise(sh, 40, 1702 + i, 1.4) * 1.4 * k + noise(sh, 8, 1720 + i, 2.4) * 6 * k
        tear_side = sstep(-0.2, 0.6, noise(sh, 2, 1740 + i, 3.0))   # some edges straight, some torn
        sd = box + torn * (0.3 + 0.7 * tear_side)
        if kind == "napkin" or kind == "wrapper":
            sd = box + noise(sh, 8, 1702 + i, 2.6) * 7 * k + noise(sh, 40, 1730 + i, 1.6) * 1.0 * k
        alpha = np.clip(0.5 - sd / 0.8, 0, 1)
        uu, vv = u + hw, v + hh      # local paper coords from top-left
        crumple = sum(w_ * (1 - np.abs(noise(sh, f_, 1760 + i * 3 + j, 2.0))) for j, (f_, w_) in
                      enumerate([(4, 1.0), (9, 0.5), (18, 0.25)]))
        rough = 0.85
        metal = 0.0
        if kind == "news":
            paper = C(0.76, 0.74, 0.68)
            col = np.zeros(sh + (3,), F32) + paper
            lh = 4.5 * k
            row = np.floor(vv / lh)
            colw = (2 * hw) / 3
            ci = np.floor(uu / colw)
            gutter = (uu % colw) < 3 * k
            charc = np.floor(uu / (2.2 * k))
            hsh = np.sin(charc * 12.9898 + row * 78.233 + i) * 43758.5453
            hsh = hsh - np.floor(hsh)
            text = ((vv % lh) < 2.2 * k) & ~gutter & (hsh > 0.18) & (row > 4)
            head = (row <= 3) & (row >= 1) & ((uu % (14 * k)) < 11 * k) & (uu < hw * 1.6)
            photo = (ci == 1) & (row > 7) & (row < 22)
            ink = text.astype(F32) * 0.75 + head.astype(F32)
            col = mix(col, C(0.18, 0.18, 0.18), np.clip(ink, 0, 1))
            col = mix(col, C(0.35, 0.35, 0.34) + 0.15 * cdf(noise(sh, 20, 1800 + i, 1.5))[..., None], photo.astype(F32))
        elif kind == "flyer":
            bg = [C(0.85, 0.65, 0.20), C(0.30, 0.55, 0.75), C(0.82, 0.40, 0.55)][i % 3]
            col = np.zeros(sh + (3,), F32) + bg
            col = mix(col, C(0.86, 0.84, 0.80), ((vv > hh * 1.2) & (vv < hh * 1.7)).astype(F32))
            blocks = ((np.floor(vv / (9 * k)) % 2 == 0) & (vv < hh * 0.8) & (vv > 8 * k) & ((uu % (26 * k)) < 20 * k))
            col = mix(col, C(0.12, 0.12, 0.14), blocks.astype(F32))
            circ = np.sqrt((uu - hw * 1.4) ** 2 + (vv - hh * 1.45) ** 2) < 0.18 * hw
            col = mix(col, C(0.75, 0.2, 0.15), circ.astype(F32))
            rough = 0.6
        elif kind == "receipt":
            col = np.zeros(sh + (3,), F32) + C(0.86, 0.85, 0.82)
            lh = 5 * k
            row = np.floor(vv / lh)
            charc = np.floor(uu / (2.4 * k))
            hsh = np.sin(charc * 12.9898 + row * 78.233 + i * 3) * 43758.5453
            hsh = hsh - np.floor(hsh)
            text = ((vv % lh) < 2.4 * k) & (hsh > 0.25) & ((uu < hw * 1.1) | (uu > hw * 1.5)) & (row % 7 != 6)
            col = mix(col, C(0.40, 0.40, 0.42), text.astype(F32) * 0.8)
            rough = 0.55
        elif kind == "wrapper":
            base = [C(0.75, 0.15, 0.12), C(0.85, 0.65, 0.10), C(0.35, 0.22, 0.14)][i % 3]
            col = np.zeros(sh + (3,), F32) + base
            stripe = (np.abs(vv - hh * 0.9) < 0.12 * hh)
            col = mix(col, C(0.88, 0.86, 0.82), stripe.astype(F32))
            col = col * (0.82 + 0.3 * blur(crumple, 2.0 * k, False) / 1.75)[..., None]
            rough = 0.3
            metal = 0.6
        elif kind == "napkin":
            col = np.zeros(sh + (3,), F32) + C(0.84, 0.83, 0.80)
            rough = 0.95
        elif kind == "notebook":
            col = np.zeros(sh + (3,), F32) + C(0.86, 0.86, 0.83)
            col = mix(col, C(0.45, 0.55, 0.75), (((vv % (7 * k)) < 0.9 * k)).astype(F32) * 0.8)
            col = mix(col, C(0.75, 0.35, 0.35), (np.abs(uu - 14 * k) < 0.8 * k).astype(F32))
            scrib = sstep(2.0, 2.6, noise(sh, 25, 1850, 1.5, aniso=(6, 1))) * ((vv % (7 * k)) > 2 * k)
            col = mix(col, C(0.18, 0.22, 0.45), scrib * 0.8)
        else:  # card / packet piece
            col = np.zeros(sh + (3,), F32) + C(0.80, 0.78, 0.72)
            col = mix(col, C(0.25, 0.32, 0.30), (vv < hh * 0.9).astype(F32))
            col = mix(col, C(0.82, 0.70, 0.30), (np.abs(vv - hh * 0.9) < 3 * k).astype(F32))
            rough = 0.6
        # torn white fibre rim on printed stock, dirt and water marks
        rim = sstep(-2.5 * k, -0.5 * k, sd) * tear_side * (kind not in ("wrapper", "napkin"))
        col = mix(col, C(0.86, 0.85, 0.82), rim * 0.8)
        dirt = sstep(0.5, 1.0, cdf(noise(sh, 3, 1900 + i, 2.6)))
        col = mix(col, col * C(0.78, 0.72, 0.6), dirt * 0.4)
        f = sd / (0.15 * cs) + noise(sh, 8, 1950 + i, 1.6) * 0.3
        col = mix(col, col * C(0.72, 0.64, 0.5), sstep(-1.0, -0.2, f) * 0.5 * (rng.random() < 0.6))
        shade = 0.85 + 0.15 * crumple / 1.75
        col *= shade[..., None]
        rgba[cy0:cy0 + cs, cx0:cx0 + cs, :3] = col
        rgba[cy0:cy0 + cs, cx0:cx0 + cs, 3] = alpha
        hgt_all[cy0:cy0 + cs, cx0:cx0 + cs] = crumple
        rough_all[cy0:cy0 + cs, cx0:cx0 + cs] = rough
        metal_all[cy0:cy0 + cs, cx0:cx0 + cs] = metal * (alpha > 0.5)
    # dilate colour into transparent areas to avoid dark fringes under mip-mapping
    rgb = rgba[..., :3]
    a = rgba[..., 3]
    filled = blur(rgb * a[..., None], 3, False) / np.maximum(blur(a, 3, False), 1e-3)[..., None]
    rgb = np.where(a[..., None] > 0.5, rgb, np.clip(filled, 0, 1))
    normal = height_to_normal(hgt_all, 3.0 * k, (False, False))
    finish("paper_litter", rgb, None, rough_all, ao=0.8 + 0.2 * hgt_all / 1.75, metal=metal_all,
           alpha=a, normal=normal)


def blade_polygon(base, ang, L, w, bend, n=10):
    pts_l, pts_r = [], []
    for j in range(n + 1):
        t = j / n
        a = ang + bend * t * t
        x = base[0] + sum(math.sin(ang + bend * (s / n) ** 2) for s in range(j)) * L / n
        y = base[1] - sum(math.cos(ang + bend * (s / n) ** 2) for s in range(j)) * L / n
        ww = w * (1 - t) ** 0.8 + 0.4
        nx, ny = math.cos(a), math.sin(a)
        pts_l.append((x - nx * ww, y - ny * ww))
        pts_r.append((x + nx * ww, y + ny * ww))
    return pts_l + pts_r[::-1], (x, y)


@tex("foliage_weeds")
def foliage_weeds():
    S = RES(1024)
    cs = S // 2
    SS = 2                      # supersample
    rng = np.random.default_rng(1801)
    big = Image.new("RGBA", (S * SS, S * SS), (0, 0, 0, 0))
    hmap = Image.new("L", (S * SS, S * SS), 0)
    dr = ImageDraw.Draw(big)
    dh = ImageDraw.Draw(hmap)
    green = [(118, 126, 52), (134, 138, 62), (150, 146, 70), (104, 116, 48)]
    dry = [(176, 160, 96), (190, 172, 110), (160, 140, 82), (200, 180, 120), (150, 128, 74)]

    def tuft(cx, cy, n, Lr, wr, spread, palette, tip_brown=0.5, scale=1.0):
        for _ in range(n):
            ang = rng.normal(0, spread)
            L = rng.uniform(*Lr) * scale
            w = rng.uniform(*wr) * scale
            bend = ang * rng.uniform(0.3, 1.2) + rng.normal(0, 0.3)
            base = (cx + rng.normal(0, 8 * scale), cy)
            poly, tip = blade_polygon(base, ang, L, w, bend)
            c = palette[rng.integers(0, len(palette))]
            shade = rng.uniform(0.8, 1.1)
            c = tuple(int(min(255, v * shade)) for v in c)
            dr.polygon(poly, fill=c + (255,))
            # browner tip: overdraw the last third
            if rng.random() < tip_brown:
                half = len(poly) // 2
                tp = poly[int(half * 0.65):half] + poly[half:half + int(half * 0.35) + 1]
                tc = tuple(int(min(255, v * 1.15 + 15)) for v in (150, 120, 70))
                if len(tp) >= 3:
                    dr.polygon(tp, fill=tc + (255,))
            dh.polygon(poly, fill=int(rng.uniform(120, 255)))

    s = SS * cs / 512
    # cell 0 (top-left): green-yellow grass tuft
    tuft(0.5 * cs * SS, 0.97 * cs * SS, 70, (180 * s, 420 * s), (5 * s, 9 * s), 0.45, green + dry[:2], 0.4)
    # cell 1 (top-right): dry straw tuft with seed heads
    ox = cs * SS
    tuft(ox + 0.5 * cs * SS, 0.97 * cs * SS, 60, (220 * s, 460 * s), (3.5 * s, 7 * s), 0.35, dry, 0.2)
    for _ in range(6):
        ang = rng.normal(0, 0.25)
        L = rng.uniform(320, 470) * s
        bx = ox + 0.5 * cs * SS + rng.normal(0, 10 * s)
        by = 0.97 * cs * SS
        tx, ty = bx + math.sin(ang) * L, by - math.cos(ang) * L
        dr.line([(bx, by), (tx, ty)], fill=(170, 150, 95, 255), width=int(2.5 * s))
        for j in range(14):
            t = 0.75 + 0.25 * j / 14
            px, py = bx + math.sin(ang) * L * t, by - math.cos(ang) * L * t
            dr.ellipse([px - 4 * s, py - 9 * s, px + 4 * s, py + 3 * s], fill=(196, 176, 120, 255))
    # cell 2 (bottom-left): dandelion-like weed: jagged leaves + stems with flower / seed puff
    oy = cs * SS
    cx, cy = 0.5 * cs * SS, oy + 0.97 * cs * SS
    for _ in range(11):
        ang = rng.uniform(-1.25, 1.25)
        L = rng.uniform(150, 260) * s
        pts_l, pts_r = [], []
        for j in range(17):
            t = j / 16
            a = ang * (0.6 + 0.6 * t)
            x = cx + math.sin(a) * L * t
            y = cy - math.cos(a) * L * t * 0.8
            ww = (36 * s) * math.sin(math.pi * min(1, t * 1.1)) * (0.55 + 0.45 * ((j % 3) == 0))
            nx, ny = math.cos(a), math.sin(a)
            pts_l.append((x - nx * ww, y - ny * ww))
            pts_r.append((x + nx * ww, y + ny * ww))
        c = green[rng.integers(0, len(green))]
        dr.polygon(pts_l + pts_r[::-1], fill=c + (255,))
        dh.polygon(pts_l + pts_r[::-1], fill=200)
        dr.line([(cx, cy)] + [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(pts_l, pts_r)],
                fill=(150, 160, 90, 255), width=int(2 * s))
    for j, (ang, L, kind) in enumerate([(-0.15, 380, "flower"), (0.22, 430, "puff"), (0.05, 300, "bud")]):
        L *= s
        tx, ty = cx + math.sin(ang) * L, cy - math.cos(ang) * L
        dr.line([(cx, cy - 10 * s), (tx, ty)], fill=(130, 140, 70, 255), width=int(5 * s))
        if kind == "flower":
            for q in range(40):
                a = q / 40 * 2 * math.pi
                r = rng.uniform(30, 44) * s
                dr.line([(tx, ty), (tx + math.cos(a) * r, ty + math.sin(a) * r * 0.6)],
                        fill=(225, 185, 40, 255), width=int(6 * s))
            dr.ellipse([tx - 14 * s, ty - 9 * s, tx + 14 * s, ty + 9 * s], fill=(200, 150, 30, 255))
        elif kind == "puff":
            for q in range(70):
                a = rng.uniform(0, 2 * math.pi)
                r = rng.uniform(30, 52) * s
                dr.line([(tx, ty), (tx + math.cos(a) * r, ty + math.sin(a) * r)],
                        fill=(220, 218, 205, 230), width=max(1, int(1.5 * s)))
                ex, ey = tx + math.cos(a) * r, ty + math.sin(a) * r
                dr.ellipse([ex - 3 * s, ey - 3 * s, ex + 3 * s, ey + 3 * s], fill=(232, 230, 220, 200))
        else:
            dr.ellipse([tx - 10 * s, ty - 18 * s, tx + 10 * s, ty + 4 * s], fill=(120, 135, 60, 255))
    # cell 3 (bottom-right): broadleaf weed (plantain-like) with a few grass blades
    cx, cy = cs * SS + 0.5 * cs * SS, oy + 0.97 * cs * SS
    tuft(cx, cy, 25, (150 * s, 330 * s), (4 * s, 7 * s), 0.6, dry + green, 0.5)
    for _ in range(8):
        ang = rng.uniform(-1.1, 1.1)
        L = rng.uniform(170, 280) * s
        pts_l, pts_r, mid = [], [], []
        for j in range(15):
            t = j / 14
            a = ang * (0.7 + 0.5 * t)
            x = cx + math.sin(a) * L * t
            y = cy - math.cos(a) * L * t * 0.85
            ww = 55 * s * math.sin(math.pi * t) ** 0.8 * (t > 0.25 or t * 4)
            nx, ny = math.cos(a), math.sin(a)
            pts_l.append((x - nx * ww, y - ny * ww))
            pts_r.append((x + nx * ww, y + ny * ww))
            mid.append((x, y))
        c = green[rng.integers(0, len(green))]
        c = tuple(int(v * rng.uniform(0.85, 1.05)) for v in c)
        dr.polygon(pts_l + pts_r[::-1], fill=c + (255,))
        dh.polygon(pts_l + pts_r[::-1], fill=180)
        dr.line(mid, fill=(165, 170, 105, 255), width=int(3 * s))
    img = big.resize((S, S), Image.LANCZOS)
    arr = np.asarray(img, F32) / 255.0
    rgb, a = arr[..., :3], arr[..., 3]
    filled = blur(rgb * a[..., None], 4, False) / np.maximum(blur(a, 4, False), 1e-3)[..., None]
    rgb = np.where(a[..., None] > 0.3, rgb / np.maximum(a, 0.3)[..., None], np.clip(filled, 0, 1))
    hm = np.asarray(hmap.resize((S, S), Image.BILINEAR), F32) / 255.0
    yy, _ = grid(S, S)
    base_ao = 0.55 + 0.45 * sstep(0.97, 0.6, (yy % cs) / cs)
    rgb = rgb * (0.75 + 0.25 * base_ao)[..., None]
    normal = height_to_normal(blur(hm, 1.0, False), 2.0, (False, False))
    finish("foliage_weeds", rgb, None, np.full((S, S), 0.72, F32), ao=base_ao, alpha=a, normal=normal)


@tex("stain_decals")
def stain_decals():
    S = RES(2048)
    cs = S // 4
    k = cs / 512
    sh = (cs, cs)
    yy, xx = grid(cs, cs)
    rgba = np.zeros((S, S, 4), F32)
    rough_all = np.full((S, S), 0.85, F32)
    rng = np.random.default_rng(2001)
    edge_fade = sstep(0.0, 0.06 * cs, np.minimum(np.minimum(xx, cs - xx), np.minimum(yy, cs - yy)))

    def place(i, col, alpha, rough):
        cy0, cx0 = (i // 4) * cs, (i % 4) * cs
        rgba[cy0:cy0 + cs, cx0:cx0 + cs, :3] = col
        rgba[cy0:cy0 + cs, cx0:cx0 + cs, 3] = np.clip(alpha * edge_fade, 0, 1)
        rough_all[cy0:cy0 + cs, cx0:cx0 + cs] = rough

    def radial(cx, cy, rx, ry, seed, wamp=0.22, wf=3.0):
        f = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        return f + noise(sh, wf, seed, 3.2) * wamp + noise(sh, wf * 4, seed + 1, 2.6) * wamp * 0.22

    def runs(x0, x1, y_top, n, len_rng, r_rng, seed):
        """Vertical streaks: returns (alpha-ish coverage, t along streak 0..1)."""
        rr = np.random.default_rng(seed)
        polys = []
        for _ in range(n):
            x = rr.uniform(x0, x1)
            y = y_top(x) if callable(y_top) else y_top
            L = rr.uniform(*len_rng)
            r = rr.uniform(*r_rng)
            m = max(3, int(L / 4))
            t = np.linspace(0, 1, m, dtype=F32)
            px = x + np.cumsum(rr.normal(0, 0.35, m)).astype(F32)
            pts = np.stack([px, y + t * L], 1)
            polys.append((pts, r * (1 - 0.6 * t), t))
        sd, tv = skel_sd(cs, polys, attr=True)
        cov = np.clip(0.5 - sd / 1.6, 0, 1)
        return cov, tv

    # 0-3 water stains / tide marks (darker rims, lighter interiors, nested tide lines)
    for i in range(4):
        elong = [1.0, 0.85, 0.62, 0.5][i]
        cy = cs * (0.5 if i < 2 else 0.4)
        ry = 0.33 * cs / elong * (0.9 if i >= 2 else 1.0)
        f = radial(cs / 2, cy, 0.33 * cs, min(ry, 0.36 * cs), 2002 + i * 5, 0.15)
        inside = sstep(1.0, 0.97, f)
        a = inside * (0.05 + 0.12 * sstep(0.5, 1.0, f)) * (0.85 + 0.3 * cdf(noise(sh, 8, 2003 + i, 2.0)))
        levels = [(1.0, 0.8, 0.010)] + [(lv, rng.uniform(0.25, 0.5), 0.008) for lv in sorted(rng.uniform(0.45, 0.92, 2 + i % 2))]
        for lv, amp, wdt in levels:
            a = np.maximum(a, np.exp(-((f - lv) / wdt) ** 2) * amp)
            a = np.maximum(a, np.exp(-((f - lv + 0.03) / 0.03) ** 2) * amp * 0.35 * (f < lv))
        col = mix(C(0.46, 0.38, 0.26), C(0.34, 0.24, 0.13), sstep(0.15, 0.6, a))
        if i >= 2:   # runs down from the lowest tide line
            bottom = lambda x: cy + min(ry, 0.36 * cs) * 0.85
            cov, tv = runs(cs * 0.3, cs * 0.7, cy + min(ry, 0.36 * cs) * 0.8, 9, (0.15 * cs, 0.45 * cs),
                           (1.5 * k, 4 * k), 2006 + i)
            a = np.maximum(a, cov * 0.35 * (1 - tv) ** 0.8)
        place(i, col, a, 0.88)
    # 4-5 mould blooms
    for j, i in enumerate((4, 5)):
        f = radial(cs / 2, cs / 2, 0.36 * cs, 0.30 * cs, 2030 + j, 0.3, 3)
        density = sstep(1.1, 0.2, f)
        spots = sstep(0.8, 1.6, noise(sh, 90, 2032 + j, 1.8) + density * 1.5 - 0.7) * sstep(1.3, 0.8, f)
        speck = sstep(2.2, 2.8, noise(sh, 260, 2034 + j, 2.5)) * sstep(1.15, 0.6, f)
        haze = density * 0.28
        a = np.clip(np.maximum(spots * 0.85, speck * 0.8) + haze, 0, 0.92)
        col = mix(C(0.32, 0.33, 0.22), C(0.10, 0.12, 0.08), sstep(0.3, 0.9, a))
        col = mix(col, C(0.38, 0.36, 0.22), (j == 1) * cdf(noise(sh, 20, 2036, 1.5)) * 0.5)
        place(i, col, a, 0.9)
    # 6-7 rust (6) / urine (7) drip runs, vertical, source at the top
    for j, i in enumerate((6, 7)):
        f = radial(cs / 2, 0.12 * cs, 0.17 * cs, 0.05 * cs, 2040 + j, 0.2, 3)
        src = sstep(1.0, 0.6, f)
        top = lambda x: 0.13 * cs + 0.03 * cs
        cov, tv = runs(cs * 0.36, cs * 0.64, 0.11 * cs, 16, (0.25 * cs, 0.78 * cs), (2 * k, 7 * k), 2042 + j)
        var = 0.6 + 0.4 * cdf(noise(sh, 12, 2044 + j, 2.0, aniso=(1, 4)))
        streak = cov * (1 - tv) ** 0.6 * var
        wide = blur(streak, 6 * k, False) * 0.6
        a = np.clip(np.maximum.reduce([src * 0.7, streak * 0.85, wide]), 0, 0.9)
        edge = np.clip((a - blur(a, 2.5 * k, False)) * 3, 0, 1)
        if j == 0:
            col = mix(C(0.60, 0.35, 0.15), C(0.36, 0.17, 0.08), np.clip(sstep(0.2, 0.8, a) + edge, 0, 1))
            place(i, col, a, 0.85)
        else:
            col = mix(C(0.64, 0.55, 0.30), C(0.42, 0.32, 0.15), np.clip(sstep(0.2, 0.8, a) + edge, 0, 1))
            place(i, col, a * 0.8, 0.35)
    # 8-9 soot plumes (vertical, source at the bottom; for fire scorch on walls)
    for j, i in enumerate((8, 9)):
        t = 1 - yy / cs
        sway = noise(sh, 2, 2050 + j, 3.0) * 25 * k * t
        wdt = (0.05 + 0.38 * t ** 0.75) * cs
        dx = np.abs(xx - cs / 2 + sway)
        edge_n = noise(sh, 4, 2052 + j, 2.6, aniso=(1, 2.5)) * 0.22 + noise(sh, 14, 2053 + j, 2.2) * 0.05
        body = sstep(1.0, 0.25, dx / wdt + edge_n) * sstep(0.97, 0.7, t + noise(sh, 3, 2054 + j, 2.6) * 0.1)
        tongues = cdf(noise(sh, 5, 2056 + j, 2.4, aniso=(1, 3)))
        a = np.clip(body * (0.45 + 0.4 * tongues) * (0.35 + 0.75 * (1 - t) ** 1.2) * 1.15, 0, 0.96)
        a *= sstep(0.0, 0.04, t)
        core = sstep(0.45, 0.95, a)
        col = mix(C(0.22, 0.20, 0.18), C(0.07, 0.065, 0.06), core)
        col = mix(col, C(0.32, 0.22, 0.13), sstep(0.22, 0.02, t) * sstep(0.2, 0.0, dx / cs) * 0.5)
        place(i, col, a, 0.95)
    # 10-11 oil (10) and dark liquid (11) floor stains, glossy
    for j, i in enumerate((10, 11)):
        f = radial(cs / 2, cs / 2, 0.30 * cs, (0.24 if j == 0 else 0.18) * cs, 2060 + j, 0.28, 2.5)
        body = sstep(1.0, 0.95, f)
        a = body * (0.5 + 0.12 * cdf(noise(sh, 6, 2062 + j, 2.4)) + 0.25 * sstep(0.6, 0.97, f))
        drops = np.zeros(sh, F32)
        for _ in range(10):
            ang = rng.uniform(0, 2 * math.pi)
            rr_ = rng.uniform(0.33, 0.42) * cs
            r = rng.uniform(3, 12) * k
            d = np.sqrt((xx - cs / 2 - math.cos(ang) * rr_) ** 2 + (yy - cs / 2 - math.sin(ang) * rr_ * 0.8) ** 2)
            drops = np.maximum(drops, sstep(r, r * 0.7, d))
        a = np.clip(np.maximum(a, drops * 0.7), 0, 0.9)
        col = mix(C(0.22, 0.20, 0.17), C(0.09, 0.085, 0.08), sstep(0.4, 0.85, a))
        if j == 1:
            col = mix(col, C(0.30, 0.22, 0.13), 0.45)
        place(i, col, a, 0.25 if j == 0 else 0.35)
    # 12-13 burn / scorch marks on the floor (charred crackle centre, ash, brown halo)
    for j, i in enumerate((12, 13)):
        f = radial(cs / 2, cs / 2, 0.36 * cs, 0.31 * cs, 2070 + j, 0.25, 3)
        char = sstep(0.55, 0.4, f)
        scorch = sstep(1.0, 0.35, f)
        _, ce, _, _ = voronoi(sh, 700, 2071 + j, noise(sh, 30, 2076, 2.0) * 4 * k, noise(sh, 30, 2077, 2.0) * 4 * k)
        crackle = sstep(1.2 * k, 0.2 * k, ce) * char * sstep(0.3, 0.7, cdf(noise(sh, 20, 2078 + j, 1.5)))
        ash = sstep(1.6, 2.4, noise(sh, 120, 2072 + j, 2.4)) * sstep(0.6, 0.1, f)
        col = mix(C(0.36, 0.27, 0.18), C(0.075, 0.07, 0.065), np.clip(char + scorch * 0.25, 0, 1))
        col = mix(col, C(0.30, 0.29, 0.27), crackle * 0.5)
        col = mix(col, C(0.60, 0.58, 0.55), ash)
        a = np.clip(scorch * 0.7 + char * 0.27 + ash * 0.5, 0, 0.97) * (0.9 + 0.1 * cdf(noise(sh, 20, 2074 + j, 1.6)))
        place(i, col, a, 0.95)
    # 14-15 dust patches with footprints (14: dirty prints on dust, 15: prints/swipes wiped into dust)
    for j, i in enumerate((14, 15)):
        f = radial(cs / 2, cs / 2, 0.42 * cs, 0.38 * cs, 2080 + j, 0.3, 3)
        dust = sstep(1.0, 0.35, f) * (0.32 + 0.2 * cdf(noise(sh, 6, 2082 + j, 2.2)))
        prints = np.zeros(sh, F32)
        for q in range(4 if j == 0 else 3):
            ang = (-math.pi / 2 + rng.normal(0, 0.2)) if j == 0 else rng.uniform(0, 2 * math.pi)
            px = cs * (0.40 + 0.2 * (q % 2)) + rng.normal(0, 6 * k)
            py = cs * (0.80 - 0.2 * q) if j == 0 else rng.uniform(0.3, 0.7) * cs
            prints = np.maximum(prints, shoe_print(sh, px, py, ang, 0.24 * cs, 2084 + q + j * 10))
        swirl = sstep(0.6, 0.95, cdf(noise(sh, 6, 2095 + j, 2.6, aniso=(6, 1), angle=0.8))) * (j == 1)
        if j == 0:
            a = np.clip(dust + prints * 0.55, 0, 0.85)
            col = mix(C(0.63, 0.61, 0.57), C(0.27, 0.24, 0.21), np.clip(prints * 1.3, 0, 1))
        else:
            a = np.clip(dust * (1 - prints * 0.9) * (1 - swirl * 0.7) * 1.4, 0, 0.75)
            col = np.zeros(sh + (3,), F32) + C(0.65, 0.63, 0.58)
        place(i, col, a, 1.0)

    rgb, a = rgba[..., :3], rgba[..., 3]
    finish("stain_decals", np.clip(rgb, 0.035, 0.93), None, rough_all, ao=np.ones((S, S), F32), alpha=a,
           maps=("orm",))


# ------------------------------------------------------------------------------- graffiti atlas
GRAF = dict(
    throwups=[("ZEKO", C(0.78, 0.79, 0.80), "chrome"), ("OMBA", C(0.93, 0.45, 0.66), "pink"),
              ("RUFE", C(0.95, 0.52, 0.12), "orange"), ("TOXY", C(0.42, 0.72, 0.92), "sky"),
              ("KAS", C(0.78, 0.79, 0.80), "chrome")],
    tags=[("DREKO", C(0.07, 0.07, 0.08)), ("VAMZ", C(0.72, 0.10, 0.10)), ("KILO", C(0.12, 0.25, 0.65)),
          ("SEPT", C(0.07, 0.07, 0.08)), ("NUXA", C(0.75, 0.12, 0.14))],
)


def throwup_cell(S, word, fill, style, seed):
    k = S / 512
    cv = Canvas(S, seed)
    rng = cv.rng
    hgt = 0.36 * S
    letters, width = layout_word(word, 0, 0, hgt, rng, spacing=0.05, slant=0.12, jitter=0.02,
                                 rot=rng.uniform(-0.08, 0.04), scale_var=0.1, base_var=0.08)
    r = 0.15 * hgt
    flat = [p for L in letters for p in L]
    fitted, sc = fit_points(flat, S, margin=0.06 + r / S)
    r *= sc
    hgt *= sc
    it = iter(fitted)
    letters = [[next(it) for _ in L] for L in letters]
    ow = 0.06 * hgt
    sds = []
    for L in letters:
        polys = []
        for s in L:
            s2 = chaikin(s, 2)
            wob = r * (1 + 0.12 * np.sin(np.linspace(0, rng.uniform(4, 9), len(s2)) + rng.uniform(0, 6)))
            polys.append((s2, wob))
        sds.append(skel_sd(S, polys))
    sd_all = np.minimum.reduce(sds)
    outline_c = C(0.08, 0.08, 0.10) if style != "sky" else C(0.10, 0.10, 0.25)
    shadow_c = {"chrome": C(0.14, 0.12, 0.30), "pink": C(0.30, 0.10, 0.25), "orange": C(0.35, 0.12, 0.08),
                "sky": C(0.08, 0.15, 0.32)}[style]
    # background: faint overspray cloud / 3D block shadow
    off = np.array([0.045, 0.06]) * hgt
    sd_sh = ndi.shift(sd_all, (off[1], off[0]), order=1, mode="nearest")
    cv.spray(np.minimum(sd_sh, sd_all) - ow * 1.4, shadow_c, soft=1.0, halo=6 * k, halo_amt=0.18, cover=0.1)
    yy, xx = grid(S, S)
    ys = np.nonzero(sd_all < 0)[0]
    y0, y1 = (ys.min(), ys.max()) if len(ys) else (0, S)
    vt = np.clip((yy - y0) / max(1, y1 - y0), 0, 1)
    if style == "chrome":
        fillc = mix(C(0.86, 0.87, 0.88), C(0.50, 0.53, 0.58), sstep(0.35, 0.55, vt))
        fillc = mix(fillc, C(0.82, 0.83, 0.85), sstep(0.6, 0.95, vt))
    else:
        fillc = mix(fill * 1.08, fill * 0.82, vt)
    for i, sd in enumerate(sds):
        cv.spray(sd - ow, outline_c, soft=0.9, halo=4 * k, halo_amt=0.12, speck=0.15, cover=0.04)
        core = cv.spray(sd, fillc, soft=0.9, halo=2 * k, halo_amt=0.05, speck=0.05, cover=0.18,
                        cover_freq=8)
        # highlight strokes: short white dashes offset toward upper-left inside the fill
        L = letters[i]
        s = chaikin(L[0], 2)
        n = len(s)
        a0 = int(n * rng.uniform(0.05, 0.3))
        a1 = min(n, a0 + int(n * rng.uniform(0.25, 0.45)))
        hs = s[a0:a1] + np.array([-0.4 * r, -0.4 * r])
        if len(hs) >= 2:
            sdh = skel_sd(S, [(hs, max(2.0, 0.13 * r))])
            sdh = np.maximum(sdh, sd + 0.25 * r)
            cv.spray(sdh, C(0.93, 0.93, 0.92), soft=0.8, halo=2 * k, halo_amt=0.1, speck=0.1, cover=0.0)
    # drips from the fill and the outline
    drips = drips_from(sd_all < 0, rng, rng.integers(3, 7), 2.6 * k, 70 * k, S)
    if drips:
        cv.spray(skel_sd(S, drips), fillc if style != "chrome" else C(0.70, 0.72, 0.75), soft=0.8,
                 halo=2 * k, halo_amt=0.05, speck=0.05, cover=0.0)
    dr2 = drips_from(sd_all < ow, rng, rng.integers(1, 4), 2.2 * k, 55 * k, S)
    if dr2:
        cv.spray(np.maximum(skel_sd(S, dr2), -sd_all - ow), outline_c, soft=0.8, halo=2 * k,
                 halo_amt=0.05, speck=0.05, cover=0.0)
    # sparkle stars
    for _ in range(rng.integers(1, 3)):
        sx, sy = rng.uniform(0.15, 0.85) * S, rng.uniform(0.1, 0.3) * S
        sz = rng.uniform(10, 18) * k
        sds_ = skel_sd(S, [(np.array([[sx - sz, sy], [sx + sz, sy]]), 1.6 * k),
                           (np.array([[sx, sy - sz * 1.3], [sx, sy + sz * 1.3]]), 1.6 * k)])
        cv.spray(sds_, C(0.92, 0.92, 0.9), soft=0.8, halo=3 * k, halo_amt=0.15, speck=0.1, cover=0)
    return cv.result()


def tag_cell(S, word, color, seed, hgt_frac=0.26, cross=None, drip_n=(2, 5)):
    k = S / 512
    cv = Canvas(S, seed)
    rng = cv.rng
    pts = tag_path(word, S, rng, 0, 0, hgt_frac * S, slant=rng.uniform(0.3, 0.6), spacing=-0.05,
                   rot=rng.uniform(-0.18, 0.05))
    (pts,), sc = fit_points([pts], S, margin=0.1)
    n = len(pts)
    t = np.linspace(0, 1, n)
    rad = (5.2 * k) * (0.8 + 0.35 * np.sin(t * rng.uniform(8, 15) + rng.uniform(0, 6)) ** 2)
    rad[: max(2, n // 60)] *= 1.5          # heavier start (pen pressure)
    sd = skel_sd(S, [(pts, rad)])
    cv.spray(sd, color, soft=0.9, halo=3.5 * k, halo_amt=0.12, speck=0.12, cover=0.08)
    drips = drips_from(sd < 0, rng, rng.integers(*drip_n), 1.8 * k, 60 * k, S)
    if drips:
        cv.spray(skel_sd(S, drips), color, soft=0.8, halo=2 * k, halo_amt=0.05, speck=0.04, cover=0)
    if cross is not None:
        ys = np.nonzero(sd < 0)
        cy = ys[0].mean()
        p = np.array([[0.06 * S, cy + 0.05 * S], [0.5 * S, cy - 0.02 * S], [0.94 * S, cy - 0.07 * S]], F32)
        p = chaikin(p, 3) + rng.normal(0, 0.6, (len(chaikin(p, 3)), 2))
        sdc = skel_sd(S, [(p, 6.0 * k)])
        cv.spray(sdc, cross, soft=0.9, halo=5 * k, halo_amt=0.2, speck=0.2, cover=0.1)
        dr = drips_from(sdc < 0, rng, 4, 2.6 * k, 90 * k, S)
        if dr:
            cv.spray(skel_sd(S, dr), cross, soft=0.8, halo=2 * k, halo_amt=0.05, speck=0.05, cover=0)
    return cv.result()


def crew_cell(S, words, colors, seed):
    k = S / 512
    cv = Canvas(S, seed)
    rng = cv.rng
    paths = []
    for j, w in enumerate(words):
        p = tag_path(w, S, rng, 0, j * 0.3 * S, (0.2 if j == 0 else 0.15) * S, slant=0.35,
                     spacing=0.0, rot=rng.uniform(-0.1, 0.05), flourish=(j == len(words) - 1))
        paths.append(p)
    allp = np.vstack(paths)
    cx, top = allp[:, 0].mean(), allp[:, 1].min() - 0.05 * S
    w = 0.08 * S
    crown = np.array([[cx - w, top], [cx - w, top - 0.6 * w], [cx - 0.5 * w, top - 0.25 * w],
                      [cx, top - 0.8 * w], [cx + 0.5 * w, top - 0.25 * w], [cx + w, top - 0.6 * w],
                      [cx + w, top], [cx - w, top]], F32)
    fitted, sc = fit_points(paths + [crown], S, margin=0.1)
    paths, crown = fitted[:-1], fitted[-1]
    for j, p in enumerate(paths):
        n = len(p)
        rad = (5.0 * k if j == 0 else 4.0 * k) * (0.85 + 0.3 * np.sin(np.linspace(0, 12, n)) ** 2)
        sd = skel_sd(S, [(p, rad)])
        cv.spray(sd, colors[j], soft=0.9, halo=3.5 * k, halo_amt=0.12, speck=0.12, cover=0.08)
        dr = drips_from(sd < 0, rng, 3, 1.7 * k, 50 * k, S)
        if dr:
            cv.spray(skel_sd(S, dr), colors[j], soft=0.8, halo=2 * k, halo_amt=0.05, speck=0.04, cover=0)
    # small crown above the stack
    cv.spray(skel_sd(S, [(crown, 2.6 * k)]), colors[0], soft=0.9, halo=3 * k, halo_amt=0.12, cover=0.05)
    return cv.result()


def stencil_cell(S, seed):
    k = S / 512
    cv = Canvas(S, seed)
    yy, xx = grid(S, S)

    def circ(cx, cy, r):
        return np.sqrt((xx - cx * S) ** 2 + (yy - cy * S) ** 2) - r * S

    def box(cx, cy, hx, hy, rr=0.0):
        qx = np.abs(xx - cx * S) - hx * S + rr * S
        qy = np.abs(yy - cy * S) - hy * S + rr * S
        return np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - rr * S

    def smin(a, b, kk):
        h = np.clip(0.5 + 0.5 * (b - a) / kk, 0, 1)
        return b + (a - b) * h - kk * h * (1 - h)
    skull = smin(circ(0.5, 0.40, 0.26), box(0.5, 0.64, 0.155, 0.10, 0.04), 0.06 * S)
    skull = np.minimum(skull, box(0.5, 0.80, 0.12, 0.035, 0.02))            # lower jaw
    holes = np.minimum.reduce([
        circ(0.40, 0.45, 0.07), circ(0.60, 0.45, 0.07),
        np.maximum(circ(0.5, 0.585, 0.04), -(yy - 0.555 * S)),             # nose
        box(0.44, 0.735, 0.012, 0.045), box(0.5, 0.735, 0.012, 0.045), box(0.56, 0.735, 0.012, 0.045),
        box(0.5, 0.735, 0.13, 0.008),                                      # mouth gap
    ])
    sd = np.maximum(skull, -holes)
    fuzz = noise((S, S), 80, seed + 1, 1.2) * 0.6
    cv.spray(sd + fuzz, C(0.07, 0.07, 0.075), soft=0.7, halo=2.5 * k, halo_amt=0.18, speck=0.3,
             cover=0.12, cover_freq=10)
    # stencil text bar under the skull
    rng = cv.rng
    sdw = paint_word_mask("NOKA", S, 0.5 * S, 0.93 * S, 0.075 * S, 4.5 * k, rng)
    cv.spray(sdw, C(0.07, 0.07, 0.075), soft=0.7, halo=2 * k, halo_amt=0.15, speck=0.25, cover=0.1)
    return cv.result()


def heart_cell(S, seed):
    k = S / 512
    cv = Canvas(S, seed)
    rng = cv.rng
    t = np.linspace(0, 2 * math.pi, 200)
    hx = 16 * np.sin(t) ** 3
    hy = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    sc = 0.021 * S
    pts = [(0.5 * S + x * sc, 0.55 * S + y * sc) for x, y in zip(hx, hy)]
    img = Image.new("L", (S, S), 0)
    ImageDraw.Draw(img).polygon(pts, fill=255)
    sd = mask_sd(np.asarray(img) > 127)
    # crown on top of the heart
    cw = 0.13 * S
    top = 0.25 * S
    crown = np.array([[0.5 * S - cw, top], [0.5 * S - cw, top - 0.55 * cw], [0.5 * S - 0.5 * cw, top - 0.2 * cw],
                      [0.5 * S, top - 0.75 * cw], [0.5 * S + 0.5 * cw, top - 0.2 * cw],
                      [0.5 * S + cw, top - 0.55 * cw], [0.5 * S + cw, top], [0.5 * S - cw, top]], F32)
    sdcr = skel_sd(S, [(crown, 4.5 * k)])
    # arrow through the heart
    a0 = np.array([0.1 * S, 0.75 * S])
    a1 = np.array([0.88 * S, 0.36 * S])
    shaft = skel_sd(S, [(np.array([a0, a1]), 5 * k)])
    d = (a1 - a0) / np.linalg.norm(a1 - a0)
    nrm = np.array([-d[1], d[0]])
    head = Image.new("L", (S, S), 0)
    tip = a1 + d * 0.05 * S
    ImageDraw.Draw(head).polygon([tuple(tip), tuple(a1 - d * 0.03 * S + nrm * 0.04 * S),
                                  tuple(a1 - d * 0.03 * S - nrm * 0.04 * S)], fill=255)
    for f in (0.0, 0.03, 0.06):
        b = a0 + d * f * S
        ImageDraw.Draw(head).line([tuple(b), tuple(b - d * 0.04 * S + nrm * 0.035 * S)], fill=255, width=int(5 * k))
        ImageDraw.Draw(head).line([tuple(b), tuple(b - d * 0.04 * S - nrm * 0.035 * S)], fill=255, width=int(5 * k))
    sdh = mask_sd(np.asarray(head) > 127)
    # back half of arrow is behind the heart: paint arrow first, heart over, front shaft after
    proj = (grid(S, S)[1] - a0[0]) * d[0] + (grid(S, S)[0] - a0[1]) * d[1]
    back = np.where(proj < 0.45 * np.linalg.norm(a1 - a0), np.minimum(shaft, sdh), 1e4)
    front = np.where(proj >= 0.45 * np.linalg.norm(a1 - a0), np.minimum(shaft, sdh), 1e4)
    arrow_c = C(0.10, 0.10, 0.12)
    cv.spray(back, arrow_c, soft=0.9, halo=3 * k, halo_amt=0.12, cover=0.05)
    cv.spray(sd - 7 * k, C(0.12, 0.05, 0.06), soft=0.9, halo=5 * k, halo_amt=0.18, cover=0.05)
    cv.spray(sd, C(0.85, 0.18, 0.25), soft=0.9, halo=2 * k, halo_amt=0.05, cover=0.2, cover_freq=7)
    hl = np.array([[0.36 * S, 0.40 * S], [0.33 * S, 0.47 * S], [0.35 * S, 0.53 * S]], F32)
    cv.spray(skel_sd(S, [(chaikin(hl, 2), 4 * k)]), C(0.95, 0.85, 0.85), soft=0.8, halo=2 * k, halo_amt=0.1, cover=0)
    cv.spray(front, arrow_c, soft=0.9, halo=3 * k, halo_amt=0.12, cover=0.05)
    cv.spray(sdcr, C(0.95, 0.75, 0.15), soft=0.9, halo=4 * k, halo_amt=0.15, cover=0.08)
    dr = drips_from(sd < 0, rng, 4, 2.4 * k, 80 * k, S)
    if dr:
        cv.spray(skel_sd(S, dr), C(0.80, 0.16, 0.22), soft=0.8, halo=2 * k, halo_amt=0.05, cover=0)
    return cv.result()


def drip_word_cell(S, word, color, seed):
    k = S / 512
    cv = Canvas(S, seed)
    rng = cv.rng
    letters, _ = layout_word(word, 0, 0, 0.3 * S, rng, spacing=0.22, slant=0.05, jitter=0.02,
                             rot=rng.uniform(-0.05, 0.05), scale_var=0.08, base_var=0.05)
    flat = [p for L in letters for p in L]
    fitted, sc = fit_points(flat, S, margin=0.1)
    fitted = [p - np.array([0, 0.12 * S]) for p in fitted]
    polys = [(chaikin(p, 1), 11 * k * sc) for p in fitted]
    sd = skel_sd(S, polys)
    cv.spray(sd, color, soft=0.9, halo=6 * k, halo_amt=0.2, speck=0.25, cover=0.12)
    drips = drips_from(sd < 0, rng, 22, 4.0 * k, 260 * k, S)
    if drips:
        cv.spray(skel_sd(S, drips), color, soft=0.8, halo=2.5 * k, halo_amt=0.08, speck=0.05, cover=0.04)
    return cv.result()


@tex("graffiti_atlas")
def graffiti_atlas():
    S = RES(2048)
    cs = S // 4
    rgba = np.zeros((S, S, 4), F32)
    cells = []
    for i, (w, fill, style) in enumerate(GRAF["throwups"]):
        cells.append(lambda w=w, fill=fill, style=style, i=i: throwup_cell(cs, w, fill, style, 3000 + i * 17))
    for i, (w, c) in enumerate(GRAF["tags"]):
        cells.append(lambda w=w, c=c, i=i: tag_cell(cs, w, c, 3100 + i * 17))
    cells.append(lambda: crew_cell(cs, ["TBK", "ROSKO"], [C(0.07, 0.07, 0.08), C(0.12, 0.30, 0.70)], 3200))
    cells.append(lambda: crew_cell(cs, ["NVR", "KASH"], [C(0.72, 0.10, 0.12), C(0.07, 0.07, 0.08)], 3217))
    cells.append(lambda: stencil_cell(cs, 3300))
    cells.append(lambda: tag_cell(cs, "ZUKE", C(0.15, 0.28, 0.70), 3400, cross=C(0.75, 0.10, 0.10)))
    cells.append(lambda: heart_cell(cs, 3500))
    cells.append(lambda: drip_word_cell(cs, "VOID", C(0.35, 0.72, 0.22), 3600))
    for i, fn in enumerate(cells):
        rgb, a = fn()
        cy0, cx0 = (i // 4) * cs, (i % 4) * cs
        # keep paint off the cell border so mip-maps don't bleed across cells
        yy, xx = grid(cs, cs)
        fade = sstep(0, 6, np.minimum(np.minimum(xx, cs - 1 - xx), np.minimum(yy, cs - 1 - yy)))
        rgba[cy0:cy0 + cs, cx0:cx0 + cs, :3] = rgb
        rgba[cy0:cy0 + cs, cx0:cx0 + cs, 3] = a * fade
    rgb, a = rgba[..., :3], rgba[..., 3]
    # bleed paint colour into transparent pixels (prevents dark halos when filtering)
    filled = blur(rgb * a[..., None], 4, False) / np.maximum(blur(a, 4, False), 1e-3)[..., None]
    rgb = np.where(a[..., None] > 0.02, rgb, np.clip(filled, 0, 1))
    finish("graffiti_atlas", rgb, None, alpha=a, maps=())


@tex("candle_flame")
def candle_flame():
    S = RES(256)
    yy, xx = grid(S, S)
    u = (xx + 0.5) / S - 0.5
    v = (yy + 0.5) / S
    base, tip = 0.88, 0.08
    t = np.clip((base - v) / (base - tip), -0.2, 1.2)            # 0 at base, 1 at tip
    prof = 0.17 * np.clip(t + 0.12, 0, None) ** 0.45 * np.clip(1 - t, 0, None) ** 0.9 * 1.9
    f = np.abs(u) / np.maximum(prof, 1e-3)
    shape = sstep(1.0, 0.55, f) * sstep(-0.12, 0.05, t) * sstep(1.02, 0.85, t)
    core = sstep(0.75, 0.15, f) * sstep(0.0, 0.2, t) * sstep(0.75, 0.35, t)
    glow = np.exp(-(u ** 2 + ((v - 0.55) * 0.6) ** 2) / 0.02) * 0.25
    alpha = np.clip(np.maximum(shape, glow), 0, 1)
    emis = mix(C(0.75, 0.32, 0.12), C(1.0, 0.82, 0.55), sstep(0.2, 1.0, shape))
    emis = mix(emis, C(1.0, 0.98, 0.92), core)
    blue = sstep(0.12, 0.0, t) * sstep(-0.12, 0.0, t) * shape
    emis = mix(emis, C(0.35, 0.45, 0.9), blue * 0.6)
    inten = np.clip(shape * (0.6 + 0.4 * core) + glow, 0, 1)
    emis = emis * inten[..., None]
    alb = np.clip(mix(C(1.0, 0.75, 0.4), C(1.0, 0.95, 0.85), core), 0, 1)
    save_png("candle_flame_albedo.png", np.dstack([alb, alpha]))
    save_jpg("candle_flame_emissive.jpg", emis, 92)


# =================================================================================== contact sheet
def contact_sheet():
    files = sorted(p for p in OUT.glob("*_albedo.*"))
    files += sorted(OUT.glob("*_emissive.jpg"))
    th = 300
    cols = 6
    rows = math.ceil(len(files) / cols)
    sheet = Image.new("RGB", (cols * th, rows * (th + 22)), (40, 40, 40))
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:
        font = ImageFont.load_default()
    dr = ImageDraw.Draw(sheet)
    for i, p in enumerate(files):
        im = Image.open(p)
        if im.mode == "RGBA":
            bg = Image.new("RGBA", im.size, (140, 136, 128, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB").resize((th - 6, th - 6), Image.LANCZOS)
        x, y = (i % cols) * th, (i // cols) * (th + 22)
        sheet.paste(im, (x + 3, y + 3))
        dr.text((x + 6, y + th), p.name, fill=(230, 230, 230), font=font)
    sheet.save(OUT / "_preview.jpg", quality=88)


# ============================================================================================ main
def main():
    global QS
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        QS = 0.5
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(TEX)
    bad = [n for n in names if n not in TEX]
    if bad:
        sys.exit(f"unknown texture(s): {bad}; known: {list(TEX)}")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n in names:
        t = time.time()
        TEX[n]()
        print(f"  {n:18s} {time.time() - t:6.1f}s", flush=True)
    contact_sheet()
    total = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file() and not p.name.startswith("_"))
    print(f"done in {time.time() - t0:.1f}s; textures total {total / 1e6:.1f} MB "
          f"({len(list(OUT.glob('*')))} files) -> {OUT}")


if __name__ == "__main__":
    main()
