"""Lay out every prop in props.CATALOG on a grid, export build/props_preview.gltf and render a
quick sanity image build/props_preview.png with a tiny numpy z-buffer rasterizer.

usage: python3 generator/props_preview.py [--seed N] [--only name1,name2] [--variants K]
                                          [--out build/props_preview] [--no-gltf]
"""
from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gltfkit  # noqa: E402
import props  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

COLORS = {
    "concrete_raw": (0.55, 0.54, 0.52), "concrete_floor": (0.5, 0.5, 0.48),
    "brick_exposed": (0.62, 0.3, 0.22), "tiles_wall": (0.8, 0.8, 0.75),
    "steel_rusty": (0.5, 0.3, 0.18), "wood_plank": (0.6, 0.45, 0.28), "plywood": (0.72, 0.6, 0.42),
    "mattress_fabric": (0.78, 0.74, 0.62), "blanket_wool": (0.45, 0.22, 0.2),
    "sleeping_bag": (0.2, 0.35, 0.55), "cardboard": (0.66, 0.5, 0.32), "trash_bag": (0.08, 0.08, 0.09),
    "metal_can": (0.75, 0.15, 0.12), "cloth_clothes": (0.35, 0.45, 0.35), "glass_dirty": (0.6, 0.65, 0.6),
    "paper_litter": (0.85, 0.83, 0.78), "foliage_weeds": (0.3, 0.5, 0.15), "candle_flame": (1.0, 0.75, 0.3),
    "glass_green": (0.15, 0.45, 0.2), "glass_brown": (0.4, 0.22, 0.08), "glass_clear": (0.75, 0.8, 0.8),
    "plastic_white": (0.85, 0.85, 0.82), "plastic_blue": (0.15, 0.3, 0.7), "plastic_red": (0.75, 0.12, 0.1),
    "rubber_black": (0.07, 0.07, 0.07), "wax": (0.9, 0.86, 0.75), "ash_char": (0.1, 0.09, 0.08),
    "fabric_dark": (0.16, 0.16, 0.2),
}


def build_layout(seed=1, only=None, variants=1, row_width=16.0, gap=0.5):
    names = [n for n in props.CATALOG if not only or n in only]
    placed = []      # (name, parts_world, (x, z))
    x = z = 0.0
    row_depth = 0.0
    for name in names:
        for v in range(variants):
            rng = np.random.default_rng(seed * 1000 + v * 7919 + zlib.crc32(name.encode()) % 997)
            parts = props.CATALOG[name](rng)
            probs = props.validate(parts, name)
            for p in probs:
                print("VALIDATION:", p)
            lo = np.min([m.p.min(0) for m, _ in parts], 0)
            hi = np.max([m.p.max(0) for m, _ in parts], 0)
            w, d = hi[0] - lo[0], hi[2] - lo[2]
            if x + w > row_width and x > 0:
                x = 0.0
                z += row_depth + gap
                row_depth = 0.0
            M = gltfkit.translate(x - lo[0], 0, z - lo[2])
            placed.append((name, props.tf_parts(parts, M), (x + w / 2, z + d / 2)))
            x += w + gap
            row_depth = max(row_depth, d)
    return placed


def export_gltf(placed, path):
    sc = gltfkit.Scene()
    for mat in props.MATERIAL_NAMES:
        c = COLORS.get(mat, (0.7, 0.7, 0.7))
        alpha = "BLEND" if mat.startswith("glass") else ("MASK" if mat in ("foliage_weeds",) else "OPAQUE")
        sc.material(gltfkit.Material(mat, color=(*c, 0.5 if alpha == "BLEND" else 1.0), alpha=alpha,
                                     emissive=(1, 0.7, 0.3) if mat == "candle_flame" else (0, 0, 0)))
    for _, parts, _ in placed:
        for m, mat in parts:
            sc.add(m, mat)
    return sc.export(path)


# ------------------------------------------------------------------------------------- rasterizer
def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = map(lambda v: np.asarray(v, float), (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    V = np.eye(4)
    V[0, :3], V[1, :3], V[2, :3] = r, u, -f
    V[:3, 3] = -V[:3, :3] @ eye
    return V


def render(placed, eye, target, out_png, W=1600, H=1000, fov=40.0, floor=True, light_dir=(0.5, 0.8, 0.3)):
    V = look_at(eye, target)
    fy = 1 / np.tan(np.radians(fov) / 2)
    fx = fy * H / W
    img = np.zeros((H, W, 3))
    sky = np.linspace(0.75, 0.55, H)[:, None, None] * np.array([0.8, 0.85, 1.0])
    img[:] = sky
    zbuf = np.full((H, W), np.inf)
    light = np.array(light_dir, float)
    light /= np.linalg.norm(light)
    tris_all = []
    for _, parts, _ in placed:
        for m, mat in parts:
            tris_all.append((m, np.array(COLORS.get(mat, (0.7, 0.7, 0.7)))))
    if floor:
        lo = np.min([m.p.min(0) for m, _ in tris_all], 0) - 1
        hi = np.max([m.p.max(0) for m, _ in tris_all], 0) + 1
        fm = gltfkit.quad((lo[0], 0, lo[2]), (lo[0], 0, hi[2]), (hi[0], 0, hi[2]), (hi[0], 0, lo[2]))
        tris_all.append((fm, np.array([0.42, 0.41, 0.4])))
    for m, col in tris_all:
        P = np.c_[m.p, np.ones(len(m.p))] @ V.T
        z = -P[:, 2]
        sx = (P[:, 0] / np.maximum(z, 1e-6) * fx * 0.5 + 0.5) * W
        sy = (0.5 - P[:, 1] / np.maximum(z, 1e-6) * fy * 0.5) * H
        tri = m.i.reshape(-1, 3)
        za = z[tri]
        vis = (za > 0.05).all(1)
        X, Y = sx[tri], sy[tri]
        # back-face cull (screen-space signed area; CCW in world -> CW in y-down screen)
        area = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
        vis &= area < 0
        vis &= (X.max(1) >= 0) & (X.min(1) < W) & (Y.max(1) >= 0) & (Y.min(1) < H)
        nrm = m.n[tri].mean(1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        shade = 0.35 + 0.65 * np.clip(nrm @ light, 0, 1)
        for t in np.where(vis)[0]:
            x0, x1 = int(max(np.floor(X[t].min()), 0)), int(min(np.ceil(X[t].max()), W - 1))
            y0, y1 = int(max(np.floor(Y[t].min()), 0)), int(min(np.ceil(Y[t].max()), H - 1))
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            (ax, bx, cx), (ay, by, cy) = X[t], Y[t]
            d = area[t]
            w0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) / d
            w1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) / d
            w2 = 1 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not inside.any():
                continue
            zz = 1 / (w0 / za[t, 0] + w1 / za[t, 1] + w2 / za[t, 2])
            sub = zbuf[y0:y1 + 1, x0:x1 + 1]
            upd = inside & (zz < sub)
            sub[upd] = zz[upd]
            img[y0:y1 + 1, x0:x1 + 1][upd] = col * shade[t]
    if out_png is None:
        return img
    write_png(out_png, img)
    return img


def contact_sheet(placed, out_png, tile=(400, 300), cols=6, yaw=0.6, pitch=0.5):
    """Render every placed prop framed in its own tile (3/4 view)."""
    tw, th = tile
    rows = (len(placed) + cols - 1) // cols
    sheet = np.zeros((rows * th, cols * tw, 3))
    for k, item in enumerate(placed):
        _, parts, _ = item
        lo = np.min([m.p.min(0) for m, _ in parts], 0)
        hi = np.max([m.p.max(0) for m, _ in parts], 0)
        c = (lo + hi) / 2
        rad = np.linalg.norm(hi - lo) / 2 + 0.05
        d = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        eye = c + d * rad / np.tan(np.radians(18))
        img = render([item], eye, c, None, tw, th, 36.0)
        img[:2] = img[:, :2] = 0.2
        r, q = divmod(k, cols)
        sheet[r * th:(r + 1) * th, q * tw:(q + 1) * tw] = img
    write_png(out_png, sheet)


def write_png(path, img):
    a = (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    h, w = a.shape[:2]
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "build" / "props_preview"))
    ap.add_argument("--no-gltf", action="store_true")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--row", type=float, default=16.0)
    ap.add_argument("--sheet", action="store_true", help="also write <out>_sheet.png (one tile per prop)")
    ap.add_argument("--yaw", type=float, default=0.6)
    args = ap.parse_args()
    only = set(filter(None, args.only.split(",")))
    placed = build_layout(args.seed, only, args.variants, args.row)
    tri = sum(m.triangles for _, ps, _ in placed for m, _ in ps)
    print(f"{len(placed)} props, {tri} triangles")
    if not args.no_gltf:
        export_gltf(placed, Path(args.out).with_suffix(".gltf"))
    lo = np.min([m.p.min(0) for _, ps, _ in placed for m, _ in ps], 0)
    hi = np.max([m.p.max(0) for _, ps, _ in placed for m, _ in ps], 0)
    c = (lo + hi) / 2
    ext = max(hi[0] - lo[0], hi[2] - lo[2])
    eye = c + np.array([-0.35, 0.75, 0.85]) * ext * 0.95
    target = c.copy()
    target[1] = 0.2
    render(placed, eye, target, Path(args.out).with_suffix(".png"), args.width, args.height)
    if args.sheet:
        contact_sheet(placed, Path(str(args.out) + "_sheet.png"), yaw=args.yaw)


if __name__ == "__main__":
    main()
