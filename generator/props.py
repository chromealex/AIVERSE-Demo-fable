"""Procedural prop library for the derelict squat scene (written from scratch for this project).

Every prop is a function ``name(rng, **params) -> list[(Mesh, material_name)]``.

Conventions
- Meshes are in LOCAL space: origin at the prop's footprint centre on the floor, y = 0 is the
  floor, +Y up, metres.  The assembler transforms and places them.
- Triangles are counter-clockwise seen from outside; normals are unit length.
- Tiling materials get world-scaled UVs (``TILE`` metres per repeat); atlas materials
  (paper_litter 4x4, foliage_weeds 2x2) get random cells; candle_flame is one quad texture.
- metal_can: u = angle / 2pi around the can, v = 1 - y / H (v = 0 at the lid, 1 at the base).
- Thin double-sided goods (cloth, paper, leaves, tent fabric) are emitted as two layers with a
  small offset, so they render correctly with or without double-sided materials.

Special helpers
- ``candle_jar_flame_offset(**params)``  -> (x, y, z) local position of the flame centre.
- ``hanging_cable_endpoints(**params)``  -> (p0, p1) as given / defaulted.
- ``clothesline_endpoints(**params)``    -> (p0, p1).
- ``broken_light_fixture_anchor(**params)`` -> ceiling anchor point of the chain.
- ``validate(parts)`` -> list of problems (empty when fine).
"""
from __future__ import annotations

import math

import numpy as np

try:
    from .gltfkit import Mesh, merge, box, translate, scale, rot_x, rot_y, rot_z, compose
except ImportError:  # run as a plain script from generator/
    from gltfkit import Mesh, merge, box, translate, scale, rot_x, rot_y, rot_z, compose

TAU = 2 * math.pi

TILE = dict(concrete_raw=2.0, concrete_floor=4.0, brick_exposed=2.0, tiles_wall=1.5,
            steel_rusty=1.0, wood_plank=1.2, plywood=1.2, mattress_fabric=1.0, blanket_wool=1.0,
            sleeping_bag=1.0, cardboard=1.0, trash_bag=0.6, metal_can=0.25, cloth_clothes=0.8,
            glass_dirty=1.0)


def T(mat):
    return TILE.get(mat, 1.0)


# =============================================================================================== noise
class Noise:
    """Smooth multi-octave noise built from random-direction sine waves (cheap, seamless, any dim).
    Output roughly in [-1, 1] (std ~0.6)."""

    def __init__(self, rng, octaves=3, wavelength=1.0, dims=3, waves=5, gain=0.5):
        self.dirs, self.ph, self.amp = [], [], []
        for o in range(octaves):
            f = TAU / wavelength * (2.0 ** o)
            for _ in range(waves):
                d = rng.normal(size=dims)
                d /= np.linalg.norm(d) + 1e-12
                self.dirs.append(d * f * rng.uniform(0.75, 1.3))
                self.ph.append(rng.uniform(0, TAU))
                self.amp.append(gain ** o / math.sqrt(waves) * 1.2)
        self.dirs = np.array(self.dirs)
        self.ph = np.array(self.ph)
        self.amp = np.array(self.amp)

    def __call__(self, P):
        P = np.asarray(P, float)
        return np.sin(P @ self.dirs.T + self.ph) @ self.amp


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ============================================================================================ mesh ops
def grid_idx(nr, nc):
    """Triangles for an nr x nc row-major vertex grid; normal = d(row) x d(col)."""
    j, i = np.mgrid[0:nr - 1, 0:nc - 1]
    a = j * nc + i
    b, c = a + 1, a + nc
    d = c + 1
    return np.stack([a, c, b, b, c, d], -1).reshape(-1)


def mk(P, I, UV=None, N=None, C=None):
    P = np.asarray(P, float).reshape(-1, 3)
    return Mesh(P, N, UV, I, C)


def fix_winding(m):
    """Flip triangles whose geometric normal disagrees with their vertex normals."""
    tri = m.i.reshape(-1, 3).copy()
    a, b, c = m.p[tri[:, 0]], m.p[tri[:, 1]], m.p[tri[:, 2]]
    fn = np.cross(b - a, c - a)
    vn = m.n[tri].sum(axis=1)
    bad = np.einsum("ij,ij->i", fn, vn) < 0
    tri[bad] = tri[bad][:, [0, 2, 1]]
    m.i = tri.reshape(-1).astype(np.uint32)
    return m


def orient_outward(m, center):
    """Flip the whole mesh if most faces point towards `center`."""
    tri = m.i.reshape(-1, 3)
    a, b, c = m.p[tri[:, 0]], m.p[tri[:, 1]], m.p[tri[:, 2]]
    fn = np.cross(b - a, c - a)
    cen = (a + b + c) / 3 - np.asarray(center, np.float32)
    if np.einsum("ij,ij->i", fn, cen).sum() < 0:
        m.flip()
    return m


def weld_normals(m, decimals=5):
    """Average normals of coincident vertices (removes seams of split meshes)."""
    key = np.round(m.p.astype(np.float64), decimals)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    acc = np.zeros((inv.max() + 1, 3))
    np.add.at(acc, inv, m.n.astype(np.float64))
    n = acc[inv]
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ok = ln[:, 0] > 1e-9
    m.n[ok] = (n[ok] / ln[ok]).astype(np.float32)
    return m


def refresh(m, weld=True):
    m.recompute_normals()
    if weld:
        weld_normals(m)
    return m


def tf(m, M):
    return m.copy().transform(M)


def tf_parts(parts, M):
    return [(m.copy().transform(M), mat) for m, mat in parts]


def ground(parts, eps=0.0):
    """Translate parts so the lowest vertex touches y = eps."""
    lo = min(float(m.p[:, 1].min()) for m, _ in parts)
    return tf_parts(parts, translate(0, eps - lo, 0))


def two_sided(m, offset=0.002):
    """Return [front, back] layers: back is a flipped copy pushed along -normal."""
    b = m.copy()
    b.p = (b.p - b.n * offset).astype(np.float32)
    b.flip()
    return [m, b]


def drop_faces(m, keep):
    """Keep only triangles where `keep` (bool per triangle) is True; unused vertices remain."""
    tri = m.i.reshape(-1, 3)[keep]
    out = m.copy()
    out.i = tri.reshape(-1).astype(np.uint32)
    return out


def compact(m):
    used = np.unique(m.i)
    remap = np.full(len(m.p), -1, np.int64)
    remap[used] = np.arange(len(used))
    return Mesh(m.p[used], m.n[used], m.uv[used], remap[m.i],
                None if m.c is None else m.c[used])


def atlas_uv(uv01, cell, n):
    """Map unit uv into atlas cell (cx, cy) of an n x n atlas."""
    cx, cy = cell
    return (np.asarray(uv01, float) + np.array([cx, cy])) / n


# ========================================================================================= primitives
def _rbox_axis(h, r, k, nd):
    th = np.linspace(0, math.pi / 4, k + 1)
    arc = (h - r) + r * np.tan(th)
    inner = np.linspace(-(h - r), h - r, nd + 1)
    return np.concatenate([-arc[::-1], inner[1:-1], arc])


def rbox(sx, sy, sz, r=0.01, k=2, div=(1, 1, 1), center=(0, 0, 0)):
    """Rounded (k>=2) or chamfered (k=1) box with exact analytic normals; `div` subdivides the flat
    middle of each axis so the box can be deformed.  UVs are not set (call box_uv)."""
    h = np.array([sx, sy, sz], float) / 2
    rr = float(min(r, *(h * 0.98)))
    rr = max(rr, 1e-4)
    ax = [_rbox_axis(h[i], rr, k, div[i]) for i in range(3)]
    inner = h - rr
    parts = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for s in (-1.0, 1.0):
            B, C = np.meshgrid(ax[b], ax[c], indexing="ij")
            P = np.zeros(B.shape + (3,))
            P[..., a] = s * h[a]
            P[..., b] = B
            P[..., c] = C
            P = P.reshape(-1, 3)
            q = np.clip(P, -inner, inner)
            d = P - q
            n = d / np.linalg.norm(d, axis=1, keepdims=True)
            P = q + n * rr + np.asarray(center, float)
            m = Mesh(P, n, None, grid_idx(len(ax[b]), len(ax[c])))
            parts.append(fix_winding(m))
    return merge(parts)


def wood_box(rng, sx, sy, sz, r=0.004, mat="wood_plank", k=1, div=(1, 1, 1)):
    """Chamfered board with world UVs and grain along its longest horizontal axis (x)."""
    m = rbox(sx, sy, sz, r, k, div)
    m.box_uv(T(mat), rng.random(2) * 4)
    return m


def lathe(prof, seg=24, uv_tile=1.0, u_mode="world", theta0=0.0, v_fn=None):
    """Revolve profile [(r, y), ...] about +Y.  Outward normals when the solid lies to the left
    of the profile direction (outer wall traversed upwards).  Repeat a profile point to get a
    hard crease."""
    prof = np.asarray(prof, float)
    R, Y = prof[:, 0], prof[:, 1]
    th = np.linspace(0, TAU, seg + 1) + theta0
    P = np.stack([R[:, None] * np.cos(th), Y[:, None] + 0 * th, R[:, None] * np.sin(th)], -1)
    seglen = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    if u_mode == "fraction":
        U = np.broadcast_to((th - theta0) / TAU, P.shape[:2])
    else:
        rref = max(R.max(), 1e-3)
        U = np.broadcast_to((th - theta0) * rref / uv_tile, P.shape[:2])
    V = np.broadcast_to((seglen / uv_tile if v_fn is None else v_fn(Y))[:, None], P.shape[:2])
    UV = np.stack([U, V], -1).reshape(-1, 2)
    m = Mesh(P.reshape(-1, 3), None, UV, grid_idx(len(prof), seg + 1))
    _lathe_seams(m, len(prof), seg, R)
    return m


def _lathe_seams(m, npf, seg, R):
    n = m.n.reshape(npf, seg + 1, 3).astype(np.float64)
    s = n[:, 0] + n[:, -1]
    n[:, 0] = s
    n[:, -1] = s
    for j in np.where(R < 1e-7)[0]:
        n[j, :] = n[j].sum(axis=0)
    ln = np.linalg.norm(n, axis=2, keepdims=True)
    ln[ln < 1e-12] = 1
    n = n / ln
    # rows with an all-zero normal (degenerate) fall back to +-Y
    z = np.linalg.norm(n, axis=2) < 0.5
    n[z] = (0, 1, 0)
    m.n = n.reshape(-1, 3).astype(np.float32)


def lathe_refresh(m, npf, seg, R):
    m.recompute_normals()
    _lathe_seams(m, npf, seg, np.asarray(R))
    return m


def frames(path):
    path = np.asarray(path, float)
    Tn = np.gradient(path, axis=0)
    Tn /= np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-12
    up = np.array([0, 1, 0.0]) if abs(Tn[0, 1]) < 0.9 else np.array([1, 0, 0.0])
    N1 = np.zeros_like(path)
    n = np.cross(up, Tn[0])
    N1[0] = n / np.linalg.norm(n)
    for i in range(1, len(path)):
        v = N1[i - 1] - np.dot(N1[i - 1], Tn[i]) * Tn[i]
        ln = np.linalg.norm(v)
        N1[i] = v / ln if ln > 1e-9 else N1[i - 1]
    N2 = np.cross(Tn, N1)
    return Tn, N1, N2


def tube(path, radius, seg=8, caps=False, uv_tile=1.0, flatten=1.0, twist=0.0):
    """Tube along a polyline; `radius` scalar or per point; flatten < 1 squashes along N2."""
    path = np.asarray(path, float)
    Tn, N1, N2 = frames(path)
    r = np.broadcast_to(np.asarray(radius, float), (len(path),))
    a = np.linspace(0, TAU, seg + 1)[None, :] + twist
    ca, sa = np.cos(a)[..., None], np.sin(a)[..., None]
    P = path[:, None] + r[:, None, None] * (ca * N1[:, None] + sa * flatten * N2[:, None])
    Nn = ca * N1[:, None] * flatten + sa * N2[:, None]
    Nn /= np.linalg.norm(Nn, axis=2, keepdims=True)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    U = np.broadcast_to(a / TAU * TAU * r.mean() / uv_tile, P.shape[:2])
    V = np.broadcast_to((L / uv_tile)[:, None], P.shape[:2])
    m = Mesh(P.reshape(-1, 3), Nn.reshape(-1, 3), np.stack([U, V], -1).reshape(-1, 2),
             grid_idx(len(path), seg + 1))
    fix_winding(m)
    parts = [m]
    if caps:
        for end, sgn in ((0, -1), (len(path) - 1, 1)):
            ring = P[end, :-1]
            cp = np.vstack([path[end], ring])
            ci = []
            for k in range(seg):
                ci += [0, 1 + k, 1 + (k + 1) % seg]
            cm = Mesh(cp, np.tile(Tn[end] * sgn, (len(cp), 1)), (cp[:, [0, 2]] / uv_tile), ci)
            parts.append(fix_winding(cm))
    return merge(parts)


def sag_path(p0, p1, sag, n=24):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.linspace(0, 1, n)[:, None]
    P = p0 + (p1 - p0) * t
    P[:, 1] -= 4 * sag * (t[:, 0] * (1 - t[:, 0]))
    return P


def hull_mesh(pts, uv_tile=1.0, uv_off=(0, 0)):
    """Flat-shaded convex hull with outward winding and box UVs."""
    from scipy.spatial import ConvexHull
    pts = np.asarray(pts, float)
    h = ConvexHull(pts)
    tri = h.simplices.copy()
    c = pts[h.vertices].mean(axis=0)
    a, b, d = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    fn = np.cross(b - a, d - a)
    bad = np.einsum("ij,ij->i", fn, (a + b + d) / 3 - c) < 0
    tri[bad] = tri[bad][:, [0, 2, 1]]
    m = Mesh(pts[tri].reshape(-1, 3), None, None, None)
    m.recompute_normals()
    m.box_uv(uv_tile, uv_off)
    return m


def box_points(sx, sy, sz, n_extra=0, rng=None):
    h = np.array([sx, sy, sz]) / 2
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h
    if n_extra and rng is not None:
        e = rng.uniform(-1, 1, (n_extra, 3))
        ax = rng.integers(0, 3, n_extra)
        e[np.arange(n_extra), ax] = np.sign(e[np.arange(n_extra), ax] + 1e-9)
        c = np.vstack([c, e * h])
    return c


def cut_points(pts, rng, n_cuts=2, depth=(0.15, 0.45), jitter=0.0):
    """Intersect a point set's hull with random half-spaces (broken pieces)."""
    pts = np.asarray(pts, float)
    ext = pts.max(0) - pts.min(0)
    for _ in range(n_cuts):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        proj = pts @ n
        lim = proj.max() - rng.uniform(*depth) * (proj.max() - proj.min())
        out = proj > lim
        if out.all() or out.sum() == 0:
            continue
        moved = pts[out] - np.outer(proj[out] - lim, n)
        moved += rng.normal(0, jitter, moved.shape) * ext.mean()
        pts = np.vstack([pts[~out], moved])
    return pts


def thick_sheet(P, UV, t, rim=True, rng=None):
    """Grid sheet P (nr, nc, 3) -> closed slab: top (normal = dRow x dCol), bottom offset by -t*n
    and an edge strip.  Returns one Mesh."""
    nr, nc = P.shape[:2]
    top = Mesh(P.reshape(-1, 3), None, np.asarray(UV).reshape(-1, 2), grid_idx(nr, nc))
    bot = top.copy()
    bot.p = (top.p - top.n * t).astype(np.float32)
    bot.flip()
    parts = [top, bot]
    if rim:
        idx = np.arange(nr * nc).reshape(nr, nc)
        loop = np.r_[idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0], idx[0, 0]]
        inward = np.r_[idx[1, :], idx[1:, -2], idx[-2, -2::-1], idx[-2:0:-1, 1], idx[1, 0]]
        A = top.p[loop]
        Bp = bot.p[loop]
        RP = np.stack([A, Bp], 0).reshape(-1, 3)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        ruv = np.stack([np.r_[L, L], np.r_[np.zeros_like(L), np.full_like(L, t)]], -1)
        rm = Mesh(RP, None, ruv, grid_idx(2, len(loop)))
        tri = rm.i.reshape(-1, 3).copy()
        a, b, c = rm.p[tri[:, 0]], rm.p[tri[:, 1]], rm.p[tri[:, 2]]
        fn = np.cross(b - a, c - a)
        out = top.p[loop] - top.p[inward]
        outr = np.r_[out, out]
        bad = np.einsum("ij,ij->i", fn, outr[tri[:, 0]]) < 0
        tri[bad] = tri[bad][:, [0, 2, 1]]
        rm.i = tri.reshape(-1).astype(np.uint32)
        rm.recompute_normals()
        parts.append(rm)
    return merge(parts)


def sheet_grid(w, l, nx, nz):
    """Rest grid in XZ (rows along z, cols along x), returns P (nz+1, nx+1, 3) facing +Y."""
    xs = np.linspace(-w / 2, w / 2, nx + 1)
    zs = np.linspace(-l / 2, l / 2, nz + 1)
    X, Z = np.meshgrid(xs, zs)
    return np.stack([X, np.zeros_like(X), Z], -1)


def extrude_polygon(poly, y0, y1, uv_tile=1.0, uv_off=(0, 0)):
    """Closed prism from a CCW (seen from +Y... any) 2D polygon [(x, z)] between heights y0..y1."""
    poly = np.asarray(poly, float)
    n = len(poly)
    c = poly.mean(axis=0)
    parts = []
    for y, up in ((y1, 1), (y0, -1)):
        P = np.vstack([[c[0], y, c[1]], np.c_[poly[:, 0], np.full(n, y), poly[:, 1]]])
        I = []
        for k in range(n):
            I += [0, 1 + k, 1 + (k + 1) % n]
        m = Mesh(P, np.tile([0, up, 0], (n + 1, 1)), P[:, [0, 2]] / uv_tile + uv_off, I)
        parts.append(fix_winding(m))
    ring = np.r_[poly, poly[:1]]
    P = np.stack([np.c_[ring[:, 0], np.full(n + 1, y0), ring[:, 1]],
                  np.c_[ring[:, 0], np.full(n + 1, y1), ring[:, 1]]], 0).reshape(-1, 3)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    UV = np.stack([np.r_[L, L], np.r_[np.full(n + 1, y0), np.full(n + 1, y1)]], -1) / uv_tile
    side = Mesh(P, None, UV, grid_idx(2, n + 1))
    side = side.unweld_by_face()
    orient = np.einsum("ij,ij->", side.n, side.p - np.array([c[0], (y0 + y1) / 2, c[1]]))
    if orient < 0:
        side.flip()
    parts.append(side)
    return merge(parts)


# ========================================================================================= cloth sim
def _grid_constraints(nr, nc):
    idx = np.arange(nr * nc).reshape(nr, nc)
    sets = [(idx[:, :-1], idx[:, 1:], 1.0), (idx[:-1, :], idx[1:, :], 1.0),
            (idx[:-1, :-1], idx[1:, 1:], 0.7), (idx[:-1, 1:], idx[1:, :-1], 0.7),
            (idx[:, :-2], idx[:, 2:], 0.12), (idx[:-2, :], idx[2:, :], 0.12)]
    A = np.concatenate([s[0].ravel() for s in sets])
    B = np.concatenate([s[1].ravel() for s in sets])
    W = np.concatenate([np.full(s[0].size, s[2]) for s in sets])
    return A, B, W


def cloth_sim(P, rest, nr, nc, collide, steps=110, iters=10, friction=0.85, pinned=None,
              gravity=9.8, dt=1 / 60.0):
    """Tiny position-based cloth: Jacobi distance constraints + collision projection.
    P, rest: (nr*nc, 3).  collide(P) -> (P, contact_mask)."""
    P = np.asarray(P, float).copy()
    rest = np.asarray(rest, float).reshape(-1, 3)
    A, B, W = _grid_constraints(nr, nc)
    L = np.linalg.norm(rest[B] - rest[A], axis=1)
    deg = np.bincount(A, W, len(P)) + np.bincount(B, W, len(P))
    inv = 1.0 / np.maximum(deg, 1e-6)
    V = np.zeros_like(P)
    pin_pos = None if pinned is None else P[pinned].copy()
    g = np.array([0, -gravity, 0.0])
    for _ in range(steps):
        prev = P.copy()
        P = P + V * dt * 0.98 + g * dt * dt
        contact = np.zeros(len(P), bool)
        for _ in range(iters):
            d = P[B] - P[A]
            ln = np.linalg.norm(d, axis=1) + 1e-12
            corr = ((ln - L) / ln * W)[:, None] * d
            delta = np.zeros_like(P)
            for k in range(3):
                delta[:, k] = np.bincount(A, corr[:, k], len(P)) - np.bincount(B, corr[:, k], len(P))
            P += delta * inv[:, None] * 1.6
            if pin_pos is not None:
                P[pinned] = pin_pos
            P, c = collide(P)
            contact |= c
        if friction > 0:
            mv = P - prev
            mv[contact, 0] *= 1 - friction
            mv[contact, 2] *= 1 - friction
            P = prev + mv
        V = (P - prev) / dt
    return P


def collider_floor(y0=0.004):
    def f(P):
        c = P[:, 1] < y0
        P[c, 1] = y0
        return P, c
    return f


def collider_rbox(center, half, r, margin=0.004):
    center, half = np.asarray(center, float), np.asarray(half, float)
    inner = half - r

    def f(P):
        rel = P - center
        q = np.clip(rel, -inner, inner)
        d = rel - q
        ln = np.linalg.norm(d, axis=1)
        inside = ln < r + margin
        if inside.any():
            dd = d[inside]
            l2 = ln[inside]
            deep = l2 < 1e-6
            dd[deep] = (0, 1, 0)
            l2[deep] = 1
            P[inside] = center + q[inside] + dd / l2[:, None] * (r + margin)
        return P, inside
    return f


def collider_ellipsoids(ells, margin=0.004):
    """ells: list of (center, radii)."""
    def f(P):
        contact = np.zeros(len(P), bool)
        for c, rad in ells:
            c, rad = np.asarray(c, float), np.asarray(rad, float) + margin
            q = (P - c) / rad
            ln = np.linalg.norm(q, axis=1)
            ins = ln < 1
            if ins.any():
                qq = q[ins] / np.maximum(ln[ins], 1e-6)[:, None]
                P[ins] = c + qq * rad
                contact |= ins
        return P, contact
    return f


def collider_chain(*cs):
    def f(P):
        contact = np.zeros(len(P), bool)
        for c in cs:
            P, k = c(P)
            contact |= k
        return P, contact
    return f


def fold_wrinkles(rng, rest_xz, n_folds=5, amp=0.006, wavelength=(0.08, 0.25)):
    """Sine ridges along random directions with noisy envelopes (in rest coordinates)."""
    out = np.zeros(len(rest_xz))
    env_n = Noise(rng, 2, 0.6, dims=2)
    for _ in range(n_folds):
        a = rng.uniform(0, math.pi)
        d = np.array([math.cos(a), math.sin(a)])
        lam = rng.uniform(*wavelength)
        env = np.clip(env_n(rest_xz + rng.normal(0, 3, 2)) + 0.3, 0, 1.5)
        out += np.sin(rest_xz @ d * TAU / lam + rng.uniform(0, TAU)) ** 3 * env
    return out * amp / max(1, math.sqrt(n_folds) * 0.6)


# ======================================================================================== soft goods
def mattress(rng, length=1.9, width=0.9, thickness=0.18, torn_corner=None, body_dent=True,
             curl=None, material="mattress_fabric"):
    """Old saggy mattress lying on the floor: rounded bulging edges, lumpy top, body impression,
    curled-up ends and an optional torn corner (bitten crater + fabric flap)."""
    if torn_corner is None:
        torn_corner = rng.random() < 0.4
    rr = min(0.07, thickness * 0.42)
    m = rbox(width, thickness, length, rr, k=3, div=(14, 2, 26), center=(0, thickness / 2, 0))
    m.box_uv(T(material), rng.random(2) * 3)
    P = m.p.astype(float)
    hw, hl = width / 2, length / 2
    yf = np.clip(P[:, 1] / thickness, 0, 1)
    lump = Noise(rng, 3, 0.7)
    P[:, 1] += yf ** 1.5 * lump(P) * 0.011
    ex = np.clip(np.abs(P[:, 0]) / hw, 0, 1) ** 6
    ez = np.clip(np.abs(P[:, 2]) / hl, 0, 1) ** 6
    bulge = 0.014 * np.sin(math.pi * yf) * (1 + 0.5 * lump(P * 1.7))
    P[:, 0] += np.sign(P[:, 0]) * bulge * ex
    P[:, 2] += np.sign(P[:, 2]) * bulge * ez
    if body_dent:
        cx = rng.uniform(-0.15, 0.15) * width
        cz = rng.uniform(-0.12, 0.08) * length
        depth = rng.uniform(0.025, 0.06)
        g = np.exp(-((P[:, 0] - cx) / (0.24 * width)) ** 2 - ((P[:, 2] - cz) / (0.28 * length)) ** 2)
        g += 0.6 * np.exp(-((P[:, 0] - cx) / (0.15 * width)) ** 2
                          - ((P[:, 2] - (hl - 0.32)) / 0.13) ** 2)     # head
        P[:, 1] -= depth * g * yf ** 2
    if curl is None:
        curl = rng.uniform(0.0, 0.035)
    zc = rng.choice([-1, 1])
    P[:, 1] += curl * np.clip(P[:, 2] * zc / hl, 0, 1) ** 3
    sx_ = rng.choice([-1, 1])
    P[:, 1] += rng.uniform(0, 0.025) * (np.clip(P[:, 0] * sx_ / hw, 0, 1) *
                                       np.clip(-P[:, 2] * zc / hl, 0, 1)) ** 3
    parts = []
    if torn_corner:
        sx, sz = rng.choice([-1, 1]), rng.choice([-1, 1])
        cxz = np.array([sx * (hw - 0.04), sz * (hl - 0.06)])
        rel = P[:, [0, 2]] - cxz
        ang = np.arctan2(rel[:, 1], rel[:, 0])
        R = rng.uniform(0.13, 0.2) * (1 + 0.25 * np.sin(3 * ang + rng.uniform(0, TAU))
                                      + 0.12 * np.sin(7 * ang + rng.uniform(0, TAU)))
        d = np.linalg.norm(rel, axis=1)
        w = smoothstep(1.0, 0.7, d / R)
        cdepth = rng.uniform(0.04, 0.08)
        P[:, 1] -= cdepth * w * smoothstep(0.35, 0.9, yf) * (1 + 0.3 * lump(P * 3))
        # torn ticking flap curling up from the inner edge of the crater
        fw, fl = rng.uniform(0.1, 0.16), rng.uniform(0.08, 0.13)
        S = sheet_grid(fw, fl, 5, 5)
        s = (S[..., 2] + fl / 2) / fl
        bend = rng.uniform(1.2, 2.2)
        S[..., 1] = fl / bend * (1 - np.cos(s * bend))
        S[..., 2] = -fl / 2 + fl / bend * np.sin(s * bend)
        S[..., 1] += Noise(rng, 2, 0.1)(S) * 0.004
        uv = S[..., [0, 2]].reshape(-1, 2) / T(material) + rng.random(2)
        flap = thick_sheet(S, uv, 0.003)
        yaw = math.atan2(-cxz[0], -cxz[1])
        dirv = -cxz / np.linalg.norm(cxz)
        base = cxz + dirv * 0.8 * R.mean()
        ytop = thickness - cdepth * 0.4
        flap.transform(compose(translate(base[0], ytop, base[1]), rot_y(yaw + math.pi),
                               translate(0, 0, fl / 2)))
        parts.append((flap, material))
    m.p = P.astype(np.float32)
    refresh(m)
    parts.insert(0, (m, material))
    return parts


def pillow(rng, width=0.62, depth=0.42, thickness=0.13, material="mattress_fabric"):
    """Squashed pillow: domed top, flat bottom, pinched seam and corner ears, head dent, wrinkles."""
    nx, nz = 18, 13
    u = np.linspace(-1, 1, nx + 1)
    v = np.linspace(-1, 1, nz + 1)
    U, V = np.meshgrid(u, v)
    env = np.sqrt(np.clip((1 - np.abs(U) ** 3.2) * (1 - np.abs(V) ** 3.2), 0, 1))
    X = U * width / 2 * (1 - 0.07 * (1 - V ** 2))
    Z = V * depth / 2 * (1 - 0.07 * (1 - U ** 2))
    seam = thickness * 0.28
    nz_ = Noise(rng, 3, 0.25, dims=2)
    XZ = np.stack([X, Z], -1)
    top = seam + thickness * 0.72 * env * (1 + 0.12 * nz_(XZ))
    cx, cz = rng.uniform(-0.12, 0.12) * width, rng.uniform(-0.1, 0.1) * depth
    top -= thickness * rng.uniform(0.2, 0.45) * env * np.exp(-((X - cx) / (0.22 * width)) ** 2
                                                            - ((Z - cz) / (0.3 * depth)) ** 2)
    top += fold_wrinkles(rng, XZ.reshape(-1, 2), 4, 0.004, (0.05, 0.14)).reshape(X.shape) * env
    bot = seam * (1 - np.sqrt(env)) + 0.002
    uvs = XZ.reshape(-1, 2) / T(material) + rng.random(2)
    Pt = np.stack([X, top, Z], -1).reshape(-1, 3)
    Pb = np.stack([X, bot, Z], -1).reshape(-1, 3)
    I = grid_idx(nz + 1, nx + 1)
    mt = Mesh(Pt, None, uvs, I)
    mb = Mesh(Pb, None, uvs, I).flip()
    mb.recompute_normals()
    m = merge([mt, mb])
    m.p[:, 1] = np.maximum(m.p[:, 1], 0.0)
    return [(m, material)]


def _cloth_grid(w, l, res=0.05):
    nx = max(4, int(round(w / res)))
    nz = max(4, int(round(l / res)))
    return sheet_grid(w, l, nx, nz), nz + 1, nx + 1


def _finish_cloth(rng, P, rest, nr, nc, thickness, material, collide=None, fold_amp=0.006,
                  n_folds=6, uv_rot=None, mask=None, uv_scale=None):
    """Add fold wrinkles along normals, re-collide, build a two-sided slab."""
    rest = rest.reshape(-1, 3)
    tmp = Mesh(P, None, None, grid_idx(nr, nc))
    disp = fold_wrinkles(rng, rest[:, [0, 2]], n_folds, fold_amp)
    disp += Noise(rng, 3, 0.35)(rest) * fold_amp * 0.5
    P = P + tmp.n.astype(float) * disp[:, None]
    if collide is not None:
        P, _ = collide(P)
    a = rng.uniform(0, TAU) if uv_rot is None else uv_rot
    ca, sa = math.cos(a), math.sin(a)
    uv = rest[:, [0, 2]] @ np.array([[ca, -sa], [sa, ca]]) / (uv_scale or T(material)) + rng.random(2)
    if mask is None:
        m = thick_sheet(P.reshape(nr, nc, 3), uv.reshape(nr, nc, 2), thickness)
        return [(m, material)]
    m = Mesh(P, None, uv, grid_idx(nr, nc))
    tri = m.i.reshape(-1, 3)
    keep = mask(rest[tri].mean(axis=1))
    m = compact(drop_faces(m, keep))
    m.recompute_normals()
    return [(x, material) for x in two_sided(m, thickness)]


def blanket_crumpled(rng, support=None, size=None, material="blanket_wool", res=0.05):
    """Blanket simulated as cloth.  support=(width, length, height) drapes it over a rounded block
    (e.g. a mattress, footprint centred on the origin); support=None crumples it on the floor."""
    if size is None:
        size = (rng.uniform(1.3, 1.6), rng.uniform(1.7, 2.1))
    w, l = size
    S, nr, nc = _cloth_grid(w, l, res)
    rest = S.reshape(-1, 3).copy()
    yaw = rng.uniform(-0.35, 0.35)
    floor = collider_floor(0.004)
    if support is not None:
        sw, sl, sh = support
        sw, sl, sh = sw + 0.045, sl + 0.045, sh + 0.035   # clearance over lumps / curled ends
        rr = min(0.06, sh * 0.4)
        col = collider_chain(collider_rbox((0, sh / 2, 0), (sw / 2, sh / 2, sl / 2), rr), floor)
        P = (rest @ rot_y(yaw)[:3, :3].T)
        P[:, 0] += rng.uniform(-0.25, 0.25) * sw
        P[:, 2] += rng.uniform(-0.15, 0.15) * sl
        P[:, 1] = sh + 0.03 + Noise(rng, 2, 0.6)(P) * 0.02
        P = cloth_sim(P, rest, nr, nc, col, steps=120, iters=10, friction=0.6)
    else:
        ells = []
        for _ in range(rng.integers(2, 5)):
            ells.append(((rng.uniform(-0.3, 0.3), 0, rng.uniform(-0.35, 0.35)),
                         (rng.uniform(0.15, 0.35), rng.uniform(0.06, 0.2), rng.uniform(0.15, 0.3))))
        col = collider_chain(collider_ellipsoids(ells), floor)
        comp = rng.uniform(0.6, 0.75)
        P = (rest @ rot_y(yaw)[:3, :3].T) * np.array([comp, 1, comp * rng.uniform(0.85, 1.0)])
        P[:, 1] = 0.25 + Noise(rng, 2, 0.4)(P) * 0.08
        P = cloth_sim(P, rest, nr, nc, col, steps=110, iters=10, friction=0.9)
        col = collider_chain(collider_ellipsoids(ells), floor)
    return _finish_cloth(rng, P, rest, nr, nc, 0.007, material, col, fold_amp=0.008)


def _puffy_slab(rng, W, L, t, nx, nz, quilt=8, material="sleeping_bag"):
    """Quilted puffy pad lying on the floor (top + bottom surfaces meeting in a seam)."""
    u = np.linspace(-1, 1, nx + 1)
    v = np.linspace(-1, 1, nz + 1)
    U, V = np.meshgrid(u, v)
    env = np.sqrt(np.clip((1 - np.abs(U) ** 6) * (1 - np.abs(V) ** 8), 0, 1))
    X, Z = U * W / 2, V * L / 2
    XZ = np.stack([X, Z], -1)
    q = 0.7 + 0.3 * np.abs(np.sin(math.pi * (V + 1) / 2 * quilt))
    seam = t * 0.3
    top = seam + t * 0.7 * env * q * (1 + 0.15 * Noise(rng, 2, 0.4, dims=2)(XZ))
    bot = 0.002 + seam * (1 - env ** 0.3)
    uv = XZ.reshape(-1, 2) / T(material) + rng.random(2)
    I = grid_idx(nz + 1, nx + 1)
    mt = Mesh(np.stack([X, top, Z], -1).reshape(-1, 3), None, uv, I)
    mb = Mesh(np.stack([X, bot, Z], -1).reshape(-1, 3), None, uv, I).flip()
    mb.recompute_normals()
    return merge([mt, mb])


def sleeping_bag(rng, mode=None, length=2.0, width=0.78, material="sleeping_bag"):
    """mode 'open': quilted bottom half with the unzipped top flap thrown aside (cloth sim);
    mode 'rolled': rolled and strapped bundle lying on its side."""
    if mode is None:
        mode = "open" if rng.random() < 0.65 else "rolled"
    if mode == "open":
        pad_t = 0.06
        pad = _puffy_slab(rng, width, length, pad_t, 12, 30, quilt=9, material=material)
        S, nr, nc = _cloth_grid(width, length * 0.97, 0.05)
        rest = S.reshape(-1, 3).copy()
        P = rest @ rot_y(rng.uniform(-0.15, 0.15))[:3, :3].T
        side = rng.choice([-1, 1])
        P[:, 0] += side * width * rng.uniform(0.45, 0.8)
        P[:, 2] += rng.uniform(-0.05, 0.1)
        P[:, 1] = pad_t + 0.06
        col = collider_chain(collider_rbox((0, pad_t / 2, 0), (width / 2, pad_t / 2, length / 2), 0.025),
                             collider_floor(0.012))
        P = cloth_sim(P, rest, nr, nc, col, steps=100, iters=10, friction=0.7)
        # quilted puff of the flap
        tmp = Mesh(P, None, None, grid_idx(nr, nc))
        puff = 0.012 * np.abs(np.sin(math.pi * (rest[:, 2] / length + 0.5) * 9))
        P = P + tmp.n.astype(float) * puff[:, None]
        flap = _finish_cloth(rng, P, rest, nr, nc, 0.018, material, col, fold_amp=0.006,
                             uv_rot=0.0)
        return [(pad, material)] + flap
    # rolled bundle along x
    rad = rng.uniform(0.12, 0.15)
    ln = rng.uniform(0.42, 0.5)
    nl, na = 14, 28
    xs = np.linspace(-ln / 2, ln / 2, nl + 1)
    th = np.linspace(0, TAU, na + 1)
    Xg, Th = np.meshgrid(xs, th, indexing="ij")
    nzs = Noise(rng, 2, 0.2, dims=2)
    r = rad * (1 + 0.04 * nzs(np.stack([Xg, Th * rad], -1)))
    r *= 1 - 0.1 * smoothstep(0.75, 1.0, np.abs(Xg) / (ln / 2))
    for sx in (-0.28, 0.28):    # straps cinch
        r *= 1 - 0.07 * np.exp(-((Xg - sx * ln) / 0.02) ** 2)
    Y = rad + r * np.sin(Th)
    Zg = r * np.cos(Th)
    P = np.stack([Xg, Y, Zg], -1)
    P[..., 1] = np.where(P[..., 1] < 0.02, 0.02 - (0.02 - P[..., 1]) * 0.15, P[..., 1])
    uv = np.stack([Xg / T(material), Th * rad / T(material)], -1)
    side = Mesh(P.reshape(-1, 3), None, uv.reshape(-1, 2), grid_idx(nl + 1, na + 1))
    side.recompute_normals()
    orient_outward(side, (0, rad, 0))
    weld_normals(side)
    parts = [(side, material)]
    # end caps with a spiral groove
    for k, sgn in ((0, -1), (nl, 1)):
        ring = P[k]
        nr_ = 6
        rad_ring = []
        for j in range(nr_ + 1):
            f = j / nr_
            cpos = np.array([xs[k], rad, 0.0])
            pts = cpos + (ring - cpos) * f
            rad_ring.append(pts)
        C = np.array(rad_ring)
        rr = np.linalg.norm(C[..., 1:] - np.array([rad, 0]), axis=-1)
        spiral = np.sin(TAU * (rr / 0.025 - Th[0][None, :] / TAU))
        C[..., 0] += sgn * (0.006 * spiral - 0.012 * (1 - rr / rad))
        cuv = C[..., 1:].reshape(-1, 2) / T(material)
        cap = Mesh(C.reshape(-1, 3), None, cuv, grid_idx(nr_ + 1, na + 1))
        cap.recompute_normals()
        if np.mean(cap.n[:, 0]) * sgn < 0:
            cap.flip()
        parts.append((cap, material))
    for sx in (-0.28, 0.28):
        a = np.linspace(0, TAU, 25)
        rs = rad * 0.95 + 0.004
        path = np.c_[np.full_like(a, sx * ln), rad + rs * np.sin(a), rs * np.cos(a)]
        path[:, 1] = np.maximum(path[:, 1], 0.012)
        parts.append((tube(path, 0.008, 4, flatten=0.35), "fabric_dark"))
    return parts


def _garment_mask(kind):
    def tshirt(c):
        s, t = c[:, 0], c[:, 1]
        body = (np.abs(s - 0.5) < 0.3) & (t < 0.8)
        sleeve = (t > 0.52) & (t < 0.8) & (np.abs(s - 0.5) < 0.5)
        neck = (t > 0.72) & (np.abs(s - 0.5) < 0.09)
        return (body | sleeve) & ~neck

    def trousers(c):
        s, t = c[:, 0], c[:, 1]
        waist = (t > 0.78) & (np.abs(s - 0.5) < 0.42)
        legs = (np.abs(s - 0.5) < 0.42 - 0.08 * (0.78 - t)) & (np.abs(s - 0.5) > 0.03 + 0.05 * (0.78 - t))
        return waist | (legs & (t <= 0.78))

    def towel(c):
        return np.ones(len(c), bool)
    return dict(tshirt=tshirt, trousers=trousers, towel=towel)[kind]


def _norm_mask(kind, w, l):
    f = _garment_mask(kind)

    def m(c):  # c is rest xyz centroid
        return f(np.c_[(c[:, 0] + w / 2) / w, (c[:, 2] + l / 2) / l])
    return m


def clothes_pile(rng, count=None, radius=0.35, material="cloth_clothes"):
    """Heap of crumpled garments (t-shirts, trousers, towels) draped over each other."""
    if count is None:
        count = int(rng.integers(3, 6))
    parts = []
    core = [((rng.uniform(-0.05, 0.05), 0, rng.uniform(-0.05, 0.05)),
             (radius * rng.uniform(0.6, 0.9), rng.uniform(0.1, 0.18), radius * rng.uniform(0.5, 0.8)))]
    for g in range(count):
        kind = rng.choice(["tshirt", "trousers", "towel", "tshirt"])
        w, l = (rng.uniform(0.5, 0.65), rng.uniform(0.6, 0.75)) if kind != "trousers" else \
            (rng.uniform(0.45, 0.55), rng.uniform(0.9, 1.05))
        S, nr, nc = _cloth_grid(w, l, 0.04)
        rest = S.reshape(-1, 3).copy()
        comp = rng.uniform(0.6, 0.8)
        P = rest @ rot_y(rng.uniform(0, TAU))[:3, :3].T * np.array([comp, 1, comp])
        off = rng.normal(0, radius * 0.4, 2)
        P[:, 0] += off[0]
        P[:, 2] += off[1]
        P[:, 1] = 0.35 + g * 0.03 + Noise(rng, 2, 0.3)(P) * 0.04
        lift = 1 + 0.08 * g
        ells = [(c, (rad[0], rad[1] * lift + 0.01 * g, rad[2])) for c, rad in core]
        col = collider_chain(collider_ellipsoids(ells), collider_floor(0.004 + 0.002 * g))
        P = cloth_sim(P, rest, nr, nc, col, steps=80, iters=8, friction=0.9)
        parts += _finish_cloth(rng, P, rest, nr, nc, 0.003, material, col, fold_amp=0.007,
                               mask=_norm_mask(kind, w, l))
        core.append(((off[0], 0, off[1]), (w * comp * 0.35, 0.03 + 0.02 * g, l * comp * 0.35)))
    return parts


def clothesline_endpoints(p0=(-1.5, 1.85, 0.0), p1=(1.5, 1.95, 0.0), **_):
    return tuple(map(float, p0)), tuple(map(float, p1))


def clothesline_items(rng, p0=(-1.5, 1.85, 0.0), p1=(1.5, 1.95, 0.0), sag=None, count=None,
                      material="cloth_clothes", rope_material="plastic_white"):
    """Sagging rope between p0 and p1 (local coordinates) with 3-5 hanging garments."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    span = np.linalg.norm(p1 - p0)
    if sag is None:
        sag = span * rng.uniform(0.03, 0.06)
    if count is None:
        count = int(rng.integers(3, 6))
    path = sag_path(p0, p1, sag, 40)
    parts = [(tube(path, 0.004, 6), rope_material)]
    hd = (p1 - p0) * np.array([1, 0, 1])
    hd /= np.linalg.norm(hd)
    nrm = np.cross(hd, [0, 1, 0])
    slots = np.sort(rng.uniform(0.1, 0.9, count))
    for k in range(1, count):
        slots[k] = max(slots[k], slots[k - 1] + 0.6 / span)
    slots = slots[slots < 0.95]
    for t0 in slots:
        kind = rng.choice(["tshirt", "towel", "trousers", "towel"])
        w = rng.uniform(0.35, 0.6) if kind != "trousers" else rng.uniform(0.38, 0.45)
        h = rng.uniform(0.4, 0.7) if kind != "trousers" else rng.uniform(0.85, 1.0)
        if kind == "tshirt":
            h = rng.uniform(0.55, 0.7)
            w = rng.uniform(0.7, 0.85)
        nx, ny = 14, 16
        su = np.linspace(0, 1, nx + 1)
        sv = np.linspace(0, 1, ny + 1)          # 0 = top edge (on the rope)
        SU, SV = np.meshgrid(su, sv)
        t_of = np.clip(t0 + (SU - 0.5) * w / span, 0.01, 0.99)
        top = p0 + (p1 - p0) * t_of[..., None]
        top[..., 1] -= 4 * sag * t_of * (1 - t_of)
        npins = 2 if w < 0.5 else 3
        pinu = np.linspace(0.04, 0.96, npins)
        dpin = np.min(np.abs(SU[..., None] - pinu), axis=-1)
        seg_w = 1.0 / (npins - 1)
        droop = 0.05 * w * np.sin(np.clip(dpin / (seg_w / 2), 0, 1) * math.pi / 2)
        P = top.copy()
        P[..., 1] -= SV * h + droop * (1 - 0.6 * SV)
        # vertical folds hanging from the pins, wind belly, noise
        folds = np.zeros_like(SU)
        for kf in range(npins - 1):
            mid = (pinu[kf] + pinu[kf + 1]) / 2
            folds += np.sin((SU - mid) / seg_w * TAU * rng.uniform(1.5, 2.5)) * \
                np.exp(-((SU - mid) / (seg_w * 0.6)) ** 2)
        wind = rng.uniform(0.01, 0.05) * np.sin(math.pi * SU) * SV ** 1.3
        nn = Noise(rng, 3, 0.3, dims=2)(np.stack([SU * w, SV * h], -1))
        off = folds * 0.012 * (0.4 + SV) + wind + nn * 0.008
        P += nrm * off[..., None]
        rest = np.stack([(SU - 0.5) * w, np.zeros_like(SU), (1 - SV - 0.5) * h], -1).reshape(-1, 3)
        Pf = P.reshape(-1, 3)
        m = Mesh(Pf, None, None, grid_idx(ny + 1, nx + 1))
        if np.mean(m.n.astype(float) @ nrm) < 0:
            m.flip()
        nr_, nc_ = ny + 1, nx + 1
        res = _finish_cloth(rng, Pf, rest, nr_, nc_, 0.003, material, None, fold_amp=0.003,
                            uv_rot=0.0, mask=_norm_mask(kind, w, h) if kind != "towel" else
                            (lambda c: np.ones(len(c), bool)))
        parts += res
        for pu in pinu:   # clothes pegs
            tp = np.clip(t0 + (pu - 0.5) * w / span, 0.01, 0.99)
            pp = p0 + (p1 - p0) * tp
            pp[1] -= 4 * sag * tp * (1 - tp)
            peg = rbox(0.012, 0.07, 0.01, 0.003, k=1, center=(0, -0.02, 0))
            peg.transform(compose(translate(*pp), rot_y(math.atan2(-hd[2], hd[0]))))
            parts.append((peg, rng.choice(["plastic_blue", "plastic_red", "plastic_white"])))
    return parts


# ========================================================================================= cardboard
def _torn_outline(rng, S, amp=0.012):
    """Perturb the border vertices of a sheet grid in-plane (ragged, torn edges)."""
    nr, nc = S.shape[:2]
    n = Noise(rng, 3, 0.15, dims=2)
    B = np.zeros((nr, nc), bool)
    B[0, :] = B[-1, :] = B[:, 0] = B[:, -1] = True
    xz = S[..., [0, 2]]
    c = xz.reshape(-1, 2).mean(0)
    d = xz - c
    dn = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)
    off = (np.abs(n(xz.reshape(-1, 2))).reshape(nr, nc) * amp)
    S[..., 0] -= np.where(B, dn[..., 0] * off, 0)
    S[..., 2] -= np.where(B, dn[..., 1] * off, 0)
    return S


def cardboard_sheets(rng, count=None, area=(1.0, 1.9), material="cardboard"):
    """Flattened boxes laid out as floor bedding: creases, curled edges, torn borders, overlapping."""
    if count is None:
        count = int(rng.integers(2, 5))
    aw, al = area
    parts = []
    hcell = 0.04
    gx = np.arange(-aw / 2 - 0.6, aw / 2 + 0.6, hcell)
    gz = np.arange(-al / 2 - 0.6, al / 2 + 0.6, hcell)
    hmap = np.zeros((len(gz), len(gx)))
    t = 0.004
    for k in range(count):
        w, l = rng.uniform(0.55, 0.95), rng.uniform(0.6, 1.1)
        nx, nz = max(6, int(w / 0.06)), max(6, int(l / 0.06))
        S = sheet_grid(w, l, nx, nz)
        X, Z = S[..., 0], S[..., 2]
        crease_x = rng.uniform(-0.2, 0.2) * w
        Y = 0.006 * np.exp(-((X - crease_x) / 0.02) ** 2) * rng.choice([-1, 1])
        for s in rng.choice(4, size=int(rng.integers(1, 3)), replace=False):
            e = [(X + w / 2) / w, (w / 2 - X) / w, (Z + l / 2) / l, (l / 2 - Z) / l][s]
            Y += rng.uniform(0.02, 0.06) * np.clip(0.25 - e, 0, None) ** 2 / 0.0625
        Y += Noise(rng, 3, 0.4, dims=2)(np.stack([X, Z], -1)) * 0.004
        Y += np.abs(Noise(rng, 2, 0.15, dims=2)(np.stack([X, Z], -1))) * 0.002
        S[..., 1] = Y - Y.min()
        S = _torn_outline(rng, S, 0.015)
        uv = S[..., [0, 2]] / T(material) + rng.random(2)
        yaw = rng.uniform(-0.5, 0.5) + (math.pi / 2 if rng.random() < 0.3 else 0)
        off = np.array([rng.uniform(-0.3, 0.3) * aw, rng.uniform(-0.35, 0.35) * al])
        P = S.reshape(-1, 3) @ rot_y(yaw)[:3, :3].T
        P[:, 0] += off[0]
        P[:, 2] += off[1]
        ix = np.clip(np.searchsorted(gx, P[:, 0]), 0, len(gx) - 1)
        iz = np.clip(np.searchsorted(gz, P[:, 2]), 0, len(gz) - 1)
        base = hmap[iz, ix]
        # local support: a sheet resting on another follows it, gently
        P[:, 1] += base + t + 0.001
        S2 = P.reshape(S.shape)
        m = thick_sheet(S2, uv, t)
        parts.append((m, material))
        np.maximum.at(hmap, (iz, ix), P[:, 1])
    return parts


def cardboard_box(rng, size=None, crushed=None, material="cardboard"):
    """Open cardboard box with flaps at random angles (some torn off) and optional crushing."""
    if size is None:
        size = (rng.uniform(0.35, 0.6), rng.uniform(0.25, 0.45), rng.uniform(0.25, 0.4))
    sx, sy, sz = size
    if crushed is None:
        crushed = rng.uniform(0, 1) if rng.random() < 0.7 else 0.0
    t = 0.004
    n = 6
    parts = []
    dn = Noise(rng, 2, 0.3)

    def deform(P):
        P = P.copy()
        yf = np.clip(P[:, 1] / sy, 0, 1.6)
        P[:, 1] *= 1 - 0.45 * crushed * yf ** 1.5 / 1.6
        lean = crushed * 0.12
        P[:, 0] += lean * P[:, 1]
        bulge = 1 + 0.12 * crushed * np.sin(math.pi * np.clip(yf, 0, 1))
        P[:, 0] *= bulge
        P[:, 2] *= bulge
        P += dn(P)[:, None] * np.array([1, 0.5, 1]) * (0.006 + 0.02 * crushed)
        P[:, 1] = np.maximum(P[:, 1], 0.0)
        return P

    def panel(origin, ua, va, lu, lv, uv_off, ragged=False):
        ua, va = np.asarray(ua, float), np.asarray(va, float)
        s = np.linspace(0, 1, n + 1)
        SU, SV = np.meshgrid(s, s)
        P = np.asarray(origin, float) + SU[..., None] * ua * lu + SV[..., None] * va * lv
        if ragged:
            P += (Noise(rng, 2, 0.1)(P)[..., None] * 0.012 * SV[..., None] ** 2) * va
        P = deform(P.reshape(-1, 3)).reshape(P.shape)
        uv = np.stack([SU * lu, SV * lv], -1) / T(material) + uv_off
        return thick_sheet(P, uv, t)

    hx, hz = sx / 2, sz / 2
    walls = [((-hx, 0, hz), (1, 0, 0), sx, (0, 0, 1)), ((hx, 0, -hz), (-1, 0, 0), sx, (0, 0, -1)),
             ((hx, 0, hz), (0, 0, -1), sz, (1, 0, 0)), ((-hx, 0, -hz), (0, 0, 1), sz, (-1, 0, 0))]
    for o, ua, lu, outn in walls:
        m = panel(o, ua, (0, 1, 0), lu, sy, rng.random(2))
        # make the panel face outward
        if np.mean(m.n[: (n + 1) ** 2].astype(float) @ np.asarray(outn, float)) < 0:
            m = panel(np.asarray(o) + np.asarray(ua) * lu, -np.asarray(ua, float), (0, 1, 0), lu, sy,
                      rng.random(2))
        parts.append((m, material))
        if rng.random() < 0.2 + 0.3 * crushed:
            continue   # flap torn off
        ang = rng.uniform(0.3, 2.4)   # 0 = straight up, pi/2 = folded out flat
        fl = (sz / 2 if lu == sx else sx / 2) * rng.uniform(0.85, 1.0)
        if rng.random() < 0.25:
            fl *= rng.uniform(0.4, 0.7)
        va = np.asarray((0, 1, 0), float) * math.cos(ang) + np.asarray(outn, float) * math.sin(ang)
        orig = np.asarray(o, float) + np.array([0, sy, 0])
        mm = panel(orig, ua, va, lu, fl, rng.random(2), ragged=True)
        if np.mean(mm.n[: (n + 1) ** 2].astype(float) @ np.cross(np.asarray(ua, float), va)) * \
                np.dot(np.cross(np.asarray(ua, float), (0, 1, 0)), outn) > 0:
            pass
        parts.append((mm, material))
    s = np.linspace(0, 1, n + 1)
    SU, SV = np.meshgrid(s, s)
    Pb = np.stack([-hx + SU * sx, np.full_like(SU, 0.0045), hz - SV * sz], -1)
    Pb = deform(Pb.reshape(-1, 3)).reshape(Pb.shape)
    Pb[..., 1] = np.maximum(Pb[..., 1], 0.0045)
    bm = thick_sheet(Pb, np.stack([SU * sx, SV * sz], -1) / T(material), t)
    if np.mean(bm.n[: (n + 1) ** 2, 1]) < 0:
        Pb = Pb[::-1]
        bm = thick_sheet(Pb, np.stack([SU * sx, SV * sz], -1) / T(material), t)
    parts.append((bm, material))
    return parts


# ============================================================================================= wood
def pallet(rng, broken=None, material="wood_plank"):
    """Euro pallet 1.2 x 0.8 x 0.144 m: 5 top boards, 3 stringer boards, 9 blocks, 3 bottom boards.
    Old and wonky; optionally a broken / missing top board."""
    if broken is None:
        broken = rng.random() < 0.5
    parts = []

    def board(L, th, w, x, y, z, along_z=False, tilt=0.0):
        b = wood_box(rng, L, th, w, 0.004, material)
        b.p[:, 1] += (Noise(rng, 1, 1.5)(b.p) * 0.002).astype(np.float32)
        M = compose(translate(x, y, z), rot_y(math.pi / 2) if along_z else np.eye(4),
                    rot_z(tilt + rng.normal(0, 0.004)), rot_y(rng.normal(0, 0.006)))
        parts.append((b.transform(M), material))

    zs3 = (-0.3275, 0.0, 0.3275)
    wid3 = (0.1, 0.145, 0.1)
    xs3 = (-0.5275, 0.0, 0.5275)
    for z, w in zip(zs3, wid3):
        board(1.2, 0.022, w, 0, 0.011, z)
    for x in xs3:
        for z, w in zip(zs3, wid3):
            blk = wood_box(rng, 0.145, 0.078, w, 0.005, material)
            parts.append((blk.transform(translate(x + rng.normal(0, 0.002), 0.061, z)), material))
    for x in xs3:
        board(0.8, 0.022, 0.145, x, 0.111, 0, along_z=True)
    tops = [(-0.3275, 0.145), (-0.1638, 0.1), (0.0, 0.145), (0.1638, 0.1), (0.3275, 0.145)]
    bad = int(rng.integers(0, 5)) if broken else -1
    for k, (z, w) in enumerate(tops):
        if k == bad:
            mode = rng.choice(["missing", "snapped"])
            if mode == "snapped":
                cut = rng.uniform(-0.3, 0.3)
                l1 = cut + 0.6
                b = wood_box(rng, l1, 0.022, w, 0.003, material, div=(3, 1, 1))
                P = b.p
                tip = P[:, 0] > l1 / 2 - 1e-5
                P[tip, 0] += (rng.uniform(0.0, 0.025, tip.sum())).astype(np.float32)
                b.recompute_normals()
                parts.append((b.transform(compose(translate(-0.6 + l1 / 2, 0.133, z))), material))
                l2 = 1.2 - l1 - 0.02
                b2 = wood_box(rng, l2, 0.022, w, 0.003, material)
                piv = translate(0.6 - l2, 0.122, z)
                parts.append((b2.transform(compose(piv, rot_z(-rng.uniform(0.05, 0.12)),
                                                   translate(l2 / 2, 0.011, 0))), material))
            continue
        board(1.2, 0.022, w, 0, 0.133, z)
    return parts


def plastic_crate(rng, size=None, material=None, damaged=None):
    """Open stacking crate with grid walls (rails + slats) and a bar-grid bottom."""
    if size is None:
        size = (0.6, 0.31, 0.4) if rng.random() < 0.5 else (0.4, 0.28, 0.3)
    if material is None:
        material = rng.choice(["plastic_blue", "plastic_red", "plastic_white"])
    if damaged is None:
        damaged = rng.random() < 0.4
    sx, sy, sz = size
    th = 0.012
    parts = []
    hx, hz = sx / 2, sz / 2
    for y, h in ((sy - 0.012, 0.024), (0.012, 0.024), (sy * 0.5, 0.012)):
        for along_x, L, off in ((True, sx, hz), (False, sz, hx)):
            for s in (-1, 1):
                if along_x:
                    b = rbox(L, h, th, 0.003, k=1, center=(0, y, s * (off - th / 2)))
                else:
                    b = rbox(th, h, L, 0.003, k=1, center=(s * (off - th / 2), y, 0))
                parts.append(b)
    for along_x, L, off in ((True, sx, hz), (False, sz, hx)):
        nsl = max(3, int(L / 0.045))
        for s in (-1, 1):
            handle = not along_x
            for k in range(1, nsl):
                c = -L / 2 + k * L / nsl
                if damaged and rng.random() < 0.08:
                    continue
                y0, y1 = 0.024, sy - 0.024
                if handle and abs(c) < 0.06:
                    y1 = sy - 0.07
                hgt = y1 - y0
                if along_x:
                    b = box(0.008, hgt, th * 0.8, center=(c, (y0 + y1) / 2, s * (off - th / 2)))
                else:
                    b = box(th * 0.8, hgt, 0.008, center=(s * (off - th / 2), (y0 + y1) / 2, c))
                parts.append(b)
            if handle:
                parts.append(rbox(th, 0.012, 0.13, 0.003, k=1, center=(s * (off - th / 2), sy - 0.07, 0)))
    for k in range(5):
        parts.append(rbox(0.04, 0.03, 0.04, 0.008, k=1, center=(((k % 2) * 2 - 1) * (hx - 0.03),
                                                              sy / 2, ((k // 2 % 2) * 2 - 1) * (hz - 0.03)))
                     if k < 4 else None)
    for k in range(4):
        sxn, szn = (1 if k & 1 else -1), (1 if k & 2 else -1)
        parts.append(rbox(0.022, sy, 0.022, 0.006, k=1, center=(sxn * (hx - 0.011), sy / 2, szn * (hz - 0.011))))
    nbx = max(4, int(sx / 0.04))
    nbz = max(3, int(sz / 0.04))
    for k in range(nbx + 1):
        parts.append(box(0.006, 0.01, sz - 0.02, center=(-hx + 0.01 + k * (sx - 0.02) / nbx, 0.006, 0)))
    for k in range(nbz + 1):
        parts.append(box(sx - 0.02, 0.008, 0.006, center=(0, 0.004, -hz + 0.01 + k * (sz - 0.02) / nbz)))
    m = merge([p for p in parts if p is not None])
    if damaged:  # a chunk broken out of the top rim corner region
        cx, cz = rng.choice([-1, 1]) * hx, rng.choice([-1, 1]) * hz
        tri = m.i.reshape(-1, 3)
        cen = m.p[tri].mean(axis=1)
        hole = (np.abs(cen[:, 0] - cx * 0.6) < 0.05) & (cen[:, 1] > sy - 0.03) & \
               (np.abs(np.abs(cen[:, 2]) - hz) < 0.02)
        m = drop_faces(m, ~hole)
        m.p[:, 1] -= (np.exp(-((m.p[:, 0] - cx * 0.6) / 0.08) ** 2) * 0.006 *
                      (m.p[:, 1] / sy) ** 4).astype(np.float32)
    return [(m, material)]


def _leg(rng, top, bottom, w0, w1, mat, snapped=False):
    """Tapered square leg between two points (chamfered)."""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    L = np.linalg.norm(top - bottom)
    b = rbox(w0, L, w0, 0.0015 if snapped else 0.004, k=1, div=(1, 3, 1), center=(0, L / 2, 0))
    f = np.clip(b.p[:, 1] / L, 0, 1)
    sc = (w1 + (w0 - w1) * f) / w0
    b.p[:, 0] *= sc.astype(np.float32)
    b.p[:, 2] *= sc.astype(np.float32)
    if snapped:
        lo = b.p[:, 1] < 1e-5
        b.p[lo, 1] -= rng.uniform(0.0, 0.02, lo.sum()).astype(np.float32)
    b.recompute_normals()
    b.box_uv(T(mat), rng.random(2))
    # orient +Y of the leg along bottom->top
    d = (top - bottom) / L
    ax = np.cross([0, 1, 0], d)
    s = np.linalg.norm(ax)
    if s > 1e-6:
        ax /= s
        ang = math.atan2(s, d[1])
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Rm = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
        M = np.eye(4)
        M[:3, :3] = Rm
    else:
        M = np.eye(4)
    return b.transform(compose(translate(*bottom), M))


def wooden_chair(rng, broken=None, tipped=None, material="wood_plank"):
    """Simple kitchen chair: seat 0.45 m high, four tapered legs, stretchers, slatted back.
    broken -> one leg snapped (piece lying nearby); tipped -> 'back' or 'side' or None."""
    if broken is None:
        broken = rng.random() < 0.35
    if tipped is None:
        tipped = rng.choice(["back", "side"]) if (broken or rng.random() < 0.25) else None
    sw, sd, sh = rng.uniform(0.4, 0.44), rng.uniform(0.38, 0.42), 0.45
    st = 0.025
    parts = []
    seat = rbox(sw, st, sd, 0.008, k=2, div=(2, 1, 2), center=(0, sh - st / 2, 0))
    seat.p[:, 1] -= (0.004 * (1 - (seat.p[:, 0] / (sw / 2)) ** 2) * (1 - (seat.p[:, 2] / (sd / 2)) ** 2)
                     * (seat.p[:, 1] > sh - st / 2)).astype(np.float32)
    seat.recompute_normals()
    seat.box_uv(T(material), rng.random(2))
    parts.append((seat, material))
    ix, iz = sw / 2 - 0.03, sd / 2 - 0.03
    bad = int(rng.integers(0, 4)) if broken else -1
    rake = rng.uniform(0.06, 0.1)
    back_h = rng.uniform(0.88, 0.95)
    feet = []
    for k, (sx, sz) in enumerate(((-1, 1), (1, 1), (-1, -1), (1, -1))):
        top = (sx * ix, sh - st, sz * iz)
        bottom = (sx * (ix + 0.012), 0.0, sz * (iz + 0.012))
        if sz < 0:
            top = (sx * ix, back_h, sz * (iz + rake))
        if k == bad:
            frac = rng.uniform(0.35, 0.7)
            bt = np.asarray(bottom) + (np.asarray(top) - np.asarray(bottom)) * frac
            if sz < 0:
                bt = np.asarray(bottom) + (np.array([sx * ix, sh - st, sz * iz]) - np.asarray(bottom)) * frac
            parts.append((_leg(rng, top, bt, 0.034, 0.031, material, snapped=True), material))
            piece = _leg(rng, (0, 0.42 * frac, 0), (0, 0, 0), 0.031, 0.028, material, snapped=True)
            feet.append(piece)
        else:
            parts.append((_leg(rng, top, bottom, 0.034 if sz > 0 else 0.036, 0.026, material), material))
    for y, pairs in ((0.16, (((-1, 1), (-1, -1)), ((1, 1), (1, -1)))), (0.22, (((-1, 1), (1, 1)),))):
        for (ax_, az_), (bx_, bz_) in pairs:
            a = np.array([ax_ * (ix + 0.008), y, az_ * (iz + 0.008)])
            b = np.array([bx_ * (ix + 0.008), y, bz_ * (iz + 0.008)])
            parts.append((tube(np.array([a, b]), 0.009, 6, caps=True, uv_tile=T(material)), material))
    for k, y in enumerate(np.linspace(sh + 0.12, back_h - 0.04, 3)):
        f = (y - (sh - st)) / (back_h - (sh - st))
        z = -(iz + rake * f)
        hgt = 0.07 if k == 2 else 0.04
        sl = rbox(2 * ix - 0.02, hgt, 0.016, 0.005, k=1, div=(6, 1, 1), center=(0, y, 0))
        sl.p[:, 2] += (-0.012 * (1 - (sl.p[:, 0] / ix) ** 2)).astype(np.float32)
        sl.recompute_normals()
        sl.box_uv(T(material), rng.random(2))
        sl.transform(compose(translate(0, 0, z), rot_x(-rake * 0.9)))
        parts.append((sl, material))
    if tipped == "back":
        a = math.pi / 2 + math.atan2(rake + 0.012, back_h)
        parts = ground(tf_parts(parts, rot_x(-a)))
    elif tipped == "side":
        parts = ground(tf_parts(parts, rot_z(math.pi / 2 * rng.choice([-1, 1]))))
    for piece in feet:
        piece.transform(compose(translate(rng.uniform(0.35, 0.55) * rng.choice([-1, 1]), 0.016,
                                          rng.uniform(-0.3, 0.3)), rot_y(rng.uniform(0, TAU)),
                                rot_z(math.pi / 2)))
        parts.append((piece, material))
    return parts


def plastic_garden_chair(rng, tipped=None, material="plastic_white"):
    """Monobloc stacking chair: one curved shell (seat + back), armrests and flared legs."""
    if tipped is None:
        tipped = rng.random() < 0.2
    W = rng.uniform(0.44, 0.48)
    prof = np.array([[0.25, 0.39], [0.235, 0.43], [0.2, 0.44], [0.0, 0.425], [-0.15, 0.41],
                     [-0.215, 0.44], [-0.25, 0.55], [-0.28, 0.7], [-0.3, 0.84], [-0.29, 0.875]])
    from scipy.interpolate import CubicSpline
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    cs = CubicSpline(s, prof)
    ss = np.linspace(0, s[-1], 26)
    pz, py = cs(ss)[:, 0], cs(ss)[:, 1]
    xs = np.linspace(-1, 1, 15)
    S, X = np.meshgrid(ss, xs, indexing="ij")
    backf = smoothstep(0.45, 0.8, S / s[-1])
    width = W / 2 * (1 - 0.1 * backf)
    Px = X * width
    dish = 0.02 * (1 - X ** 2) * (1 - backf) + 0.03 * X ** 2 * backf
    Py = py[:, None] + dish * (1 - backf) + 0 * X
    Pz = pz[:, None] + 0.035 * X ** 2 * backf
    P = np.stack([Px, Py, Pz], -1)
    # embossed horizontal slots in the back
    slot = backf * (np.sin((S / s[-1] - 0.6) * 60) > 0.6) * (np.abs(X) < 0.75) * 0.004
    P[..., 1] += slot * 0.3
    P[..., 2] += slot
    if P[1, 0, 0] - P[0, 0, 0] > 0:
        P = P[:, ::-1]
    uv = np.stack([Px, S], -1)
    shell = thick_sheet(P, uv, 0.005)
    if np.mean(shell.n[: P.shape[0] * P.shape[1] // 3, 1]) < 0:
        shell = thick_sheet(P[:, ::-1], uv[:, ::-1], 0.005)
    parts = [(shell, material)]
    for sx in (-1, 1):
        arm = np.array([[sx * W * 0.47, 0.62, -0.24], [sx * W * 0.52, 0.63, -0.05],
                        [sx * W * 0.52, 0.63, 0.12], [sx * W * 0.5, 0.6, 0.2]])
        parts.append((tube(arm, 0.02, 8, caps=True, flatten=0.45), material))
        for fz, top in ((0.2, (sx * W * 0.5, 0.6, 0.2)), (-0.22, (sx * W * 0.45, 0.43, -0.2))):
            bot = (sx * (W * 0.5 + 0.06), 0.0, fz + np.sign(fz) * 0.06)
            path = np.linspace(top, bot, 6)
            r = np.linspace(0.026, 0.017, 6)
            parts.append((tube(path, r, 8, caps=True, flatten=0.6), material))
    parts = [(refresh(m) if False else m, mt) for m, mt in parts]
    if tipped:
        parts = ground(tf_parts(parts, compose(rot_x(-math.pi / 2 - 0.25))))
    return parts


def office_chair_broken(rng, material_seat="fabric_dark"):
    """Office chair with five-star base (one caster missing), gas lift, torn-looking seat cushion
    and a snapped-off backrest lying on the floor (or hanging at an angle)."""
    parts = []
    hub_y = 0.11
    yaw0 = rng.uniform(0, TAU)
    missing = int(rng.integers(0, 5))
    for k in range(5):
        a = yaw0 + k * TAU / 5
        d = np.array([math.cos(a), 0, math.sin(a)])
        arm = rbox(0.32, 0.035, 0.045, 0.01, k=1, div=(3, 1, 1), center=(0.17, 0, 0))
        f = np.clip(arm.p[:, 0] / 0.34, 0, 1)
        arm.p[:, 1] = (arm.p[:, 1] * (1 - 0.4 * f) - 0.03 * f).astype(np.float32)
        arm.recompute_normals()
        parts.append((arm.transform(compose(translate(0, hub_y, 0), rot_y(-a))), "rubber_black"))
        end = d * 0.33
        if k != missing:
            wheel = tube(np.array([[0, 0, -0.022], [0, 0, 0.022]]), 0.025, 10, caps=True)
            wheel.transform(compose(translate(end[0], 0.025, end[2]), rot_y(-a + rng.normal(0, 0.6))))
            parts.append((wheel, "rubber_black"))
            stem = rbox(0.03, 0.03, 0.05, 0.006, k=1, center=(end[0], 0.055, end[2]))
            parts.append((stem, "rubber_black"))
    lift = 0.22
    tilt = rng.uniform(0.0, 0.08)
    parts.append((tube(np.array([[0, hub_y, 0], [0, hub_y + lift, 0]]), 0.026, 12, caps=True),
                  "steel_rusty"))
    parts.append((tube(np.array([[0, hub_y - 0.02, 0], [0, hub_y + 0.1, 0]]), 0.04, 12, caps=True),
                  "rubber_black"))
    seat_y = hub_y + lift
    pan = rbox(0.42, 0.02, 0.42, 0.01, k=1, center=(0, 0.01, 0))
    cush = pillow(rng, 0.48, 0.47, 0.085, material_seat)[0][0]
    cush.transform(translate(0, 0.02, 0))
    Ms = compose(translate(0, seat_y, 0), rot_x(tilt), rot_z(rng.uniform(-0.05, 0.05)))
    parts.append((pan.transform(Ms), "rubber_black"))
    parts.append((cush.transform(Ms), material_seat))
    back = pillow(rng, 0.44, 0.52, 0.07, material_seat)[0][0]
    bshell = rbox(0.42, 0.5, 0.02, 0.02, k=2, center=(0, 0.26, 0))
    back.transform(compose(translate(0, 0.27, 0.0), rot_x(-math.pi / 2), translate(0, -0.035, 0)))
    bar = tube(np.array([[0, 0.0, 0.0], [0, 0.0, -0.24], [0, 0.08, -0.27], [0, 0.3, -0.27]]), 0.012, 6,
               caps=True)
    bparts = [(back, material_seat), (bshell.transform(translate(0, 0, -0.012)), "rubber_black")]
    if rng.random() < 0.6:   # backrest snapped off, lying on the floor
        Mb = compose(translate(rng.uniform(0.45, 0.6) * rng.choice([-1, 1]), 0.0, rng.uniform(-0.2, 0.3)),
                     rot_y(rng.uniform(0, TAU)), rot_x(-math.pi / 2))
        lying = ground(tf_parts(bparts + [(bar.copy().transform(translate(0, -0.3, 0.27)), "steel_rusty")],
                                Mb))
        parts += lying
    else:                    # hanging backwards at an angle on the bent bar
        Mb = compose(translate(0, seat_y + 0.02, -0.02), rot_x(-rng.uniform(0.6, 1.1)))
        parts += tf_parts([(bar.copy(), "steel_rusty")], Mb)
        parts += tf_parts(bparts, compose(Mb, translate(0, 0.25, -0.28)))
    return parts


def cable_spool_table(rng, radius=None, height=None, material=None):
    """Wooden cable drum standing on end as a table: two bevelled discs, slatted core, bolts."""
    R = rng.uniform(0.38, 0.5) if radius is None else radius
    H = rng.uniform(0.5, 0.62) if height is None else height
    mat = material or rng.choice(["plywood", "wood_plank"])
    th = 0.035
    parts = []
    chip = Noise(rng, 2, 0.5, dims=2)
    for y0 in (0.0, H - th):
        b = 0.006
        prof = [(0, y0), (R - b, y0), (R, y0 + b), (R, y0 + th - b), (R - b, y0 + th), (0, y0 + th)]
        d = lathe(prof, 40, T(mat))
        a = np.arctan2(d.p[:, 2], d.p[:, 0])
        rr = np.linalg.norm(d.p[:, [0, 2]], axis=1)
        k = 1 - np.clip(chip(np.c_[np.cos(a), np.sin(a)] * 2) * 0.03, 0, None) * (rr / R) ** 4
        d.p[:, 0] *= k.astype(np.float32)
        d.p[:, 2] *= k.astype(np.float32)
        if y0 > 0:
            d.p[:, 1] -= (0.006 * (rr / R) ** 2 * (np.cos(a * 1) * 0.5 + 0.5)).astype(np.float32)
        refresh(d)
        d.box_uv(T(mat), rng.random(2))
        parts.append((d, mat))
    rc = R * rng.uniform(0.38, 0.45)
    nsl = 10
    for k in range(nsl):
        a = k * TAU / nsl
        w = 2 * rc * math.tan(math.pi / nsl) * 0.98
        sl = wood_box(rng, H - 2 * th, 0.02, w, 0.003, "wood_plank")
        sl.transform(compose(translate(rc * math.cos(a), H / 2, rc * math.sin(a)), rot_y(-a),
                             rot_z(math.pi / 2)))
        parts.append((sl, "wood_plank"))
    for k in range(4):
        a = k * TAU / 4 + 0.4
        bp = (rc * 0.7 * math.cos(a), H, rc * 0.7 * math.sin(a))
        bolt = tube(np.array([bp, np.add(bp, (0, 0.008, 0))]), 0.012, 6, caps=True)
        parts.append((bolt, "steel_rusty"))
    hole = tube(np.array([[0, H - th + 0.002, 0], [0, H + 0.0015, 0]]), 0.04, 16, caps=False)
    hole.flip()
    parts.append((hole, "steel_rusty"))
    cap = Mesh([[0, H - th + 0.01, 0]] + [[0.04 * math.cos(a), H - th + 0.01, 0.04 * math.sin(a)]
                                         for a in np.linspace(0, TAU, 17)[:-1]], None, None,
               sum([[0, 1 + (k + 1) % 16, 1 + k] for k in range(16)], []))
    cap.recompute_normals()
    if cap.n[0, 1] < 0:
        cap.flip()
    parts.append((cap, "ash_char"))
    return parts


def shopping_cart(rng, tipped=None, material="steel_rusty"):
    """Wire shopping cart: tapered wire basket, tube frame, lower tray, red handle, 4 casters.
    A few bent / missing wires; optionally tipped on its side."""
    if tipped is None:
        tipped = rng.random() < 0.3
    wr = 0.0028
    by0, by1 = 0.5, 0.97
    Lt, Lb, Wt, Wb = 0.9, 0.68, 0.54, 0.44
    zb = 0.42                         # back of basket at z = -zb ; front slants in
    Bc = np.array([[-Wb / 2, by0, -zb + 0.05], [Wb / 2, by0, -zb + 0.05],
                   [Wb / 2, by0, -zb + 0.05 + Lb], [-Wb / 2, by0, -zb + 0.05 + Lb]])
    Tc = np.array([[-Wt / 2, by1, -zb], [Wt / 2, by1, -zb], [Wt / 2, by1, -zb + Lt], [-Wt / 2, by1, -zb + Lt]])
    wires = []
    rough = []
    bend = Noise(rng, 2, 0.5)
    for e in range(4):
        a, b = e, (e + 1) % 4
        L = np.linalg.norm(Tc[b] - Tc[a])
        nw = int(L / 0.035)
        for k in range(1, nw):
            s = k / nw
            p0 = Bc[a] + (Bc[b] - Bc[a]) * s
            p1 = Tc[a] + (Tc[b] - Tc[a]) * s
            if rng.random() < 0.03:
                continue
            path = np.linspace(p0, p1, 4 if rng.random() < 0.1 else 2)
            if len(path) == 4:
                path[1:3] += rng.normal(0, 0.03, (2, 3)) * np.array([1, 0.3, 1])
            wires.append(path)
    for t in (0.0, 0.33, 0.66, 1.0):
        loop = Bc + (Tc - Bc) * t
        loop = np.vstack([loop, loop[:1]])
        pts = []
        for k in range(4):
            pts += list(np.linspace(loop[k], loop[k + 1], 6)[:-1])
        pts.append(loop[0])
        rough.append((np.array(pts), 0.006 if t == 1.0 else 0.0035))
    for k in range(1, int(Wb / 0.035)):
        x = -Wb / 2 + k * Wb / int(Wb / 0.035)
        wires.append(np.array([[x, by0, Bc[0, 2]], [x, by0, Bc[2, 2]]]))
    for k in range(1, int(Lb / 0.04)):
        z = Bc[0, 2] + k * Lb / int(Lb / 0.04)
        wires.append(np.array([[-Wb / 2, by0, z], [Wb / 2, by0, z]]))
    parts = []
    wm = []
    for p in wires:
        wm.append(tube(p, wr, 4))
    for p, r in rough:
        wm.append(tube(p, r, 6))
    # chassis
    fr = 0.011
    for sx in (-1, 1):
        rail = np.array([[sx * 0.2, 0.13, -0.36], [sx * 0.17, 0.13, 0.36]])
        wm.append(tube(rail, fr, 8, caps=True))
        post = np.array([[sx * 0.2, 0.13, -0.36], [sx * 0.22, 0.5, -0.4], [sx * Wt / 2, by1, -zb],
                         [sx * Wt / 2 * 0.98, by1 + 0.07, -zb - 0.1]])
        wm.append(tube(post, fr, 8))
        wm.append(tube(np.array([[sx * 0.2, 0.13, -0.3], [sx * Wb / 2, by0, Bc[2, 2]]]), fr * 0.8, 6))
    for k in range(1, 10):
        z = -0.33 + k * 0.066
        wm.append(tube(np.array([[-0.19, 0.2, z], [0.19, 0.2, z]]), wr, 4))
    for sx in (-1, 1):
        wm.append(tube(np.array([[sx * 0.19, 0.2, -0.33], [sx * 0.19, 0.2, 0.33]]), 0.004, 4))
    wire = merge(wm)
    wire.p += (bend(wire.p)[:, None] * np.array([0.004, 0.002, 0.004])).astype(np.float32)
    parts.append((wire, material))
    handle = tube(np.array([[-Wt / 2 * 0.98, by1 + 0.07, -zb - 0.1], [Wt / 2 * 0.98, by1 + 0.07, -zb - 0.1]]),
                  0.016, 10, caps=True)
    parts.append((handle, "plastic_red"))
    for (x, z) in ((-0.2, -0.36), (0.2, -0.36), (-0.17, 0.36), (0.17, 0.36)):
        fork = rbox(0.03, 0.06, 0.05, 0.005, k=1, center=(x, 0.09, z))
        parts.append((fork, material))
        yaw = rng.uniform(0, TAU)
        wheel = tube(np.array([[-0.014, 0, 0], [0.014, 0, 0]]), 0.05, 12, caps=True)
        wheel.transform(compose(translate(x, 0.05, z + 0.01), rot_y(yaw)))
        parts.append((wheel, "rubber_black"))
    if tipped:
        parts = ground(tf_parts(parts, rot_z(rng.choice([-1, 1]) * (math.pi / 2 - 0.12))))
    return parts


# ====================================================================================== fire barrel
def fire_barrel(rng, height=0.88, radius=0.286, ash_level=None, holes=None, material="steel_rusty"):
    """Open 200 l steel drum used as a fire barrel: rolling hoops, top chime, dents, punched draft
    holes + burnt-through holes, soot (vertex colour), ash bed and charred sticks inside."""
    H, R = height, radius
    t = 0.003
    if ash_level is None:
        ash_level = rng.uniform(0.3, 0.65) * H
    hoops = (H * 0.33, H * 0.66)
    ys = np.linspace(0.03, H - 0.03, 24)

    def hoop_r(y):
        r = np.full_like(y, R)
        for hy in hoops:
            r += 0.009 * np.exp(-((y - hy) / 0.012) ** 2)
        return r
    outer = [(0, 0.0), (R - 0.01, 0.0), (R + 0.004, 0.006), (R + 0.004, 0.018), (R, 0.026)]
    outer += [(float(hoop_r(np.array([y]))[0]), float(y)) for y in ys]
    outer += [(R, H - 0.022), (R + 0.007, H - 0.012), (R + 0.007, H - 0.002), (R + 0.002, H),
              (R - t - 0.002, H), (R - t, H - 0.01)]
    inner_ys = np.linspace(H - 0.03, 0.03, 14)
    inner = [(float(hoop_r(np.array([y]))[0]) - t, float(y)) for y in inner_ys]
    prof = outer + inner + [(R - t - 0.01, 0.012), (0, 0.012)]
    seg = 36
    m = lathe(prof, seg, T(material))
    npf = len(prof)
    P = m.p.astype(float)
    ang = np.arctan2(P[:, 2], P[:, 0])
    rr = np.linalg.norm(P[:, [0, 2]], axis=1)
    dent = np.ones(len(P))
    for _ in range(rng.integers(1, 4)):
        a0, y0 = rng.uniform(-math.pi, math.pi), rng.uniform(0.15, 0.85) * H
        da = np.angle(np.exp(1j * (ang - a0)))
        dent -= rng.uniform(0.03, 0.08) * np.exp(-(da / 0.35) ** 2 - ((P[:, 1] - y0) / 0.12) ** 2)
    lean = Noise(rng, 2, 1.5)
    dent += 0.01 * lean(P)
    P[:, 0] *= dent
    P[:, 2] *= dent
    P[:, 1] += np.where(P[:, 1] > H - 0.05, 0.012 * np.sin(ang * 2 + rng.uniform(0, TAU)) *
                        rng.uniform(0, 1), 0)
    m.p = P.astype(np.float32)
    lathe_refresh(m, npf, seg, np.array(prof)[:, 0])
    # soot: darker near the top and around holes
    soot = 1 - 0.75 * smoothstep(H * 0.5, H, P[:, 1]) * (0.7 + 0.3 * lean(P * 3))
    inside = rr < R - t * 0.5
    soot = np.where(inside, 0.35, soot)
    # holes
    tri = m.i.reshape(-1, 3)
    cen = P[tri].mean(axis=1)
    cang = np.arctan2(cen[:, 2], cen[:, 0])
    keep = np.ones(len(tri), bool)
    hole_list = []
    na = int(rng.integers(3, 7)) if holes is None else holes
    a0 = rng.uniform(0, TAU)
    for k in range(na):      # punched draft holes low on the drum
        hole_list.append((a0 + k * TAU / na, 0.1 + rng.uniform(0, 0.03), 0.03))
    for _ in range(rng.integers(1, 4)):   # burn-through
        hole_list.append((rng.uniform(0, TAU), rng.uniform(0.4, 0.8) * H, rng.uniform(0.04, 0.09)))
    jag = Noise(rng, 2, 0.08, dims=2)
    wall = (cen[:, 1] > 0.03) & (cen[:, 1] < H - 0.03)
    for ha, hy, hr in hole_list:
        da = np.angle(np.exp(1j * (cang - ha))) * R
        d = np.sqrt(da ** 2 + (cen[:, 1] - hy) ** 2)
        lim = hr * (1 + 0.35 * jag(np.c_[da, cen[:, 1]]))
        keep &= ~((d < lim) & wall)
        pd = np.sqrt((np.angle(np.exp(1j * (ang - ha))) * R) ** 2 + (P[:, 1] - hy) ** 2)
        soot *= 1 - 0.6 * np.exp(-(pd / (hr * 2.2)) ** 2)
    m = drop_faces(m, keep)
    m.c = np.c_[np.repeat(np.clip(soot, 0.15, 1)[:, None], 3, 1), np.ones(len(P))].astype(np.float32)
    parts = [(m, material)]
    # ash bed
    nr_, na_ = 8, 32
    rad = np.linspace(0, R - t - 0.004, nr_ + 1)
    th = np.linspace(0, TAU, na_ + 1)
    RR, TH = np.meshgrid(rad, th, indexing="ij")
    X, Z = RR * np.cos(TH), RR * np.sin(TH)
    an = Noise(rng, 3, 0.25, dims=2)
    Y = ash_level + 0.03 * an(np.stack([X, Z], -1)) + 0.02 * (RR / R) ** 2
    ash = Mesh(np.stack([X, Y, Z], -1).reshape(-1, 3), None, np.stack([X, Z], -1).reshape(-1, 2),
               grid_idx(nr_ + 1, na_ + 1))
    ash.recompute_normals()
    if ash.n[:, 1].mean() < 0:
        ash.flip()
    ash.p *= np.array([1, 1, 1], np.float32)
    # match dents roughly by shrinking slightly
    ash.p[:, [0, 2]] *= 0.93
    weld_normals(ash)
    parts.append((ash, "ash_char"))
    for _ in range(rng.integers(2, 6)):
        L = rng.uniform(0.25, 0.55)
        st = rbox(rng.uniform(0.03, 0.05), L, rng.uniform(0.03, 0.05), 0.008, k=1, div=(1, 4, 1),
                  center=(0, L / 2, 0))
        st.p += (Noise(rng, 2, 0.08)(st.p)[:, None] * 0.006).astype(np.float32)
        tipw = smoothstep(0.7, 1.0, st.p[:, 1] / L)
        st.p[:, [0, 2]] *= (1 - 0.5 * tipw[:, None]).astype(np.float32)
        st.recompute_normals()
        st.box_uv(1.0)
        a = rng.uniform(0, TAU)
        rpos = rng.uniform(0, R * 0.55)
        base = (rpos * math.cos(a), ash_level - 0.05, rpos * math.sin(a))
        tilt = rng.uniform(0.1, 0.45)
        st.transform(compose(translate(*base), rot_y(rng.uniform(0, TAU)), rot_z(tilt)))
        top = st.p[st.p[:, 1].argmax()]
        if np.hypot(top[0], top[2]) > R - 0.02:
            st.transform(compose(translate(*base), rot_z(0.0)))
        parts.append((st, "ash_char"))
    return parts


# ======================================================================================= trash bags
def trash_bag(rng, height=None, width=None, material="trash_bag", on_floor=True):
    """Lumpy knotted bin bag: sagging, flat-bottomed, content bumps, gathered neck, knot ears."""
    h = rng.uniform(0.4, 0.62) if height is None else height
    w = rng.uniform(0.38, 0.5) if width is None else width
    nv, nu = 18, 28
    pol = np.linspace(math.pi, 0, nv + 1)          # bottom pole -> top pole (outer wall upwards)
    prof = np.c_[np.sin(pol), -np.cos(pol)]
    m = lathe(prof, nu, 1.0, u_mode="fraction")
    P = m.p.astype(float)                          # unit sphere, y in [-1, 1]
    phi = np.arctan2(P[:, 2], P[:, 0])
    y = P[:, 1]
    yf = (y + 1) / 2                               # 0 bottom .. 1 top
    neck = smoothstep(0.72, 1.0, yf)
    rscale = (1 + 0.25 * (1 - yf) ** 1.5) * (1 - 0.88 * neck)
    rscale *= 1 + 0.08 * np.sin(13 * phi + rng.uniform(0, TAU)) * neck * (1 - neck) * 4
    P[:, 0] *= rscale * w / 2
    P[:, 2] *= rscale * w / 2 * rng.uniform(0.8, 1.0)
    P[:, 1] = yf * h * (1 + 0.22 * neck)
    lumps = Noise(rng, 3, 0.25)
    nrm = np.c_[P[:, 0], np.zeros(len(P)), P[:, 2]]
    nl = np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    nrm = nrm / nl
    bump = lumps(P) * 0.025 * (1 - neck)
    for _ in range(rng.integers(4, 9)):
        c = np.array([rng.uniform(-1, 1) * w / 2, rng.uniform(0.15, 0.7) * h, rng.uniform(-1, 1) * w / 2])
        bump += rng.uniform(0.01, 0.035) * np.exp(-np.sum((P - c) ** 2, axis=1) / rng.uniform(0.004, 0.012))
    P += nrm * bump[:, None] * (1 - neck[:, None])
    # flat bottom where it rests
    if on_floor:
        ybase = 0.05 * h
        low = P[:, 1] < ybase
        P[low, 1] = ybase - (ybase - P[low, 1]) * 0.12
        P[:, 1] -= P[:, 1].min()
    m.p = P.astype(np.float32)
    lathe_refresh(m, nv + 1, nu, prof[:, 0])
    circ = math.pi * w
    m.uv = (m.uv * np.array([circ, h * 1.6]) / T(material) + rng.random(2)).astype(np.float32)
    parts = [(m, material)]
    top = P[P[:, 1].argmax()]
    knot = trash_knot(rng, top, w, material)
    parts += knot
    return parts


def trash_knot(rng, top, w, material):
    parts = []
    k = Mesh(*_blob(rng, 0.025, 8, 6))
    k.transform(translate(top[0], top[1] - 0.01, top[2]))
    parts.append((k, material))
    for s in (-1, 1):
        a = rng.uniform(0, TAU)
        d = np.array([math.cos(a) * s, 0.6, math.sin(a) * s])
        path = top + np.outer(np.linspace(0, 1, 5), d * rng.uniform(0.06, 0.1))
        path[:, 1] -= np.linspace(0, 1, 5) ** 2 * 0.04
        parts.append((tube(path, np.linspace(0.018, 0.006, 5), 6, caps=True, flatten=0.35), material))
    return parts


def _blob(rng, r, nu=10, nv=7, rough=0.25, wavelength=None):
    pol = np.linspace(math.pi, 0, nv + 1)
    prof = np.c_[np.sin(pol) * r, -np.cos(pol) * r]
    m = lathe(prof, nu, 1.0, u_mode="fraction")
    P = m.p.astype(float)
    P *= (1 + rough * Noise(rng, 2, wavelength or r * 3)(P))[:, None]
    m.p = P.astype(np.float32)
    lathe_refresh(m, nv + 1, nu, prof[:, 0])
    return m.p, m.n, m.uv, m.i


def trash_bag_pile(rng, count=None, radius=0.6, material="trash_bag"):
    """Several bags slumped on and against each other."""
    if count is None:
        count = int(rng.integers(3, 7))
    parts = []
    placed = []
    for k in range(count):
        hgt = rng.uniform(0.35, 0.6)
        wdt = rng.uniform(0.35, 0.5)
        bag = trash_bag(rng, hgt, wdt, material)
        a = rng.uniform(0, TAU)
        r = radius * math.sqrt(rng.uniform(0, 1)) * (0.4 if k < 2 else 0.8)
        x, z = r * math.cos(a), r * math.sin(a)
        base = 0.0
        tilt = 0.0
        for (px, pz, ph, pw) in placed:
            d = math.hypot(px - x, pz - z)
            if d < (pw + wdt) * 0.45:
                base = max(base, ph * 0.7 * (1 - d / ((pw + wdt) * 0.45)))
                tilt = rng.uniform(0.2, 0.6)
        M = compose(translate(x, base, z), rot_y(rng.uniform(0, TAU)), rot_x(tilt * rng.choice([-1, 1])))
        moved = tf_parts(bag, M)
        lo = min(float(mm.p[:, 1].min()) for mm, _ in moved)
        if lo < 0:
            moved = tf_parts(moved, translate(0, -lo, 0))
        parts += moved
        placed.append((x, z, base + hgt, wdt))
    return parts


# ======================================================================================== small items
def can(rng, crushed=None, lying=None, material="metal_can"):
    """330 ml drink can (12.2 cm).  crushed: None/'axial' (stepped on end) /'stomped' (flattened
    lying) / False.  UV: u = angle fraction, v = 1 - y/H (label wraps once)."""
    if crushed is None:
        crushed = rng.choice([False, "axial", "stomped"], p=[0.35, 0.35, 0.3])
    if lying is None:
        lying = crushed != "axial" and rng.random() < 0.7
    R, H = 0.033, 0.122
    prof = [(0, 0.009), (0.022, 0.006), (0.026, 0.0), (0.026, 0.0), (0.03, 0.002), (R, 0.012)]
    prof += [(R, y) for y in np.linspace(0.02, H - 0.016, 8)]
    prof += [(0.0285, H - 0.005), (0.027, H), (0.027, H), (0.025, H), (0.025, H - 0.004), (0, H - 0.004)]
    seg = 20
    m = lathe(prof, seg, 1.0, u_mode="fraction", v_fn=lambda y: 1 - y / H)
    npf = len(prof)
    P = m.p.astype(float)
    ang = np.arctan2(P[:, 2], P[:, 0])
    if crushed == "axial":
        s = rng.uniform(0.35, 0.65)
        yf = P[:, 1] / H
        k = rng.integers(2, 4)
        P[:, 1] *= s
        fold = np.sin(yf * math.pi * k) * np.cos(rng.integers(3, 6) * ang + rng.uniform(0, TAU))
        wall = (np.linalg.norm(P[:, [0, 2]], axis=1) > 0.028) & (yf > 0.08) & (yf < 0.9)
        rs = 1 + np.where(wall, 0.18 * fold * (1 - s), 0)
        P[:, 0] *= rs
        P[:, 2] *= rs
        P[:, 0] += 0.012 * yf * (1 - s) * rng.choice([-1, 1])
    elif crushed == "stomped":
        f = rng.uniform(0.25, 0.45)
        a0 = rng.uniform(0, TAU)
        c, s_ = math.cos(a0), math.sin(a0)
        Ry = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
        Q = P @ Ry.T
        Q[:, 0] *= f
        Q[:, 2] *= 1 + (1 - f) * 0.35
        Q[:, 1] *= rng.uniform(0.75, 0.95)
        Q += Noise(rng, 2, 0.04)(Q)[:, None] * 0.003
        P = Q @ Ry
    else:
        a0 = rng.uniform(0, TAU)
        da = np.angle(np.exp(1j * (ang - a0)))
        dn = rng.uniform(0, 0.12) * np.exp(-(da / 0.5) ** 2 - ((P[:, 1] - rng.uniform(0.3, 0.7) * H) / 0.02) ** 2)
        P[:, 0] *= 1 - dn
        P[:, 2] *= 1 - dn
    m.p = P.astype(np.float32)
    lathe_refresh(m, npf, seg, np.array(prof)[:, 0])
    parts = [(m, material)]
    if lying or crushed == "stomped":
        if crushed == "stomped":
            ext = P.max(0) - P.min(0)
            # lie on the flat side: the squashed axis is the smallest horizontal extent
            ax = 0 if ext[0] < ext[2] else 2
            M = rot_z(math.pi / 2) if ax == 0 else rot_x(math.pi / 2)
            parts = ground(tf_parts(parts, compose(rot_y(rng.uniform(0, TAU)), M,
                                                   translate(0, -H / 2, 0))))
        else:
            parts = ground(tf_parts(parts, compose(rot_y(rng.uniform(0, TAU)), rot_z(math.pi / 2),
                                                   translate(0, -H / 2, 0))))
        parts = tf_parts(parts, translate(0, -0.0015, 0))
    return parts


def _bottle_profile(H=0.25, R=0.0325, t=0.003, neck_r=0.0125, y_cut=None):
    outer = [(0, 0.005), (0.024, 0.003), (0.029, 0.0), (R, 0.007), (R, 0.06), (R, 0.15)]
    sh = [(R * 0.97, 0.162), (R * 0.85, 0.175), (R * 0.65, 0.188), (neck_r * 1.12, 0.2), (neck_r, 0.212)]
    outer += sh + [(neck_r, H - 0.016), (neck_r * 1.12, H - 0.012), (neck_r * 1.12, H - 0.002),
                   (neck_r * 0.98, H)]
    inner_top = [(neck_r - t * 0.9, H)]
    inner = [(neck_r - t * 0.9, 0.212), (R * 0.65 - t, 0.188), (R * 0.85 - t, 0.175), (R - t, 0.16),
             (R - t, 0.06), (R - t, 0.012), (0, 0.009)]
    if y_cut is not None:
        outer = [p for p in outer if p[1] < y_cut]
        rc = np.interp(y_cut, [p[1] for p in outer[3:]] + [y_cut + 1],
                       [p[0] for p in outer[3:]] + [outer[-1][0]])
        outer.append((float(rc), y_cut))
        ri = max(float(rc) - t, 0.004)
        inner = [(ri, y_cut)] + [p for p in inner if p[1] < y_cut - 0.004]
        return outer + inner
    return outer + inner_top + inner


def bottle(rng, broken=None, lying=None, color=None):
    """Beer bottle (25 cm) with real glass thickness; broken -> jagged neck + a few shards."""
    if broken is None:
        broken = rng.random() < 0.3
    if lying is None:
        lying = rng.random() < 0.5
    mat = color or rng.choice(["glass_green", "glass_brown", "glass_clear"], p=[0.4, 0.45, 0.15])
    H = rng.uniform(0.23, 0.25)
    y_cut = rng.uniform(0.17, 0.205) if broken else None
    prof = _bottle_profile(H, y_cut=y_cut)
    seg = 18
    m = lathe(prof, seg, 0.2)
    npf = len(prof)
    if broken:
        P = m.p.reshape(npf, seg + 1, 3).astype(float)
        f = rng.uniform(0.15, 1.0, seg + 1)
        f[-1] = f[0]
        y_lo = y_cut - 0.035
        sel = P[..., 1] > y_lo
        P[..., 1] = np.where(sel, y_lo + (P[..., 1] - y_lo) * f[None, :], P[..., 1])
        m.p = P.reshape(-1, 3).astype(np.float32)
        lathe_refresh(m, npf, seg, np.array(prof)[:, 0])
    parts = [(m, mat)]
    if lying:
        parts = ground(tf_parts(parts, compose(rot_z(math.pi / 2 - 0.08), translate(0, -H * 0.4, 0))))
    if broken:
        for _ in range(rng.integers(2, 6)):
            pts = rng.normal(0, 1, (5, 2)) * rng.uniform(0.006, 0.015)
            from scipy.spatial import ConvexHull
            hull = pts[ConvexHull(pts).vertices]
            a = rng.uniform(0, TAU)
            d = rng.uniform(0.08, 0.25)
            sh = extrude_polygon(hull, 0.0, 0.0025)
            sh.transform(compose(translate(d * math.cos(a), 0.0, d * math.sin(a)), rot_y(rng.uniform(0, TAU))))
            parts.append((sh, mat))
    return parts


def plastic_bottle(rng, crumple=None, material=None, cap=None):
    """1.5 l PET bottle, crumpled and lying on its side; clear (glass_clear) or tinted."""
    if crumple is None:
        crumple = rng.uniform(0.3, 1.0)
    mat = material or rng.choice(["glass_clear", "plastic_blue", "glass_clear"])
    capm = cap or rng.choice(["plastic_blue", "plastic_red", "plastic_white"])
    R, H = 0.045, 0.31
    prof = [(0, 0.008), (0.02, 0.0), (0.035, 0.004), (R, 0.02)]
    prof += [(R * (1 - 0.05 * (abs(math.sin(y * 70)) > 0.85)), y) for y in np.linspace(0.04, 0.2, 9)]
    prof += [(R * 0.95, 0.22), (R * 0.75, 0.25), (R * 0.45, 0.27), (0.014, 0.285), (0.014, 0.295),
             (0.012, 0.295), (0.012, 0.29), (0, 0.29)]
    seg = 20
    m = lathe(prof, seg, 0.3)
    npf = len(prof)
    P = m.p.astype(float)
    n = Noise(rng, 3, 0.12)
    r = np.linalg.norm(P[:, [0, 2]], axis=1)
    body = (P[:, 1] > 0.02) & (P[:, 1] < 0.26)
    dent = 1 - crumple * np.clip(0.15 + 0.3 * n(P), 0, 0.45) * body
    P[:, 0] *= dent
    P[:, 2] *= dent
    P[:, 1] *= 1 - 0.25 * crumple * (P[:, 1] / H) * body
    tw = crumple * 0.6 * (P[:, 1] / H)
    c, s = np.cos(tw), np.sin(tw)
    P[:, 0], P[:, 2] = c * P[:, 0] - s * P[:, 2], s * P[:, 0] + c * P[:, 2]
    m.p = P.astype(np.float32)
    lathe_refresh(m, npf, seg, np.array(prof)[:, 0])
    capm_ = lathe([(0, 0.288), (0.0155, 0.288), (0.0155, 0.288), (0.0155, 0.31), (0.0155, 0.31),
                   (0, 0.31)], 12, 0.1)
    capm_.p[:, 1] -= np.float32(0.288 - P[:, 1].max() + 0.004)
    parts = [(m, mat), (capm_, capm)]
    parts = ground(tf_parts(parts, compose(rot_y(rng.uniform(0, TAU)), rot_z(math.pi / 2 - 0.05),
                                           translate(0, -H / 2, 0))))
    return parts


def paper_litter_scatter(rng, area=(2.0, 2.0), count=30, ball_frac=0.15):
    """Curled paper scraps (and a few crumpled balls) using random cells of the 4x4 paper atlas."""
    aw, al = area
    parts = []
    for _ in range(count):
        cell = (int(rng.integers(0, 4)), int(rng.integers(0, 4)))
        x, z = rng.uniform(-aw / 2, aw / 2), rng.uniform(-al / 2, al / 2)
        yaw = rng.uniform(0, TAU)
        if rng.random() < ball_frac:
            r = rng.uniform(0.02, 0.04)
            p, n_, uv, i = _blob(rng, r, 8, 6, 0.35, r * 1.2)
            b = Mesh(p, n_, atlas_uv(np.clip(uv, 0, 1), cell, 4), i)
            b.transform(compose(translate(x, 0, z), rot_y(yaw)))
            b.p[:, 1] -= b.p[:, 1].min() - 0.001
            parts.append((b, "paper_litter"))
            continue
        w = rng.uniform(0.08, 0.3)
        l = w * rng.uniform(0.6, 1.4)
        S = sheet_grid(w, l, 4, 3)
        X, Z = S[..., 0], S[..., 2]
        curl = rng.uniform(0, 8) * rng.choice([-1, 1])
        Y = 0.5 * curl * (X ** 2) * 0.5 + rng.uniform(0, 0.4) * (Z / l) ** 2 * l * 0.2
        Y += rng.normal(0, 0.002, Y.shape)
        S[..., 1] = Y - Y.min() + 0.002
        uv01 = np.stack([(X + w / 2) / w, 1 - (Z + l / 2) / l], -1) * 0.96 + 0.02
        uv = atlas_uv(uv01, cell, 4)
        m = Mesh(S.reshape(-1, 3), None, uv.reshape(-1, 2), grid_idx(*S.shape[:2]))
        m.transform(compose(translate(x, 0, z), rot_y(yaw)))
        if m.n[:, 1].mean() < 0:
            m.flip()
        for layer in two_sided(m, 0.0008):
            parts.append((layer, "paper_litter"))
    return parts


def candle_jar_flame_offset(jar_height=0.1, wax_frac=0.55, **_):
    """Local position (x, y, z) of the candle flame centre for candle_jar(...) with these params."""
    return (0.0, float(jar_height * wax_frac + 0.004 + 0.015), 0.0)   # wax top + gap + half flame


def candle_jar(rng, jar_height=0.1, wax_frac=0.55, glass="glass_clear"):
    """Glass jar with a wax candle, wick and a crossed-quad flame (material candle_flame).
    Flame centre: candle_jar_flame_offset(jar_height=..., wax_frac=...)."""
    H = jar_height
    R = H * rng.uniform(0.38, 0.45)
    t = 0.0025
    prof = [(0, 0.004), (R - 0.006, 0.0), (R, 0.006), (R, H - 0.004), (R - 0.001, H), (R - t, H),
            (R - t, 0.008), (0, 0.007)]
    jar = lathe(prof, 20, 0.2)
    rr = np.linalg.norm(jar.p[:, [0, 2]], axis=1)
    soot = 1 - 0.55 * smoothstep(H * 0.6, H, jar.p[:, 1]) * (rr > R - t * 0.5)
    jar.c = np.c_[np.repeat(soot[:, None], 3, 1), np.ones(len(soot))].astype(np.float32)
    wy = H * wax_frac
    wr = R - t - 0.0005
    wax = lathe([(0, 0.008), (wr, 0.008), (wr, 0.008), (wr, wy + 0.004), (wr * 0.85, wy + 0.002),
                 (wr * 0.4, wy), (0, wy - 0.001)], 20, 0.2)
    parts = [(jar, glass), (wax, "wax")]
    wick = np.array([[0, wy - 0.002, 0], [0.0005, wy + 0.006, 0], [0.002, wy + 0.012, 0.0005]])
    parts.append((tube(wick, 0.0009, 4, caps=True), "ash_char"))
    fy0 = wy + 0.004
    fh, fw = 0.03, 0.013
    for a in (0.0, math.pi / 2):
        c, s = math.cos(a), math.sin(a)
        q = Mesh([[-fw / 2 * c, fy0, -fw / 2 * s], [fw / 2 * c, fy0, fw / 2 * s],
                  [fw / 2 * c, fy0 + fh, fw / 2 * s], [-fw / 2 * c, fy0 + fh, -fw / 2 * s]],
                 None, [[0, 1], [1, 1], [1, 0], [0, 0]], [0, 1, 2, 0, 2, 3])
        for layer in two_sided(q, 0.0003):
            parts.append((layer, "candle_flame"))
    return parts


def tire(rng, lying=None, stack=1, material="rubber_black"):
    """Old car tyre (approx 205/55 R16) with tread blocks and wear; lying flat (optionally
    stacked) or leaning upright."""
    if lying is None:
        lying = rng.random() < 0.6
    ro, ri, wdt = rng.uniform(0.3, 0.32), rng.uniform(0.2, 0.21), rng.uniform(0.18, 0.21)
    rc, a, b = (ro + ri) / 2, (ro - ri) / 2, wdt / 2
    tt = np.linspace(0, TAU, 25)
    c, s = np.cos(tt), np.sin(tt)
    prof = np.c_[rc + a * np.sign(c) * np.abs(c) ** 0.45, b * np.sign(s) * np.abs(s) ** 0.6]
    seg = 40
    parts = []
    for k in range(stack if lying else 1):
        m = lathe(prof, seg, 1.0)
        P = m.p.astype(float)
        th = np.arctan2(P[:, 2], P[:, 0])
        r = np.linalg.norm(P[:, [0, 2]], axis=1)
        on_tread = r > rc + a * 0.85
        block = (np.sin(th * 30 + np.where(P[:, 1] > 0, 0.8, 0)) > 0).astype(float)
        groove = (np.abs(P[:, 1]) < b * 0.25).astype(float)
        dr = on_tread * (0.006 * block * (1 - groove) - 0.004 * groove)
        dr += Noise(rng, 2, 0.4)(P) * 0.003
        P[:, 0] *= 1 + dr / np.maximum(r, 1e-6)
        P[:, 2] *= 1 + dr / np.maximum(r, 1e-6)
        m.p = P.astype(np.float32)
        lathe_refresh(m, len(prof), seg, prof[:, 0])
        m.box_uv(1.0, rng.random(2))
        if lying:
            M = compose(translate(rng.normal(0, 0.02), b + k * wdt * 0.98, rng.normal(0, 0.02)),
                        rot_y(rng.uniform(0, TAU)), rot_x(rng.normal(0, 0.02)))
        else:
            lean = rng.uniform(0.1, 0.25)
            M = compose(rot_y(rng.uniform(0, TAU)), rot_x(lean), translate(0, ro, 0), rot_x(math.pi / 2))
        parts.append((m.transform(M), material))
    if not lying:
        parts = ground(parts)
    return parts


# ========================================================================================== debris
def _chunk(rng, size, cuts=3):
    pts = box_points(size[0], size[1], size[2], 10, rng)
    pts = cut_points(pts, rng, cuts, (0.08, 0.3), jitter=0.02)
    pts += rng.normal(0, 0.02, pts.shape) * np.asarray(size).mean()
    return pts


def rubble_pile(rng, radius=None, height=None, n_chunks=None, brick_frac=None, n_fine=None):
    """Pile of broken concrete chunks and brick fragments on a dusty gravel mound with fine debris."""
    R = rng.uniform(0.5, 0.9) if radius is None else radius
    Hh = rng.uniform(0.25, 0.45) if height is None else height
    nc = int(rng.integers(12, 24)) if n_chunks is None else n_chunks
    bf = rng.uniform(0.25, 0.6) if brick_frac is None else brick_frac
    nf = int(rng.integers(60, 110)) if n_fine is None else n_fine
    parts = []
    # mound
    nr_, na_ = 10, 36
    rad = np.linspace(0, R * 1.15, nr_ + 1)
    th = np.linspace(0, TAU, na_ + 1)
    RR, TH = np.meshgrid(rad, th, indexing="ij")
    rn = Noise(rng, 2, 0.8, dims=2)
    edge = R * 1.15 * (1 + 0.15 * rn(np.c_[np.cos(TH).ravel(), np.sin(TH).ravel()]).reshape(TH.shape))
    X, Z = RR / (R * 1.15) * edge * np.cos(TH), RR / (R * 1.15) * edge * np.sin(TH)
    gn = Noise(rng, 3, 0.3, dims=2)

    def mound_h(x, z):
        rr = np.sqrt(x ** 2 + z ** 2) / R
        return Hh * 0.3 * np.clip(1 - rr ** 2, 0, None) ** 1.3 + 0.012 * gn(np.stack([x, z], -1))
    Y = mound_h(X, Z)
    Y[-1] = -0.004
    mound = Mesh(np.stack([X, Y, Z], -1).reshape(-1, 3), None, None, grid_idx(nr_ + 1, na_ + 1))
    mound.recompute_normals()
    if mound.n[:, 1].mean() < 0:
        mound.flip()
    weld_normals(mound)
    mound.box_uv(T("concrete_raw"), rng.random(2))
    parts.append((mound, "concrete_raw"))
    sizes = np.sort(rng.uniform(0.08, 0.35, nc))[::-1]
    for k, sz in enumerate(sizes):
        brick = rng.random() < bf
        a = rng.uniform(0, TAU)
        rr = R * math.sqrt(rng.uniform(0, 1)) * (0.5 + 0.5 * k / nc)
        x, z = rr * math.cos(a), rr * math.sin(a)
        if brick:
            dims = np.array([0.215, 0.065, 0.1025]) * rng.uniform(0.95, 1.05)
            pts = box_points(*dims, 12, rng)
            if rng.random() < 0.75:
                pts = cut_points(pts, rng, int(rng.integers(1, 3)), (0.2, 0.6), jitter=0.02)
            mat = "brick_exposed"
            ext = dims
        else:
            ext = np.array([sz, sz * rng.uniform(0.5, 0.9), sz * rng.uniform(0.6, 1.0)])
            pts = _chunk(rng, ext)
            mat = "concrete_raw"
        R3 = compose(rot_y(rng.uniform(0, TAU)), rot_x(rng.normal(0, 0.35)), rot_z(rng.normal(0, 0.35)))[:3, :3]
        pts = pts @ R3.T
        y = float(mound_h(np.array(x), np.array(z))) - pts[:, 1].min() - 0.1 * (pts[:, 1].max() - pts[:, 1].min()) + Hh * 0.35 * max(0, 1 - rr / R) * (k < nc // 3)
        y = max(y, -pts[:, 1].min() - 0.01)
        pts = pts + np.array([x, y, z])
        parts.append((hull_mesh(pts, T(mat), rng.random(2)), mat))
    fine = {"concrete_raw": [], "brick_exposed": []}
    for _ in range(nf):
        a = rng.uniform(0, TAU)
        rr = R * 1.4 * math.sqrt(rng.uniform(0, 1))
        x, z = rr * math.cos(a), rr * math.sin(a)
        s = rng.uniform(0.01, 0.045)
        pts = rng.normal(0, 1, (7, 3)) * s * np.array([1, 0.5, 1])
        y = max(float(mound_h(np.array(x), np.array(z))), 0) - pts[:, 1].min() * 0.6
        mat = "brick_exposed" if rng.random() < bf * 0.8 else "concrete_raw"
        fine[mat].append(hull_mesh(pts + np.array([x, y, z]), T(mat), rng.random(2)))
    for mat, ms in fine.items():
        if ms:
            parts.append((merge(ms), mat))
    return parts


def plaster_debris(rng, area=(1.6, 0.6), count=None, material="concrete_raw"):
    """Flat broken plaster flakes along a wall: wall side is -z (z = -area[1]/2), density
    falls off away from it; some flakes curled, stacked or leaning."""
    aw, ad = area
    n = int(rng.integers(18, 36)) if count is None else count
    parts = []
    placed = []
    for _ in range(n):
        s = rng.uniform(0.07, 0.24) * rng.choice([1, 1, 1.3])
        pts = rng.uniform(-1, 1, (9, 2)) * s * 0.5 * np.array([1, rng.uniform(0.5, 1)])
        from scipy.spatial import ConvexHull
        hull = pts[ConvexHull(pts).vertices]
        poly = []
        for k in range(len(hull)):
            a, b = hull[k], hull[(k + 1) % len(hull)]
            for f in (0, 0.33, 0.66):
                q = a + (b - a) * f
                if f > 0:
                    q = q + rng.normal(0, s * 0.06, 2)
                poly.append(q)
        poly = np.array(poly)
        th = rng.uniform(0.006, 0.014)
        m = extrude_polygon(poly, 0.0, th, T(material), rng.random(2))
        P = m.p.astype(float)
        curl = rng.uniform(-0.8, 1.5)
        P[:, 1] += curl * (P[:, 0] ** 2 + 0.3 * P[:, 2] ** 2)
        m.p = P.astype(np.float32)
        m = m.unweld_by_face()
        m.box_uv(T(material), rng.random(2))
        x = rng.uniform(-aw / 2, aw / 2)
        z = -ad / 2 + ad * rng.random() ** 2
        lift = 0.0
        for (px, pz, pr, ph) in placed:
            if math.hypot(px - x, pz - z) < (pr + s) * 0.35:
                lift = max(lift, min(ph, 0.03))
        tilt = rng.normal(0, 0.05) + (rng.uniform(0.25, 0.6) if (rng.random() < 0.12 and lift > 0) else 0)
        M = compose(translate(x, lift, z), rot_y(rng.uniform(0, TAU)), rot_x(tilt))
        m.transform(M)
        lo = float(m.p[:, 1].min())
        if lo < 0:
            m.transform(translate(0, -lo, 0))
        parts.append(m)
        placed.append((x, z, s * 0.5, float(np.median(m.p[:, 1])) + th))
    return [(merge(parts), material)]


# ==================================================================================== hanging stuff
def hanging_cable_endpoints(p0=(0.0, 2.9, 0.0), p1=(2.5, 2.7, 0.4), **_):
    return tuple(map(float, p0)), tuple(map(float, p1))


def hanging_cable(rng, p0=(0.0, 2.9, 0.0), p1=(2.5, 2.7, 0.4), sag=None, radius=0.006,
                  loose_end=None, material="rubber_black"):
    """Sagging electrical cable between p0 and p1 (local coords).  loose_end: length of a cut end
    dangling down from p1 (None = random, 0 = none)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    span = np.linalg.norm(p1 - p0)
    if sag is None:
        sag = span * rng.uniform(0.05, 0.15)
    if loose_end is None:
        loose_end = rng.uniform(0.3, 0.9) if rng.random() < 0.4 else 0.0
    n = max(12, int(span / 0.06))
    path = sag_path(p0, p1, sag, n)
    kink = Noise(rng, 2, 0.6)
    w = np.sin(np.linspace(0, math.pi, n))[:, None]
    path += w * np.c_[kink(path), kink(path + 3) * 0.3, kink(path + 7)] * 0.02
    parts = [(tube(path, radius, 6, caps=True), material)]
    if loose_end > 0:
        k = 10
        t = np.linspace(0, 1, k)
        d = (p1 - p0) * np.array([1, 0, 1])
        d /= np.linalg.norm(d) + 1e-9
        tail = p1 + np.outer(np.sin(t * 1.2), d * 0.08) - np.outer(t, [0, loose_end, 0])
        tail[:, 0] += np.sin(t * 5) * 0.03 * t
        parts.append((tube(tail, radius, 6, caps=True), material))
    return parts


def broken_light_fixture_anchor(ceiling_height=3.0, **_):
    return (-0.5, float(ceiling_height), 0.0)


def broken_light_fixture(rng, ceiling_height=3.0, length=1.2, angle=None, material="steel_rusty"):
    """Old twin-tube fluorescent batten hanging at an angle: one end on a chain (anchor at
    broken_light_fixture_anchor()), the other end held by its stretched power cable; the second
    chain is snapped and dangles; one tube is broken."""
    if angle is None:
        angle = rng.uniform(0.35, 0.75)
    anchor = np.array(broken_light_fixture_anchor(ceiling_height))
    chain_len = rng.uniform(0.25, 0.5)
    parts = []
    links = []
    lk = 0.032
    nl = int(chain_len / (lk * 0.75))
    for k in range(nl):
        a = np.linspace(0, TAU, 9)
        loop = np.c_[np.cos(a) * 0.006, np.sin(a) * lk / 2, np.zeros_like(a)]
        lm = tube(loop, 0.0018, 4)
        lm.transform(compose(translate(anchor[0], anchor[1] - 0.01 - k * lk * 0.75 - lk / 2, anchor[2]),
                             rot_y(math.pi / 2 * (k % 2))))
        links.append(lm)
    attach = anchor - np.array([0, 0.01 + nl * lk * 0.75, 0])
    hh, hd = 0.075, 0.17
    Mf = compose(translate(*attach), rot_z(-angle), translate(length / 2 - 0.05, -hh / 2 - 0.004, 0))
    housing = rbox(length, hh, hd, 0.01, k=1, div=(4, 1, 1))
    housing.p[:, 1] += (np.sin(housing.p[:, 0] * 3) * 0.004).astype(np.float32)
    housing.box_uv(T(material), rng.random(2))
    reflector = rbox(length - 0.04, 0.004, hd - 0.03, 0.002, k=1, center=(0, -hh / 2 - 0.001, 0))
    parts.append((housing.transform(Mf), material))
    parts.append((reflector.transform(Mf), "plastic_white"))
    broken_k = int(rng.integers(0, 2))
    for k, z in enumerate((-0.04, 0.04)):
        L = length - 0.08
        x0, x1 = -L / 2, L / 2
        if k == broken_k:
            if rng.random() < 0.5:
                continue
            x1 = x0 + L * rng.uniform(0.3, 0.6)
        tb = tube(np.array([[x0, -hh / 2 - 0.02, z], [x1, -hh / 2 - 0.02, z]]), 0.013, 10, caps=True)
        parts.append((tb.transform(Mf), "plastic_white"))
    # snapped second chain dangling from the far end
    far = Mf @ np.array([length / 2 - 0.05, hh / 2, 0, 1])
    for k in range(int(rng.integers(2, 5))):
        a = np.linspace(0, TAU, 9)
        loop = np.c_[np.cos(a) * 0.006, np.sin(a) * lk / 2, np.zeros_like(a)]
        lm = tube(loop, 0.0018, 4)
        lm.transform(compose(translate(far[0], far[1] - k * lk * 0.75 - lk / 2 + 0.01, far[2]),
                             rot_y(math.pi / 2 * (k % 2))))
        links.append(lm)
    parts.append((merge(links), material))
    # stretched power cable from ceiling to the far end
    top = np.array([far[0] + rng.uniform(-0.1, 0.2), ceiling_height, rng.uniform(-0.1, 0.1)])
    cab = sag_path(top, far[:3], 0.02, 10)
    parts.append((tube(cab, 0.004, 5, caps=True), "rubber_black"))
    plate = rbox(0.08, 0.012, 0.08, 0.003, k=1, center=(anchor[0], ceiling_height - 0.006, anchor[2]))
    parts.append((plate, material))
    return parts


def radiator(rng, sections=None, height=None, depth=0.14, lying=False, material="steel_rusty"):
    """Cast-iron column radiator: N sections (twin columns each), top/bottom hubs, feet, pipe stubs.
    Long axis = x, depth = z, standing on its feet; lying=True puts it on its back."""
    n = int(rng.integers(7, 14)) if sections is None else sections
    H = rng.uniform(0.55, 0.7) if height is None else height
    pitch = 0.06
    L = n * pitch
    foot = 0.08
    parts = []
    for k in range(n):
        x = -L / 2 + pitch * (k + 0.5)
        for z in (-depth / 4, depth / 4):
            col = rbox(pitch * 0.72, H - 0.02, depth * 0.38, 0.012, k=1, div=(1, 2, 1),
                       center=(x, foot + (H - 0.02) / 2, z))
            P = col.p
            mid = np.exp(-((P[:, 1] - foot - H / 2) / (H * 0.3)) ** 2)
            P[:, 0] = (x + (P[:, 0] - x) * (1 - 0.15 * mid)).astype(np.float32)
            col.recompute_normals()
            parts.append(col)
    for y in (foot + 0.035, foot + H - 0.035):
        parts.append(rbox(L - 0.004, 0.05, depth * 0.55, 0.012, k=1, center=(0, y, 0)))
    for x in (-L / 2 + pitch, L / 2 - pitch):
        parts.append(rbox(0.05, foot + 0.02, depth * 0.8, 0.01, k=1, center=(x, (foot + 0.02) / 2, 0)))
    for y in (foot + 0.035, foot + H - 0.035):
        parts.append(tube(np.array([[L / 2, y, 0], [L / 2 + 0.06, y, 0]]), 0.016, 10, caps=True))
    m = merge(parts)
    m.p += (Noise(rng, 2, 0.05)(m.p)[:, None] * 0.001).astype(np.float32)
    m.box_uv(T(material), rng.random(2))
    out = [(m, material)]
    if lying:
        out = ground(tf_parts(out, rot_x(-math.pi / 2)))
    return out


# =========================================================================================== tent
def dome_tent(rng, length=2.1, width=1.4, height=1.0, collapse=None, material="sleeping_bag"):
    """Two-person dome tent: fabric sagging between two crossing poles, partly collapsed, door
    unzipped (opening on +z) with the rolled flap, floor tub.  Fabric is two-sided."""
    if collapse is None:
        collapse = rng.uniform(0.1, 0.45)
    a, b, H = length / 2, width / 2, height
    nr_, na_ = 14, 56
    rho = np.linspace(0, 1, nr_ + 1)
    phi = np.linspace(0, TAU, na_ + 1)
    RH, PH = np.meshgrid(rho, phi, indexing="ij")
    se = 4.0
    c, s = np.cos(PH), np.sin(PH)
    rx = a * np.sign(c) * np.abs(c) ** (2 / se)
    rz = b * np.sign(s) * np.abs(s) ** (2 / se)
    pole_phi = (math.atan2(b, a), math.pi - math.atan2(b, a))
    dpole = np.min([np.abs(np.angle(np.exp(1j * (PH - p0)))) % math.pi for p0 in pole_phi] +
                   [math.pi - np.abs(np.angle(np.exp(1j * (PH - p0)))) % math.pi for p0 in pole_phi], axis=0)
    sagw = np.clip(dpole / (math.pi / 4), 0, 1) ** 1.5
    prof_y = H * np.sqrt(np.clip(1 - RH ** 2.2, 0, 1))
    shrink = 1 - 0.07 * sagw * np.sin(math.pi * RH)
    X, Z = RH * rx * shrink, RH * rz * shrink
    Y = prof_y * (1 - 0.1 * sagw * np.sin(math.pi * RH) ** 0.5)
    cx_, cz_ = rng.uniform(-0.4, 0.4) * a, rng.uniform(-0.3, 0.3) * b
    sink = collapse * np.exp(-((X - cx_) ** 2 + (Z - cz_) ** 2) / (0.5 * a * a))
    Y *= 1 - sink
    wr = np.sin(PH * 14 + rng.uniform(0, TAU)) * sagw * np.sin(math.pi * RH) * 0.01
    Y += wr + Noise(rng, 3, 0.4, dims=2)(np.stack([X, Z], -1)) * 0.01 * RH
    Y[-1] = 0.0
    P = np.stack([X, Y, Z], -1).reshape(-1, 3)
    uv = np.stack([PH * (a + b) / 2, RH * H * 1.5], -1).reshape(-1, 2) / T(material)
    m = Mesh(P, None, uv, grid_idx(nr_ + 1, na_ + 1))
    orient_outward(m, (0, 0, 0))
    tri = m.i.reshape(-1, 3)
    cen = m.p[tri].mean(axis=1)
    cph = np.arctan2(cen[:, 2] / b, cen[:, 0] / a)
    crh = np.sqrt((cen[:, 0] / a) ** 2 + (cen[:, 2] / b) ** 2)
    door = (np.abs(np.angle(np.exp(1j * (cph - math.pi / 2)))) < 0.42) & (crh > 0.42) & (cen[:, 1] < H * 0.8)
    m = compact(drop_faces(m, ~door))
    m.recompute_normals()
    weld_normals(m)
    parts = [(x, material) for x in two_sided(m, 0.003)]
    # poles
    for p0 in pole_phi:
        for side in (0, math.pi):
            pass
        pp = np.linspace(-1, 1, 25)
        ph0 = p0
        cc, ss = math.cos(ph0), math.sin(ph0)
        rx0 = a * np.sign(cc) * abs(cc) ** (2 / se)
        rz0 = b * np.sign(ss) * abs(ss) ** (2 / se)
        px, pz = pp * rx0, pp * rz0
        py = H * np.sqrt(np.clip(1 - np.abs(pp) ** 2.2, 0, 1)) + 0.01
        py *= 1 - collapse * np.exp(-((px - cx_) ** 2 + (pz - cz_) ** 2) / (0.5 * a * a))
        parts.append((tube(np.c_[px, py, pz], 0.0055, 5, caps=True), "rubber_black"))
    # floor tub
    fl = sheet_grid(length * 0.92, width * 0.88, 6, 4)
    fl[..., 1] = 0.006
    fm = thick_sheet(fl, fl[..., [0, 2]] / T(material), 0.004)
    parts.append((fm, material))
    # rolled door flap tied at the top of the opening
    ry = H * 0.72
    zz = b * 0.82
    roll = np.array([[-0.32, ry, zz], [0, ry + 0.06, zz + 0.02], [0.32, ry, zz]])
    roll[:, 1] *= 1 - collapse * 0.5
    parts.append((tube(roll, 0.03, 8, caps=True, flatten=0.7), material))
    return parts


# ===================================================================================== personal
def backpack(rng, lying=None, material=None):
    """Worn backpack: slumped rounded body, front pocket, lid, shoulder straps, grab handle."""
    if lying is None:
        lying = rng.random() < 0.5
    mat = material or rng.choice(["sleeping_bag", "fabric_dark"])
    W, Hb, D = rng.uniform(0.28, 0.32), rng.uniform(0.4, 0.46), rng.uniform(0.16, 0.2)
    body = rbox(W, Hb, D, 0.06, k=3, div=(3, 4, 2), center=(0, Hb / 2, 0))
    P = body.p.astype(float)
    yf = P[:, 1] / Hb
    P[:, 0] *= 1 - 0.12 * yf
    P[:, 2] += 0.03 * np.sin(math.pi * yf) * (P[:, 2] > 0)
    P[:, 2] += -0.03 * yf ** 2
    P[:, 1] *= 1 - 0.1 * yf
    P += Noise(rng, 3, 0.2)(P)[:, None] * 0.008
    body.p = P.astype(np.float32)
    refresh(body)
    body.box_uv(T(mat), rng.random(2))
    parts = [(body, mat)]
    pk = rbox(W * 0.75, Hb * 0.4, 0.07, 0.03, k=2, div=(2, 2, 1),
              center=(0, Hb * 0.27, D / 2 + 0.02))
    pk.p += (Noise(rng, 2, 0.15)(pk.p)[:, None] * 0.006).astype(np.float32)
    refresh(pk)
    pk.box_uv(T(mat), rng.random(2))
    parts.append((pk, mat))
    lid = rbox(W * 0.95, 0.05, D * 1.05, 0.022, k=2, div=(2, 1, 2), center=(0, Hb * 0.9, 0.01))
    lid.p[:, 1] -= (0.03 * (lid.p[:, 2] / D) ** 2).astype(np.float32)
    refresh(lid)
    lid.box_uv(T(mat), rng.random(2))
    parts.append((lid, mat))
    for sx in (-1, 1):
        sp = np.array([[sx * 0.06, Hb * 0.86, -D / 2], [sx * 0.08, Hb * 0.8, -D / 2 - 0.025],
                       [sx * 0.1, Hb * 0.5, -D / 2 - 0.03], [sx * 0.11, Hb * 0.2, -D / 2 - 0.015],
                       [sx * 0.11, Hb * 0.05, -D / 2 + 0.005]])
        from scipy.interpolate import CubicSpline
        ts = np.linspace(0, 1, 5)
        cs = CubicSpline(ts, sp)
        path = cs(np.linspace(0, 1, 14))
        parts.append((tube(path, 0.03, 6, caps=True, flatten=0.22, twist=math.pi / 2), "fabric_dark"))
    ha = np.array([[-0.03, Hb * 0.88, -D / 2 + 0.01], [0, Hb * 0.88 + 0.03, -D / 2 - 0.005],
                   [0.03, Hb * 0.88, -D / 2 + 0.01]])
    parts.append((tube(ha, 0.008, 5, caps=True), "fabric_dark"))
    if lying:
        parts = ground(tf_parts(parts, rot_x(-math.pi / 2 + rng.normal(0, 0.05))))
    else:
        parts = ground(tf_parts(parts, rot_x(rng.uniform(-0.25, -0.1))))
    return parts


def _shoe(rng, L, upper_mat):
    nu, nv = 22, 12
    u = np.linspace(0, 1, nu + 1)
    x = (u - 0.5) * L
    w = 0.5 * L * (0.25 + 0.1 * np.exp(-((u - 0.7) / 0.18) ** 2) - 0.03 * np.exp(-((u - 0.45) / 0.12) ** 2))
    env = np.clip(1 - (2 * u - 1) ** 10, 0, 1) ** 0.5
    sole_h = 0.025
    hU = 0.04 + 0.045 * np.exp(-((u - 0.45) / 0.22) ** 2) + 0.03 * smoothstep(0.75, 0.95, u)
    hU *= env
    wU = w * env
    v = np.linspace(0, math.pi, nv + 1)
    Ug, Vg = np.meshgrid(np.arange(nu + 1), v, indexing="ij")
    X = x[Ug]
    Y = sole_h - 0.002 + hU[Ug] * np.sin(Vg)
    Z = wU[Ug] * np.cos(Vg) * 0.98
    P = np.stack([X, Y, Z], -1)
    uu_ = u[Ug]
    op = smoothstep(0.58, 0.68, uu_) * smoothstep(0.95, 0.86, uu_) * smoothstep(0.85, 0.45, np.abs(Vg - math.pi / 2))
    P[..., 1] = P[..., 1] + (sole_h + 0.012 - P[..., 1]) * op * 0.92
    P[..., 2] *= 1 - 0.15 * op
    P += Noise(rng, 2, 0.06)(P)[..., None] * 0.003 * np.sin(Vg)[..., None]
    uv = np.stack([X, Vg * 0.05], -1) / T(upper_mat)
    up = Mesh(P.reshape(-1, 3), None, uv.reshape(-1, 2), grid_idx(nu + 1, nv + 1))
    orient_outward(up, (0, 0.02, 0))
    col = np.ones((len(up.p), 4), np.float32)
    col[:, :3] = (1 - 0.8 * op.reshape(-1))[:, None]       # dark insole inside the opening
    up.c = col
    poly = np.r_[np.c_[x, w * np.sqrt(env) * 1.04], np.c_[x[::-1], -w[::-1] * np.sqrt(env[::-1]) * 1.04]]
    keep = np.linalg.norm(poly - np.roll(poly, 1, axis=0), axis=1) > 1e-4
    poly = poly[keep]
    sole = extrude_polygon(poly, 0.0, sole_h, 0.5)
    return [(up, upper_mat), (sole, "rubber_black")]


def shoes_pair(rng, size=None, material=None):
    """Pair of worn shoes (upper + lining + rubber sole); one may lie on its side."""
    L = rng.uniform(0.26, 0.3) if size is None else size
    mat = material or rng.choice(["cloth_clothes", "fabric_dark", "plastic_white"])
    a = _shoe(rng, L, mat)
    b = tf_parts(_shoe(rng, L, mat), scale(1, 1, -1))
    parts = tf_parts(a, compose(translate(0, 0, -0.07), rot_y(rng.normal(0, 0.2))))
    if rng.random() < 0.4:
        side = tf_parts(b, compose(translate(rng.uniform(0.05, 0.2), 0, 0.1), rot_y(rng.uniform(0, TAU)),
                                   rot_x(math.pi / 2 - 0.2)))
        parts += ground(side)
    else:
        parts += tf_parts(b, compose(translate(rng.uniform(-0.05, 0.08), 0, 0.08), rot_y(rng.normal(0, 0.3))))
    return parts


def weeds_tuft(rng, height=None, n_quads=None):
    """Tuft of weeds from crossed, slightly bent quads with random cells of the 2x2 weed atlas."""
    h = rng.uniform(0.2, 0.55) if height is None else height
    n = int(rng.integers(3, 6)) if n_quads is None else n_quads
    parts = []
    for k in range(n):
        w = h * rng.uniform(0.7, 1.2)
        hh = h * rng.uniform(0.75, 1.1)
        cell = (int(rng.integers(0, 2)), int(rng.integers(0, 2)))
        yaw = k * math.pi / n + rng.normal(0, 0.2)
        lean = rng.normal(0, 0.15)
        s = np.linspace(0, 1, 3)
        SU, SV = np.meshgrid(np.array([0.0, 1.0]), s)
        X = (SU - 0.5) * w * (1 + 0.25 * SV)
        Y = SV * hh - 0.01
        Z = (SV ** 2) * hh * (0.15 + lean)
        P = np.stack([X, Y, Z], -1)
        uv = atlas_uv(np.stack([SU, 1 - SV], -1) * 0.98 + 0.01, cell, 2)
        m = Mesh(P.reshape(-1, 3), None, uv.reshape(-1, 2), grid_idx(3, 2))
        m.transform(compose(translate(rng.normal(0, 0.03), 0, rng.normal(0, 0.03)), rot_y(yaw)))
        for layer in two_sided(m, 0.001):
            parts.append((layer, "foliage_weeds"))
    return parts


# ========================================================================================= catalog
CATALOG = {
    "mattress": mattress,
    "pillow": pillow,
    "blanket_crumpled": blanket_crumpled,
    "sleeping_bag": sleeping_bag,
    "clothes_pile": clothes_pile,
    "clothesline_items": clothesline_items,
    "cardboard_sheets": cardboard_sheets,
    "cardboard_box": cardboard_box,
    "pallet": pallet,
    "plastic_crate": plastic_crate,
    "wooden_chair": wooden_chair,
    "plastic_garden_chair": plastic_garden_chair,
    "office_chair_broken": office_chair_broken,
    "cable_spool_table": cable_spool_table,
    "shopping_cart": shopping_cart,
    "fire_barrel": fire_barrel,
    "trash_bag": trash_bag,
    "trash_bag_pile": trash_bag_pile,
    "can": can,
    "bottle": bottle,
    "plastic_bottle": plastic_bottle,
    "paper_litter_scatter": paper_litter_scatter,
    "candle_jar": candle_jar,
    "tire": tire,
    "rubble_pile": rubble_pile,
    "plaster_debris": plaster_debris,
    "hanging_cable": hanging_cable,
    "broken_light_fixture": broken_light_fixture,
    "radiator": radiator,
    "dome_tent": dome_tent,
    "backpack": backpack,
    "shoes_pair": shoes_pair,
    "weeds_tuft": weeds_tuft,
}

def _sanitize(m):
    n = m.n.astype(np.float64)
    ln = np.linalg.norm(n, axis=1)
    bad = ~np.isfinite(ln) | (ln < 1e-6)
    n[bad] = (0, 1, 0)
    ln[bad] = 1
    m.n = (n / ln[:, None]).astype(np.float32)
    m.p = m.p.astype(np.float32)
    m.uv = m.uv.astype(np.float32)
    m.i = m.i.astype(np.uint32)
    return m


def _finalized(fn):
    import functools

    @functools.wraps(fn)
    def wrapper(rng, *args, **params):
        out = []
        for m, mat in fn(rng, *args, **params):
            if m is not None and len(m.i):
                out.append((_sanitize(m), mat))
        return out
    return wrapper


for _k in list(CATALOG):
    CATALOG[_k] = _finalized(CATALOG[_k])
    globals()[_k] = CATALOG[_k]

MATERIAL_NAMES = sorted(set(TILE) | {"paper_litter", "foliage_weeds", "candle_flame", "glass_green",
                                     "glass_brown", "glass_clear", "plastic_white", "plastic_blue",
                                     "plastic_red", "rubber_black", "wax", "ash_char", "fabric_dark"})


# ====================================================================================== validation
def _edge_manifold_closed(m):
    tri = m.i.reshape(-1, 3)
    key = np.round(m.p.astype(np.float64), 5)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    t = inv[tri]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(cnt == 2))


def validate(parts, name="prop"):
    """Return a list of problem strings for a prop's parts (empty list = OK)."""
    probs = []
    for k, (m, mat) in enumerate(parts):
        tag = f"{name}[{k}:{mat}]"
        if mat not in MATERIAL_NAMES:
            probs.append(f"{tag}: unknown material")
        if not len(m.i):
            probs.append(f"{tag}: empty")
            continue
        for arr, nm in ((m.p, "pos"), (m.n, "normal"), (m.uv, "uv")):
            if not np.all(np.isfinite(arr)):
                probs.append(f"{tag}: non-finite {nm}")
        if m.i.max() >= len(m.p) or len(m.i) % 3:
            probs.append(f"{tag}: bad indices")
        if len(m.n) != len(m.p) or len(m.uv) != len(m.p):
            probs.append(f"{tag}: attribute length mismatch")
        ln = np.linalg.norm(m.n, axis=1)
        if np.any(np.abs(ln - 1) > 1e-3):
            probs.append(f"{tag}: {int(np.sum(np.abs(ln - 1) > 1e-3))} non-unit normals")
        tri = m.i.reshape(-1, 3)
        a, b, c = m.p[tri[:, 0]], m.p[tri[:, 1]], m.p[tri[:, 2]]
        fn = np.cross(b - a, c - a)
        area = np.linalg.norm(fn, axis=1)
        ok = area > 1e-12
        agree = np.einsum("ij,ij->i", fn[ok], m.n[tri[ok]].sum(axis=1)) > 0
        if ok.sum() and agree.mean() < 0.97:
            probs.append(f"{tag}: winding/normal disagreement {1 - agree.mean():.1%}")
        if _edge_manifold_closed(m):
            vol = np.einsum("ij,ij->i", a.astype(float), np.cross(b, c).astype(float)).sum() / 6
            if vol < 0:
                probs.append(f"{tag}: closed mesh is inside-out (volume {vol:.4g})")
    return probs
