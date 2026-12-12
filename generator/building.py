"""Architecture of the derelict building: walls with openings, floor, ceiling, columns, windows.

Layout (metres, +X east, +Z south, +Y up). The sun is low in the west-south-west, so light rakes in
through the broken west window band and the south windows.

    z=-8  +------------------------------+--------+--------+
          |  HALL (x -15..5)             | ROOM B | ROOM D |   north rooms (toilet, dark den)
          |   columns at x=-11,-5,1      +--door--+--door--+
          |           z=-3, 3            | corridor z -1.2..1.2 -> east window
    west  |  broken window band          +--door--+--door--+
   (sun)  |  + breach                    | ROOM A | ROOM C |   south rooms (sunny squat, rubble)
    z=8   +------------------------------+--------+--------+
         x=-15                          x=5      x=10     x=15

All geometry is written into a gltfkit.Scene; walls are also returned as `WallInfo` records so the
assembler can put graffiti and stains on their faces.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import gltfkit as gk

H = 4.2            # floor to ceiling
SLAB = 0.35        # roof slab thickness
EXT_T = 0.32       # exterior wall thickness
INT_T = 0.14       # partition thickness
X0, X1, Z0, Z1 = -15.0, 15.0, -8.0, 8.0
PLASTER_TILE = 4.0


@dataclass
class Opening:
    u0: float
    u1: float
    y0: float
    y1: float
    kind: str = "window"     # window | door | breach | hole


@dataclass
class WallInfo:
    """One wall face that may carry decals: a(u=0) -> b along the face, `normal` points into the room."""
    name: str
    a: np.ndarray
    b: np.ndarray
    normal: np.ndarray
    y0: float
    y1: float
    openings: list
    exterior: bool = False

    @property
    def length(self):
        return float(np.linalg.norm(self.b - self.a))

    def point(self, u, y, off=0.0):
        d = (self.b - self.a) / self.length
        return np.array([self.a[0] + d[0] * u + self.normal[0] * off, y,
                         self.a[1] + d[1] * u + self.normal[2] * off])

    def free(self, u0, u1, y0, y1, margin=0.08):
        """True when [u0,u1]x[y0,y1] avoids every opening and the wall ends."""
        if u0 < margin or u1 > self.length - margin or y0 < self.y0 or y1 > self.y1:
            return False
        for o in self.openings:
            if u1 > o.u0 - margin and u0 < o.u1 + margin and y1 > o.y0 - margin and y0 < o.y1 + margin:
                return False
        return True


def oriented_quad(p0, du, dv, normal, uv0=(0, 0), uv_du=(1, 0), uv_dv=(0, 1)):
    """Quad with corners p0, p0+du, p0+du+dv, p0+dv; winding fixed so it faces `normal`."""
    p0, du, dv = map(np.asarray, (p0, du, dv))
    P = [p0, p0 + du, p0 + du + dv, p0 + dv]
    uv0, uv_du, uv_dv = map(np.asarray, (uv0, uv_du, uv_dv))
    UV = [uv0, uv0 + uv_du, uv0 + uv_du + uv_dv, uv0 + uv_dv]
    n = np.asarray(normal, float)
    m = gk.Mesh(P, [n] * 4, UV, [0, 1, 2, 0, 2, 3])
    if np.dot(np.cross(du, dv), n) < 0:
        m.i = np.array([0, 2, 1, 0, 3, 2], np.uint32)
    return m


def cells(L, y0, y1, openings):
    """Rectangles covering [0,L]x[y0,y1] minus the openings."""
    us = sorted({0.0, L, *[o.u0 for o in openings], *[o.u1 for o in openings]})
    ys = sorted({y0, y1, *[o.y0 for o in openings], *[o.y1 for o in openings]})
    us = [u for u in us if 0 <= u <= L]
    ys = [y for y in ys if y0 <= y <= y1]
    out = []
    for i in range(len(us) - 1):
        for j in range(len(ys) - 1):
            cu, cy = (us[i] + us[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if any(o.u0 < cu < o.u1 and o.y0 < cy < o.y1 for o in openings):
                continue
            out.append((us[i], us[i + 1], ys[j], ys[j + 1]))
    return out


def wall(scene, name, a, b, inward, thick, openings, inner_mat, outer_mat, reveal_mat="concrete_raw",
         y0=0.0, y1=H, u_offset=0.0, outer_is_plaster=False, walls_out=None, exterior=False):
    """Wall whose inner face runs a->b (XZ), thickness extends away from `inward` (unit XZ normal)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    d2 = (b - a) / L
    n2 = np.asarray(inward, float)
    d = np.array([d2[0], 0, d2[1]])
    n = np.array([n2[0], 0, n2[1]])
    base = np.array([a[0], 0, a[1]])
    meshes_in, meshes_out, reveals = [], [], []
    for (u0, u1, v0, v1) in cells(L, y0, y1, openings):
        p = base + d * u0 + np.array([0, v0, 0])
        du, dv = d * (u1 - u0), np.array([0, v1 - v0, 0])
        # inner face (plaster: U along the wall, V = 0 at the ceiling, 1 at the floor)
        meshes_in.append(oriented_quad(p, du, dv, n,
                                       uv0=((u0 + u_offset) / PLASTER_TILE, (H - v0) / H),
                                       uv_du=((u1 - u0) / PLASTER_TILE, 0), uv_dv=(0, -(v1 - v0) / H)))
        q = p - n * thick
        if outer_is_plaster:
            meshes_out.append(oriented_quad(q, du, dv, -n,
                                            uv0=((L - u0 + u_offset + 1.3) / PLASTER_TILE, (H - v0) / H),
                                            uv_du=(-(u1 - u0) / PLASTER_TILE, 0), uv_dv=(0, -(v1 - v0) / H)))
        else:
            meshes_out.append(oriented_quad(q, du, dv, -n, uv0=(u0 / 2, -v0 / 2),
                                            uv_du=((u1 - u0) / 2, 0), uv_dv=(0, -(v1 - v0) / 2)))
    # opening reveals across the thickness
    for o in openings:
        t = -n * thick
        hgt = np.array([0, o.y1 - o.y0, 0])
        for u, face in ((o.u0, d), (o.u1, -d)):
            p = base + d * u + np.array([0, o.y0, 0])
            reveals.append(oriented_quad(p, t, hgt, face, uv0=(u / 2, -o.y0 / 2), uv_du=(thick / 2, 0),
                                         uv_dv=(0, -(o.y1 - o.y0) / 2)))
        w = d * (o.u1 - o.u0)
        if o.y0 > y0 + 1e-3:
            p = base + d * o.u0 + np.array([0, o.y0, 0])
            reveals.append(oriented_quad(p, w, t, np.array([0, 1, 0]), uv_du=((o.u1 - o.u0) / 2, 0),
                                         uv_dv=(0, thick / 2)))
        if o.y1 < y1 - 1e-3:
            p = base + d * o.u0 + np.array([0, o.y1, 0])
            reveals.append(oriented_quad(p, w, t, np.array([0, -1, 0]), uv_du=((o.u1 - o.u0) / 2, 0),
                                         uv_dv=(0, thick / 2)))
    # end caps
    for u, face in ((0.0, -d), (L, d)):
        p = base + d * u + np.array([0, y0, 0])
        reveals.append(oriented_quad(p, -n * thick, np.array([0, y1 - y0, 0]), face,
                                     uv_du=(thick / 2, 0), uv_dv=(0, -(y1 - y0) / 2)))
    scene.add(gk.merge(meshes_in), inner_mat)
    scene.add(gk.merge(meshes_out), outer_mat)
    scene.add(gk.merge(reveals), reveal_mat if not any(o.kind == "breach" for o in openings) else reveal_mat)
    if walls_out is not None:
        walls_out.append(WallInfo(name, a, b, n, y0, y1, list(openings), exterior))
        if outer_is_plaster:  # the other side is a room face too
            walls_out.append(WallInfo(name + "_back", b - n2 * thick, a - n2 * thick, -n, y0, y1,
                                      [Opening(L - o.u1, L - o.u0, o.y0, o.y1, o.kind) for o in openings],
                                      exterior))
    return L


# ----------------------------------------------------------------------------------- slabs & columns
def slab_with_holes(x0, x1, z0, z1, y, facing, holes, mat, tile):
    """Horizontal surface at height y over [x0,x1]x[z0,z1] minus rectangular holes (x0,x1,z0,z1)."""
    ops = [Opening(h[0] - x0, h[1] - x0, h[2], h[3]) for h in holes]
    out = []
    for (u0, u1, v0, v1) in cells(x1 - x0, z0, z1, ops):
        p = np.array([x0 + u0, y, v0])
        out.append(oriented_quad(p, np.array([u1 - u0, 0, 0]), np.array([0, 0, v1 - v0]),
                                 np.array([0, facing, 0]), uv0=((x0 + u0) / tile, v0 / tile),
                                 uv_du=((u1 - u0) / tile, 0), uv_dv=(0, (v1 - v0) / tile)))
    return gk.merge(out)


def chamfer_box(sx, sy, sz, c=0.02, center=(0, 0, 0), uv_scale=1.0):
    """Box with bevelled vertical and horizontal edges (convex hull of three inset boxes)."""
    parts = [gk.box(sx, sy - 2 * c, sz - 2 * c, center, uv_scale),
             gk.box(sx - 2 * c, sy, sz - 2 * c, center, uv_scale),
             gk.box(sx - 2 * c, sy - 2 * c, sz, center, uv_scale)]
    return gk.merge(parts)


def frustum(bottom, top, h, y0, center_xz):
    """Square frustum (capital flare) from size `bottom` at y0 to size `top` at y0+h."""
    cx, cz = center_xz
    b, t = bottom / 2, top / 2
    P, UV, I = [], [], []
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for k in range(4):
        sa, sb = corners[k], corners[(k + 1) % 4]
        base = len(P)
        P += [(cx + sa[0] * b, y0, cz + sa[1] * b), (cx + sb[0] * b, y0, cz + sb[1] * b),
              (cx + sb[0] * t, y0 + h, cz + sb[1] * t), (cx + sa[0] * t, y0 + h, cz + sa[1] * t)]
        UV += [(0, 0), (bottom / 2, 0), (top / 2, -h / 2), (0, -h / 2)]
        I += [base, base + 2, base + 1, base, base + 3, base + 2]
    m = gk.Mesh(P, None, UV, I)
    # orient outward
    tri = m.i.reshape(-1, 3)
    a, bb, c = m.p[tri[:, 0]], m.p[tri[:, 1]], m.p[tri[:, 2]]
    fn = np.cross(bb - a, c - a)
    cen = (a + bb + c) / 3 - np.array([cx, 0, cz])
    cen[:, 1] = 0
    bad = np.einsum("ij,ij->i", fn, cen) < 0
    tri[bad] = tri[bad][:, [0, 2, 1]]
    m.i = tri.reshape(-1).astype(np.uint32)
    return m.unweld_by_face()


def column(x, z):
    shaft = chamfer_box(0.46, H - 0.65, 0.46, 0.025, (x, (H - 0.65) / 2, z), uv_scale=2.0)
    cap = frustum(0.46, 1.25, 0.5, H - 0.65, (x, z))
    drop = chamfer_box(1.7, 0.15, 1.7, 0.02, (x, H - 0.075, z), uv_scale=2.0)
    return gk.merge([shaft.box_uv(2.0), cap, drop.box_uv(2.0)])


# ------------------------------------------------------------------------------------------- windows
def steel_window(scene, rng, origin, d, n, width, height, cols, rows, broken=0.7, glass="glass_dirty",
                 frame="steel_rusty", depth_off=0.1):
    """Industrial steel-frame window in an opening: origin = bottom-left corner on the inner face.
    d = along-wall unit vector, n = into-room unit vector. Returns pane rectangles that are open."""
    origin, d, n = (np.asarray(v, float) for v in (origin, d, n))
    up = np.array([0, 1, 0])
    c = origin - n * depth_off
    fr = 0.055
    bars = []

    def bar(p0, p1, w=fr, t=0.05):
        mid = (p0 + p1) / 2
        L = np.linalg.norm(p1 - p0)
        horizontal = abs((p1 - p0)[1]) < 1e-6
        sx = L if horizontal else w
        sy = w if horizontal else L
        m = gk.box(sx, sy, t)
        ang = math.atan2(-d[2], d[0])
        m.transform(gk.compose(gk.translate(*mid), gk.rot_y(ang)))
        return m.box_uv(1.0)

    for k in range(cols + 1):
        u = width * k / cols
        bars.append(bar(c + d * u, c + d * u + up * height, w=fr if 0 < k < cols else fr * 1.6))
    for j in range(rows + 1):
        y = height * j / rows
        bars.append(bar(c + up * y, c + up * y + d * width, w=fr if 0 < j < rows else fr * 1.6))
    scene.add(gk.merge(bars), frame)
    panes, shards = [], []
    open_panes = []
    pw, ph = width / cols, height / rows
    for k in range(cols):
        for j in range(rows):
            p0 = c + d * (k * pw) + up * (j * ph)
            r = rng.random()
            if r < broken:   # missing pane, maybe a jagged shard left in a corner
                open_panes.append((k, j))
                if rng.random() < 0.45:
                    corner = rng.integers(4)
                    cu = [0, pw, pw, 0][corner]; cv = [0, 0, ph, ph][corner]
                    su = (1 if cu == 0 else -1) * pw * rng.uniform(0.25, 0.8)
                    sv = (1 if cv == 0 else -1) * ph * rng.uniform(0.25, 0.8)
                    a = p0 + d * cu + up * cv
                    tri = gk.Mesh([a, a + d * su, a + up * sv], [n] * 3,
                                  [(0, 0), (su, 0), (0, sv)], [0, 1, 2])
                    shards.append(tri)
            else:
                q = oriented_quad(p0 + d * 0.01 + up * 0.01, d * (pw - 0.02), up * (ph - 0.02), n,
                                  uv0=(rng.random(), rng.random()), uv_du=(pw, 0), uv_dv=(0, ph))
                panes.append(q)
    glass_mesh = gk.merge(panes + shards)
    if glass_mesh is not None:
        scene.add(glass_mesh, glass)
    return open_panes


def boarded_window(scene, rng, origin, d, n, width, height, gap_chance=0.5):
    """Horizontal planks nailed over an opening from the inside, with light gaps between them."""
    origin, d, n = (np.asarray(v, float) for v in (origin, d, n))
    up = np.array([0, 1, 0])
    y = -0.05
    planks = []
    while y < height + 0.05:
        h = rng.uniform(0.14, 0.24)
        if rng.random() < 0.18:     # missing plank: a wide slot
            y += h + rng.uniform(0.02, 0.08)
            continue
        over = rng.uniform(0.08, 0.2)
        L = width + 2 * over
        m = chamfer_box(L, h, 0.022, 0.004, uv_scale=1.2)
        ang = math.atan2(-d[2], d[0])
        tilt = rng.normal(0, 0.03)
        mid = origin + d * (width / 2 + rng.normal(0, 0.03)) + up * (y + h / 2) + n * 0.02
        m.transform(gk.compose(gk.translate(*mid), gk.rot_y(ang), gk.rot_z(tilt)))
        m.box_uv(1.2, (rng.random(), rng.random()))
        planks.append(m)
        y += h + (rng.uniform(0.015, 0.06) if rng.random() < gap_chance else 0.003)
    scene.add(gk.merge(planks), "wood_plank")


# ------------------------------------------------------------------------------------------ building
@dataclass
class Building:
    walls: list = field(default_factory=list)
    breach: tuple = None
    ceiling_holes: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    rooms: dict = field(default_factory=dict)
    openings_light: list = field(default_factory=list)


def build(scene: gk.Scene, rng) -> Building:
    B = Building()
    W = B.walls
    # ---------------------------------------------------------------- exterior walls
    # West wall: inner face x=-15 running north->south (z -8 -> 8), room is +x.
    west_ops = []
    u = 0.7
    bays = [(0.7, 2.9), (3.6, 5.8), (6.5, 8.7), (9.4, 11.6)]    # four window bays (u along z from -8)
    for (u0, u1) in bays:
        west_ops.append(Opening(u0, u1, 1.0, 3.55, "window"))
    breach = Opening(12.3, 14.9, 0.0, 2.9, "breach")              # collapsed section near the south end
    west_ops.append(breach)
    wall(scene, "west", (X0, Z0), (X0, Z1), (1, 0), EXT_T, west_ops, "plaster_wall", "concrete_raw",
         walls_out=W, exterior=True)
    B.breach = (X0, Z0 + breach.u0, Z0 + breach.u1, breach.y1)
    # South wall: inner face z=8 running west->east, room is -z.
    south_ops = [Opening(3.0, 5.2, 1.0, 3.4), Opening(8.0, 10.2, 1.0, 3.4), Opening(13.0, 15.2, 1.0, 3.4),
                 Opening(21.0, 22.8, 1.1, 3.0), Opening(26.3, 28.1, 1.1, 3.0)]
    wall(scene, "south", (X0, Z1), (X1, Z1), (0, -1), EXT_T, south_ops, "plaster_wall", "concrete_raw",
         walls_out=W, exterior=True)
    # North wall: inner face z=-8 running east->west (so u runs from x=15 to -15), room is +z.
    north_ops = [Opening(18.0, 20.2, 1.0, 3.4), Opening(23.0, 25.2, 1.0, 3.4), Opening(28.0, 29.0, 2.3, 3.2),
                 Opening(5.6, 6.4, 2.6, 3.3)]
    wall(scene, "north", (X1, Z0), (X0, Z0), (0, 1), EXT_T, north_ops, "plaster_wall", "concrete_raw",
         walls_out=W, exterior=True)
    # East wall: inner face x=15 running south->north, room is -x. Corridor end window.
    east_ops = [Opening(7.0, 9.0, 1.0, 3.2)]
    wall(scene, "east", (X1, Z1), (X1, Z0), (-1, 0), EXT_T, east_ops, "plaster_wall", "concrete_raw",
         walls_out=W, exterior=True)

    # ---------------------------------------------------------------- partitions
    # Hall / east wing wall at x=5: corridor arch z -1.2..1.2 plus a broken door into room A.
    wall(scene, "x5", (5.0, Z1), (5.0, Z0), (-1, 0), INT_T,
         [Opening(6.8, 9.2, 0.0, 2.7, "door"), Opening(1.6, 2.6, 0.0, 2.15, "door")],
         "plaster_wall", "plaster_wall", outer_is_plaster=True, walls_out=W, u_offset=1.1)
    # Corridor walls (south side z=1.2 faces the corridor, north side z=-1.2).
    wall(scene, "corr_s", (5.0 + INT_T, 1.2), (X1, 1.2), (0, -1), INT_T,
         [Opening(1.4, 2.4, 0.0, 2.15, "door"), Opening(6.2, 7.2, 0.0, 2.15, "door")],
         "plaster_wall", "plaster_wall", outer_is_plaster=True, walls_out=W, u_offset=2.3)
    wall(scene, "corr_n", (X1, -1.2), (5.0 + INT_T, -1.2), (0, 1), INT_T,
         [Opening(1.2, 2.2, 0.0, 2.15, "door"), Opening(6.0, 7.0, 0.0, 2.15, "door")],
         "plaster_wall", "plaster_wall", outer_is_plaster=True, walls_out=W, u_offset=0.4)
    # Room dividers at x=10 (south part has a sledgehammered hole between rooms A and C).
    wall(scene, "x10s", (10.0, 1.2 + INT_T), (10.0, Z1), (-1, 0), INT_T,
         [Opening(3.1, 4.3, 0.35, 1.75, "hole")], "plaster_wall", "plaster_wall",
         reveal_mat="brick_exposed", outer_is_plaster=True, walls_out=W, u_offset=3.0)
    wall(scene, "x10n", (10.0, Z0), (10.0, -1.2 - INT_T), (-1, 0), INT_T, [], "plaster_wall", "plaster_wall",
         outer_is_plaster=True, walls_out=W, u_offset=0.7)

    # ---------------------------------------------------------------- floor, ceiling, roof
    holes = [(-9.4, -7.6, 0.6, 2.4), (11.2, 12.4, 3.5, 4.6)]
    B.ceiling_holes = holes
    floor = gk.grid(X1 - X0, Z1 - Z0, 30, 16, uv_scale=4.0)
    floor.p[:, 0] += (X0 + X1) / 2
    floor.box_uv(4.0) if False else None
    scene.add(floor, "concrete_floor")
    scene.add(slab_with_holes(X0, X1, Z0, Z1, H, -1, holes, "concrete_raw", 2.0), "concrete_raw")
    roof = slab_with_holes(X0 - EXT_T, X1 + EXT_T, Z0 - EXT_T, Z1 + EXT_T, H + SLAB, 1,
                           [(h[0] - 0.4, h[1] + 0.5, h[2] - 0.3, h[3] + 0.4) for h in holes], "concrete_raw", 2.0)
    scene.add(roof, "concrete_raw")
    # hole rims through the slab (broken concrete edges)
    rims = []
    for (hx0, hx1, hz0, hz1) in holes:
        for (p, du, nrm) in (((hx0, H, hz0), (hx1 - hx0, 0, 0), (0, 0, 1)), ((hx0, H, hz1), (hx1 - hx0, 0, 0), (0, 0, -1)),
                             ((hx0, H, hz0), (0, 0, hz1 - hz0), (1, 0, 0)), ((hx1, H, hz0), (0, 0, hz1 - hz0), (-1, 0, 0))):
            rims.append(oriented_quad(np.array(p), np.array(du), np.array([0, SLAB, 0]), np.array(nrm),
                                      uv_du=(np.linalg.norm(du) / 2, 0), uv_dv=(0, SLAB / 2)))
        # the roof hole is larger than the ceiling hole: a stepped, broken edge
        bigger = (hx0 - 0.4, hx1 + 0.5, hz0 - 0.3, hz1 + 0.4)
        ring = slab_with_holes(bigger[0], bigger[1], bigger[2], bigger[3], H + 0.18, 1,
                               [(hx0, hx1, hz0, hz1)], "concrete_raw", 2.0)
        rims.append(ring)
        bx0, bx1, bz0, bz1 = bigger
        for (p, du, nrm) in (((bx0, H + 0.18, bz0), (bx1 - bx0, 0, 0), (0, 0, 1)), ((bx0, H + 0.18, bz1), (bx1 - bx0, 0, 0), (0, 0, -1)),
                             ((bx0, H + 0.18, bz0), (0, 0, bz1 - bz0), (1, 0, 0)), ((bx1, H + 0.18, bz0), (0, 0, bz1 - bz0), (-1, 0, 0))):
            rims.append(oriented_quad(np.array(p), np.array(du), np.array([0, SLAB - 0.18, 0]), np.array(nrm),
                                      uv_du=(np.linalg.norm(du) / 2, 0), uv_dv=(0, (SLAB - 0.18) / 2)))
    scene.add(gk.merge(rims), "concrete_raw")
    # slab edge band outside and a low parapet
    edge = []
    for (p, du, nrm) in (((X0 - EXT_T, H, Z1 + EXT_T), (X1 - X0 + 2 * EXT_T, 0, 0), (0, 0, 1)),
                         ((X0 - EXT_T, H, Z0 - EXT_T), (X1 - X0 + 2 * EXT_T, 0, 0), (0, 0, -1)),
                         ((X0 - EXT_T, H, Z0 - EXT_T), (0, 0, Z1 - Z0 + 2 * EXT_T), (-1, 0, 0)),
                         ((X1 + EXT_T, H, Z0 - EXT_T), (0, 0, Z1 - Z0 + 2 * EXT_T), (1, 0, 0))):
        edge.append(oriented_quad(np.array(p), np.array(du), np.array([0, SLAB, 0]), np.array(nrm),
                                  uv_du=(np.linalg.norm(du) / 2, 0), uv_dv=(0, SLAB / 2)))
    scene.add(gk.merge(edge), "concrete_raw")
    para = []
    for (c, s) in (((0, H + SLAB + 0.45, Z1 + EXT_T - 0.1), (X1 - X0 + 2 * EXT_T, 0.9, 0.2)),
                   ((0, H + SLAB + 0.45, Z0 - EXT_T + 0.1), (X1 - X0 + 2 * EXT_T, 0.9, 0.2)),
                   ((X0 - EXT_T + 0.1, H + SLAB + 0.45, 0), (0.2, 0.9, Z1 - Z0 + 2 * EXT_T)),
                   ((X1 + EXT_T - 0.1, H + SLAB + 0.45, 0), (0.2, 0.9, Z1 - Z0 + 2 * EXT_T))):
        para.append(gk.box(s[0], s[1], s[2], c).box_uv(2.0))
    scene.add(gk.merge(para), "concrete_raw")
    # plinth: floor slab edge visible outside
    plinth = []
    for (p, du, nrm) in (((X0 - EXT_T, -0.25, Z1 + EXT_T), (X1 - X0 + 2 * EXT_T, 0, 0), (0, 0, 1)),
                         ((X0 - EXT_T, -0.25, Z0 - EXT_T), (X1 - X0 + 2 * EXT_T, 0, 0), (0, 0, -1)),
                         ((X0 - EXT_T, -0.25, Z0 - EXT_T), (0, 0, Z1 - Z0 + 2 * EXT_T), (-1, 0, 0)),
                         ((X1 + EXT_T, -0.25, Z0 - EXT_T), (0, 0, Z1 - Z0 + 2 * EXT_T), (1, 0, 0))):
        plinth.append(oriented_quad(np.array(p), np.array(du), np.array([0, 0.25, 0]), np.array(nrm),
                                    uv_du=(np.linalg.norm(du) / 2, 0), uv_dv=(0, 0.125)))
    scene.add(gk.merge(plinth), "concrete_raw")

    # ---------------------------------------------------------------- columns
    cols = []
    for x in (-11.0, -5.0, 0.5):
        for z in (-3.2, 3.2):
            if (x, z) == (-11.0, 3.2):
                continue   # this one fell: its stump and debris are placed by the assembler
            cols.append(column(x, z))
            B.columns.append((x, z))
    # a downstand beam along the column lines
    for z in (-3.2, 3.2):
        cols.append(gk.box(X1 - X0 - 10, 0.4, 0.42, ((X0 + 5) / 2 + 0.0 - 2.5 + 0.0, H - 0.2, z)).box_uv(2.0))
    scene.add(gk.merge(cols), "concrete_raw")
    stump = chamfer_box(0.46, 0.7, 0.46, 0.03, (-11.0, 0.35, 3.2)).box_uv(2.0)
    scene.add(stump, "concrete_raw")
    cap_hang = gk.merge([frustum(0.46, 1.25, 0.5, H - 0.65, (-11.0, 3.2)),
                         chamfer_box(1.7, 0.15, 1.7, 0.02, (-11.0, H - 0.075, 3.2)).box_uv(2.0)])
    scene.add(cap_hang, "concrete_raw")

    # ---------------------------------------------------------------- windows
    for k, (u0, u1) in enumerate(bays):
        z0 = Z0 + u0
        steel_window(scene, rng, (X0, 1.0, z0), (0, 0, 1), (1, 0, 0), u1 - u0, 2.55, 4, 5,
                     broken=[0.75, 0.55, 0.85, 0.65][k])
        B.openings_light.append(("west", z0, Z0 + u1))
    # south hall windows: one steel, two boarded with gaps
    steel_window(scene, rng, (X0 + 3.0, 1.0, Z1), (1, 0, 0), (0, 0, -1), 2.2, 2.4, 4, 4, broken=0.6)
    boarded_window(scene, rng, np.array([X0 + 8.0, 1.0, Z1]), np.array([1, 0, 0]), np.array([0, 0, -1]), 2.2, 2.4, 0.7)
    steel_window(scene, rng, (X0 + 13.0, 1.0, Z1), (1, 0, 0), (0, 0, -1), 2.2, 2.4, 4, 4, broken=0.85)
    # room A: steel window mostly gone (the sunny squat bedroom); room C boarded with gaps
    steel_window(scene, rng, (X0 + 21.0, 1.1, Z1), (1, 0, 0), (0, 0, -1), 1.8, 1.9, 3, 3, broken=0.7)
    boarded_window(scene, rng, np.array([X0 + 26.3, 1.1, Z1]), np.array([1, 0, 0]), np.array([0, 0, -1]), 1.8, 1.9, 0.8)
    # north windows (no direct sun): dirty, partly broken
    for (u0, u1, y0, y1) in ((18.0, 20.2, 1.0, 3.4), (23.0, 25.2, 1.0, 3.4)):
        x0 = X1 - u0
        steel_window(scene, rng, (x0, y0, Z0), (-1, 0, 0), (0, 0, 1), u1 - u0, y1 - y0, 4, 4, broken=0.4)
    steel_window(scene, rng, (X1 - 28.0, 2.3, Z0), (-1, 0, 0), (0, 0, 1), 1.0, 0.9, 2, 2, broken=0.3)
    # room D's window was bricked up: a brick infill flush inside the opening
    brick = oriented_quad(np.array([X1 - 5.6, 2.6, Z0 - 0.12]), np.array([-0.8, 0, 0]), np.array([0, 0.7, 0]),
                          np.array([0, 0, 1]), uv_du=(0.4, 0), uv_dv=(0, -0.35))
    scene.add(brick, "brick_exposed")
    # room B (toilet) high window above is opening (5.6..6.4) -> same bricked treatment already
    # corridor end window (east)
    steel_window(scene, rng, (X1, 1.0, Z1 - 7.0), (0, 0, -1), (-1, 0, 0), 2.0, 2.2, 3, 4, broken=0.5)

    B.rooms = {
        "hall": (X0, 5.0, Z0, Z1),
        "A": (5.0, 10.0, 1.2, Z1),
        "C": (10.0, X1, 1.2, Z1),
        "B": (5.0, 10.0, Z0, -1.2),
        "D": (10.0, X1, Z0, -1.2),
        "corridor": (5.0, X1, -1.2, 1.2),
    }
    return B


def exterior(scene: gk.Scene, rng):
    """Ground around the building and a few distant masses so the windows frame something."""
    def ground_h(X, Z):
        r = np.sqrt(X ** 2 + Z ** 2)
        bumps = 0.06 * np.sin(X * 0.37) * np.cos(Z * 0.29) + 0.04 * np.sin(X * 1.3 + Z * 0.7)
        far = np.clip((r - 30) / 90, 0, 1) ** 2 * 6.0 * (0.5 + 0.5 * np.sin(np.arctan2(Z, X) * 3 + 1))
        return -0.04 + bumps * np.clip((r - 20) / 10, 0, 1) + far
    g = gk.grid(320, 320, 96, 96, ground_h, uv_scale=4.0)
    # cut the part under the building down slightly so it never pokes through the floor
    inside = (np.abs(g.p[:, 0]) < 15.4) & (np.abs(g.p[:, 2]) < 8.4)
    g.p[inside, 1] = -0.08
    g.recompute_normals()
    scene.add(g, "ground_dirt")
    # distant neighbours (north and east; the west stays open so the sun reaches the windows)
    masses = []
    for (cx, cz, sx, sy, sz) in ((-6, -42, 26, 14, 14), (30, -36, 18, 22, 16), (52, 4, 14, 11, 30),
                                 (24, 40, 30, 9, 12), (-60, -70, 30, 26, 18), (80, -50, 24, 34, 24)):
        masses.append(gk.box(sx, sy, sz, (cx, sy / 2 - 0.1, cz)).box_uv(2.0))
    scene.add(gk.merge(masses), "concrete_raw")
    # a broken perimeter wall along the west lot edge (low, so it never blocks the sun)
    lot = []
    for k in range(14):
        if rng.random() < 0.25:
            continue
        z = -22 + k * 3.2
        h = rng.uniform(0.6, 1.4)
        lot.append(gk.box(0.25, h, 3.1, (-34, h / 2 - 0.05, z)).box_uv(2.0))
    scene.add(gk.merge(lot), "brick_exposed")
