"""Assemble the derelict squat: architecture, props, decals, lights and the AIVERSE renderbench recipe.

    python3 generator/build_scene.py            # writes content/derelict*.gltf/.bin and content/scene.json
    python3 generator/build_scene.py --textures # also (re)generates the textures first
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gltfkit as gk            # noqa: E402
import building as bd           # noqa: E402

CONTENT = ROOT / "content"

# ----------------------------------------------------------------------------------------------- lighting
# Golden hour: the sun sits ~9.5 degrees above the west-south-west horizon.
SUN_ELEV = math.radians(9.5)
SUN_COLOR = [1.0, 0.58, 0.29]


# ---------------------------------------------------------------------------------------------- materials
def flat(name, color, rough=0.8, metal=0.0, alpha="OPAQUE", double=False, emissive=(0, 0, 0), strength=1.0):
    return gk.Material(name, color=color, roughness=rough, metallic=metal, alpha=alpha,
                       double_sided=double, emissive=emissive, emissive_strength=strength)


def load_materials():
    mats = {}
    try:
        import materials as mm
        mats.update(mm.materials())
        tiles = getattr(mm, "TILE_METRES", {})
    except Exception as e:   # textures not generated yet: placeholders keep the pipeline running
        print("materials.py unavailable, using flat placeholders:", e)
        tiles = {}
        for n, c in {"concrete_raw": (0.42, 0.4, 0.37, 1), "concrete_floor": (0.35, 0.33, 0.3, 1),
                     "plaster_wall": (0.62, 0.62, 0.52, 1), "brick_exposed": (0.45, 0.25, 0.18, 1),
                     "tiles_wall": (0.7, 0.7, 0.66, 1), "steel_rusty": (0.3, 0.2, 0.14, 1),
                     "wood_plank": (0.4, 0.33, 0.25, 1), "plywood": (0.5, 0.42, 0.3, 1),
                     "ground_dirt": (0.36, 0.31, 0.24, 1), "mattress_fabric": (0.6, 0.62, 0.66, 1),
                     "blanket_wool": (0.35, 0.33, 0.3, 1), "sleeping_bag": (0.5, 0.12, 0.1, 1),
                     "cardboard": (0.55, 0.42, 0.28, 1), "trash_bag": (0.03, 0.03, 0.03, 1),
                     "metal_can": (0.6, 0.6, 0.62, 1), "cloth_clothes": (0.25, 0.3, 0.4, 1),
                     "paper_litter": (0.75, 0.72, 0.65, 1), "foliage_weeds": (0.35, 0.4, 0.18, 1)}.items():
            mats[n] = flat(n, c)
        mats["glass_dirty"] = flat("glass_dirty", (0.6, 0.65, 0.62, 0.3), 0.1, alpha="BLEND", double=True)
        mats["graffiti_atlas"] = flat("graffiti_atlas", (0.8, 0.2, 0.5, 0.8), 0.5, alpha="BLEND")
        mats["stain_decals"] = flat("stain_decals", (0.1, 0.08, 0.05, 0.4), 0.8, alpha="BLEND")
        mats["candle_flame"] = flat("candle_flame", (1, 0.7, 0.3, 1), emissive=(1, 0.62, 0.28), strength=6, alpha="BLEND", double=True)
    # untextured extras used by props
    for m in (flat("glass_green", (0.08, 0.28, 0.1, 0.55), 0.06, alpha="BLEND", double=True),
              flat("glass_brown", (0.25, 0.11, 0.03, 0.6), 0.06, alpha="BLEND", double=True),
              flat("glass_clear", (0.75, 0.78, 0.76, 0.25), 0.04, alpha="BLEND", double=True),
              flat("plastic_white", (0.78, 0.77, 0.73, 1), 0.45), flat("plastic_blue", (0.12, 0.25, 0.55, 1), 0.4),
              flat("plastic_red", (0.6, 0.08, 0.06, 1), 0.45), flat("rubber_black", (0.035, 0.035, 0.035, 1), 0.85),
              flat("wax", (0.85, 0.8, 0.68, 1), 0.5), flat("ash_char", (0.03, 0.028, 0.026, 1), 0.95),
              flat("fabric_dark", (0.09, 0.085, 0.08, 1), 0.95),
              flat("ember", (0.05, 0.02, 0.01, 1), 0.9, emissive=(1.0, 0.33, 0.08), strength=3.0)):
        mats.setdefault(m.name, m)
    # wet / damp variants of the floor for puddles (SSR reflects the low sun in them)
    if "concrete_floor" in mats:
        base = mats["concrete_floor"]
        mats["concrete_wet"] = gk.Material("concrete_wet", base.albedo, base.normal, base.orm,
                                           color=(0.42, 0.42, 0.43, 1), roughness=0.07, normal_scale=0.15)
        mats["concrete_damp"] = gk.Material("concrete_damp", base.albedo, base.normal, base.orm,
                                            color=(0.62, 0.61, 0.6, 1), roughness=0.55, normal_scale=0.6)
    return mats, tiles


# --------------------------------------------------------------------------------------------- decals
def cell_uv(index, grid=4):
    cx, cy = index % grid, index // grid
    return (cx / grid, cy / grid), (1 / grid, 1 / grid)


def wall_decal(w: bd.WallInfo, u, y, width, height, cell, grid=4, off=0.004, rot=0.0):
    """Decal quad on a wall face: (u, y) is the bottom-left corner in wall coordinates."""
    d = (w.b - w.a) / w.length
    d3 = np.array([d[0], 0, d[1]])
    up = np.array([0, 1, 0])
    if rot:
        c, s = math.cos(rot), math.sin(rot)
        d3, up = d3 * c + up * s, -d3 * s + up * c
    p0 = w.point(u, y, off)
    (u0, v0), (su, sv) = cell_uv(cell, grid)
    inset = 0.004
    # seen from the room, the wall's u axis may run right-to-left: mirror U so lettering stays readable
    mirrored = float(np.dot(np.cross(d3, up), np.asarray(w.normal, float))) < 0
    ua, ud = (u0 + su - inset, -(su - 2 * inset)) if mirrored else (u0 + inset, su - 2 * inset)
    m = bd.oriented_quad(p0, d3 * width, up * height, w.normal,
                         uv0=(ua, v0 + sv - inset), uv_du=(ud, 0), uv_dv=(0, -(sv - 2 * inset)))
    return m


def floor_decal(x, z, w, h, yaw, cell, grid=4, y=0.003):
    c, s = math.cos(yaw), math.sin(yaw)
    du = np.array([c * w, 0, -s * w]); dv = np.array([s * h, 0, c * h])
    p0 = np.array([x, y, z]) - du / 2 - dv / 2
    (u0, v0), (su, sv) = cell_uv(cell, grid)
    return bd.oriented_quad(p0, du, dv, np.array([0, 1, 0]), uv0=(u0, v0), uv_du=(su, 0), uv_dv=(0, sv))


def blob(cx, cz, r, rng, y, n=40, rough=0.35):
    """Irregular flat disc (puddle) as a triangle fan."""
    ph = rng.uniform(0, 6.3, 4)
    angs = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rad = r * (1 + rough * (0.5 * np.sin(angs * 2 + ph[0]) + 0.3 * np.sin(angs * 3 + ph[1]) +
                            0.2 * np.sin(angs * 5 + ph[2]) + 0.1 * np.sin(angs * 9 + ph[3])))
    P = [(cx, y, cz)] + [(cx + math.cos(a) * q, y, cz + math.sin(a) * q * 0.7) for a, q in zip(angs, rad)]
    I = []
    for k in range(n):
        I += [0, 1 + (k + 1) % n, 1 + k]
    m = gk.Mesh(P, [(0, 1, 0)] * len(P), [(p[0] / 4, p[2] / 4) for p in P], I)
    return m


# ---------------------------------------------------------------------------------------------- props
def place(scene, items, mat_ok, x, z, yaw=0.0, y=0.0, tilt=(0.0, 0.0), sc=1.0):
    M = gk.compose(gk.translate(x, y, z), gk.rot_y(yaw), gk.rot_x(tilt[0]), gk.rot_z(tilt[1]), gk.scale(sc))
    for mesh, mat in items:
        m = mesh.copy().transform(M)
        scene.add(m, mat if mat in mat_ok else "concrete_raw")


def build(args):
    rng = np.random.default_rng(1977)
    mats, tiles = load_materials()
    arch = gk.Scene(); big = gk.Scene(); small = gk.Scene(); decals = gk.Scene()
    for s in (arch, big, small, decals):
        for m in mats.values():
            s.material(m)
    B = bd.build(arch, rng)
    bd.exterior(arch, rng)

    lights = []
    flame_points = []

    # ------------------------------------------------------------------ puddles (rain through the breach / roof hole)
    for (cx, cz, r) in ((-12.6, 5.4, 1.5), (-8.4, 1.6, 1.2), (-6.2, 0.4, 0.7), (-13.6, 1.0, 0.8), (11.8, 4.1, 0.6)):
        arch.add(blob(cx, cz, r * 1.35, rng, 0.0015, rough=0.4), "concrete_damp")
        arch.add(blob(cx + rng.normal(0, 0.1), cz + rng.normal(0, 0.1), r, rng, 0.003, rough=0.3), "concrete_wet")

    # ------------------------------------------------------------------ props
    try:
        import props as pp
        cat = pp.CATALOG
    except Exception as e:
        print("props.py unavailable:", e)
        cat = {}

    def P(name, x, z, yaw=0.0, scene=big, y=0.0, tilt=(0, 0), sc=1.0, **kw):
        f = cat.get(name)
        if f is None:
            return None
        try:
            items = f(np.random.default_rng(int(rng.integers(1 << 30))), **kw)
        except TypeError:
            items = f(np.random.default_rng(int(rng.integers(1 << 30))))
        place(small if scene is _small_scene_marker else scene, items, mats, x, z, yaw, y, tilt, sc)
        return items

    hall_squat(P, rng, flame_points, lights)
    room_props(P, rng, flame_points, lights)
    debris(P, rng, B)

    # ------------------------------------------------------------------ decals
    graffiti(decals, B, rng)
    stains(decals, B, rng)

    # ------------------------------------------------------------------ export
    CONTENT.mkdir(exist_ok=True)
    for f in CONTENT.glob("*.gltf"):
        f.unlink()
    for f in CONTENT.glob("*.bin"):
        f.unlink()
    stats = {"architecture": arch.export(CONTENT / "derelict.gltf")}
    for name, sc in (("props", big), ("litter", small), ("decals", decals)):
        if sc.triangle_count():
            stats[name] = sc.export(CONTENT / f"{name}.gltf")
    write_recipe(lights, flame_points, B, stats)
    print(json.dumps(stats))


# ---------------------------------------------------------------------------------- scene dressing
def hall_squat(P, rng, flames, lights):
    """The camp in the hall: north-west corner between the wall and the first column row."""
    # sleeping area against the north wall
    P("cardboard_sheets", -12.2, -6.9, 0.1)
    P("mattress", -12.4, -6.8, 0.04, y=0.02)
    P("blanket_crumpled", -12.4, -6.8, 0.04, support=(0.9, 1.9, 0.18))
    P("pillow", -13.1, -6.9, 0.3, y=0.2)
    P("mattress", -9.8, -6.9, -0.12)
    P("sleeping_bag", -9.7, -6.8, -0.1, y=0.18)
    P("clothes_pile", -8.5, -7.3, 0.6)
    P("backpack", -11.1, -7.4, 2.2)
    P("shoes_pair", -10.8, -6.0, 0.4)
    P("dome_tent", -7.0, -6.2, 0.35)
    # the fire barrel and the circle of chairs
    P("fire_barrel", -10.2, -3.9, 0.0)
    P("plastic_garden_chair", -11.4, -4.4, 1.1)
    P("wooden_chair", -9.1, -4.8, -2.3)
    P("cable_spool_table", -9.0, -2.4, 0.2)
    P("can", -9.1, -2.45, 0.3, y=0.62, scene=_small_scene_marker)
    P("bottle", -8.85, -2.3, 0.0, y=0.62, scene=_small_scene_marker)
    P("office_chair_broken", -11.2, -2.6, 2.8)
    P("pallet", -13.6, -3.6, 1.57, tilt=(0, 0))
    P("pallet", -13.65, -3.4, 1.57, y=0.145)
    P("shopping_cart", -7.6, -4.2, 0.7)
    P("clothesline_items", 0, 0, 0, p0=(-11.0, 2.35, -3.2 + 0.25), p1=(-5.0, 2.25, -3.2 + 0.25))
    P("trash_bag_pile", -1.8, -6.9, 0.4)
    P("trash_bag", -3.1, -7.2, 1.0)
    P("trash_bag", 3.6, 7.1, 2.0)
    P("plastic_crate", -8.2, -5.7, 0.3)
    P("plastic_crate", -8.2, -5.7, 0.5, y=0.29)
    P("tire", 2.8, -6.6, 0.0)
    P("cardboard_box", -4.6, 6.6, 0.4)
    P("cardboard_box", 1.2, -6.9, 1.1)
    P("radiator", -14.6, 2.0, math.pi / 2)
    P("radiator", -14.6, -5.0, math.pi / 2)
    # second camp in the south-east corner of the hall (by the boarded window)
    P("cardboard_sheets", 0.8, 6.2, 1.5)
    P("mattress", 1.0, 6.4, 1.57, y=0.02)
    P("blanket_crumpled", 1.0, 6.4, 1.57, support=(0.9, 1.9, 0.18))
    P("candle_jar", 2.3, 7.1, 0.0)
    flames.append(("candle_jar", 2.3, 7.1))
    lights.append({"position": [2.3, 0.35, 7.0], "color": [1.0, 0.55, 0.22], "radius": 3.2, "intensity": 0.5, "id": "candle-hall"})
    # fire barrel glow (embers)
    lights.append({"position": [-10.2, 1.05, -3.9], "color": [1.0, 0.36, 0.1], "radius": 4.5, "intensity": 0.9, "id": "barrel"})


def room_props(P, rng, flames, lights):
    # Room A (sunny squat bedroom, x 5..10, z 1.2..8)
    P("mattress", 8.2, 6.6, 1.6, y=0.0)
    P("blanket_crumpled", 8.2, 6.6, 1.6, support=(0.9, 1.9, 0.18))
    P("pillow", 8.3, 7.4, 0.1, y=0.18)
    P("mattress", 6.1, 6.9, 0.05)
    P("sleeping_bag", 6.1, 6.8, 0.1, y=0.17)
    P("clothesline_items", 0, 0, 0, p0=(5.2, 2.1, 3.0), p1=(9.8, 2.05, 3.6))
    P("candle_jar", 9.6, 4.1, 0.0)
    flames.append(("candle_jar", 9.6, 4.1))
    lights.append({"position": [9.6, 0.35, 4.1], "color": [1.0, 0.55, 0.22], "radius": 3.0, "intensity": 0.45, "id": "candle-a"})
    P("wooden_chair", 9.2, 2.2, 0.8)
    P("clothes_pile", 5.7, 2.0, 0.0)
    P("cardboard_box", 9.5, 7.4, 0.3)
    P("plastic_bottle", 7.2, 5.6, 0.4, scene=_small_scene_marker)
    # Room C (collapsed ceiling, x 10..15, z 1.2..8)
    P("rubble_pile", 11.8, 4.1, 0.0)
    P("rubble_pile", 13.8, 6.8, 1.2, sc=0.7)
    P("broken_light_fixture", 12.8, 3.0, 0.4, ceiling_height=bd.H)
    P("office_chair_broken", 14.0, 2.2, 1.0)
    # Room B (old toilet, x 5..10, z -8..-1.2)
    P("trash_bag_pile", 6.0, -7.0, 0.0)
    P("radiator", 9.85, -4.0, -math.pi / 2)
    P("plastic_crate", 8.0, -2.0, 0.6)
    # Room D (dark den, x 10..15, z -8..-1.2) lit by candles
    P("mattress", 12.6, -6.7, 0.0)
    P("blanket_crumpled", 12.6, -6.7, 0.0, support=(0.9, 1.9, 0.18))
    P("mattress", 14.3, -4.5, 1.57)
    P("sleeping_bag", 14.3, -4.5, 1.5, y=0.17)
    P("cable_spool_table", 12.2, -4.4, 0.0)
    P("candle_jar", 12.25, -4.35, 0.0, y=0.62)
    flames.append(("candle_jar", 12.25, -4.35, 0.62))
    lights.append({"position": [12.25, 0.95, -4.35], "color": [1.0, 0.52, 0.2], "radius": 6.5, "intensity": 1.5, "id": "candle-d1"})
    P("candle_jar", 10.6, -7.5, 0.0)
    flames.append(("candle_jar", 10.6, -7.5))
    lights.append({"position": [10.6, 0.35, -7.4], "color": [1.0, 0.52, 0.2], "radius": 4.5, "intensity": 0.9, "id": "candle-d2"})
    P("clothes_pile", 14.4, -7.4, 0.3)
    P("backpack", 11.2, -2.0, 0.9)
    # corridor
    P("shopping_cart", 13.2, 0.4, 2.7)
    P("hanging_cable", 0, 0, 0, p0=(6.0, 4.15, -0.5), p1=(14.5, 4.15, 0.6))
    P("broken_light_fixture", 8.0, 0.0, 1.57, ceiling_height=bd.H)
    P("trash_bag", 14.4, -0.8, 0.0)


def debris(P, rng, B):
    # the fallen column and the breach
    P("rubble_pile", -11.3, 3.6, 0.3, sc=1.2)
    P("rubble_pile", -14.2, 5.8, 0.0, sc=1.1)
    P("rubble_pile", -8.5, 1.4, 0.7, sc=0.8)      # under the roof hole
    for k in range(10):   # plaster flakes along the walls
        x, z = rng.uniform(-14.5, 4.5), rng.choice([-7.6, 7.6])
        P("plaster_debris", x, z, rng.uniform(0, 6.28))
    for k in range(6):
        P("plaster_debris", -14.6, rng.uniform(-7, 7), rng.uniform(0, 6.28))
    # litter everywhere (small scene: no collision, no GI)
    for (x0, x1, z0, z1, n) in ((-14.5, 4.5, -7.5, 7.5, 16), (5.3, 9.7, 1.5, 7.7, 4), (10.3, 14.7, -7.7, -1.5, 4),
                                (5.3, 14.7, -1.0, 1.0, 4), (10.3, 14.7, 1.5, 7.7, 2), (5.3, 9.7, -7.7, -1.5, 3)):
        for k in range(n):
            P("paper_litter_scatter", rng.uniform(x0, x1), rng.uniform(z0, z1), rng.uniform(0, 6.28),
              scene=_small_scene_marker)
    for k in range(70):
        x, z = rng.uniform(-14.5, 14.5), rng.uniform(-7.6, 7.6)
        name = rng.choice(["can", "can", "bottle", "plastic_bottle"])
        P(name, x, z, rng.uniform(0, 6.28), scene=_small_scene_marker,
          tilt=(math.pi / 2 if rng.random() < 0.6 else 0, 0), y=0.035 if rng.random() < 0.6 else 0)
    for k in range(40):  # weeds in the breach, along the west wall and outside
        if k < 14:
            x, z = rng.uniform(-15.0, -12.5), rng.uniform(3.8, 7.0)
        elif k < 22:
            x, z = rng.uniform(-14.9, -14.2), rng.uniform(-7.5, 7.5)
        else:
            x, z = rng.uniform(-30, -15.8), rng.uniform(-12, 14)
        P("weeds_tuft", x, z, rng.uniform(0, 6.28), scene=_small_scene_marker, sc=rng.uniform(0.6, 1.4))


_small_scene_marker = object()


def graffiti(scene, B, rng):
    """Spray paint everywhere a person can reach; bigger pieces on the hall walls."""
    # atlas: 0-4 throw-ups, 5-9 tags, 10-11 crew stacks, 12 stencil, 13 crossed tag, 14 doodle, 15 drip word
    throws, tags, crew, other = [0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11], [12, 13, 14, 15]
    off = 0.004
    for w in B.walls:
        L = w.length
        density = 1.0 if L > 12 else 0.7
        placed = 0
        tries = int(L * 6 * density)
        for t in range(tries):
            kind = rng.random()
            if kind < 0.22:
                cell = int(rng.choice(throws)); width = rng.uniform(1.5, 2.6); height = width * rng.uniform(0.45, 0.6)
                y = rng.uniform(0.25, 1.0)
            elif kind < 0.7:
                cell = int(rng.choice(tags)); width = rng.uniform(0.45, 1.1); height = width * rng.uniform(0.4, 0.7)
                y = rng.uniform(0.6, 2.0) if rng.random() < 0.85 else rng.uniform(2.4, 3.4)
            elif kind < 0.85:
                cell = int(rng.choice(crew)); width = rng.uniform(0.5, 0.9); height = width * 0.8
                y = rng.uniform(0.8, 1.9)
            else:
                cell = int(rng.choice(other)); width = rng.uniform(0.5, 1.4); height = width * rng.uniform(0.6, 0.9)
                y = rng.uniform(0.4, 2.2)
            u = rng.uniform(0.1, L - width - 0.1)
            if not w.free(u, u + width, y, y + height, margin=0.05):
                continue
            rot = rng.normal(0, 0.035)
            scene.add(wall_decal(w, u, y, width, height, cell, off=off + placed * 0.0004, rot=rot), "graffiti_atlas")
            placed += 1
            if placed > L * 1.4:
                break
    # tags on the column shafts (four faces)
    for (x, z) in B.columns:
        for face in range(4):
            if rng.random() < 0.6:
                n = [(1, 0), (0, 1), (-1, 0), (0, -1)][face]
                d = (-n[1], n[0])
                c = np.array([x + n[0] * 0.23, z + n[1] * 0.23])
                w = bd.WallInfo("col", c - np.array(d) * 0.22, c + np.array(d) * 0.22, np.array([n[0], 0, n[1]]),
                                0, 3.0, [])
                width = 0.4
                scene.add(wall_decal(w, 0.02, rng.uniform(0.9, 1.7), width, width * 0.6,
                                     int(rng.choice(tags + crew)), off=0.004), "graffiti_atlas")


def stains(scene, B, rng):
    # atlas: 0-3 water stains, 4-5 mold, 6-7 drip runs, 8-9 soot plumes, 10-11 floor oil, 12-13 scorch, 14-15 scuff
    for w in B.walls:
        L = w.length
        for k in range(int(L * 0.8)):
            u = rng.uniform(0.1, max(0.2, L - 2.2))
            kind = rng.random()
            if kind < 0.45:     # water stains from the ceiling
                width = rng.uniform(0.9, 2.2); h = rng.uniform(1.0, 2.6)
                y = bd.H - h
                cell = int(rng.integers(0, 4))
            elif kind < 0.65:   # drip runs
                width = rng.uniform(0.3, 0.7); h = rng.uniform(1.2, 2.6); y = bd.H - h - rng.uniform(0, 0.6)
                cell = int(rng.integers(6, 8))
            elif kind < 0.85:   # mold near the floor
                width = rng.uniform(0.6, 1.6); h = width * 0.8; y = rng.uniform(0.0, 0.2)
                cell = int(rng.integers(4, 6))
            else:
                width = rng.uniform(0.8, 1.6); h = width; y = rng.uniform(0.0, 0.4)
                cell = 14 + int(rng.integers(0, 2))
            if not w.free(u, u + width, max(y, w.y0), min(y + h, w.y1), margin=0.0):
                continue
            scene.add(wall_decal(w, u, max(y, 0.0), width, min(h, bd.H - max(y, 0) - 0.01), cell, off=0.0025 + k * 0.0002),
                      "stain_decals")
    # soot plume above the fire barrel on the north wall? (barrel is in the room: plume on the ceiling)
    scene.add(floor_decal(-10.2, -3.9, 2.6, 2.6, 0.4, 8, y=bd.H - 0.003).flip(), "stain_decals")
    # floor: oil, scorch under the barrel, scuffed paths
    scene.add(floor_decal(-10.2, -3.9, 1.8, 1.8, 0.0, 12), "stain_decals")
    for k in range(26):
        x, z = rng.uniform(-14.5, 14.5), rng.uniform(-7.6, 7.6)
        cell = int(rng.choice([10, 11, 14, 15, 14, 15]))
        s = rng.uniform(0.6, 2.0)
        scene.add(floor_decal(x, z, s, s * rng.uniform(0.6, 1.0), rng.uniform(0, 6.28), cell, y=0.002 + k * 0.00005), "stain_decals")


# -------------------------------------------------------------------------------------------- recipe
def write_recipe(lights, flames, B, stats):
    sun = np.array([-0.84, math.sin(SUN_ELEV), 0.5]); sun[[0, 2]] *= math.cos(SUN_ELEV) / np.linalg.norm(sun[[0, 2]])
    sun = [round(float(v), 4) for v in sun]
    recipe = {
        "id": "aiverse-derelict-golden-hour",
        "model": "derelict.gltf",
        "width": 1920, "height": 1080,
        "fovYDegrees": 74, "near": 0.04, "far": 600,
        "sunDirection": sun,
        "sunColor": SUN_COLOR,
        "sunIntensity": 7.5,
        "skyColor": [0.05, 0.06, 0.08],
        "groundColor": [0.04, 0.03, 0.025],
        "clearColor": [0.62, 0.55, 0.5],
        "fogDensity": 0.0035,
        "fogColor": [0.9, 0.62, 0.42],
        "cameras": [
            {"name": "Corridor", "eye": [13.5, 1.45, 0.0], "target": [5.0, 1.3, 0.0], "fovYDegrees": 74},
            {"name": "Hall-West", "eye": [-1.0, 1.45, -1.0], "target": [-15.0, 1.6, 3.0], "fovYDegrees": 74},
            {"name": "Hall-Camp", "eye": [-6.0, 1.45, -1.0], "target": [-11.5, 0.8, -6.0], "fovYDegrees": 74},
            {"name": "Room-A", "eye": [6.0, 1.45, 2.0], "target": [9.5, 1.0, 7.5], "fovYDegrees": 74},
            {"name": "Room-D", "eye": [11.2, 1.45, -2.0], "target": [13.5, 0.6, -6.5], "fovYDegrees": 74},
            {"name": "Breach", "eye": [-10.0, 1.45, 2.0], "target": [-15.0, 1.4, 6.0], "fovYDegrees": 74},
        ],
        "pointLights": lights,
        "staticPointLightGrid": True,
        "staticPointShadows": True,
        "pointShadowResolution": 128,
        "staticLightCellSize": 1.5,
        "models": [
            {"id": "props", "path": "props.gltf"},
            {"id": "litter", "path": "litter.gltf", "bake": False, "collide": False},
            {"id": "decals", "path": "decals.gltf", "bake": False, "collide": False},
        ],
        "dynamicGI": {
            "backend": "cpu", "origin": [-15.4, 0.35, -8.4], "dimensions": [31, 5, 17], "spacing": 1.0,
            "samples": 48, "distance": 22, "cascades": 1, "scroll": False, "cpuBudgetMs": 7,
            "sunDirection": sun, "sunColor": SUN_COLOR, "sunIntensity": 15.0,
            "skyColor": [0.42, 0.52, 0.72], "skyIntensity": 2.4,
        },
        "interiorVolumes": [
            {"center": [0, 2.1, 0], "halfSize": [15, 2.1, 8], "skyVisibility": 0.12, "blend": 0.4},
        ],
        "volumetricLight": {"enabled": True, "density": 0.05, "anisotropy": 0.72, "maxDistance": 40, "steps": 32,
                            "tint": [1.0, 0.8, 0.6], "ambient": [0.012, 0.012, 0.014], "ambientDensity": 0.02},
        "look": {"shadowSoftness": 0.22, "shadowMapSize": 4096},
        "postfx": {
            "hdr": "on",
            "physicalSky": {"enabled": True, "clouds": True, "godRays": False, "coverage": 0.3},
            "effects": [
                {"type": "ambientOcclusion", "radius": 0.7, "intensity": 1.2, "power": 1.5},
                {"type": "screenSpaceReflections", "maxDistance": 20, "steps": 48, "thickness": 0.2,
                 "minNormalY": 0.7, "intensity": 1.0, "edgeFade": 0.12, "roughness": 0.35},
                {"type": "autoExposure", "keyValue": 0.16, "minEV": -3.0, "maxEV": 5.0, "speedUp": 1.6,
                 "speedDown": 2.4, "compensation": -0.2, "centerWeight": 0.45, "centerRadius": 0.5,
                 "highlightRejection": 0.25, "darkAdaptation": 0.6, "darkEV": 4.0},
                {"type": "bloom", "threshold": 1.0, "intensity": 0.42, "radius": 0.75},
                {"type": "lensFlare", "intensity": 0.04, "threshold": 30.0, "dirt": 0.25, "ghosts": 3, "halo": 0.1, "chromatic": 0.4},
                {"type": "halation", "intensity": 0.1, "threshold": 2.0},
                {"type": "motionBlur", "intensity": 0.5, "maxPixels": 18, "samples": 8},
                {"type": "temporalResolve", "minQuality": "high", "historyWeight": 0.86},
                {"type": "colorGrade", "contrast": 1.05, "saturation": 0.86, "temperature": 0.05,
                 "lift": [0.012, 0.012, 0.016], "gain": [1.02, 1.0, 0.97]},
                {"type": "lensDistortion", "distortion": 0.13, "scale": 1.16, "chromatic": 0.12},
                {"type": "chromaticAberration", "intensity": 0.035},
                {"type": "vignette", "intensity": 0.42, "softness": 0.55},
                {"type": "sharpen", "amount": 0.35},
                {"type": "grain", "intensity": 0.06, "size": 1.3},
                {"type": "smaa"},
            ],
        },
        "materialQuality": "high",
        "walk": {
            "title": "Derelict · golden hour", "graphicsTier": 2, "controlBar": False,
            "start": [3.6, 0.05, -0.6], "yawDegrees": 264, "eyeHeight": 1.42, "walkSpeed": 1.55,
            "runSpeed": 3.6, "radius": 0.28, "height": 1.78, "stepHeight": 0.32, "sensitivity": 0.0003,
            "bodycam": {"strideLength": 0.72, "bob": 0.03, "runBob": 1.8, "sway": 0.02, "rollDegrees": 1.5,
                        "joltDegrees": 0.8, "breathDegrees": 0.3, "tremorDegrees": 0.25, "lagSeconds": 0.08,
                        "leanDegrees": 2.0},
        },
    }
    recipe["models"] = [m for m in recipe["models"] if m["id"] in stats]
    (CONTENT / "scene.json").write_text(json.dumps(recipe, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", action="store_true")
    a = ap.parse_args()
    if a.textures:
        subprocess.check_call([sys.executable, str(HERE / "textures.py")])
    build(a)
