"""Minimal glTF 2.0 writer and mesh toolkit for the derelict scene (written for this project).

Everything is world space: props are transformed when they are added, and meshes that share a
material are merged on export so the browser draws few, large batches.

Conventions
- Units are metres, +Y up, right handed (glTF).
- Texture paths are relative to the .gltf file (for example "textures/concrete_albedo.jpg").
- ORM textures follow glTF: R = ambient occlusion, G = roughness, B = metallic.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------------------------- material
@dataclass
class Material:
    name: str
    albedo: str | None = None          # baseColor texture (sRGB)
    normal: str | None = None          # tangent-space normal map (OpenGL convention, +Y up)
    orm: str | None = None             # occlusion/roughness/metallic texture
    emissive_tex: str | None = None
    color: tuple = (1.0, 1.0, 1.0, 1.0)
    roughness: float = 1.0
    metallic: float = 0.0
    emissive: tuple = (0.0, 0.0, 0.0)
    emissive_strength: float = 1.0
    alpha: str = "OPAQUE"              # OPAQUE | MASK | BLEND
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    normal_scale: float = 1.0
    occlusion_strength: float = 1.0
    transmission: float = 0.0          # KHR_materials_transmission (thin glass)
    ior: float | None = None


# ------------------------------------------------------------------------------------------------- mesh
class Mesh:
    """Indexed triangle mesh with per-vertex position, normal, uv and optional colour."""

    def __init__(self, positions, normals=None, uvs=None, indices=None, colors=None):
        self.p = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
        n = len(self.p)
        self.i = (np.arange(n, dtype=np.uint32) if indices is None
                  else np.asarray(indices, dtype=np.uint32).reshape(-1))
        self.uv = (np.zeros((n, 2), np.float32) if uvs is None
                   else np.asarray(uvs, dtype=np.float32).reshape(-1, 2))
        self.c = None if colors is None else np.asarray(colors, dtype=np.float32).reshape(-1, 4)
        if normals is None:
            self.n = np.zeros((n, 3), np.float32)
            self.recompute_normals()
        else:
            self.n = np.asarray(normals, dtype=np.float32).reshape(-1, 3)

    # -- basic ops ----------------------------------------------------------------------------------
    def copy(self) -> "Mesh":
        return Mesh(self.p.copy(), self.n.copy(), self.uv.copy(), self.i.copy(),
                    None if self.c is None else self.c.copy())

    def recompute_normals(self, smooth=True):
        """Area-weighted vertex normals (smooth over shared vertices)."""
        tri = self.i.reshape(-1, 3)
        a, b, c = self.p[tri[:, 0]], self.p[tri[:, 1]], self.p[tri[:, 2]]
        fn = np.cross(b - a, c - a)
        n = np.zeros_like(self.p)
        for k in range(3):
            np.add.at(n, tri[:, k], fn)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln < 1e-12] = 1
        self.n = (n / ln).astype(np.float32)
        return self

    def transform(self, m: np.ndarray) -> "Mesh":
        """Apply a 4x4 matrix in place (normals use the inverse transpose)."""
        m = np.asarray(m, dtype=np.float64)
        p = np.c_[self.p, np.ones(len(self.p))] @ m.T
        self.p = p[:, :3].astype(np.float32)
        nm = np.linalg.inv(m[:3, :3]).T
        n = self.n @ nm.T
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln < 1e-12] = 1
        self.n = (n / ln).astype(np.float32)
        if np.linalg.det(m[:3, :3]) < 0:   # mirrored: keep counter-clockwise winding
            tri = self.i.reshape(-1, 3)
            self.i = tri[:, [0, 2, 1]].reshape(-1).astype(np.uint32)
        return self

    def flip(self) -> "Mesh":
        self.i = self.i.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1).astype(np.uint32)
        self.n = -self.n
        return self

    def bounds(self):
        return self.p.min(axis=0), self.p.max(axis=0)

    def box_uv(self, scale=1.0, offset=(0.0, 0.0)):
        """World-space box (tri-planar style) UVs: `scale` metres per texture repeat.
        Each vertex projects on the plane its normal faces most."""
        n = np.abs(self.n)
        ax = np.argmax(n, axis=1)
        u = np.where(ax == 0, self.p[:, 2] * np.sign(self.n[:, 0] + 1e-9),
            np.where(ax == 1, self.p[:, 0], self.p[:, 0] * -np.sign(self.n[:, 2] + 1e-9)))
        v = np.where(ax == 1, self.p[:, 2], -self.p[:, 1])
        self.uv = (np.c_[u, v] / scale + np.asarray(offset)).astype(np.float32)
        return self

    def unweld_by_face(self) -> "Mesh":
        """Give every triangle its own vertices (flat shading, hard edges, independent UVs)."""
        idx = self.i
        m = Mesh(self.p[idx], None, self.uv[idx], None, None if self.c is None else self.c[idx])
        m.recompute_normals()
        return m

    @property
    def triangles(self):
        return len(self.i) // 3


def merge(meshes) -> Mesh:
    meshes = [m for m in meshes if m is not None and len(m.i)]
    if not meshes:
        return None
    off = 0
    P, N, U, I, C = [], [], [], [], []
    want_c = any(m.c is not None for m in meshes)
    for m in meshes:
        P.append(m.p); N.append(m.n); U.append(m.uv); I.append(m.i + off)
        if want_c:
            C.append(m.c if m.c is not None else np.ones((len(m.p), 4), np.float32))
        off += len(m.p)
    return Mesh(np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(I),
                np.concatenate(C) if want_c else None)


# ------------------------------------------------------------------------------------------ matrices
def translate(x, y, z):
    m = np.eye(4); m[:3, 3] = (x, y, z); return m


def scale(sx, sy=None, sz=None):
    sy = sx if sy is None else sy; sz = sx if sz is None else sz
    return np.diag([sx, sy, sz, 1.0])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], float)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], float)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)


def compose(*ms):
    """compose(A, B, C) = A @ B @ C (C applied first)."""
    out = np.eye(4)
    for m in ms:
        out = out @ m
    return out


# --------------------------------------------------------------------------------------- primitives
def box(sx, sy, sz, center=(0, 0, 0), uv_scale=1.0) -> Mesh:
    """Axis-aligned box with hard edges and world-scaled UVs (sx, sy, sz are full sizes)."""
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = [  # normal, u axis, v axis
        ((1, 0, 0), (0, 0, -1), (0, -1, 0)), ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
        ((0, 1, 0), (1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
        ((0, 0, 1), (1, 0, 0), (0, -1, 0)), ((0, 0, -1), (-1, 0, 0), (0, -1, 0)),
    ]
    P, N, U, I = [], [], [], []
    h = np.array([hx, hy, hz])
    for n, ua, va in faces:
        n, ua, va = map(np.array, (n, ua, va))
        c = n * h
        eu, ev = np.abs(ua) @ h, np.abs(va) @ h
        base = len(P)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = c + ua * eu * su + va * ev * sv
            P.append(p + np.asarray(center)); N.append(n)
            U.append(((np.dot(p, ua)) / uv_scale, (np.dot(p, va)) / uv_scale))
        # counter-clockwise seen from outside
        I += [base, base + 2, base + 1, base, base + 3, base + 2]
    m = Mesh(P, N, U, I)
    # make winding agree with normals
    tri = m.i.reshape(-1, 3)
    a, b, c = m.p[tri[:, 0]], m.p[tri[:, 1]], m.p[tri[:, 2]]
    fn = np.cross(b - a, c - a)
    bad = np.einsum("ij,ij->i", fn, m.n[tri[:, 0]]) < 0
    tri[bad] = tri[bad][:, [0, 2, 1]]
    m.i = tri.reshape(-1).astype(np.uint32)
    return m


def grid(width, depth, nx, nz, height_fn=None, uv_scale=1.0) -> Mesh:
    """Horizontal grid in XZ centred on the origin facing +Y; optional height_fn(x, z) -> y."""
    xs = np.linspace(-width / 2, width / 2, nx + 1)
    zs = np.linspace(-depth / 2, depth / 2, nz + 1)
    X, Z = np.meshgrid(xs, zs)
    Y = np.zeros_like(X) if height_fn is None else height_fn(X, Z)
    P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    UV = np.c_[X.ravel(), Z.ravel()] / uv_scale
    I = []
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 1, a + nx + 2
            I += [a, c, b, b, c, d]
    return Mesh(P, None, UV, I)


def quad(p0, p1, p2, p3, uv=((0, 0), (1, 0), (1, 1), (0, 1))) -> Mesh:
    """Quad p0-p1-p2-p3 counter-clockwise seen from the front."""
    m = Mesh([p0, p1, p2, p3], None, uv, [0, 1, 2, 0, 2, 3])
    return m


def cylinder(radius, height, segments=16, caps=True, uv_scale=1.0, radius_top=None) -> Mesh:
    """Cylinder along +Y from y=0 to y=height."""
    rt = radius if radius_top is None else radius_top
    P, N, U, I = [], [], [], []
    for k in range(segments + 1):
        a = 2 * math.pi * k / segments
        ca, sa = math.cos(a), math.sin(a)
        slope = (radius - rt) / max(height, 1e-6)
        nrm = np.array([ca, slope, sa]); nrm /= np.linalg.norm(nrm)
        P += [(ca * radius, 0, sa * radius), (ca * rt, height, sa * rt)]
        N += [nrm, nrm]
        u = a * radius / uv_scale
        U += [(u, 0), (u, -height / uv_scale)]
    for k in range(segments):
        a = 2 * k
        I += [a, a + 1, a + 2, a + 2, a + 1, a + 3]
    m = Mesh(P, N, U, I)
    # fix winding to face outward
    tri = m.i.reshape(-1, 3)
    pa, pb, pc = m.p[tri[:, 0]], m.p[tri[:, 1]], m.p[tri[:, 2]]
    fn = np.cross(pb - pa, pc - pa)
    bad = np.einsum("ij,ij->i", fn, m.n[tri[:, 0]]) < 0
    tri[bad] = tri[bad][:, [0, 2, 1]]
    m.i = tri.reshape(-1).astype(np.uint32)
    parts = [m]
    if caps:
        for y, r, up in ((0, radius, -1), (height, rt, 1)):
            cp = [(0, y, 0)] + [(math.cos(2 * math.pi * k / segments) * r, y,
                                 math.sin(2 * math.pi * k / segments) * r) for k in range(segments)]
            cu = [(0, 0)] + [(p[0] / uv_scale, p[2] / uv_scale) for p in cp[1:]]
            ci = []
            for k in range(segments):
                a, b = 1 + k, 1 + (k + 1) % segments
                ci += [0, b, a] if up > 0 else [0, a, b]
            parts.append(Mesh(cp, [(0, up, 0)] * len(cp), cu, ci))
    return merge(parts)


def sphere(radius, seg_u=16, seg_v=10) -> Mesh:
    P, U, I = [], [], []
    for j in range(seg_v + 1):
        v = j / seg_v; th = v * math.pi
        for i in range(seg_u + 1):
            u = i / seg_u; ph = u * 2 * math.pi
            P.append((math.sin(th) * math.cos(ph) * radius, math.cos(th) * radius, math.sin(th) * math.sin(ph) * radius))
            U.append((u, v))
    for j in range(seg_v):
        for i in range(seg_u):
            a = j * (seg_u + 1) + i; b = a + seg_u + 1
            I += [a, a + 1, b, a + 1, b + 1, b]
    m = Mesh(P, None, U, I)
    m.n = (m.p / max(radius, 1e-9)).astype(np.float32)
    tri = m.i.reshape(-1, 3)
    pa, pb, pc = m.p[tri[:, 0]], m.p[tri[:, 1]], m.p[tri[:, 2]]
    fn = np.cross(pb - pa, pc - pa)
    bad = np.einsum("ij,ij->i", fn, m.n[tri[:, 0]]) < 0
    tri[bad] = tri[bad][:, [0, 2, 1]]
    m.i = tri.reshape(-1).astype(np.uint32)
    return m


# ------------------------------------------------------------------------------------------- export
class Scene:
    """Collects (mesh, material) pairs; export() merges per material and writes .gltf + .bin."""

    def __init__(self):
        self.materials: dict[str, Material] = {}
        self.parts: dict[str, list[Mesh]] = {}

    def material(self, mat: Material) -> Material:
        self.materials.setdefault(mat.name, mat)
        return self.materials[mat.name]

    def add(self, mesh: Mesh, mat: Material | str):
        name = mat if isinstance(mat, str) else self.material(mat).name
        if name not in self.materials:
            raise KeyError(f"unknown material {name}")
        if mesh is not None and len(mesh.i):
            self.parts.setdefault(name, []).append(mesh)

    def triangle_count(self):
        return sum(m.triangles for ms in self.parts.values() for m in ms)

    def export(self, path: Path, max_vertices=60000):
        path = Path(path)
        bin_path = path.with_suffix(".bin")
        blob = bytearray()
        g = {"asset": {"version": "2.0", "generator": "derelict gltfkit"}, "scene": 0,
             "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [], "textures": [],
             "images": [], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
             "accessors": [], "bufferViews": [], "buffers": []}
        used_ext = set()
        image_index: dict[str, int] = {}

        def tex(uri):
            if uri not in image_index:
                g["images"].append({"uri": uri})
                g["textures"].append({"sampler": 0, "source": len(g["images"]) - 1})
                image_index[uri] = len(g["textures"]) - 1
            return {"index": image_index[uri]}

        def view(data: bytes, target=None):
            while len(blob) % 4:
                blob.append(0)
            off = len(blob)
            blob.extend(data)
            bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
            if target:
                bv["target"] = target
            g["bufferViews"].append(bv)
            return len(g["bufferViews"]) - 1

        def accessor(arr, ctype, typ, target, minmax=False):
            bv = view(arr.tobytes(), target)
            acc = {"bufferView": bv, "componentType": ctype, "count": int(arr.shape[0]), "type": typ}
            if minmax:
                acc["min"] = arr.min(axis=0).astype(float).tolist()
                acc["max"] = arr.max(axis=0).astype(float).tolist()
            g["accessors"].append(acc)
            return len(g["accessors"]) - 1

        mat_index = {}
        for name, mat in self.materials.items():
            if name not in self.parts:
                continue
            pbr = {"baseColorFactor": list(mat.color), "roughnessFactor": mat.roughness,
                   "metallicFactor": mat.metallic}
            if mat.albedo: pbr["baseColorTexture"] = tex(mat.albedo)
            if mat.orm: pbr["metallicRoughnessTexture"] = tex(mat.orm)
            md = {"name": name, "pbrMetallicRoughness": pbr}
            if mat.normal:
                md["normalTexture"] = dict(tex(mat.normal), scale=mat.normal_scale)
            if mat.orm:
                md["occlusionTexture"] = dict(tex(mat.orm), strength=mat.occlusion_strength)
            if any(mat.emissive):
                md["emissiveFactor"] = list(mat.emissive)
                if mat.emissive_tex:
                    md["emissiveTexture"] = tex(mat.emissive_tex)
                if mat.emissive_strength != 1.0:
                    md.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                        "emissiveStrength": mat.emissive_strength}
                    used_ext.add("KHR_materials_emissive_strength")
            if mat.alpha != "OPAQUE":
                md["alphaMode"] = mat.alpha
                if mat.alpha == "MASK":
                    md["alphaCutoff"] = mat.alpha_cutoff
            if mat.double_sided:
                md["doubleSided"] = True
            if mat.transmission > 0:
                md.setdefault("extensions", {})["KHR_materials_transmission"] = {
                    "transmissionFactor": mat.transmission}
                used_ext.add("KHR_materials_transmission")
            if mat.ior is not None:
                md.setdefault("extensions", {})["KHR_materials_ior"] = {"ior": mat.ior}
                used_ext.add("KHR_materials_ior")
            g["materials"].append(md)
            mat_index[name] = len(g["materials"]) - 1

        for name, meshes in self.parts.items():
            # chunk so every primitive stays under max_vertices (16-bit friendly, physics-friendly)
            chunks, cur, count = [], [], 0
            for m in meshes:
                if cur and count + len(m.p) > max_vertices:
                    chunks.append(cur); cur, count = [], 0
                cur.append(m); count += len(m.p)
            if cur:
                chunks.append(cur)
            prims = []
            for ch in chunks:
                m = merge(ch)
                attrs = {"POSITION": accessor(m.p.astype(np.float32), 5126, "VEC3", 34962, True),
                         "NORMAL": accessor(m.n.astype(np.float32), 5126, "VEC3", 34962),
                         "TEXCOORD_0": accessor(m.uv.astype(np.float32), 5126, "VEC2", 34962)}
                if m.c is not None:
                    attrs["COLOR_0"] = accessor(m.c.astype(np.float32), 5126, "VEC4", 34962)
                ind = m.i.astype(np.uint32)
                prims.append({"attributes": attrs, "material": mat_index[name],
                              "indices": accessor(ind, 5125, "SCALAR", 34963)})
            g["meshes"].append({"name": name, "primitives": prims})
            g["nodes"].append({"name": name, "mesh": len(g["meshes"]) - 1})
            g["scenes"][0]["nodes"].append(len(g["nodes"]) - 1)

        g["buffers"].append({"uri": bin_path.name, "byteLength": len(blob)})
        if used_ext:
            g["extensionsUsed"] = sorted(used_ext)
        for k in ("textures", "images"):
            if not g[k]:
                del g[k]
        if "textures" not in g:
            del g["samplers"]
        path.parent.mkdir(parents=True, exist_ok=True)
        bin_path.write_bytes(bytes(blob))
        path.write_text(json.dumps(g, indent=1))
        return self.triangle_count()
