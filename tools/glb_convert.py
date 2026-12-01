#!/usr/bin/env python3
"""ogawa_c20.glb -> compact device model (MDL2) for the StickS3 scratch 3D engine.

- Bakes scene-graph world transforms into vertices (engine v1 uses one model matrix).
- Positions quantized to int16 against the model bbox.
- Per-face: RGB565 color (material baseColorFactor, linear -> sRGB) + int8 flat normal.

MDL1 layout (little endian):
  char[4] magic "MDL2"
  u32 vert_count, u32 tri_count
  f32 center[3], f32 inv_scale   (world = center + q * inv_scale)
  verts:  i16 x,y,z * vert_count
  tris:   u16 i0,i1,i2, u16 color565, i8 nx,ny,nz, u8 flags, u8 alpha, u8 pad  * tri_count
"""
import json
import math
import struct
import sys

import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else "ogawa_c20.glb"
OUT_BIN = sys.argv[2] if len(sys.argv) > 2 else "model_c20.mdl"
OUT_H = sys.argv[3] if len(sys.argv) > 3 else "model_c20.h"
CELL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0  # vertex-clustering cell size (0 = off)
OUT6 = sys.argv[5] if len(sys.argv) > 5 else ""  # optional MDL6 output prefix (segment ids)
OUT7 = sys.argv[6] if len(sys.argv) > 6 else ""  # optional MDL7 output prefix (MDL6 + skin blend)


def load_glb(path):
    data = open(path, "rb").read()
    assert data[:4] == b"glTF"
    clen, _ = struct.unpack("<I4s", data[12:20])
    js = json.loads(data[20:20 + clen])
    off = 20 + clen
    blen, _ = struct.unpack("<I4s", data[off:off + 8])
    bin_chunk = data[off + 8:off + 8 + blen]
    return js, bin_chunk


def accessor(js, bin_chunk, idx):
    acc = js["accessors"][idx]
    bv = js["bufferViews"][acc["bufferView"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[acc["componentType"]]
    arr = np.frombuffer(bin_chunk, dtype=dt, count=acc["count"] * ncomp, offset=start)
    return arr.reshape(acc["count"], ncomp) if ncomp > 1 else arr


def node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
    t = n.get("translation", [0, 0, 0])
    r = n.get("rotation", [0, 0, 0, 1])
    s = n.get("scale", [1, 1, 1])
    x, y, z, w = r
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
        [0, 0, 0, 1]], dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = rot[:3, :3] @ np.diag(s)
    m[:3, 3] = t
    return m


def srgb(c):
    return c / 12.92 if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055


def main():
    js, bin_chunk = load_glb(SRC)
    nodes = js["nodes"]

    world = {}

    def walk(i, parent):
        m = parent @ node_matrix(nodes[i])
        world[i] = m
        for c in nodes[i].get("children", []):
            walk(c, m)

    for r in js["scenes"][0]["nodes"]:
        walk(r, np.eye(4))

    verts = []          # world-space float positions
    tris = []           # (i0, i1, i2, color565, nx, ny, nz)
    prims_meta = []     # (base, count, rgba_linear, world bbox lo, hi) for arm labeling
    for ni, n in enumerate(nodes):
        if "mesh" not in n:
            continue
        m = world[ni]
        nmat = np.linalg.inv(m[:3, :3]).T
        for prim in js["meshes"][n["mesh"]]["primitives"]:
            pos = accessor(js, bin_chunk, prim["attributes"]["POSITION"]).astype(np.float64)
            pos = pos @ m[:3, :3].T + m[:3, 3]
            base = len(verts)
            verts.extend(pos.tolist())
            _mat = js["materials"][prim["material"]] if "material" in prim else {}
            _rgba = _mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])
            prims_meta.append((base, len(pos), _rgba, pos.min(axis=0), pos.max(axis=0)))
            if "indices" in prim:
                idx = accessor(js, bin_chunk, prim["indices"]).astype(np.int64)
            else:
                idx = np.arange(len(pos), dtype=np.int64)
            mat = js["materials"][prim["material"]] if "material" in prim else {}
            dbl = 1 if mat.get("doubleSided") else 0
            rgba = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])
            r8, g8, b8 = (max(0, min(255, round(srgb(c) * 255))) for c in rgba[:3])
            color = ((r8 >> 3) << 11) | ((g8 >> 2) << 5) | (b8 >> 3)
            alpha8 = int(round(rgba[3] * 255)) if len(rgba) > 3 else 255
            P = np.array(pos)
            for a, b, c in idx.reshape(-1, 3):
                nrm = np.cross(P[b] - P[a], P[c] - P[a])
                ln = np.linalg.norm(nrm)
                nrm = nrm / ln if ln > 0 else np.array([0.0, 0.0, 1.0])
                tris.append((base + a, base + b, base + c, color,
                             int(round(nrm[0] * 127)), int(round(nrm[1] * 127)), int(round(nrm[2] * 127)), dbl, alpha8))
    V = np.array(verts)
    # --- arm labeling (MDL3): arms are whole meshes (sleeves + hands).
    # Position-based weights split sleeve vs skin by |x| and produced a
    # "ghost arm" artifact, so label by mesh color + bbox instead.
    arm_side = np.zeros(len(V), dtype=np.int64)  # -1 left, +1 right, 0 none
    leg_side = np.zeros(len(V), dtype=np.int64)
    _bc = (V.min(axis=0) + V.max(axis=0)) / 2
    for (base, count, rgba, lo, hi) in prims_meta:
        c = (lo + hi) / 2 - _bc
        size = hi - lo
        r, g, b = rgba[0], rgba[1], rgba[2]
        sleeve = b >= 0.85 and r <= 0.65 and abs(c[0]) >= 0.10 and -0.16 <= c[1] <= 0.08 and size[1] >= 0.03
        hand = r >= 0.9 and 0.7 <= g <= 0.85 and b >= 0.75 and abs(c[0]) >= 0.10 and c[1] <= -0.10
        if sleeve or hand:
            arm_side[base:base + count] = 1 if c[0] > 0 else -1
        leg = c[1] <= -0.18 and max(r, g, b) <= 0.12 and abs(c[0]) <= 0.08
        if leg:
            leg_side[base:base + count] = 1 if c[0] > 0 else -1
    print(f"arm verts labeled: {(arm_side != 0).sum()}, leg verts labeled: {(leg_side != 0).sum()}")
    # --- segment ids (MDL6): which rigid part each vertex skins to.
    # 0 torso, 1 head, 2/3 upper arm L/R, 4/5 forearm L/R, 6/7 thigh
    # L/R, 8/9 shin L/R, 10/11 foot L/R (v10 firmware Part enum order).
    loc = V - _bc
    seg = np.zeros(len(V), dtype=np.int64)
    for (base, count, rgba, lo, hi) in prims_meta:
        c = (lo + hi) / 2 - _bc
        if c[1] >= 0.16:
            seg[base:base + count] = 1
    armv = arm_side != 0
    upper = loc[:, 1] > -0.04
    m_ = armv & upper
    seg[m_] = np.where(arm_side[m_] < 0, 2, 3)
    m_ = armv & ~upper
    seg[m_] = np.where(arm_side[m_] < 0, 4, 5)
    legv = leg_side != 0
    thigh = loc[:, 1] > -0.30
    shin = (~thigh) & (loc[:, 1] > -0.42)
    m_ = legv & thigh
    seg[m_] = np.where(leg_side[m_] < 0, 6, 7)
    m_ = legv & shin
    seg[m_] = np.where(leg_side[m_] < 0, 8, 9)
    m_ = legv & ~thigh & ~shin
    seg[m_] = np.where(leg_side[m_] < 0, 10, 11)
    # feet may escape the dark-leg rule (shoe color): catch by position
    footv = (seg == 0) & (loc[:, 1] <= -0.42) & (np.abs(loc[:, 0]) <= 0.10)
    seg[footv] = np.where(loc[footv, 0] < 0, 10, 11)
    print("segment verts:", {int(x): int((seg == x).sum()) for x in range(12)})
    # (MDL7 joint table lives at the weight bake below, in
    # rest-pose world px -- see SEG7 / JOINTS7 there.)
    if CELL > 0:
        # Vertex-clustering decimation: merge verts sharing a grid cell
        # (representative = centroid), drop degenerate tris, recompute normals.
        lo0 = V.min(axis=0)
        # non-uniform: keep the head/face region fine, cluster the body coarser
        cellv = np.where(V[:, 1] > 0.49, CELL, CELL * 1.75)
        # NOTE: pivot-local clustering refinement was tried (finer
        # cells near joints) and rejected: on this chibi model the
        # joint bands cover much of the body, so tri count grew
        # +40..70% for little visual gain. The blend bands in
        # JOINTS7 do the work instead.
        keys = np.floor((V - lo0) / cellv[:, None]).astype(np.int64)
        # never merge across part labels: a shared cluster would drag
        # body verts with the arm/leg (the "ghost" artifact)
        key_t = [(tuple(k), int(arm_side[i]), int(leg_side[i]), int(seg[i])) for i, k in enumerate(keys)]
        clusters = {}
        for i, k in enumerate(key_t):
            clusters.setdefault(k, []).append(i)
        remap = np.zeros(len(V), dtype=np.int64)
        new_verts = []
        new_arm = []
        new_leg = []
        new_seg = []
        for k, members in clusters.items():
            remap[members] = len(new_verts)
            new_verts.append(V[members].mean(axis=0))
            sides = arm_side[members]
            nz = sides[sides != 0]
            new_arm.append(int(nz[0]) if len(nz) else 0)
            sides = leg_side[members]
            nz = sides[sides != 0]
            new_leg.append(int(nz[0]) if len(nz) else 0)
            new_seg.append(int(seg[members[0]]))
        V = np.array(new_verts)
        arm_side = np.array(new_arm, dtype=np.int64)
        leg_side = np.array(new_leg, dtype=np.int64)
        seg = np.array(new_seg, dtype=np.int64)
        NV = np.array(V)
        new_tris = []
        for (a, b, c, color, _nx, _ny, _nz, dbl, alpha8) in tris:
            a, b, c = remap[a], remap[b], remap[c]
            if a == b or b == c or a == c:
                continue
            nrm = np.cross(NV[b] - NV[a], NV[c] - NV[a])
            ln = np.linalg.norm(nrm)
            if ln < 1e-9:
                continue
            nrm = nrm / ln
            new_tris.append((a, b, c, color,
                             int(round(nrm[0] * 127)), int(round(nrm[1] * 127)), int(round(nrm[2] * 127)), dbl, alpha8))
        print(f"decimation cell={CELL}: verts {len(remap)} -> {len(V)}, tris {len(tris)} -> {len(new_tris)}")
        tris = new_tris
    lo, hi = V.min(axis=0), V.max(axis=0)
    center = (lo + hi) / 2
    scale = (hi - lo).max() / 2.0
    q = np.round((V - center) / scale * 32767).astype(np.int16)

    # per-vertex part weights (int8): side * joint fade * 127
    local_y = V[:, 1] - center[1]
    fade = np.clip((0.14 - local_y) / 0.08, 0, 1)
    arm_w = (arm_side * fade * 127).astype(np.int8)
    leg_fade = np.clip((-0.10 - local_y) / 0.08, 0, 1)
    leg_w = (leg_side * leg_fade * 127).astype(np.int8)
    # knee weights (MDL5): same side as the leg, fading in below the
    # knee line (local y -0.27 -> -0.33); the firmware rotates these
    # verts around the knee pivot at y=-0.30 (hip -0.16, feet -0.445)
    knee_fade = np.clip((-0.27 - local_y) / 0.06, 0, 1)
    knee_w = (leg_side * knee_fade * 127).astype(np.int8)

    with open(OUT_BIN, "wb") as f:
        f.write(b"MDL5")
        f.write(struct.pack("<II", len(q), len(tris)))
        f.write(struct.pack("<3f", *center))
        f.write(struct.pack("<f", scale / 32767.0))
        f.write(q.astype("<i2").tobytes())
        for t in tris:
            f.write(struct.pack("<3H H 3b B B B", t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], 0))
        f.write(arm_w.tobytes())
        f.write(leg_w.tobytes())
        f.write(knee_w.tobytes())

    raw = open(OUT_BIN, "rb").read()
    with open(OUT_H, "w") as f:
        f.write("// generated by tools/glb_convert.py - do not edit\n")
        f.write(f"// verts={len(q)} tris={len(tris)} center=({center[0]:.4f},{center[1]:.4f},{center[2]:.4f}) scale={scale:.4f}\n")
        f.write("#pragma once\n#include <stdint.h>\n")
        f.write(f"static const uint8_t kModelC20[{len(raw)}] = {{\n")
        for i in range(0, len(raw), 20):
            f.write(",".join(str(b) for b in raw[i:i + 20]) + ",\n")
        f.write("};\n")

    # --- skin blend weights (MDL7): smooth skinning across joints.
    # Hard per-vertex segment ids make every bend separate on the
    # outside and pinch on the inside (background holes, jagged
    # notches -- the "lotus root" look). For each vertex near a
    # joint, emit the segment across the joint (seg2) and a blend
    # weight peaking at 0.5 ON the joint line.
    #
    # FW 100111 rebake: the FW 100110 bake measured the weight by
    # 3D distance to the child segment's render ANCHOR (its centre)
    # with radii up to 0.13 model units (~27 px) -- larger than the
    # limb segments themselves (24-27 px). Audit of that bake:
    # EVERY limb vertex sat in some band with mean weight
    # 0.35-0.45, so ~40% of every bend dissolved into rubber smear
    # across whole segments (the "gummy" look). The weight is now
    # a function of the vertex's AXIAL distance from the true
    # joint line in rest-pose world px (mirroring the calibrated
    # geometry of tools/skin_check.py): 0.5 at the joint, smooth-
    # step to 0 at +-R_ax along the limb, gated to R_rad around
    # the limb axis. Segment middles stay rigid; only joints whose
    # pair contains the vertex's own segment are considered; the
    # strongest wins.
    # seg -> (spawn centre rel hip, render anchor (x, y), px/unit)
    SEG7 = [
        ((0, -27), (0.000, 0.0275), 144.0),
        ((0, -70), (0.000, 0.326), 144.0),
        ((-19, -35), (-0.132, 0.083), 144.0),
        ((19, -35), (0.132, 0.083), 144.0),
        ((-19, -9), (-0.132, -0.0975), 144.0),
        ((19, -9), (0.132, -0.0975), 144.0),
        ((-8, 14), (-0.038, -0.227), 208.8),
        ((8, 14), (0.038, -0.227), 208.8),
        ((-8, 41), (-0.038, -0.356), 208.8),
        ((8, 41), (0.038, -0.356), 208.8),
        ((-8, 56), (-0.038, -0.428), 208.8),
        ((8, 56), (0.038, -0.428), 208.8),
    ]
    # (parent seg, child seg, pivot rel hip, axial radius, radial gate)
    JOINTS7 = [
        (0, 1, (0, -54), 9.0, 20.0),      # neck
        (0, 2, (-17, -48), 10.0, 16.0),   # shoulder L
        (0, 3, (17, -48), 10.0, 16.0),    # shoulder R
        (2, 4, (-19, -22), 10.0, 12.0),   # elbow L
        (3, 5, (19, -22), 10.0, 12.0),    # elbow R
        (0, 6, (-8, 0), 11.0, 22.0),      # hip L
        (0, 7, (8, 0), 11.0, 22.0),       # hip R
        (6, 8, (-8, 27), 11.0, 14.0),     # knee L
        (7, 9, (8, 27), 11.0, 14.0),      # knee R
        (8, 10, (-8, 54), 8.0, 12.0),     # ankle L
        (9, 11, (8, 54), 8.0, 12.0),      # ankle R
    ]
    locf = V - center
    Wrest = np.zeros((len(V), 2))
    for i in range(len(V)):
        (sp, an, ppu) = SEG7[int(seg[i])]
        Wrest[i, 0] = sp[0] + (locf[i, 0] - an[0]) * ppu
        Wrest[i, 1] = sp[1] - (locf[i, 1] - an[1]) * ppu
    seg2 = np.full(len(V), 255, dtype=np.uint8)
    w2 = np.zeros(len(V), dtype=np.uint8)
    for i in range(len(V)):
        bw, bo = 0.0, 255
        s = int(seg[i])
        for (pa, ch, piv, rax, rrad) in JOINTS7:
            if s != pa and s != ch:
                continue
            cs = SEG7[ch][0]
            axv = (cs[0] - piv[0], cs[1] - piv[1])
            aln = math.hypot(axv[0], axv[1])
            axv = (axv[0] / aln, axv[1] / aln)
            rx = Wrest[i, 0] - piv[0]
            ry = Wrest[i, 1] - piv[1]
            axial = rx * axv[0] + ry * axv[1]
            if abs(axial) >= rax:
                continue
            radial = math.hypot(rx - axial * axv[0], ry - axial * axv[1])
            if radial >= rrad:
                continue
            t = abs(axial) / rax
            w = 0.5 * (1.0 - t * t * (3.0 - 2.0 * t))
            if w > bw:
                bw, bo = w, (ch if s == pa else pa)
        if bo != 255:
            seg2[i] = bo
            w2[i] = int(round(bw * 255))
    print(f"skin blend: {(w2 > 0).sum()} band verts / {len(V)}")

    if OUT6:
        with open(OUT6 + ".mdl", "wb") as f:
            f.write(b"MDL6")
            f.write(struct.pack("<II", len(q), len(tris)))
            f.write(struct.pack("<3f", *center))
            f.write(struct.pack("<f", scale / 32767.0))
            f.write(q.astype("<i2").tobytes())
            for t in tris:
                f.write(struct.pack("<3H H 3b B B B", t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], 0))
            f.write(arm_w.tobytes())
            f.write(leg_w.tobytes())
            f.write(knee_w.tobytes())
            f.write(seg.astype(np.uint8).tobytes())
        raw6 = open(OUT6 + ".mdl", "rb").read()
        with open(OUT6 + ".h", "w") as f:
            f.write("// generated by tools/glb_convert.py - do not edit (MDL6, v10 segments)\n")
            f.write("#pragma once\n#include <stdint.h>\n")
            f.write(f"static const uint8_t kModelC20Mdl6[{len(raw6)}] = {{\n")
            for i in range(0, len(raw6), 20):
                f.write(",".join(str(b) for b in raw6[i:i + 20]) + ",\n")
            f.write("};\n")
        print(f"{OUT6}.mdl: {len(raw6)} bytes (MDL6)")

    if OUT7:
        with open(OUT7 + ".mdl", "wb") as f:
            f.write(b"MDL7")
            f.write(struct.pack("<II", len(q), len(tris)))
            f.write(struct.pack("<3f", *center))
            f.write(struct.pack("<f", scale / 32767.0))
            f.write(q.astype("<i2").tobytes())
            for t in tris:
                f.write(struct.pack("<3H H 3b B B B", t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], 0))
            f.write(arm_w.tobytes())
            f.write(leg_w.tobytes())
            f.write(knee_w.tobytes())
            f.write(seg.astype(np.uint8).tobytes())
            f.write(seg2.tobytes())
            f.write(w2.tobytes())
        raw7 = open(OUT7 + ".mdl", "rb").read()
        with open(OUT7 + ".h", "w") as f:
            f.write("// generated by tools/glb_convert.py - do not edit (MDL7, v10 segments + skin blend)\n")
            f.write("#pragma once\n#include <stdint.h>\n")
            f.write(f"static const uint8_t kModelC20Mdl7[{len(raw7)}] = {{\n")
            for i in range(0, len(raw7), 20):
                f.write(",".join(str(b) for b in raw7[i:i + 20]) + ",\n")
            f.write("};\n")
        print(f"{OUT7}.mdl: {len(raw7)} bytes (MDL7)")

    import os
    print(f"verts={len(q)} tris={len(tris)}")
    print(f"bbox lo={lo.round(3)} hi={hi.round(3)} center={center.round(3)} half={scale:.3f}")
    print(f"{OUT_BIN}: {os.path.getsize(OUT_BIN)} bytes")


if __name__ == "__main__":
    main()
