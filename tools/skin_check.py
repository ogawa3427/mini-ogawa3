#!/usr/bin/env python3
"""Host-side skinning check for v10: draw the MDL6 c20 mesh skinned to
the articulated body's parts (paper-doll style: each vertex follows
its part's 2D rigid transform in the screen plane).

Renders two FK poses (stand, curl) at world scale 270x480 x2.
Usage: python3 tools/skin_check.py [out_prefix]
"""
import math
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw

MDL = "src/model_c20_mdl6.mdl"
PPU_UP = 144.0    # px per model unit above the hip line
PPU_LEG = 208.8   # px per model unit below the hip line
HIP_LOCAL_Y = -0.16

# part: (spawn center rel hip px (x, y-down), anchor local (x, y-up), ppu)
HIP = np.array([135.0, 412.0])
PARTS = {
    0:  ((0, -27),   (0.000, 0.0275),  PPU_UP),    # torso
    1:  ((0, -70),   (0.000, 0.326),   PPU_UP),    # head
    2:  ((-19, -35), (-0.132, 0.083),  PPU_UP),    # upper arm L
    3:  ((19, -35),  (0.132, 0.083),   PPU_UP),    # upper arm R
    4:  ((-19, -9),  (-0.132, -0.0975), PPU_UP),   # forearm L
    5:  ((19, -9),   (0.132, -0.0975), PPU_UP),    # forearm R
    6:  ((-8, 14),   (-0.038, -0.227), PPU_LEG),   # thigh L
    7:  ((8, 14),    (0.038, -0.227),  PPU_LEG),   # thigh R
    8:  ((-8, 41),   (-0.038, -0.356), PPU_LEG),   # shin L
    9:  ((8, 41),    (0.038, -0.356),  PPU_LEG),   # shin R
    10: ((-8, 56),   (-0.038, -0.428), PPU_LEG),   # foot L
    11: ((8, 56),    (0.038, -0.428),  PPU_LEG),   # foot R
}
# joint: (parent part, child part, pivot rel hip px, pose key)
JOINTS = [
    (0, 1, (0, -54), "neck"),
    (0, 2, (-17, -48), "shL"), (0, 3, (17, -48), "shR"),
    (2, 4, (-19, -22), "elL"), (3, 5, (19, -22), "elR"),
    (0, 6, (-8, 0), "hipL"), (0, 7, (8, 0), "hipR"),
    (6, 8, (-8, 27), "kneeL"), (7, 9, (8, 27), "kneeR"),
    (8, 10, (-8, 54), "ankL"), (9, 11, (8, 54), "ankR"),
]
CHILDREN = {}
for p, c, piv, key in JOINTS:
    CHILDREN.setdefault(p, []).append((c, np.array(piv, float) + HIP, key))


def fk(pose):
    """Return {part: (world_pos, world_angle)} for a pose dict."""
    out = {0: (HIP + np.array(PARTS[0][0], float), pose.get("torso", 0.0))}

    def place(part, pos, ang):
        out[part] = (pos, ang)
        for child, piv_spawn, key in CHILDREN.get(part, []):
            ja = pose.get(key, 0.0)
            # pivot world: rotate spawn offset from parent's spawn center
            parent_spawn = HIP + np.array(PARTS[part][0], float)
            off = piv_spawn - parent_spawn
            ca, sa = math.cos(ang), math.sin(ang)
            piv_world = pos + np.array([off[0] * ca - off[1] * sa,
                                        off[0] * sa + off[1] * ca])
            child_ang = ang + ja
            coff = (HIP + np.array(PARTS[child][0], float)) - piv_spawn
            ca, sa = math.cos(child_ang), math.sin(child_ang)
            child_pos = piv_world + np.array([coff[0] * ca - coff[1] * sa,
                                              coff[0] * sa + coff[1] * ca])
            place(child, child_pos, child_ang)

    place(0, *out[0])
    return out


def load_mdl6(path):
    d = open(path, "rb").read()
    assert d[:4] == b"MDL6"
    nv, nt = struct.unpack_from("<II", d, 4)
    center = struct.unpack_from("<3f", d, 12)
    inv = struct.unpack_from("<f", d, 24)[0]
    off = 28
    q = np.frombuffer(d, dtype="<i2", count=nv * 3, offset=off).reshape(nv, 3)
    off += nv * 6
    verts = q.astype(np.float64) * inv  # model local (y up)
    tris = []
    for i in range(nt):
        a, b, c, col, nx, ny, nz, dbl, al, _ = struct.unpack_from("<3H H 3b B B B", d, off + i * 14)
        tris.append((a, b, c, col, al))
    off += nt * 14 + nv * 3
    seg = np.frombuffer(d, dtype=np.uint8, count=nv, offset=off)
    return verts, tris, seg


def render(verts, tris, seg, pose, path):
    S = 2
    img = Image.new("RGB", (270 * S, 480 * S), (28, 36, 64))
    dr = ImageDraw.Draw(img)
    transforms = fk(pose)
    W = np.zeros_like(verts)
    for i, v in enumerate(verts):
        (spawn, anchor, ppu) = PARTS[int(seg[i])]
        pos, ang = transforms[int(seg[i])]
        lx = (v[0] - anchor[0]) * ppu
        ly = -(v[1] - anchor[1]) * ppu
        ca, sa = math.cos(ang), math.sin(ang)
        W[i] = (pos[0] + lx * ca - ly * sa, pos[1] + lx * sa + ly * ca, v[2] * ppu)
    order = sorted(range(len(tris)), key=lambda i: (W[tris[i][0]][2] + W[tris[i][1]][2] + W[tris[i][2]][2]))
    for i in order:
        a, b, c, col, al = tris[i]
        r = ((col >> 11) & 31) * 255 // 31
        g = ((col >> 5) & 63) * 255 // 63
        bl = (col & 31) * 255 // 31
        pts = [(W[a][0] * S, W[a][1] * S), (W[b][0] * S, W[b][1] * S), (W[c][0] * S, W[c][1] * S)]
        dr.polygon(pts, fill=(r, g, bl))
    img.save(path)
    print("saved", path)


def main():
    verts, tris, seg = load_mdl6(MDL)
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/skin"
    render(verts, tris, seg, {}, out + "_stand.png")
    curl = {"torso": 0.35, "neck": -0.3, "hipL": 0.55, "hipR": 0.55,
            "kneeL": 0.95, "kneeR": 0.95, "ankL": -1.5, "ankR": -1.5,
            "shL": -0.5, "shR": -0.5, "elL": 0.4, "elR": 0.4}
    render(verts, tris, seg, curl, out + "_curl.png")


if __name__ == "__main__":
    main()
