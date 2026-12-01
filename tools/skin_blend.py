#!/usr/bin/env python3
"""Smooth-skinning prototype for the c20 MDL6 mesh (host-side).

Mirrors tools/skin_check.py exactly, except each vertex near a joint
blends its own segment's rigid transform with the neighbouring segment's
transform (linear blend skinning, 2 bones). Weight falls off with
distance from the joint pivot at the rest pose:
  w = 0.5*(1+cos(pi*d/R)) for d < R, else 0   (R = blend radius, px)
The vertex then uses the joint with the largest weight.

Renders stand + curl poses, before (w=0) vs after, plus zoomed crops
around the right knee / right elbow in the curl pose.
Usage: python3 /tmp/skin_blend.py [out_dir]
"""
import math, os, sys
sys.path.insert(0, "/home/hatch/workspace/makotalk-sticks3-pio/tools")
import numpy as np
from PIL import Image, ImageDraw
import importlib.util
spec = importlib.util.spec_from_file_location(
    "skin_check", "/home/hatch/workspace/makotalk-sticks3-pio/tools/skin_check.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

R = 14.0  # blend radius in screen px at rest pose


def rest_world(verts, seg):
    """World pos of every vertex at the rest pose under its own segment."""
    transforms = sc.fk({})
    W = np.zeros((len(verts), 3))
    for i, v in enumerate(verts):
        (spawn, anchor, ppu) = sc.PARTS[int(seg[i])]
        pos, ang = transforms[int(seg[i])]
        lx = (v[0] - anchor[0]) * ppu
        ly = -(v[1] - anchor[1]) * ppu
        ca, sa = math.cos(ang), math.sin(ang)
        W[i] = (pos[0] + lx * ca - ly * sa, pos[1] + lx * sa + ly * ca, v[2] * ppu)
    return W


def blend_plan(verts, seg):
    """Per vertex: (other_segment or -1, weight)."""
    W0 = rest_world(verts, seg)
    piv_world = {}
    for p, c, piv, key in sc.JOINTS:
        piv_world[key] = np.array(piv, float) + sc.HIP
    other = np.full(len(verts), -1, dtype=int)
    weight = np.zeros(len(verts))
    for idx, (p, c, piv, key) in enumerate(sc.JOINTS):
        pw = piv_world[key]
        for s, o in ((p, c), (c, p)):
            m = seg == s
            d = np.linalg.norm(W0[m][:, :2] - pw, axis=1)
            w = np.where(d < R, 0.5 * (1 + np.cos(np.pi * d / R)), 0.0)
            ii = np.where(m)[0]
            upd = w > weight[ii]
            weight[ii[upd]] = w[upd]
            other[ii[upd]] = o
    return other, weight


def transform_vert(v, seg_id, transforms):
    (spawn, anchor, ppu) = sc.PARTS[int(seg_id)]
    pos, ang = transforms[int(seg_id)]
    lx = (v[0] - anchor[0]) * ppu
    ly = -(v[1] - anchor[1]) * ppu
    ca, sa = math.cos(ang), math.sin(ang)
    return np.array([pos[0] + lx * ca - ly * sa,
                     pos[1] + lx * sa + ly * ca, v[2] * ppu])


def render(verts, tris, seg, pose, path, blend=None):
    S = 2
    img = Image.new("RGB", (270 * S, 480 * S), (28, 36, 64))
    dr = ImageDraw.Draw(img)
    transforms = sc.fk(pose)
    W = np.zeros_like(verts)
    for i, v in enumerate(verts):
        w0 = transform_vert(v, seg[i], transforms)
        if blend is not None and blend[0][i] >= 0 and blend[1][i] > 0:
            w1 = transform_vert(v, blend[0][i], transforms)
            w = blend[1][i]
            W[i] = (1 - w) * w0 + w * w1
        else:
            W[i] = w0
    order = sorted(range(len(tris)),
                   key=lambda i: (W[tris[i][0]][2] + W[tris[i][1]][2] + W[tris[i][2]][2]))
    for i in order:
        a, b, c, col, al = tris[i]
        r = ((col >> 11) & 31) * 255 // 31
        g = ((col >> 5) & 63) * 255 // 63
        bl = (col & 31) * 255 // 31
        pts = [(W[a][0] * S, W[a][1] * S), (W[b][0] * S, W[b][1] * S), (W[c][0] * S, W[c][1] * S)]
        dr.polygon(pts, fill=(r, g, bl))
    img.save(path)
    print("saved", path)
    return img


def main():
    verts, tris, seg = sc.load_mdl6(
        "/home/hatch/workspace/makotalk-sticks3-pio/src/model_c20_mdl6.mdl")
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/skin_blend"
    os.makedirs(out, exist_ok=True)
    other, weight = blend_plan(verts, seg)
    print("blended verts:", int((weight > 0).sum()), "of", len(verts),
          "| max w %.2f" % weight.max(),
          "| per-seg blended:", {int(s): int(((seg == s) & (weight > 0)).sum())
                                 for s in range(12)})
    curl = {"torso": 0.35, "neck": -0.3, "hipL": 0.55, "hipR": 0.55,
            "kneeL": 0.95, "kneeR": 0.95, "ankL": -1.5, "ankR": -1.5,
            "shL": -0.5, "shR": -0.5, "elL": 0.4, "elR": 0.4}
    for name, pose in (("stand", {}), ("curl", curl)):
        render(verts, tris, seg, pose, f"{out}/{name}_before.png")
        img = render(verts, tris, seg, pose, f"{out}/{name}_after.png",
                     blend=(other, weight))
        if name == "curl":
            # zoom crops: right knee (~x 143-175, y 440-490 px at S=2 -> in
            # 270x480 coords x 143-175? knee pivot is (143, 439) at S=1...
            # crop in final-image coords (S=2): knee around (286,878)
            for label, box in (("knee", (230, 800, 380, 960)),
                               ("elbow", (300, 620, 450, 780))):
                img.crop(box).resize((450, 480)).save(f"{out}/curl_after_{label}.png")
                print("saved", f"{out}/curl_after_{label}.png")
    # before crops for comparison (re-render curl before, keep img)
    img_b = render(verts, tris, seg, curl, f"{out}/curl_before.png")
    for label, box in (("knee", (230, 800, 380, 960)),
                       ("elbow", (300, 620, 450, 780))):
        img_b.crop(box).resize((450, 480)).save(f"{out}/curl_before_{label}.png")
        print("saved", f"{out}/curl_before_{label}.png")


if __name__ == "__main__":
    main()
