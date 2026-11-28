#!/usr/bin/env python3
"""Host-side motion simulator for the StickS3 c20 character.

Replicates the firmware (v9.3) vertex pipeline exactly:
squash -> arm rotation (shoulder pivots) -> head rotation (neck pivot)
-> body yaw/pitch -> projection -> screen roll, with the same spring
constants for head/arms/squash. Motion scripts mirror the behavior
brain (exercise routine, walking) plus a scripted fall/get-up.

Usage: motion_sim.py <model.mdl> <out_dir>
Writes exercise.gif, walk.gif, fall.gif (135x240 rendered, x3 upscale).
"""
import struct, sys, os
import numpy as np
from PIL import Image, ImageDraw

W, H = 135, 240
DIST, F = 3.57, 447.9
NECK_Y = 0.13
SH_X, SH_Y = 0.115, 0.10

# ---------- model ----------
ARM_W = None  # baked weights from MDL3+, if present
LEG_W = None  # baked weights from MDL4, if present
KNEE_W = None  # baked weights from MDL5, if present

def load(path):
    global ARM_W, LEG_W, KNEE_W
    d = open(path, 'rb').read()
    assert d[:4] in (b'MDL2', b'MDL3', b'MDL4', b'MDL5')
    nv, nt = struct.unpack('<II', d[4:12])
    inv, = struct.unpack('<f', d[24:28])
    verts = np.frombuffer(d[28:28 + nv * 6], dtype='<i2').astype(np.float32).reshape(nv, 3) * inv
    tris = []
    base = 28 + nv * 6
    for i in range(nt):
        t = d[base + i * 14: base + (i + 1) * 14]
        i0, i1, i2, col = struct.unpack('<HHHH', t[:8])
        n = np.array([np.int8(t[8]), np.int8(t[9]), np.int8(t[10])], dtype=np.float32) / 127.0
        tris.append((i0, i1, i2, col, n, t[11] & 1, t[12]))
    if d[:4] in (b'MDL3', b'MDL4', b'MDL5'):
        off = base + nt * 14
        ARM_W = np.frombuffer(d[off:off + nv], dtype=np.int8).astype(np.float32) / 127.0
    if d[:4] in (b'MDL4', b'MDL5'):
        off = base + nt * 14 + nv
        LEG_W = np.frombuffer(d[off:off + nv], dtype=np.int8).astype(np.float32) / 127.0
    if d[:4] == b'MDL5':
        off = base + nt * 14 + 2 * nv
        KNEE_W = np.frombuffer(d[off:off + nv], dtype=np.int8).astype(np.float32) / 127.0
    return verts, tris

def weights(verts):
    y = verts[:, 1]
    hw = np.clip((y - 0.08) / 0.10, 0, 1)
    lw = LEG_W.copy() if LEG_W is not None else np.zeros(len(verts), dtype=np.float32)
    if ARM_W is not None:
        return hw.astype(np.float32), ARM_W.copy(), lw
    ax = np.abs(verts[:, 0])
    wx = np.clip((ax - 0.095) / 0.04, 0, 1)
    wyT = np.clip((0.18 - y) / 0.05, 0, 1)
    wyB = np.clip((y + 0.24) / 0.04, 0, 1)
    aw = wx * wyT * wyB * np.sign(verts[:, 0])
    return hw.astype(np.float32), aw.astype(np.float32), lw

# ---------- springs (firmware constants, sdt clamp 0.06, 3 substeps) ----------
class Springs:
    def __init__(self):
        self.s = dict(hR=0.0, hY=0.0, hP=0.0, sq=0.0, swL=0.0, swR=0.0, raL=0.0, raR=0.0, lgL=0.0, lgR=0.0, knL=0.0, knR=0.0, wy=0.0)
        self.v = dict(self.s)
    def step(self, tgt, dt=0.1):
        K = dict(hR=(80, 13), hY=(70, 11), hP=(80, 13), sq=(180, 20),
                 swL=(90, 13), swR=(90, 13), raL=(70, 12), raR=(70, 12),
                 lgL=(90, 13), lgR=(90, 13), knL=(110, 14), knR=(110, 14), wy=(45, 10))
        sdt = min(dt, 0.06)
        for _ in range(3):
            h = sdt / 3
            for k, (kk, cc) in K.items():
                self.v[k] += (kk * (tgt.get(k, 0.0) - self.s[k]) - cc * self.v[k]) * h
                self.s[k] += self.v[k] * h
        return self.s

# ---------- renderer ----------
def render(verts, tris, hw, aw, lw, spr, body):
    x = verts[:, 0].copy(); y = verts[:, 1].copy(); z = verts[:, 2].copy()
    y = y + body['bob']
    sq = spr['sq']
    if sq != 0:
        y = -0.445 + (y + 0.445) * (1 - sq)
        x = x * (1 + sq * 0.45); z = z * (1 + sq * 0.45)
    # legs
    for side, lgk, piv in ((-1, 'lgL', -0.053), (1, 'lgR', 0.037)):
        m = (np.sign(lw) == side) & (lw != 0)
        if not m.any(): continue
        wf = np.abs(lw[m])
        px = x[m] - piv; py = y[m] + 0.16; pz = z[m]
        sa = spr.get(lgk, 0.0) * wf; cs, sn = np.cos(sa), np.sin(sa)
        x[m] = px + piv
        y[m] = py * cs - pz * sn - 0.16
        z[m] = py * sn + pz * cs
        if KNEE_W is not None:
            km = m & (KNEE_W != 0)
            if km.any():
                idx = np.where(km)[0]
                kwf = np.abs(KNEE_W[idx])
                ka = spr.get('knL' if side < 0 else 'knR', 0.0) * kwf
                kc, ks = np.cos(ka), np.sin(ka)
                ky = y[idx] + 0.30; kz = z[idx]
                y[idx] = ky * kc - kz * ks - 0.30
                z[idx] = ky * ks + kz * kc
    # arms
    for side, swk, rak in ((-1, 'swL', 'raL'), (1, 'swR', 'raR')):
        m = (np.sign(aw) == side) & (aw != 0)
        if not m.any(): continue
        wf = np.abs(aw[m])
        px = x[m] - side * SH_X; py = y[m] - SH_Y; pz = z[m]
        sa = spr[swk] * wf; cs, sn = np.cos(sa), np.sin(sa)
        y1 = py * cs - pz * sn; z1 = py * sn + pz * cs
        ra = (-spr[rak] if side < 0 else spr[rak]) * wf; cr, sr = np.cos(ra), np.sin(ra)
        x[m] = px * cr - y1 * sr + side * SH_X
        y[m] = px * sr + y1 * cr + SH_Y
        z[m] = z1
    # head
    m = hw > 0
    if m.any():
        wf = hw[m]
        px = x[m]; py = y[m] - NECK_Y; pz = z[m]
        a1 = spr['hY'] * wf; c1, s1 = np.cos(a1), np.sin(a1)
        x1 = px * c1 + pz * s1; z1 = -px * s1 + pz * c1
        a2 = spr['hP'] * wf; c2, s2 = np.cos(a2), np.sin(a2)
        y2 = py * c2 - z1 * s2; z2 = py * s2 + z1 * c2
        a3 = spr['hR'] * wf; c3, s3 = np.cos(a3), np.sin(a3)
        x[m] = x1 * c3 - y2 * s3
        y[m] = x1 * s3 + y2 * c3 + NECK_Y
        z[m] = z2
    # body yaw/pitch
    cy, sy = np.cos(body['yaw']), np.sin(body['yaw'])
    ct, st = np.cos(body['tilt']), np.sin(body['tilt'])
    xr = x * cy + z * sy; zr = -x * sy + z * cy
    yr = y * ct - zr * st; zf = zr * ct + y * st
    zv = np.maximum(DIST - zf, 0.05)
    sx = W * 0.5 + body['offX'] + xr * F / zv
    syy = H * 0.5 + body['offY'] - yr * F / zv
    roll = body['roll']
    if roll != 0:
        cx0, cy0 = W * 0.5 + body['offX'], H * 0.5 + body['offY']
        dx, dy = sx - cx0, syy - cy0
        cr, sr = np.cos(roll), np.sin(roll)
        sx = cx0 + dx * cr - dy * sr; syy = cy0 + dx * sr + dy * cr
    # background gradient
    t = np.arange(H, dtype=np.float32) * 255 / (H - 1)
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    bg[:, :, 0] = (0x1C + (0x30 - 0x1C) * t / 255).astype(np.uint8)[:, None]
    bg[:, :, 1] = (0x26 + (0x3A - 0x26) * t / 255).astype(np.uint8)[:, None]
    bg[:, :, 2] = (0x47 + (0x63 - 0x47) * t / 255).astype(np.uint8)[:, None]
    fb = bg.astype(np.float32)
    zbuf = np.full((H, W), 1e9, dtype=np.float32)
    lx, ly, lz = 0.35, 0.75, 0.55
    for pass_ in (0, 1):
        for (i0, i1, i2, col, n, dbl, alpha) in tris:
            if (pass_ == 0) != (alpha >= 250): continue
            ax_, ay_, az_ = sx[i0], syy[i0], zv[i0]
            bx_, by_, bz_ = sx[i1], syy[i1], zv[i1]
            cx_, cy_, cz_ = sx[i2], syy[i2], zv[i2]
            area = (bx_ - ax_) * (cy_ - ay_) - (by_ - ay_) * (cx_ - ax_)
            if area > 0:
                if not dbl: continue
                bx_, cx_ = cx_, bx_; by_, cy_ = cy_, by_; bz_, cz_ = cz_, bz_
                area = -area
            if area == 0: continue
            nx = n[0] * cy + n[2] * sy; nzr = -n[0] * sy + n[2] * cy
            nyr = n[1] * ct - nzr * st; nzf = nzr * ct + n[1] * st
            diff = max(nx * lx + nyr * ly + nzf * lz, 0.0)
            s = 0.78 if diff < 0.25 else (0.9 if diff < 0.6 else 1.0)
            if nzf < 0.2: s *= 0.92
            r = min(31, int(((col >> 11) & 31) * s)); g = min(63, int(((col >> 5) & 63) * s)); b = min(31, int((col & 31) * s))
            rgb = np.array([r << 3, g << 2, b << 3], dtype=np.float32)
            x0 = max(0, int(min(ax_, bx_, cx_))); x1 = min(W - 1, int(max(ax_, bx_, cx_)))
            y0 = max(0, int(min(ay_, by_, cy_))); y1 = min(H - 1, int(max(ay_, by_, cy_)))
            if x1 < x0 or y1 < y0: continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            e0 = (xs - ax_) * (by_ - ay_) - (ys - ay_) * (bx_ - ax_)
            e1 = (xs - bx_) * (cy_ - by_) - (ys - by_) * (cx_ - bx_)
            e2 = (xs - cx_) * (ay_ - cy_) - (ys - cy_) * (ax_ - cx_)
            inside = (e0 >= 0) & (e1 >= 0) & (e2 >= 0) | (e0 <= 0) & (e1 <= 0) & (e2 <= 0)
            if not inside.any(): continue
            tot = e0 + e1 + e2
            zz = (e1 * az_ + e2 * bz_ + e0 * cz_) / tot  # barycentric depth
            sub = zbuf[y0:y1 + 1, x0:x1 + 1]
            hit = inside & (zz < sub)
            if pass_ == 0:
                if hit.any():
                    fb[y0:y1 + 1, x0:x1 + 1][hit] = rgb
                    sub[hit] = zz[hit]
            else:
                a = alpha / 255.0
                region = fb[y0:y1 + 1, x0:x1 + 1]
                region[hit] = rgb * a + region[hit] * (1 - a)
    return Image.fromarray(np.clip(fb, 0, 255).astype(np.uint8))

# ---------- motion scripts ----------
def base_body():
    return dict(offX=0.0, offY=62.0, roll=0.0, yaw=0.0, tilt=0.08, bob=0.0)

def exercise_frames(verts, tris, hw, aw, lw):
    spr = Springs(); out = []
    for f in range(90):
        t = f * 0.1; et = t
        tgt = {}; body = base_body()
        body['bob'] = np.sin(t * 1.1) * 0.006
        cap = ''
        if et < 1.2:
            tgt = dict(hP=-0.10, sq=-0.045, raL=2.3, raR=2.3); cap = 'STRETCH'
        elif et < 3.6:
            p = (et - 1.2) / 0.8
            crouch = 0.5 - 0.5 * np.cos(p * 2 * np.pi)
            body['bob'] += -0.030 * crouch
            tgt = dict(hP=0.07, swL=-1.05, swR=-1.05, knL=crouch * 1.0, knR=crouch * 1.0); cap = 'SQUATS x3'
        elif et < 5.6:
            p = (et - 3.6) * np.pi
            tgt = dict(hY=np.sin(p) * 0.28, hR=np.sin(p - np.pi / 2) * 0.10); cap = 'NECK ROLLS'
        elif et < 7.6:
            p = (et - 5.6) / 0.36
            body['bob'] += abs(np.sin(p * np.pi)) * 0.010
            body['roll'] = np.sin(p * np.pi) * 0.045
            s = np.sin(p * np.pi) * 0.5
            cs = np.cos(p * np.pi)
            tgt = dict(swL=s, swR=-s, lgL=s, lgR=-s,
                       knL=max(0.0, cs) * 0.85, knR=max(0.0, -cs) * 0.85); cap = 'MARCHING'
        else:
            k = np.sin((et - 7.6) / 1.4 * np.pi)
            tgt = dict(hP=-0.05, sq=-0.025 * (1 - (et - 7.6) / 1.4), raL=1.15 * k, raR=1.15 * k); cap = 'DEEP BREATH'
        s = spr.step(tgt)
        out.append((render(verts, tris, hw, aw, lw, s, body), 'EXERCISE - ' + cap))
    return out

def walk_frames(verts, tris, hw, aw, lw):
    spr = Springs(); out = []
    phase = 0.0
    for f in range(50):
        t = f * 0.1
        body = base_body(); tgt = {}
        if t < 0.5:
            body['offX'] = -40
        elif t < 4.0:
            u = (t - 0.5) / 3.5
            body['offX'] = -40 + 80 * (u * u * (3 - 2 * u))
            speed = 80 * 6 * u * (1 - u) / 3.5
            phase += speed * 0.125 * 0.1
            s = np.sin(phase)
            tr = (2 / np.pi) * np.arcsin(0.95 * s)  # near-triangle leg swing (v9.13)
            tgt = dict(swL=s * 0.45, swR=-s * 0.45, lgL=-tr * 0.38, lgR=tr * 0.38, knL=max(0.0, -np.cos(phase)) * 0.75, knR=max(0.0, np.cos(phase)) * 0.75, hY=0.08 * np.sin(phase * 0.5), wy=1.45)
            body['bob'] = -abs(np.sin(phase)) * 0.02
            body['roll'] = 0.025 * np.sin(phase * 2)
        else:
            body['offX'] = 40
        body['bob'] += np.sin(t * 1.1) * 0.006
        s = spr.step(tgt)
        body['yaw'] = s['wy']
        out.append((render(verts, tris, hw, aw, lw, s, body), 'WALK'))
    return out

def fall_frames(verts, tris, hw, aw, lw):
    spr = Springs(); out = []
    for f in range(55):
        t = f * 0.1
        body = base_body(); tgt = {}
        body['bob'] = np.sin(t * 1.1) * 0.006
        cap = 'STAND'
        if t < 0.7:
            pass
        elif t < 1.3:
            u = (t - 0.7) / 0.6
            body['roll'] = -1.55 * u * u
            body['offY'] = 62 + 28 * u
            body['offX'] = -14 * u
            fl = min(1.0, max(0.0, (t - 0.8) / 0.5))
            w = np.sin(t * 55) * 0.5 * fl
            tgt = dict(raL=2.2 * fl, raR=2.2 * fl, swL=w, swR=-w, hY=np.sin(t * 37) * 0.35 * fl)
            cap = 'FALLING!'
        elif t < 2.1:
            if abs(t - 1.3) < 0.05:
                spr.v['sq'] += 0.9; spr.v['hP'] += 1.4
            body['roll'] = -1.62 + 0.05 * np.sin((t - 1.3) * 10) * np.exp(-(t - 1.3) * 3)
            body['offY'] = 90; body['offX'] = -14
            cap = 'LAND / STUN'
        elif t < 3.7:
            u = (t - 2.1) / 1.6
            if u < 0.3: r = -1.62 + 0.37 * (u / 0.3)
            elif u < 0.75: r = -1.25 + 1.0 * ((u - 0.3) / 0.45)
            else: r = -0.25 + 0.25 * ((u - 0.75) / 0.25)
            body['roll'] = r
            body['offY'] = 62 + 28 * min(1.0, abs(r) / 1.62)
            body['offX'] = -14 * (1 - u)
            tgt = dict(swL=-0.7, swR=-0.7) if t < 3.3 else {}
            cap = 'GET UP'
        else:
            cap = 'STAND'
        s = spr.step(tgt)
        out.append((render(verts, tris, hw, aw, lw, s, body), 'FALL - ' + cap))
    return out

def save_gif(frames, path):
    imgs = []
    for img, cap in frames:
        big = img.resize((W * 3, H * 3), Image.NEAREST)
        d = ImageDraw.Draw(big)
        d.rectangle([0, H * 3 - 22, W * 3, H * 3], fill=(10, 14, 26))
        d.text((6, H * 3 - 17), cap, fill=(220, 230, 255))
        imgs.append(big)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=100, loop=0)
    print(path, len(imgs), 'frames')

def main():
    mdl, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    verts, tris = load(mdl)
    hw, aw, lw = weights(verts)
    print('model:', len(verts), 'verts,', len(tris), 'tris')
    save_gif(exercise_frames(verts, tris, hw, aw, lw), os.path.join(outdir, 'motion_exercise.gif'))
    save_gif(walk_frames(verts, tris, hw, aw, lw), os.path.join(outdir, 'motion_walk.gif'))
    save_gif(fall_frames(verts, tris, hw, aw, lw), os.path.join(outdir, 'motion_fall.gif'))

if __name__ == '__main__':
    main()
