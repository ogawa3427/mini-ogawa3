#!/usr/bin/env python3
"""Render the current RL policy's movement as a GIF for the viewer.

Loads a PPO checkpoint (default rl_last.pt = the policy as it is
RIGHT NOW, mid-training), replays the GA DOWN eval scenario in the
env server (standing -> poke at 3 s -> fall -> get-up attempt ->
poke at 19 s), captures part poses via protocol cmd 5, and draws
them with PIL in the c20 palette. The full eval is also scored with
the GA's KPI scorer so the viewer shows a comparable number.

Usage: rl_anim.py [--ckpt rl_last.pt] [--out rl_latest.gif]
                  [--publish] [--capture-sec 24]
Prints one JSON line with iter / KPI rows / gif path.
"""
import argparse, json, math, os, struct, subprocess, sys, time
from datetime import datetime, timedelta, timezone
import numpy as np

JST = timezone(timedelta(hours=9))

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
BIN = os.path.join(HERE, 'env_server')
NJ, OBS, NP = 11, 53, 12
BOARD = 'https://muse-body.rst34shimizuku.workers.dev'
KEY = 'YOURKEY'

# part enum order in env_server.cpp; (w, h) or ('c', r); c20 palette
PARTS = [
    (30, 54, (122, 74, 33)),    # TORSO  brown knit vest
    ('c', 17, (43, 43, 48)),    # HEAD   black bob hair
    (9, 26, (126, 195, 232)),   # UARML  light-blue shirt
    (9, 26, (126, 195, 232)),   # UARMR
    (8, 24, (242, 201, 160)),   # FARML  skin
    (8, 24, (242, 201, 160)),   # FARMR
    (11, 27, (35, 35, 42)),     # THIGHL black slacks
    (11, 27, (35, 35, 42)),     # THIGHR
    (10, 26, (35, 35, 42)),     # SHINL
    (10, 26, (35, 35, 42)),     # SHINR
    (30, 7, (107, 68, 35)),     # FOOTL  brown loafers
    (30, 7, (107, 68, 35)),     # FOOTR
]
ORDER = [10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1]  # feet -> head


class Env:
    def __init__(self):
        self.p = subprocess.Popen([BIN, '1'], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE)

    def _rd(self, n):
        b = self.p.stdout.read(n)
        if len(b) != n:
            raise RuntimeError('env server died')
        return b

    def eval_begin(self, scen):
        self.p.stdin.write(struct.pack('<Bi', 3, scen))
        self.p.stdin.flush()
        return np.frombuffer(self._rd(OBS * 4), dtype=np.float32).copy()

    def step(self, a):
        self.p.stdin.write(b'\x01' + np.tile(a, (1, 1)).astype(np.float32).tobytes())
        self.p.stdin.flush()
        obs = np.frombuffer(self._rd(OBS * 4), dtype=np.float32).copy()
        self._rd(4)
        done = self._rd(1)[0]
        return obs, done

    def poses(self):
        self.p.stdin.write(b'\x05')
        self.p.stdin.flush()
        return np.frombuffer(self._rd(NP * 3 * 4), dtype=np.float32).reshape(NP, 3).copy()

    def eval_log(self):
        self.p.stdin.write(b'\x04')
        self.p.stdin.flush()
        ln = struct.unpack('<I', self._rd(4))[0]
        return self._rd(ln).decode()

    def close(self):
        try:
            self.p.stdin.write(b'\x09')
            self.p.stdin.flush()
        except Exception:
            pass


def draw_frame(poses):
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (270, 480), (13, 17, 23))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 472, 269, 479], fill=(48, 54, 61))      # floor
    d.rectangle([0, 0, 7, 479], fill=(48, 54, 61))          # left wall
    d.rectangle([262, 0, 269, 479], fill=(48, 54, 61))      # right wall
    d.rectangle([0, 0, 269, 7], fill=(48, 54, 61))          # ceiling
    for idx in ORDER:
        w, h, col = PARTS[idx]
        x, y, a = poses[idx]
        if not np.isfinite([x, y, a]).all():
            continue
        if w == 'c':
            d.ellipse([x - h, y - h, x + h, y + h], fill=col)
        else:
            ca, sa = math.cos(a), math.sin(a)
            pts = []
            for lx, ly in ((-w / 2, -h / 2), (w / 2, -h / 2),
                           (w / 2, h / 2), (-w / 2, h / 2)):
                pts.append((x + lx * ca - ly * sa, y + lx * sa + ly * ca))
            d.polygon(pts, fill=col)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(HERE, 'rl_last.pt'))
    ap.add_argument('--out', default=os.path.join(HERE, 'rl_latest.gif'))
    ap.add_argument('--capture-sec', type=float, default=24.0)
    ap.add_argument('--publish', action='store_true')
    args = ap.parse_args()

    import torch
    from ppo import ActorCritic, ObsNorm
    ck = torch.load(args.ckpt, weights_only=False)
    model = ActorCritic()
    model.load_state_dict(ck['model'])
    model.eval()
    norm = ObsNorm()
    norm.mean, norm.var, norm.n = ck['mean'], ck['var'], ck['n']

    env = Env()
    frames = []
    cap_steps = int(args.capture_sec * 60)
    try:
        obs = env.eval_begin(0)  # DOWN
        for t in range(3456):
            with torch.no_grad():
                o = torch.as_tensor(norm.norm(obs[None]))
                a = model.actor(o).numpy()
            obs, done = env.step(a[0])
            if t < cap_steps and t % 3 == 0:
                frames.append(draw_frame(env.poses()))
            if done:
                break
        log = env.eval_log()
    finally:
        env.close()

    import ga_tune
    # score_output works on one scenario's log; the DOWN eval log is
    # what we captured. ROT scores come from rl_progress.log instead.
    down_score = ga_tune.score_output(log, 2)

    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=50, loop=0)
    status = {
        'iter': ck.get('iter'),
        'ckpt': os.path.basename(args.ckpt),
        'down_score': round(down_score, 1),
        'updated': datetime.now(JST).strftime('%Y-%m-%d %H:%M:%S'),
        'gif': os.path.basename(args.out),
    }
    # Latest full eval (all 3 scenarios) from the trainer's own log.
    base = os.path.basename(args.ckpt)
    logname = base[:-8] + '_progress.log' if base.endswith('_last.pt') \
        else 'rl_progress.log'
    plog = os.path.join(HERE, logname)
    if os.path.exists(plog):
        import re
        txt = open(plog).read()
        m = re.findall(r'eval iter (\d+): KPI total (-?[\d.]+) (\[.*?\])', txt)
        if m:
            status['eval_iter'] = int(m[-1][0])
            status['eval_total'] = float(m[-1][1])
            status['eval_rows'] = m[-1][2]
        lines = [l for l in txt.strip().split('\n') if l.startswith('iter ')]
        if lines:
            status['train_line'] = lines[-1]
        status['training'] = (time.time() - os.path.getmtime(plog)) < 180

    if args.publish:
        import urllib.request
        gif = open(args.out, 'rb').read()
        req = urllib.request.Request(
            f'{BOARD}/rl/gif?k={KEY}', data=gif, method='POST',
            headers={'Content-Type': 'image/gif',
                     'User-Agent': 'curl/8.0'})
        urllib.request.urlopen(req, timeout=60).read()
        req = urllib.request.Request(
            f'{BOARD}/rl/status?k={KEY}',
            data=json.dumps(status).encode(), method='POST',
            headers={'Content-Type': 'application/json',
                     'User-Agent': 'curl/8.0'})
        urllib.request.urlopen(req, timeout=30).read()
        status['published'] = True

    print(json.dumps(status))
    return 0


if __name__ == '__main__':
    sys.exit(main())
