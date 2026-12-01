#!/usr/bin/env python3
"""Render a WALK episode (mode 1: standing start on the bottom
floor, runway-shifted) of a checkpoint as a GIF, reusing rl_anim's
pose capture and c20-palette renderer.

Tracks the true COM from part poses + buildBody masses: reports the
while-upright +tangent distance and whether the episode fell. If
the capture runs past 15 s it is trimmed to the best continuous
15 s window (most upright frames, then most distance). Publishes
to the /rl viewer ONLY when the episode clearly walks: >= 150 px
while-upright distance with no fall (pass --publish to allow it).

  RL_TASK=walk RL_FILTER_ALPHA=0.45 python3 walk_anim.py \
      --ckpt walk1_best.pt --out walk1.gif [--publish]
"""
import argparse, json, os, struct, subprocess, sys
from datetime import datetime, timedelta, timezone
import numpy as np

JST = timezone(timedelta(hours=9))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BIN = os.path.join(HERE, 'env_server')
OBS, NP = 53, 12
BOARD = 'https://muse-body.rst34shimizuku.workers.dev'
KEY = 'YOURKEY'
# buildBody masses in part-enum order (env_server.cpp)
MASSES = np.array([5.0, 1.2, 0.4, 0.4, 0.3, 0.3,
                   0.8, 0.8, 0.6, 0.6, 0.3, 0.3])


class Env:
    def __init__(self):
        self.p = subprocess.Popen([BIN, '1'], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE)

    def _rd(self, n):
        b = self.p.stdout.read(n)
        if len(b) != n:
            raise RuntimeError('env server died')
        return b

    def reset(self, w, mode, seed):
        self.p.stdin.write(struct.pack('<Biii', 2, w, mode, seed))
        self.p.stdin.flush()
        return np.frombuffer(self._rd(OBS * 4), dtype=np.float32).copy()

    def step(self, a):
        self.p.stdin.write(b'\x01' +
                           np.asarray(a, dtype=np.float32).tobytes())
        self.p.stdin.flush()
        obs = np.frombuffer(self._rd(OBS * 4), dtype=np.float32).copy()
        self._rd(4)  # reward (unused)
        done = self._rd(1)[0]
        return obs, done

    def poses(self):
        self.p.stdin.write(b'\x05')
        self.p.stdin.flush()
        return np.frombuffer(self._rd(NP * 3 * 4),
                             dtype=np.float32).reshape(NP, 3).copy()

    def close(self):
        try:
            self.p.stdin.write(b'\x09')
            self.p.stdin.flush()
        except Exception:
            pass


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'walk1.gif'))
    ap.add_argument('--seed', type=int, default=424242)
    ap.add_argument('--publish', action='store_true')
    args = ap.parse_args()

    import torch
    from ppo import ActorCritic, ObsNorm
    from rl_anim import draw_frame

    ck = torch.load(args.ckpt, weights_only=False)
    model = ActorCritic()
    model.load_state_dict(ck['model'])
    model.eval()
    norm = ObsNorm()
    norm.mean, norm.var, norm.n = ck['mean'], ck['var'], ck['n']

    env = Env()
    frames = []        # PIL images, one per 3 steps (50 ms)
    meta = []          # (upright, com_x) per captured frame
    dist = 0.0
    fell = False
    start_x = None
    min_x = max_x = end_x = 0.0
    try:
        obs = env.reset(0, 1, args.seed)
        prev_x = None
        steps = 0
        for t in range(1201):
            with torch.no_grad():
                o = torch.as_tensor(norm.norm(obs[None]))
                a = model.actor(o).numpy()
            obs, done = env.step(a[0])
            steps = t + 1
            ps = env.poses()
            com_x = float((ps[:, 0] * MASSES).sum() / MASSES.sum())
            if start_x is None:
                start_x = min_x = max_x = com_x
            min_x, max_x, end_x = min(min_x, com_x), max(max_x, com_x), com_x
            tilt = abs(wrap(float(ps[0][2])))  # mode 1: tilt == torso a
            h = float(obs[4]) * 120.0
            upright = tilt < 0.5 and h > 55.0
            if upright and prev_x is not None and com_x > prev_x:
                dist += com_x - prev_x
            prev_x = com_x
            if t % 3 == 0:
                frames.append(draw_frame(ps))
                meta.append((upright, com_x))
            if done:
                fell = t < 1200
                break
    finally:
        env.close()

    # Trim to the best continuous 15 s (300-frame) window if longer.
    if len(frames) > 300:
        best_i, best_key = 0, None
        for i in range(len(frames) - 300 + 1):
            win = meta[i:i + 300]
            up = sum(1 for u, _ in win if u)
            d = win[-1][1] - win[0][1]
            key = (up, d)
            if best_key is None or key > best_key:
                best_key, best_i = key, i
        frames = frames[best_i:best_i + 300]

    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=50, loop=0)
    status = {
        'iter': ck.get('iter'),
        'ckpt': os.path.basename(args.ckpt),
        'updated': datetime.now(JST).strftime('%Y-%m-%d %H:%M:%S'),
        'gif': os.path.basename(args.out),
        'walk_dist_mode1': round(dist, 1),
        'walk_net_mode1': round(end_x - start_x, 1),
        'walk_range_mode1': round(max_x - min_x, 1),
        'walk_fell': fell,
        'walk_steps': steps,
        'gif_frames': len(frames),
        'published': False,
    }
    if args.publish and dist >= 150.0 and not fell:
        import urllib.request
        gif = open(args.out, 'rb').read()
        req = urllib.request.Request(
            f'{BOARD}/rl/gif?k={KEY}', data=gif, method='POST',
            headers={'Content-Type': 'image/gif',
                     'User-Agent': 'curl/8.0'})
        urllib.request.urlopen(req, timeout=60).read()
        vstatus = {
            'iter': ck.get('iter'),
            'ckpt': os.path.basename(args.ckpt),
            'updated': status['updated'],
            'gif': os.path.basename(args.out),
            'eval_total': round(end_x - start_x, 1),
            'eval_rows': f'WALK mode1: paces a {max_x - min_x:.0f}px '
                         f'range, net {end_x - start_x:+.0f}px/20s, '
                         f'cumulative +dir {dist:.0f}px, no fall',
            'train_line': f'walk policy: back-and-forth pacing across '
                          f'the floor, no fall',
            'training': False,
        }
        req = urllib.request.Request(
            f'{BOARD}/rl/status?k={KEY}',
            data=json.dumps(vstatus).encode(), method='POST',
            headers={'Content-Type': 'application/json',
                     'User-Agent': 'curl/8.0'})
        urllib.request.urlopen(req, timeout=30).read()
        status['published'] = True

    print(json.dumps(status))
    return 0


if __name__ == '__main__':
    sys.exit(main())
