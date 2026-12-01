#!/usr/bin/env python3
"""Measure how NATURALLY a checkpoint stands in the DOWN eval: while the
body is upright, how far apart are the feet (tangent split), and how far
is the feet midpoint from the torso? Lower = more natural upright stand.

  RL_FILTER_ALPHA=0.45 python3 natural_eval.py --ckpt rl3_best.pt
"""
import argparse
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, 'env_server')
OBS, NP = 53, 12
P_TORSO, P_FOOTL, P_FOOTR = 0, 10, 11


class Env:
    """Minimal env_server protocol client (cmd 3/1/5/9), world count 1."""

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
        self.p.stdin.write(b'\x01' + np.asarray(a, dtype=np.float32).tobytes())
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
    splits, offsets = [], []
    try:
        obs = env.eval_begin(0)  # DOWN
        ref = None
        for t in range(3456):
            with torch.no_grad():
                o = torch.as_tensor(norm.norm(obs[None]))
                a = model.actor(o).numpy()
            obs, done = env.step(a[0])
            ps = env.poses()
            if ref is None and t >= 30:
                ref = ps[P_TORSO][2]  # standing torso angle reference
            if ref is not None and t > 300:  # skip the initial stand
                tx, ty, ta = ps[P_TORSO]
                if abs(wrap(ta - ref)) < 0.3 and ty < 440:
                    lx, rx = ps[P_FOOTL][0], ps[P_FOOTR][0]
                    splits.append(abs(lx - rx))
                    offsets.append(abs((lx + rx) / 2 - tx))
            if done:
                break
    finally:
        env.close()

    if splits:
        s = np.array(splits)
        o = np.array(offsets)
        print(f'{os.path.basename(args.ckpt)}: upright_frames {len(s)} '
              f'foot_split mean {s.mean():.1f}px '
              f'feet_vs_torso mean {o.mean():.1f}px '
              f'split<15px {(s < 15).mean() * 100:.0f}%')
    else:
        print(f'{os.path.basename(args.ckpt)}: no upright frames found')
    return 0


if __name__ == '__main__':
    sys.exit(main())
