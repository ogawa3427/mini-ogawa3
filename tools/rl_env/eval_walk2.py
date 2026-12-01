#!/usr/bin/env python3
"""Diagnostic companion to eval_walk.py: same episodes/seeds, but
also records NET COM displacement along +gTan and the COM tangent
excursion range (max-min) per episode. Cumulative-positive distance
(the headline metric) can be farmed by shuttling or oscillating in
place; net + range expose which behaviour the policy actually has.

  RL_TASK=walk RL_FILTER_ALPHA=0.45 python3 eval_walk2.py --ckpt walk1_best.pt
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--episodes', type=int, default=8)
    args = ap.parse_args()

    import torch
    from ppo import ActorCritic, ObsNorm, EnvProc

    ck = torch.load(args.ckpt, weights_only=False)
    model = ActorCritic()
    model.load_state_dict(ck['model'])
    model.eval()
    norm = ObsNorm()
    norm.mean, norm.var, norm.n = ck['mean'], ck['var'], ck['n']

    ev = EnvProc(1)
    try:
        with torch.no_grad():
            for mode in (1, 3):
                center_tan = 135.0 if mode == 1 else 240.0
                print(f'-- mode {mode} ({os.path.basename(args.ckpt)})')
                for ep in range(args.episodes):
                    obs = ev.reset(0, mode, 777000 + mode * 1000 + ep)
                    start = float(obs[3]) * 240.0 + center_tan
                    prev, cur = start, start
                    lo = hi = start
                    cum, up_steps, fell, steps = 0.0, 0, False, 0
                    for t in range(1201):
                        o = torch.as_tensor(norm.norm(obs[None]))
                        a = model.actor(o).cpu().numpy()[0]
                        obs_all, _, done = ev.step(np.tile(a, (ev.nw, 1)))
                        obs = obs_all[0]
                        steps = t + 1
                        th = math.atan2(float(obs[0]), float(obs[1]))
                        h = float(obs[4]) * 120.0
                        cur = float(obs[3]) * 240.0 + center_tan
                        lo, hi = min(lo, cur), max(hi, cur)
                        if abs(th) < 0.5 and h > 55.0:
                            up_steps += 1
                            if cur > prev:
                                cum += cur - prev
                        prev = cur
                        if done[0]:
                            fell = t < 1200
                            break
                    print(f'  ep{ep}: cum {cum:6.1f}  net {cur - start:+7.1f}'
                          f'  range {hi - lo:6.1f}  end-start'
                          f' [{lo - start:+.0f} .. {hi - start:+.0f}]'
                          f'  up {up_steps / max(steps, 1):.2f}'
                          f'  fell {fell}')
    finally:
        ev.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
