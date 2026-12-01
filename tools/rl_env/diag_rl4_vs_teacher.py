#!/usr/bin/env python3
"""Diagnostic: how far is rl4_best's RAW actor mean from the teacher's
actions on standing states? PPO actors are unbounded (the env clamps
actions to [-1,1]), so a plain MSE against teacher targets in [-1,1]
can be enormous even when the clamped behaviour is identical. This
motivated the tanh squash in the aux-BC loss (rl7 collapse, iter 0
aux = 52.1).

  RL_FILTER_ALPHA=0.45 python3 diag_rl4_vs_teacher.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    import torch
    from ppo import ActorCritic, ObsNorm, EnvProc

    ck = torch.load(os.path.join(HERE, 'rl4_best.pt'), weights_only=False)
    m = ActorCritic()
    m.load_state_dict(ck['model'])
    m.eval()
    norm = ObsNorm()
    norm.mean, norm.var, norm.n = ck['mean'], ck['var'], ck['n']
    ep = EnvProc(16)
    try:
        obs = np.stack([ep.reset(w, 1, 5000 + w) for w in range(16)])
        ta, tm = ep.teacher_query()
        with torch.no_grad():
            mean = m.actor(torch.as_tensor(norm.norm(obs))).numpy()
        print('mask:', tm.astype(int))
        print(f'raw mean range: {mean.min():.2f} .. {mean.max():.2f}')
        per = ((mean - ta) ** 2).mean(-1)
        pert = ((np.tanh(mean) - ta) ** 2).mean(-1)
        perc = ((np.clip(mean, -1, 1) - ta) ** 2).mean(-1)
        sel = tm > 0
        print(f'MSE raw   (masked mean): {per[sel].mean():.4f}')
        print(f'MSE tanh  (masked mean): {pert[sel].mean():.4f}')
        print(f'MSE clip  (masked mean): {perc[sel].mean():.4f}')
    finally:
        ep.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
