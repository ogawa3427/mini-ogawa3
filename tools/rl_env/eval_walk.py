#!/usr/bin/env python3
"""Standalone walk-task evaluation of a checkpoint: the same
protocol as ppo.py's run_walk_eval (K=8 episodes per standing
gravity mode 1/3, 20 s each, deterministic mean policy) -- mean
+tangent distance travelled while upright, fall count, upright
fraction.

  RL_TASK=walk RL_FILTER_ALPHA=0.45 python3 eval_walk.py --ckpt rl8_best.pt
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--episodes', type=int, default=8)
    args = ap.parse_args()

    import torch
    from ppo import ActorCritic, ObsNorm, EnvProc, run_walk_eval

    ck = torch.load(args.ckpt, weights_only=False)
    model = ActorCritic()
    model.load_state_dict(ck['model'])
    model.eval()
    norm = ObsNorm()
    norm.mean, norm.var, norm.n = ck['mean'], ck['var'], ck['n']

    ev = EnvProc(1)
    try:
        score, rows = run_walk_eval(ev, model, norm, 'cpu',
                                    episodes=args.episodes)
    finally:
        ev.close()
    print(f'{os.path.basename(args.ckpt)}: WALK score {score:.1f} '
          f'rows {rows}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
