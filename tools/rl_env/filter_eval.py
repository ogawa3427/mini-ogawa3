#!/usr/bin/env python3
"""Sweep the inference-side action low-pass (RL_FILTER_ALPHA) on a trained
checkpoint: full 3-scenario KPI eval per alpha, no retraining.

  python3 filter_eval.py --ckpt rl_best.pt --alphas 1.0 0.5 0.35 0.25
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(HERE, 'rl_best.pt'))
    ap.add_argument('--alphas', type=float, nargs='+',
                    default=[1.0, 0.5, 0.35, 0.25])
    args = ap.parse_args()

    import torch
    from ppo import ActorCritic, ObsNorm, EnvProc, run_eval

    ck = torch.load(args.ckpt, weights_only=False)
    model = ActorCritic()
    model.load_state_dict(ck['model'])
    model.eval()
    norm = ObsNorm()
    norm.mean, norm.var, norm.n = ck['mean'], ck['var'], ck['n']

    for alpha in args.alphas:
        os.environ['RL_FILTER_ALPHA'] = str(alpha)
        ev = EnvProc(1)
        try:
            tot, rows = run_eval(ev, model, norm, 'cpu')
        finally:
            ev.close()
        print(f'alpha {alpha}: KPI total {tot} rows {rows}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
