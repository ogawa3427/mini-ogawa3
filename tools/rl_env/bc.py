#!/usr/bin/env python3
"""Behavior cloning pretrain from demos.npz (teacher stand/balance
segments). Trains ActorCritic.actor's deterministic mean by MSE
against the teacher actions; obs normalization stats come from the
demo set itself. Saves bc_best.pt in the exact checkpoint dict
format ppo.py --init expects (model/opt/mean/var/n/iter/best_eval).
The critic is left at its random init -- PPO trains it from scratch
during fine-tuning anyway.

Validation split is by contiguous 600-step blocks (episode-ish) to
limit leakage between train and val.

  python3 bc.py --demos demos.npz --epochs 40 --out bc_best.pt
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch
import torch.nn as nn
from ppo import ActorCritic, ObsNorm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--demos', default=os.path.join(HERE, 'demos.npz'))
    ap.add_argument('--out', default=os.path.join(HERE, 'bc_best.pt'))
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=1e-3)
    args = ap.parse_args()

    torch.set_num_threads(4)
    d = np.load(args.demos)
    obs = d['obs'].astype(np.float32)
    act = d['act'].astype(np.float32)
    n = len(obs)
    print(f'demos: {n} pairs', flush=True)

    # block split: blocks of 600, every 10th block -> val
    nblocks = (n + 599) // 600
    val_mask = np.zeros(n, dtype=bool)
    for b in range(nblocks):
        if b % 10 == 9:
            val_mask[b * 600:(b + 1) * 600] = True
    tr_o, tr_a = obs[~val_mask], act[~val_mask]
    va_o, va_a = obs[val_mask], act[val_mask]
    print(f'train {len(tr_o)} val {len(va_o)}', flush=True)

    norm = ObsNorm()
    norm.mean = tr_o.mean(axis=0).astype(np.float64)
    norm.var = tr_o.var(axis=0).astype(np.float64)
    norm.n = len(tr_o)

    model = ActorCritic()
    opt = torch.optim.Adam(model.actor.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs)
    lossf = nn.MSELoss()

    tr_on = torch.as_tensor(norm.norm(tr_o))
    tr_at = torch.as_tensor(tr_a)
    va_on = torch.as_tensor(norm.norm(va_o))
    va_at = torch.as_tensor(va_a)

    best_val = float('inf')
    best_state = None
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr_on))
        tot = 0.0
        for s in range(0, len(tr_on), args.batch):
            mb = perm[s:s + args.batch]
            pred = model.actor(tr_on[mb])
            loss = lossf(pred, tr_at[mb])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(mb)
        sched.step()
        model.eval()
        with torch.no_grad():
            vtot = 0.0
            for s in range(0, len(va_on), args.batch):
                pred = model.actor(va_on[s:s + args.batch])
                vtot += float(lossf(pred, va_at[s:s + args.batch])) * \
                    min(args.batch, len(va_on) - s)
            vloss = vtot / len(va_on)
        print(f'epoch {ep}: train MSE {tot / len(tr_on):.5f} '
              f'val MSE {vloss:.5f} ({time.time() - t0:.0f}s)', flush=True)
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    ck = {'model': model.state_dict(), 'opt': opt.state_dict(),
          'mean': norm.mean, 'var': norm.var, 'n': norm.n,
          'iter': 0, 'best_eval': -1e18}
    torch.save(ck, args.out)
    print(f'saved {args.out} (best val MSE {best_val:.5f})', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
