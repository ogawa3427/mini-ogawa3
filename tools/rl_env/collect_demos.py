#!/usr/bin/env python3
"""Collect behavior-cloning demos from the firmware teacher.

FINDING (2026-11-30, teacher_test/poke_test): the staged get-up
collapses without its external root torque (fallen resets 1/160,
poke falls 0/40), so get-up demos would be fakes. Per the fallback
plan, demos are restricted to STAND / BALANCE segments, where the
firmware's root torque is identically zero by construction
(gRootTau is only ever nonzero in get-up mode):

  * episodes start standing (reset modes 1 / 3),
  * the teacher runs with TEACHER_ROOT=0 regardless,
  * graded poke disturbances (cmd 11) every 2.5-4 s,
  * an episode is kept ONLY if the teacher never entered get-up
    mode and never respawned -- i.e. it balanced through every
    disturbance -- and it ends in a stable hold.

Output: demos.npz with obs [N,53] float32, act [N,11] float32
(teacher joint targets mapped to [-1,1] via applyAction's mapping).

  python3 collect_demos.py --target 160000
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher_test import TeacherEnv, load_ga_env

HERE = os.path.dirname(os.path.abspath(__file__))
EP_LEN = 720  # 12 s


class DemoEnv(TeacherEnv):
    def pokef(self, w, imp):
        self.p.stdin.write(struct.pack('<Bif', 11, w, float(imp)))
        # no flush: the following step() flushes, order is preserved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=int, default=160000)
    ap.add_argument('--worlds', type=int, default=32)
    ap.add_argument('--max-episodes', type=int, default=1500)
    ap.add_argument('--out', default=os.path.join(HERE, 'demos.npz'))
    args = ap.parse_args()

    env = load_ga_env(os.path.join(HERE, '..', 'ga_best.json'))
    env['TEACHER_ROOT'] = '0'
    env['TEACHER_STIFF'] = '1'
    print('collecting with TEACHER_ROOT=0 TEACHER_STIFF=1', flush=True)
    te = DemoEnv(args.worlds, env)
    nw = args.worlds
    rng = np.random.default_rng(20261130)

    all_obs, all_act = [], []
    kept_pairs = 0
    attempted = kept = 0
    kept_by_mode = {1: 0, 3: 0}
    sat_count = 0
    seed = 900000

    live = np.zeros(nw, dtype=bool)
    mode = np.zeros(nw, dtype=int)
    buf_o = [None] * nw
    buf_a = [None] * nw
    prev_obs = [None] * nw
    bad = np.zeros(nw, dtype=bool)
    next_poke = np.zeros(nw, dtype=int)
    quiet = np.zeros(nw, dtype=bool)
    steps = np.zeros(nw, dtype=int)

    try:
        while kept_pairs < args.target and attempted < args.max_episodes:
            for w in range(nw):
                if not live[w] and attempted < args.max_episodes:
                    mode[w] = 1 if rng.random() < 0.6 else 3
                    prev_obs[w] = te.begin(w, int(mode[w]), seed)
                    seed += 1
                    attempted += 1
                    live[w] = True
                    bad[w] = False
                    steps[w] = 0
                    quiet[w] = rng.random() < 0.25
                    next_poke[w] = int(rng.integers(150, 240))
                    buf_o[w] = []
                    buf_a[w] = []
            if not live.any():
                break
            for w in range(nw):
                if live[w] and not quiet[w] and steps[w] == next_poke[w]:
                    mag = rng.uniform(1200, 6000)
                    if rng.random() < 0.5:
                        mag = -mag
                    te.pokef(w, mag)
                    next_poke[w] = steps[w] + int(rng.integers(150, 240))
            obs, act, flg = te.step()
            for w in range(nw):
                if not live[w]:
                    continue
                if (flg[w] & 2) or (flg[w] & 4):
                    bad[w] = True
                buf_o[w].append(prev_obs[w])
                buf_a[w].append(act[w])
                prev_obs[w] = obs[w]
                steps[w] += 1
                if steps[w] >= EP_LEN:
                    live[w] = False
                    if not bad[w] and (flg[w] & 1):
                        o = np.stack(buf_o[w]).astype(np.float32)
                        a = np.stack(buf_a[w]).astype(np.float32)
                        all_obs.append(o)
                        all_act.append(a)
                        kept_pairs += len(o)
                        kept += 1
                        kept_by_mode[int(mode[w])] += 1
                        sat_count += int((np.abs(a) >= 0.9999).sum())
                    buf_o[w] = buf_a[w] = None
            if attempted % 64 == 0 and attempted > 0:
                print(f'  attempted {attempted} kept_eps {kept} '
                      f'pairs {kept_pairs}', flush=True)
    finally:
        te.close()

    obs = np.concatenate(all_obs).astype(np.float32)
    act = np.concatenate(all_act).astype(np.float32)
    np.savez_compressed(args.out, obs=obs, act=act)
    total = act.size
    print(f'saved {args.out}: pairs {len(obs)} '
          f'(episodes kept {kept}/{attempted}, by mode {kept_by_mode})')
    print(f'action saturation: {sat_count}/{total} '
          f'= {100.0 * sat_count / max(total, 1):.2f}% of entries at |a|=1')
    return 0


if __name__ == '__main__':
    sys.exit(main())
