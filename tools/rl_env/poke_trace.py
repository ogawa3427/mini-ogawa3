#!/usr/bin/env python3
"""Trace one poke episode (mode 1, seed 575000, poke dir -1 at step
180) every 30 steps: tilt / torso w / COM height / teacher mode."""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher_test import TeacherEnv, load_ga_env

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    env = load_ga_env(os.path.join(HERE, '..', 'ga_best.json'))
    print(f"TEACHER_ROOT={env.get('TEACHER_ROOT', '0')} "
          f"TEACHER_STIFF={env.get('TEACHER_STIFF', '1')} "
          f"TEACHER_HOP={env.get('TEACHER_HOP', '0')}", flush=True)
    te = TeacherEnv(1, env)
    try:
        te.begin(0, 1, 575000)
        for step in range(1500):
            if step == 180:
                te.p.stdin.write(struct.pack('<Bii', 10, 0, -1))
                te.p.stdin.flush()
                print('  [poked dir=-1]', flush=True)
            obs, act, flg = te.step()
            if step % 30 == 0:
                tilt = np.arctan2(obs[0][0], obs[0][1])
                h = obs[0][4] * 120.0
                mode = 'GETUP' if flg[0] & 2 else 'stand'
                ps = te.poses()
                tx, ty = ps[0][0][0], ps[0][0][1]
                lx, rx = ps[0][10][0], ps[0][11][0]
                print(f'step {step:4d}: tilt {tilt:+.2f} w {obs[0][2] * 10:+.2f} '
                      f'h {h:5.1f} {mode} torso_x {tx:5.1f} '
                      f'feet {lx:5.1f}/{rx:5.1f}', flush=True)
    finally:
        te.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
