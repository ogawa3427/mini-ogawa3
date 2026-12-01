#!/usr/bin/env python3
"""Diagnose the teacher: (A) poke-fall from standing (the GA scenario
distribution) vs (B) env fallen reset (the RL training distribution).
Prints tilt / teacher-mode traces."""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher_test import TeacherEnv, load_ga_env

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    env = load_ga_env('/home/hatch/workspace/makotalk-sticks3-pio/tools/ga_best.json')
    print(f"TEACHER_ROOT={env.get('TEACHER_ROOT', '0')} "
          f"TEACHER_STIFF={env.get('TEACHER_STIFF', '1')}", flush=True)
    te = TeacherEnv(2, env)
    try:
        te.begin(0, 1, 777)   # A: standing, will be poked
        te.begin(1, 0, 4242)  # B: fallen reset
        held = np.zeros(2)
        maxheld = np.zeros(2)
        for step in range(1200):
            if step == 180:
                te.p.stdin.write(struct.pack('<Bii', 10, 0, -1))
                te.p.stdin.flush()
                print('  [A poked dir=-1]', flush=True)
            obs, act, flg = te.step()
            for w in range(2):
                tilt = np.arctan2(obs[w][0], obs[w][1])
                h = obs[w][4] * 120.0
                if abs(tilt) < 0.2 and h > 55.0:
                    held[w] += 1.0 / 60.0
                else:
                    held[w] = 0
                maxheld[w] = max(maxheld[w], held[w])
            if step % 60 == 0 or step in (181, 240, 300):
                row = []
                for w in range(2):
                    tilt = np.arctan2(obs[w][0], obs[w][1])
                    h = obs[w][4] * 120.0
                    mode = 'GETUP' if flg[w] & 2 else 'stand'
                    row.append(f'w{w} tilt {tilt:+.2f} h {h:5.1f} {mode}')
                print(f'step {step:4d}: ' + ' | '.join(row), flush=True)
            if step < 400 and step % 10 == 0:
                tilt = np.arctan2(obs[1][0], obs[1][1])
                h = obs[1][4] * 120.0
                mode = 'GETUP' if flg[1] & 2 else 'stand'
                print(f'  B step {step:4d}: tilt {tilt:+.2f} w {obs[1][2] * 10:+.2f} '
                      f'h {h:5.1f} {mode}', flush=True)
        print(f'maxheld A {maxheld[0]:.2f}s B {maxheld[1]:.2f}s', flush=True)
    finally:
        te.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
