#!/usr/bin/env python3
"""Teacher success on POKE falls (the firmware's native distribution):
stand 3 s, poke (firmware impulse, alternating direction), then the
teacher must re-achieve a 3 s stable hold within 12 s, no respawn.
Also reports whether the get-up sequence was entered at all (vs the
teacher simply balancing through the poke).

  TEACHER_ROOT=0 python3 poke_test.py --episodes 40 --modes 1,3
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher_test import TeacherEnv, load_ga_env

HERE = os.path.dirname(os.path.abspath(__file__))
POKE_STEP = 180
MAX_POST = 720


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=40)
    ap.add_argument('--modes', default='1,3')
    ap.add_argument('--worlds', type=int, default=40)
    args = ap.parse_args()

    env = load_ga_env(os.path.join(HERE, '..', 'ga_best.json'))
    print(f"TEACHER_ROOT={env.get('TEACHER_ROOT', '0')} "
          f"TEACHER_STIFF={env.get('TEACHER_STIFF', '1')}", flush=True)
    te = TeacherEnv(args.worlds, env)
    nw = args.worlds
    try:
        for mode in (int(x) for x in args.modes.split(',')):
            succ = gotup = done_eps = 0
            entered_eps = 0
            live = np.zeros(nw, dtype=bool)
            phase = np.zeros(nw, dtype=int)  # 0 pre-poke, 1 post-poke
            steps = np.zeros(nw, dtype=int)
            held = np.zeros(nw)
            entered = np.zeros(nw, dtype=bool)
            resp = np.zeros(nw, dtype=bool)
            seed = 555000 + mode * 10000
            pending = args.episodes
            while done_eps < args.episodes:
                for w in range(nw):
                    if not live[w] and pending > 0:
                        te.begin(w, mode, seed)
                        seed += 1
                        pending -= 1
                        live[w] = True
                        phase[w] = 0
                        steps[w] = 0
                        held[w] = 0
                        entered[w] = False
                        resp[w] = False
                if not live.any():
                    break
                # pokes must be sent before the step they precede
                for w in range(nw):
                    if live[w] and phase[w] == 0 and steps[w] == POKE_STEP:
                        d = 1 if (steps[w] // POKE_STEP + w) % 2 == 0 else -1
                        te.p.stdin.write(struct.pack('<Bii', 10, w, d))
                        phase[w] = 1
                        held[w] = 0
                te.p.stdin.flush()
                obs, act, flg = te.step()
                for w in range(nw):
                    if not live[w]:
                        continue
                    steps[w] += 1
                    if flg[w] & 2:
                        entered[w] = True
                    if flg[w] & 4:
                        resp[w] = True
                    if phase[w] == 1:
                        tilt = np.arctan2(obs[w][0], obs[w][1])
                        h = obs[w][4] * 120.0
                        if abs(tilt) < 0.2 and h > 55.0:
                            held[w] += 1.0 / 60.0
                        else:
                            held[w] = 0
                        post = steps[w] - POKE_STEP
                        if (held[w] >= 3.0 and not resp[w]) or post >= MAX_POST:
                            if held[w] >= 3.0 and not resp[w]:
                                succ += 1
                                if entered[w]:
                                    gotup += 1
                            if entered[w]:
                                entered_eps += 1
                            done_eps += 1
                            live[w] = False
            print(f'mode {mode}: poke-recovery {succ}/{args.episodes} '
                  f'= {succ / args.episodes:.2f} '
                  f'(via get-up sequence: {gotup}; '
                  f'episodes entering get-up: {entered_eps})', flush=True)
    finally:
        te.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
