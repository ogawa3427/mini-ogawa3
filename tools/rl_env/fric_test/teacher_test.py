#!/usr/bin/env python3
"""Measure the firmware teacher's get-up success rate in env_server,
WITHOUT root torque by default (TEACHER_ROOT env, set by the caller).

Runs N episodes per reset mode in parallel across worlds. Success =
the training reward's criterion: |tilt| < 0.2 and COM height > 55 px
held continuously for >= 3 s, with no safety respawn.

  GA params are read from ../ga_best.json and exported as GA_* env
  vars before env_server is spawned.

  python3 teacher_test.py --episodes 40 --modes 0,2,4,5,1,3
"""
import argparse
import json
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, 'env_server')
OBS, NJ = 53, 11
MAX_STEPS = 720  # 12 s at 60 Hz


def load_ga_env(path):
    with open(path) as f:
        params = json.load(f)['params']
    env = dict(os.environ)
    for k, v in params.items():
        env[k] = repr(float(v))
    return env


class TeacherEnv:
    def __init__(self, nw, env):
        self.nw = nw
        self.p = subprocess.Popen([BIN, str(nw)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, env=env)

    def _rd(self, n):
        b = self.p.stdout.read(n)
        if len(b) != n:
            raise RuntimeError('env server died')
        return b

    def begin(self, w, mode, seed):
        self.p.stdin.write(struct.pack('<Biii', 6, w, mode, seed))
        self.p.stdin.flush()
        return np.frombuffer(self._rd(OBS * 4), dtype=np.float32).copy()

    def step(self):
        self.p.stdin.write(b'\x07')
        self.p.stdin.flush()
        obs = np.frombuffer(self._rd(self.nw * OBS * 4),
                            dtype=np.float32).reshape(self.nw, OBS).copy()
        act = np.frombuffer(self._rd(self.nw * NJ * 4),
                            dtype=np.float32).reshape(self.nw, NJ).copy()
        flg = np.frombuffer(self._rd(self.nw), dtype=np.uint8).copy()
        return obs, act, flg

    def poses(self):
        self.p.stdin.write(b'\x05')
        self.p.stdin.flush()
        return np.frombuffer(self._rd(self.nw * 12 * 3 * 4),
                             dtype=np.float32).reshape(self.nw, 12, 3).copy()

    def close(self):
        try:
            self.p.stdin.write(b'\x09')
            self.p.stdin.flush()
        except Exception:
            pass


def run_mode(env, mode, episodes, nw, seed0):
    """Run `episodes` episodes of one reset mode; return stats dict."""
    succ = 0
    done_eps = 0
    succ_steps = []
    active = [False] * nw
    held = np.zeros(nw)
    maxheld = np.zeros(nw)
    respawned = [False] * nw
    steps = np.zeros(nw, dtype=int)
    live = np.zeros(nw, dtype=bool)
    seed = seed0
    pending = episodes
    while done_eps < episodes:
        # (re)start worlds
        for w in range(nw):
            if not live[w] and pending > 0:
                env.begin(w, mode, seed)
                seed += 1
                pending -= 1
                live[w] = True
                held[w] = 0
                maxheld[w] = 0
                respawned[w] = False
                steps[w] = 0
        if not live.any():
            break
        obs, act, flg = env.step()
        for w in range(nw):
            if not live[w]:
                continue
            steps[w] += 1
            tilt = np.arctan2(obs[w][0], obs[w][1])
            h = obs[w][4] * 120.0
            if abs(tilt) < 0.2 and h > 55.0:
                held[w] += 1.0 / 60.0
            else:
                held[w] = 0
            maxheld[w] = max(maxheld[w], held[w])
            if flg[w] & 4:
                respawned[w] = True
            if (maxheld[w] >= 3.0 and not respawned[w]) or steps[w] >= MAX_STEPS:
                if maxheld[w] >= 3.0 and not respawned[w]:
                    succ += 1
                    succ_steps.append(int(steps[w]))
                done_eps += 1
                live[w] = False
    return {'mode': mode, 'episodes': episodes, 'success': succ,
            'rate': succ / max(episodes, 1),
            'mean_succ_steps': float(np.mean(succ_steps)) if succ_steps else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=40)
    ap.add_argument('--modes', default='0,2,4,5,1,3')
    ap.add_argument('--worlds', type=int, default=40)
    ap.add_argument('--ga', default=os.path.join(HERE, '..', 'ga_best.json'))
    args = ap.parse_args()

    env = load_ga_env(args.ga)
    print(f"TEACHER_ROOT={env.get('TEACHER_ROOT', '0')} "
          f"TEACHER_STIFF={env.get('TEACHER_STIFF', '1')}", flush=True)
    te = TeacherEnv(args.worlds, env)
    total_s, total_n = 0, 0
    try:
        for mi, mode in enumerate(int(x) for x in args.modes.split(',')):
            r = run_mode(te, mode, args.episodes, args.worlds,
                         seed0=100000 * (mi + 1))
            print(f"mode {mode}: success {r['success']}/{r['episodes']} "
                  f"= {r['rate']:.2f}  mean_succ_steps {r['mean_succ_steps']}",
                  flush=True)
            if mode in (0, 2, 4, 5):
                total_s += r['success']
                total_n += r['episodes']
    finally:
        te.close()
    if total_n:
        print(f'FALLEN total: {total_s}/{total_n} = {total_s / total_n:.2f}',
              flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
