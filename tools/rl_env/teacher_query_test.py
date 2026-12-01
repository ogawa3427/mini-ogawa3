#!/usr/bin/env python3
"""Smoke test for env_server cmd 8 (TEACHER_QUERY).

Checks, on a standing world:
  * the query action EXACTLY equals the action TEACHER_STEP computes
    from the same state (both are tStandControl on that state), and
  * the standing mask is 1 standing / 0 fallen, and
  * (if bc_best.pt is present) bc_best's prediction on the same obs is
    close to the query action -- bc_best was cloned from this very
    controller, so the MSE should sit near its val MSE (~1e-5).

  python3 teacher_query_test.py
"""
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, 'env_server')
OBS, NJ, NW = 53, 11, 2


class Env:
    def __init__(self):
        self.p = subprocess.Popen([BIN, str(NW)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE)

    def _rd(self, n):
        b = self.p.stdout.read(n)
        if len(b) != n:
            raise RuntimeError('env server died')
        return b

    def teacher_begin(self, w, mode, seed):
        self.p.stdin.write(struct.pack('<Biii', 6, w, mode, seed))
        self.p.stdin.flush()
        return np.frombuffer(self._rd(OBS * 4), dtype=np.float32).copy()

    def reset(self, w, mode, seed):
        self.p.stdin.write(struct.pack('<Biii', 2, w, mode, seed))
        self.p.stdin.flush()
        return np.frombuffer(self._rd(OBS * 4), dtype=np.float32).copy()

    def teacher_step(self):
        self.p.stdin.write(b'\x07')
        self.p.stdin.flush()
        self._rd(NW * OBS * 4)
        act = np.frombuffer(self._rd(NW * NJ * 4),
                            dtype=np.float32).reshape(NW, NJ).copy()
        self._rd(NW)
        return act

    def query(self):
        self.p.stdin.write(b'\x08')
        self.p.stdin.flush()
        act = np.frombuffer(self._rd(NW * NJ * 4),
                            dtype=np.float32).reshape(NW, NJ).copy()
        mask = np.frombuffer(self._rd(NW), dtype=np.uint8).copy()
        return act, mask

    def close(self):
        try:
            self.p.stdin.write(b'\x09')
            self.p.stdin.flush()
        except Exception:
            pass


def main():
    env = Env()
    try:
        obs0 = env.teacher_begin(0, 1, 424242)   # standing, grav-down
        env.reset(1, 0, 777)                     # fallen, grav-down
        aq, mask = env.query()
        print(f'mask: standing world {mask[0]} (want 1), '
              f'fallen world {mask[1]} (want 0)')
        at = env.teacher_step()                  # acts on the same state
        d = np.abs(aq[0] - at[0]).max()
        print(f'query vs teacher-step action: max|diff| {d:.2e} '
              f'(want ~0)')
        print(f'standing teacher action: '
              f'{np.array2string(aq[0], precision=3, floatmode="fixed")}')
        ok = (mask[0] == 1 and mask[1] == 0 and d < 1e-6)

        ckpt = os.path.join(HERE, 'bc_best.pt')
        if os.path.exists(ckpt):
            import torch
            from ppo import ActorCritic, ObsNorm
            ck = torch.load(ckpt, weights_only=False)
            model = ActorCritic()
            model.load_state_dict(ck['model'])
            model.eval()
            norm = ObsNorm()
            norm.mean, norm.var, norm.n = ck['mean'], ck['var'], ck['n']
            with torch.no_grad():
                pred = model.actor(
                    torch.as_tensor(norm.norm(obs0[None]))).numpy()[0]
            mse = float(((pred - aq[0]) ** 2).mean())
            print(f'bc_best vs query on same obs: MSE {mse:.6f} '
                  f'(bc val MSE was ~0.00001)')
            ok = ok and mse < 0.01
        else:
            print('bc_best.pt not present here; bc comparison skipped')
        print('SMOKE', 'PASS' if ok else 'FAIL')
        return 0 if ok else 1
    finally:
        env.close()


if __name__ == '__main__':
    sys.exit(main())
