#!/usr/bin/env python3
"""Render an animation of the current GA-best get-up parameters.

Runs the native harness (DOWN scenario: poke -> fall -> get-up) with
the GA_* params from ga_best.json, captures frames over the second
poke's fall and the get-up attempt, and writes an animated GIF.

Usage: ga_anim.py --milestone N --out PATH.gif
Prints one JSON line: {gif, fitness, best_gen, caught, failed}.
"""
import argparse, glob, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, 'v10_native')
BIN = os.path.join(NATIVE, 'v10_native')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--milestone', type=int, required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    env = dict(os.environ)
    fitness, best_gen = None, None
    best_path = os.path.join(HERE, 'ga_best.json')
    if os.path.exists(best_path):
        with open(best_path) as f:
            best = json.load(f)
        fitness, best_gen = best.get('fitness'), best.get('gen')
        for k, v in best.get('params', {}).items():
            env[k] = repr(v)
    env.update({'CAP_FROM_MS': '49000', 'CAP_TO_MS': '73000', 'CAP_EVERY': '3'})

    frames_dir = os.path.join(NATIVE, 'frames')
    shutil.rmtree(frames_dir, ignore_errors=True)
    r = subprocess.run([BIN], capture_output=True, text=True,
                       timeout=120, cwd=NATIVE, env=env)
    files = sorted(glob.glob(os.path.join(frames_dir, 'f_*.raw')))
    if not files:
        print(json.dumps({'error': 'no frames captured'}))
        return 1

    import numpy as np
    from PIL import Image

    def load(p):
        a = np.fromfile(p, dtype=np.uint16).reshape(240, 135).astype(np.uint32)
        c = ((a & 0xFF) << 8) | (a >> 8)
        rr = ((c >> 11) & 31) * 255 // 31
        gg = ((c >> 5) & 63) * 255 // 63
        bb = (c & 31) * 255 // 31
        img = Image.fromarray(np.stack([rr, gg, bb], -1).astype(np.uint8), 'RGB')
        return img.resize((270, 480), Image.NEAREST)

    frames = [load(p) for p in files]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=50, loop=0)
    import re as _re
    _tilts = _re.findall(r'tilt (-?[\d.]+) w -?[\d.]+ mode (\d+)', r.stdout)
    _end_tilt = float(_tilts[-1][0]) if _tilts else None
    _ends_up = bool(_tilts) and _tilts[-1][1] == '0' and abs(_end_tilt) < 0.2
    print(json.dumps({'gif': args.out, 'fitness': fitness, 'best_gen': best_gen,
                      'caught': r.stdout.count('getup caught'),
                      'failed': r.stdout.count('getup failed'),
                      'end_tilt': _end_tilt, 'ends_up': _ends_up}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
