#!/usr/bin/env python3
"""Hand-held gravity benchmark for the v10 body (FW 100105 work).

Builds the staged and POLICY_RL8 native binaries, runs them under
the FAKE_HAND gravity profiles (see stubs.cpp) plus the pure-DOWN
control, and scores each run from its stdout: % of 1-s lines
upright (|tilt| < 0.35, gravity-frame), down episodes (|tilt| >
0.85 for >= 2 s) and how many recovered, staged get-up events,
respawns, un-wedge hops, max pivot error.

Usage: hand_bench.py [--cores staged,policy] [--profiles p4,p1a,...]
"""
import argparse, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAT = os.path.join(HERE, 'v10_native')
OUT = '/tmp/hand_bench'
os.makedirs(OUT, exist_ok=True)

PROFILES = [
    ('p4',      {}),                          # control: pure DOWN
    ('p1+15',   {'FAKE_HAND': 'p1:15'}),
    ('p1-15',   {'FAKE_HAND': 'p1:-15'}),
    ('p1+30',   {'FAKE_HAND': 'p1:30'}),
    ('p1-30',   {'FAKE_HAND': 'p1:-30'}),
    ('p1+45',   {'FAKE_HAND': 'p1:45'}),
    ('p1-45',   {'FAKE_HAND': 'p1:-45'}),
    ('p2',      {'FAKE_HAND': 'p2'}),
    ('p3',      {'FAKE_HAND': 'p3'}),
]
LOOPS = '8000'  # 128 fake-seconds

LINE = re.compile(r'\[v10\] tilt (-?[\d.]+) w (-?[\d.]+) mode (\d+) '
                  r'hip .* perr (\d+) grav (-?\d+),(-?\d+) lean (\d+)')


def build(core):
    binp = os.path.join(OUT, 'hb_' + core)
    cmd = ['g++', '-O1', '-Istubs', '-I../../src', 'main.cpp', 'stubs.cpp',
           '../../src/v10_main.cpp', '-lm', '-o', binp]
    if core == 'policy':
        cmd.insert(2, '-DPOLICY_RL8')
    if core == 'hybrid':
        cmd.insert(2, '-DPOLICY_RL8')
        cmd.insert(2, '-DHYBRID_RL')
        cmd.insert(2, '-DAUTO_WALK')
    if core == 'acting':
        cmd.insert(2, '-DACTING')
        cmd.insert(2, '-DAUTO_WALK')
    r = subprocess.run(cmd, cwd=NAT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:])
        sys.exit('build failed: ' + core)
    return binp


def parse(text):
    rows = []
    for m in LINE.finditer(text):
        rows.append((abs(float(m.group(1))), int(m.group(4))))
    n = len(rows)
    up = sum(1 for t, _ in rows if t < 0.35) / n * 100 if n else 0
    # down episodes from the 1-s series
    falls = recov = 0
    i = 0
    while i < n:
        if rows[i][0] > 0.85:
            j = i
            while j < n and rows[j][0] > 0.35:
                j += 1
            if j - i >= 2:  # >= ~2 s down
                falls += 1
                if j < n:
                    recov += 1
            i = max(j, i + 1)
        else:
            i += 1
    return {
        'lines': n, 'up%': round(up, 1), 'falls': falls, 'recov': recov,
        'gstart': text.count('getup start'), 'gcaught': text.count('getup caught'),
        'gabort': text.count('getup abort'), 'hops': text.count('getup hop'),
        'respawn': len(re.findall(r'respawn', text)),
        'walk': text.count('walk start'),
        'maxperr': max((p for _, p in rows), default=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cores', default='staged,policy')
    ap.add_argument('--profiles', default='')
    args = ap.parse_args()
    profs = PROFILES
    if args.profiles:
        want = set(args.profiles.split(','))
        profs = [p for p in PROFILES if p[0] in want]
    print(f"{'core':8} {'prof':6} {'up%':>6} {'fall':>4} {'rec':>4} "
          f"{'gup':>4} {'catch':>5} {'abort':>5} {'hop':>4} {'rsp':>4} {'wlk':>4} {'perr':>5}")
    for core in args.cores.split(','):
        binp = build(core)
        for name, extra in profs:
            env = dict(os.environ, FAKE_LOOPS=LOOPS)
            env.update(extra)
            r = subprocess.run([binp], cwd=NAT, env=env,
                               capture_output=True, text=True, timeout=600)
            logp = os.path.join(OUT, f'{core}_{name}.log')
            with open(logp, 'w') as f:
                f.write(r.stdout)
            m = parse(r.stdout)
            print(f"{core:8} {name:6} {m['up%']:6} {m['falls']:4} {m['recov']:4} "
                  f"{m['gstart']:4} {m['gcaught']:5} {m['gabort']:5} {m['hops']:4} "
                  f"{m['respawn']:4} {m['walk']:4} {m['maxperr']:5}   -> {logp}")


if __name__ == '__main__':
    main()
