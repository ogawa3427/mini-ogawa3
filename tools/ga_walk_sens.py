#!/usr/bin/env python3
"""Sensitivity pass for the walk GA: perturb each live GA_WALK_*
parameter +/-15% around the round-6 seed (one at a time) and record
the walk-fitness v1 change. The harness is deterministic, so a
parameter whose perturbations leave fitness AND the full metrics
tuple exactly unchanged is provably dead locally and gets frozen at
its seed value in ga_walk_frozen.json (on top of the five GA_WALK_*
that no code path reads anymore).

Usage: ga_walk_sens.py [--workers 8]
"""
import argparse, json, os
from multiprocessing import Pool

import ga_walk

HERE = os.path.dirname(os.path.abspath(__file__))

# GA_WALK_* present in the Params struct but read by no code path
# (retired phased-walker leftovers) -> frozen at factory defaults.
DEAD_IN_SOURCE = {
    'GA_WALK_STEPLEN': 30.0,
    'GA_WALK_KNEESW': 0.95,
    'GA_WALK_PLANT': 0.15,
    'GA_WALK_SHIFTTOL': 12.0,
    'GA_WALK_SHIFTMO': 1.6,
}


def metrics_key(met):
    return (met['up'], met['steps'], met['alt'], met['path'],
            met['falls'], met['respawn'])


def run_params(params):
    out = ga_walk.run_harness(params)
    return ga_walk.score_text(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    seed_gene = ga_walk.default_gene()
    seed_params = ga_walk.decode(seed_gene)
    base_fit, base_met = run_params(seed_params)
    base_key = metrics_key(base_met)
    print(f'seed fitness {base_fit:.2f} metrics {base_key}', flush=True)

    jobs = []   # (name, params)
    labels = []
    for (name, seed, lo, hi, lg) in ga_walk.PARAMS:
        if name in ga_walk.FROZEN:
            continue
        deltas = []
        if seed != 0:
            deltas = [seed * 0.85, seed * 1.15]
        elif name == 'GA_WALK_GATE':
            deltas = [-0.9, 0.9]
        elif name == 'GA_WALK_CROUCHHIP':
            deltas = [0.0225]
        for v in deltas:
            v = min(hi, max(lo, v))
            p = dict(seed_params)
            p[name] = v
            jobs.append(p)
            labels.append((name, v))
    pool = Pool(args.workers)
    results = pool.map(run_params, jobs)
    pool.close()

    per_param = {}
    for (name, v), (fit, met) in zip(labels, results):
        per_param.setdefault(name, []).append((v, fit, metrics_key(met)))
    frozen = dict(DEAD_IN_SOURCE)
    report = {'seed_fitness': base_fit, 'seed_metrics': base_met,
              'params': {}}
    for name, rows in per_param.items():
        dead = all(fit == base_fit and key == base_key
                   for _, fit, key in rows)
        seed_val = [s for (n, s, lo, hi, lg) in ga_walk.PARAMS
                    if n == name][0]
        report['params'][name] = {
            'seed': seed_val, 'dead': dead,
            'trials': [{'value': v, 'fitness': f, 'metrics': list(k)}
                       for v, f, k in rows]}
        print(f'{name}: seed {seed_val} -> '
              + ', '.join(f'{v:g}: fit {f:.2f}' for v, f, _ in rows)
              + ('  DEAD -> freeze' if dead else ''), flush=True)
        if dead:
            frozen[name] = seed_val
    with open(os.path.join(HERE, 'ga_walk_frozen.json'), 'w') as f:
        json.dump(frozen, f, indent=1)
    with open(os.path.join(HERE, 'ga_walk_sens.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(f'frozen: {sorted(frozen)}')


if __name__ == '__main__':
    main()
