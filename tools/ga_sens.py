#!/usr/bin/env python3
"""Sensitivity analysis: perturb each champion gene +/-0.15 and
measure the fitness change. Params that barely move fitness are
freeze candidates for the next GA round (dimension reduction)."""
import json
import math
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ga_tune


def invert(params):
    gene = []
    for (name, dflt, lo, hi, lg) in ga_tune.PARAMS:
        v = params[name]
        if lg:
            g = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
        else:
            g = (v - lo) / (hi - lo)
        gene.append(min(1.0, max(0.0, g)))
    return gene


def job(arg):
    idx, gene = arg
    fit, rows = ga_tune.evaluate(gene)
    return idx, fit


def main():
    best = json.load(open(os.path.join(ga_tune.HERE, 'ga_best.json')))
    gene = invert(best['params'])
    jobs = [(-1, gene)]
    for i in range(len(gene)):
        for d in (-0.15, 0.15):
            g = list(gene)
            g[i] = min(1.0, max(0.0, g[i] + d))
            jobs.append((i, g))
    with Pool(7) as pool:
        results = pool.map(job, jobs)
    base = dict(results)[-1]
    deltas = {}
    for i, fit in results:
        if i >= 0:
            deltas[i] = max(deltas.get(i, 0.0), abs(fit - base))
    print(f'baseline fitness: {base:.1f}')
    ranked = sorted(deltas.items(), key=lambda kv: -kv[1])
    for i, d in ranked:
        name = ga_tune.PARAMS[i][0]
        print(f'{name:16s} max|delta| = {d:6.1f}  '
              f'{"FREEZE?" if d < 2.0 else ""}')
    frozen = [ga_tune.PARAMS[i][0] for i, d in ranked if d < 2.0]
    print('freeze candidates (<2.0):', json.dumps(frozen))
    return 0


if __name__ == '__main__':
    sys.exit(main())
