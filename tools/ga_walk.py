#!/usr/bin/env python3
"""GA tuning of the v10 IK walk gait parameters (GA_WALK_*).

Evolves the walk parameters of src/v10_main.cpp's staged controller
against the native harness (tools/v10_native), one standard trial per
genome: FAKE_WALK=1 + PHYS_LOOPSPRING=1 + WALK_METRICS=1, DOWN start.

Fitness: "walk-fitness v1" (FIXED 2026-11-30, before the first run).
Computed ONLY from the harness's final [walkm] gated-metrics line
(upright gate |tilt| < 0.35; tightened steps = airborne >= 3 frames
AND peak clearance >= 6 px, both enforced inside the harness) plus a
respawn scan of the raw output. The genome sets env values only; it
cannot touch metric or scorer code.

  fitness = 2.0 * min(upMaxSec, 25)
          + 1.0 * min(tightSteps, 20)
          + 0.5 * min(altSteps, 20)
          + 0.05 * min(pathPx, 300)
          - 10 * falls
          - 25 if a respawn occurred

Audit: every generation's champion is re-run fresh (no cache) and
its fitness is recomputed from the raw [walkm] line by a SEPARATE
parsing path (audit_fitness: token scan, no shared regex). Any
mismatch halts the run -- we do not continue on a broken scorer.

Usage: ga_walk.py [--pop 80] [--gens 100] [--workers 8] [--seed 1]
Writes ga_walk_progress.log, ga_walk_best.json and per-generation
champion archives ga_walk_gen_best/genNNN.json next to this script.
"""
import argparse, json, math, os, random, re, subprocess, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, 'v10_native', 'v10_native')
CWD = os.path.join(HERE, 'v10_native')

# Live GA_WALK_* parameters: name, seed (= round 6 hand best config:
# factory defaults except PUSH 26), min, max, log-scale?
PARAMS = [
    ('GA_WALK_SWING',      0.36,   0.30,     0.80, False),
    ('GA_WALK_CLEAR',       16.0,   8.0,     24.0, False),
    ('GA_WALK_LEANK',     0.006,  0.001,    0.020, False),
    ('GA_WALK_CROUCH',     0.02,   0.0,      0.12, False),
    ('GA_WALK_PUSH',        26.0,   0.0,     40.0, False),
    ('GA_WALK_MARGIN',       6.0,   0.0,     20.0, False),
    ('GA_WALK_WALL',        60.0,  25.0,    110.0, False),
    ('GA_WALK_HIPGAIN',      0.6,   0.2,      1.4, False),
    ('GA_WALK_CROUCHHIP',    0.0,   0.0,     0.15, False),
    ('GA_WALK_ROOTK',   250000.0, 60000.0, 800000.0, True),
    ('GA_WALK_ROOTD',    40000.0,  8000.0, 160000.0, True),
    ('GA_WALK_ROOTCAP', 400000.0, 150000.0, 1000000.0, True),
    ('GA_WALK_GATE',         0.0,  -4.0,      8.0, False),
]

# Parameters frozen at their seed values: the five GA_WALK_* that no
# code path reads anymore (STEPLEN / KNEESW / PLANT / SHIFTTOL /
# SHIFTMO -- leftovers of the retired phased walker), plus any live
# parameter the sensitivity pass (ga_walk_sens.py) proved to have
# exactly zero local effect. Written by ga_walk_sens.py.
FROZEN = {}
_fp = os.path.join(HERE, 'ga_walk_frozen.json')
if os.path.exists(_fp):
    FROZEN = json.load(open(_fp))

BASE_ENV = {'FAKE_WALK': '1', 'PHYS_LOOPSPRING': '1', 'WALK_METRICS': '1'}

WALKM_RE = re.compile(
    r'\[walkm\] t (-?[\d.]+) up (-?[\d.]+) path (-?\d+) net ([+-]?\d+) '
    r'steps (\d+) alt (\d+) loose (\d+) clr (-?[\d.]+)/(-?[\d.]+) '
    r'airf (-?[\d.]+) ss (-?[\d.]+) sep (-?\d+) falls (\d+)')


def fitness_v1(up, steps, alt, path, falls, respawn):
    """walk-fitness v1 -- the one and only formula (see docstring)."""
    f = (2.0 * min(up, 25.0)
         + 1.0 * min(steps, 20)
         + 0.5 * min(alt, 20)
         + 0.05 * min(path, 300)
         - 10.0 * falls)
    if respawn:
        f -= 25.0
    return f


def parse_walkm(text):
    """Primary parsing path: regex over [walkm] lines, last one wins."""
    last = None
    for line in text.splitlines():
        m = WALKM_RE.search(line)
        if m:
            last = m
    if last is None:
        return None
    g = last.groups()
    return {'t': float(g[0]), 'up': float(g[1]), 'path': int(g[2]),
            'net': int(g[3]), 'steps': int(g[4]), 'alt': int(g[5]),
            'ss': float(g[10]), 'falls': int(g[12]),
            'respawn': 'respawn' in text}


def score_text(text):
    """Primary scorer: harness output -> (fitness, metrics)."""
    met = parse_walkm(text)
    if met is None:
        return -50.0, {'up': 0.0, 'steps': 0, 'alt': 0, 'path': 0,
                       'falls': 0, 'respawn': False, 'ss': 0.0,
                       'no_walkm': True}
    fit = fitness_v1(met['up'], met['steps'], met['alt'], met['path'],
                     met['falls'], met['respawn'])
    return fit, met


def audit_fitness(text):
    """INDEPENDENT audit path: token scan (no shared regex, no shared
    parse code) + the v1 formula restated. Returns fitness only."""
    found = None
    for line in text.splitlines():
        if not line.startswith('[walkm]'):
            continue
        toks = line.split()
        d = {}
        for i in range(1, len(toks) - 1, 2):
            d[toks[i]] = toks[i + 1]
        found = d
    if found is None:
        return -50.0
    up = float(found['up'])
    steps = int(found['steps'])
    alt = int(found['alt'])
    path = int(found['path'])
    falls = int(found['falls'])
    fit = 2.0 * (up if up < 25.0 else 25.0)
    fit += 1.0 * (steps if steps < 20 else 20)
    fit += 0.5 * (alt if alt < 20 else 20)
    fit += 0.05 * (path if path < 300 else 300)
    fit -= 10.0 * falls
    if 'respawn' in text:
        fit -= 25.0
    return fit


def decode(gene):
    out = {}
    for (name, seed, lo, hi, lg), g in zip(PARAMS, gene):
        if lg:
            v = math.exp(math.log(lo) + g * (math.log(hi) - math.log(lo)))
        else:
            v = lo + g * (hi - lo)
        out[name] = v
    for k, v in FROZEN.items():
        out[k] = v
    return out


def default_gene():
    g = []
    for (name, seed, lo, hi, lg) in PARAMS:
        if lg:
            g.append((math.log(seed) - math.log(lo)) / (math.log(hi) - math.log(lo)))
        else:
            g.append((seed - lo) / (hi - lo))
    return g


def run_harness(params):
    env = dict(os.environ)
    env.update(BASE_ENV)
    for k, v in params.items():
        env[k] = repr(v)
    r = subprocess.run([BIN], capture_output=True, text=True,
                       timeout=30, cwd=CWD, env=env)
    return r.stdout


def evaluate(gene):
    params = decode(gene)
    try:
        out = run_harness(params)
        return score_text(out)
    except subprocess.TimeoutExpired:
        return -50.0, {'up': 0.0, 'steps': 0, 'alt': 0, 'path': 0,
                       'falls': 0, 'respawn': False, 'ss': 0.0,
                       'timeout': True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', type=int, default=80)
    ap.add_argument('--gens', type=int, default=100)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--immigrants', type=int, default=4)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    dflt = default_gene()
    n = len(PARAMS)

    pop = [dflt]
    for i in range(args.pop - len(pop)):
        if i % 5 < 3:  # jittered around the seed
            pop.append([min(1.0, max(0.0, d + rng.gauss(0, 0.15))) for d in dflt])
        else:          # uniform exploration
            pop.append([rng.random() for _ in range(n)])

    logf = open(os.path.join(HERE, 'ga_walk_progress.log'), 'a', buffering=1)
    logf.write(f'# start pop={args.pop} gens={args.gens} fitness=walk-fitness-v1 '
               f'frozen={sorted(FROZEN)}\n')
    best_path = os.path.join(HERE, 'ga_walk_best.json')
    best_fit, best_gene = -1e18, None
    cache = {}
    pool = Pool(args.workers)

    def eval_pop(population):
        keys = [tuple(round(x, 4) for x in g) for g in population]
        todo = [g for g, k in zip(population, keys) if k not in cache]
        if todo:
            results = pool.map(evaluate, todo)
            for g, res in zip(todo, results):
                cache[tuple(round(x, 4) for x in g)] = res
        return [cache[k] for k in keys]

    os.makedirs(os.path.join(HERE, 'ga_walk_gen_best'), exist_ok=True)
    for gen in range(args.gens):
        t0 = time.time()
        results = eval_pop(pop)
        fits = [r[0] for r in results]
        mets = [r[1] for r in results]
        order = sorted(range(len(pop)), key=lambda i: -fits[i])
        pop = [pop[i] for i in order]
        fits = [fits[i] for i in order]
        mets = [mets[i] for i in order]
        med = fits[len(fits) // 2]
        # --- independent audit of this generation's champion ---
        # Fresh re-run (no cache), fitness recomputed by the separate
        # audit path. Mismatch => broken scorer => halt immediately.
        champ_params = decode(pop[0])
        try:
            raw = run_harness(champ_params)
            audit_fit = audit_fitness(raw)
        except subprocess.TimeoutExpired:
            audit_fit = None
        if audit_fit is None or abs(audit_fit - fits[0]) > 1e-9:
            msg = (f'AUDIT FAIL gen {gen}: reported {fits[0]} vs '
                   f'recomputed {audit_fit} for params {champ_params}')
            logf.write(msg + '\n')
            print(msg, flush=True)
            with open(os.path.join(HERE, 'ga_walk_audit_fail.json'), 'w') as f:
                json.dump({'gen': gen, 'reported': fits[0],
                           'recomputed': audit_fit,
                           'params': champ_params}, f, indent=1)
            pool.close()
            sys.exit(3)
        with open(os.path.join(HERE, 'ga_walk_gen_best', f'gen{gen:03d}.json'), 'w') as f:
            json.dump({'gen': gen, 'fitness': fits[0],
                       'params': champ_params, 'metrics': mets[0],
                       'audit': 'OK'}, f, indent=1)
        if fits[0] > best_fit:
            best_fit, best_gene = fits[0], list(pop[0])
            with open(best_path, 'w') as f:
                json.dump({'gen': gen, 'fitness': best_fit,
                           'params': decode(best_gene),
                           'metrics': mets[0]}, f, indent=1)
        logf.write(f'gen {gen}: best {fits[0]:.2f} median {med:.2f} '
                   f'champ up {mets[0]["up"]:.1f} steps {mets[0]["steps"]} '
                   f'alt {mets[0]["alt"]} path {mets[0]["path"]} '
                   f'falls {mets[0]["falls"]} respawn {mets[0]["respawn"]} '
                   f'({time.time() - t0:.0f}s) audit OK\n')
        print(f'gen {gen}: best {fits[0]:.2f} median {med:.2f}', flush=True)
        # next generation: elites + tournament/crossover/mutation
        newpop = [list(g) for g in pop[:3]]
        while len(newpop) < args.pop:
            def tourney():
                cand = rng.sample(range(len(pop)), 3)
                return pop[max(cand, key=lambda i: fits[i])]
            a, b = tourney(), tourney()
            child = []
            for ga, gb in zip(a, b):
                v = ga if rng.random() < 0.5 else gb
                if rng.random() < 0.30:
                    v = min(1.0, max(0.0, v + rng.gauss(0, 0.22)))
                child.append(v)
            newpop.append(child)
        for k in range(min(args.immigrants, args.pop - 3)):
            newpop[args.pop - 1 - k] = [rng.random() for _ in range(n)]
        pop = newpop
    pool.close()
    logf.write(f'# done best {best_fit:.2f}\n')
    print(f'done best {best_fit:.2f}', flush=True)


if __name__ == '__main__':
    main()
