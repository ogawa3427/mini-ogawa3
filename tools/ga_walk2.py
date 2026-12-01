#!/usr/bin/env python3
"""GA tuning of the v10 IK walk gait parameters -- ROUND 2 (naturalness).

Same harness trial as round 1 (FAKE_WALK=1 + PHYS_LOOPSPRING=1 +
WALK_METRICS=1, DOWN start, deterministic), but scored with
"walk-fitness v2". v2 numbers are NEVER comparable to v1 numbers.

walk-fitness v2 (FIXED 2026-11-30, before the round-2 run):

  stability = 2.0 * min(upMaxSec, 55)          (v1 cap 25 -> 55)
            + 1.0 * min(tightSteps, 20)
            + 0.5 * min(altSteps, 20)
            + 0.05 * min(pathPx, 1400)         (v1 cap 300 -> 1400)
            - 10 * falls
            - 25 if a respawn occurred

  naturalness (all proportional bands, no cliffs; zeroed when
  tightSteps == 0 or a respawn occurred):
    clearance   25 * band: full on [6,14] px mean peak clearance,
                linear to 0 at 30 px (below 6: clr/6)
    hip height  25 * clamp((hipRatio - 0.75) / 0.17): full at
                hipRatio >= 0.92, 0 at <= 0.75
                (hipRatio = mean hip height walking / standing)
    tilt        20 * clamp((0.30 - meanTilt) / 0.20): full at
                mean |tilt| <= 0.10, 0 at >= 0.30
    step length 20 * band: full on [18,42] px, below linear to 0
                at 6 px, above linear to 0 at 60 px

  fitness = stability + naturalness
  Max = 210 + 90 = 300; naturalness is 30% of the max and stability
  dominates. Every v1 guard is kept: scorer lives outside the
  genome, respawn is a disqualifier, per-generation champion audit
  by an independent parsing path (audit_fitness_v2) halts the run
  on any mismatch, medians are reported alongside the best.

Genome: the 11 effective GA_WALK_* parameters (MARGIN and ROOTCAP
frozen at the round-1 champion's values, as round-1 sensitivity
proved them inert; the 5 dead params stay at factory defaults).
Seed = round-1 champion. PUSH range extended 0-55 and ROOTK to
1,000,000 (both hugged their round-1 upper bounds).

Usage: ga_walk2.py [--pop 80] [--gens 200] [--workers 8] [--seed 2]
                   [--time-budget 2400]
Writes ga_walk2_progress.log, ga_walk2_best.json (v2-fittest),
ga_walk2_bestnat.json (most natural individual that still clears
the v1 success bar) and ga_walk2_gen_best/genNNN.json.
"""
import argparse, json, math, os, random, re, subprocess, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, 'v10_native', 'v10_native')
CWD = os.path.join(HERE, 'v10_native')

# name, seed (= round-1 champion), min, max, log-scale?
PARAMS = [
    ('GA_WALK_SWING',      0.3551443679720484,   0.30,     0.80, False),
    ('GA_WALK_CLEAR',      22.307202137869083,   8.0,     24.0, False),
    ('GA_WALK_LEANK',      0.007876574468208402, 0.001,   0.020, False),
    ('GA_WALK_CROUCH',     0.07371969523229417,  0.0,     0.12, False),
    ('GA_WALK_PUSH',       40.0,                 0.0,     55.0, False),
    ('GA_WALK_WALL',       80.4688692781919,     25.0,    110.0, False),
    ('GA_WALK_HIPGAIN',    0.4151940913362312,   0.2,     1.4, False),
    ('GA_WALK_CROUCHHIP',  0.01584122997392213,  0.0,     0.15, False),
    ('GA_WALK_ROOTK',      800000.0,             60000.0, 1000000.0, True),
    ('GA_WALK_ROOTD',      124685.3965554252,    8000.0,  160000.0, True),
    ('GA_WALK_GATE',       3.4401059219482004,   -4.0,    8.0, False),
]
FROZEN = {'GA_WALK_MARGIN': 6.0, 'GA_WALK_ROOTCAP': 400000.0,
          'GA_WALK_STEPLEN': 30.0, 'GA_WALK_KNEESW': 0.95,
          'GA_WALK_PLANT': 0.15, 'GA_WALK_SHIFTTOL': 12.0,
          'GA_WALK_SHIFTMO': 1.6}

BASE_ENV = {'FAKE_WALK': '1', 'PHYS_LOOPSPRING': '1', 'WALK_METRICS': '1'}

WALKM_RE = re.compile(
    r'\[walkm\] t (-?[\d.]+) up (-?[\d.]+) path (-?\d+) net ([+-]?\d+) '
    r'steps (\d+) alt (\d+) loose (\d+) clr (-?[\d.]+)/(-?[\d.]+) '
    r'airf (-?[\d.]+) ss (-?[\d.]+) sep (-?\d+) falls (\d+) mode (\d+) '
    r'perr (-?[\d.]+)/(-?[\d.]+) reach (\d+) gate (\d+) rel (\d+) '
    r'bt (-?[\d.]+) hiph (-?[\d.]+) hip0 (-?[\d.]+) knee (-?[\d.]+) '
    r'tiltm (-?[\d.]+) slen (-?[\d.]+) dsep (-?[\d.]+)')


def _clamp01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def naturalness(met):
    """The v2 naturalness subtotal (0..90) from a metrics dict."""
    if met['steps'] == 0 or met['respawn']:
        return 0.0, {}
    clr = met['clr']
    if clr <= 14.0:
        clr_b = _clamp01(clr / 6.0) if clr < 6.0 else 1.0
    else:
        clr_b = _clamp01(1.0 - (clr - 14.0) / 16.0)
    ratio = (met['hiph'] / met['hip0']) if met['hip0'] > 1.0 else 0.0
    hip_b = _clamp01((ratio - 0.75) / 0.17)
    tilt_b = _clamp01((0.30 - met['tiltm']) / 0.20)
    sl = met['slen']
    if 18.0 <= sl <= 42.0:
        slen_b = 1.0
    elif sl < 18.0:
        slen_b = _clamp01((sl - 6.0) / 12.0)
    else:
        slen_b = _clamp01(1.0 - (sl - 42.0) / 18.0)
    parts = {'clr': 25.0 * clr_b, 'hip': 25.0 * hip_b,
             'tilt': 20.0 * tilt_b, 'slen': 20.0 * slen_b}
    return sum(parts.values()), parts


def fitness_v2(met):
    """walk-fitness v2 -- see module docstring."""
    f = (2.0 * min(met['up'], 55.0)
         + 1.0 * min(met['steps'], 20)
         + 0.5 * min(met['alt'], 20)
         + 0.05 * min(met['path'], 1400)
         - 10.0 * met['falls'])
    if met['respawn']:
        f -= 25.0
    nat, _ = naturalness(met)
    return f + nat


def parse_walkm(text):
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
            'clr': float(g[7]), 'clrmax': float(g[8]),
            'ss': float(g[10]), 'sep': int(g[11]), 'falls': int(g[12]),
            'hiph': float(g[20]), 'hip0': float(g[21]),
            'knee': float(g[22]), 'tiltm': float(g[23]),
            'slen': float(g[24]), 'dsep': float(g[25]),
            'respawn': 'respawn' in text}


def score_text(text):
    met = parse_walkm(text)
    if met is None:
        return -50.0, {'up': 0.0, 'steps': 0, 'alt': 0, 'path': 0,
                       'falls': 0, 'respawn': False, 'ss': 0.0,
                       'clr': 0.0, 'hiph': 0.0, 'hip0': 0.0, 'knee': 0.0,
                       'tiltm': 0.0, 'slen': 0.0, 'dsep': 0.0,
                       'nat': 0.0, 'no_walkm': True}
    fit = fitness_v2(met)
    nat, parts = naturalness(met)
    met = dict(met)
    met['nat'] = nat
    met['nat_parts'] = parts
    return fit, met


def audit_fitness_v2(text):
    """INDEPENDENT audit path: token scan + the v2 formula restated."""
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
    up = float(found['up']); steps = int(found['steps'])
    alt = int(found['alt']); path = int(found['path'])
    falls = int(found['falls'])
    fit = 2.0 * (up if up < 55.0 else 55.0)
    fit += 1.0 * (steps if steps < 20 else 20)
    fit += 0.5 * (alt if alt < 20 else 20)
    fit += 0.05 * (path if path < 1400 else 1400)
    fit -= 10.0 * falls
    respawn = 'respawn' in text
    if respawn:
        fit -= 25.0
    if steps > 0 and not respawn:
        clr = float(found['clr'].split('/')[0])
        if clr <= 14.0:
            cb = min(1.0, max(0.0, clr / 6.0)) if clr < 6.0 else 1.0
        else:
            cb = min(1.0, max(0.0, 1.0 - (clr - 14.0) / 16.0))
        hip0 = float(found['hip0']); hiph = float(found['hiph'])
        ratio = hiph / hip0 if hip0 > 1.0 else 0.0
        hb = min(1.0, max(0.0, (ratio - 0.75) / 0.17))
        tb = min(1.0, max(0.0, (0.30 - float(found['tiltm'])) / 0.20))
        sl = float(found['slen'])
        if 18.0 <= sl <= 42.0:
            sb = 1.0
        elif sl < 18.0:
            sb = min(1.0, max(0.0, (sl - 6.0) / 12.0))
        else:
            sb = min(1.0, max(0.0, 1.0 - (sl - 42.0) / 18.0))
        fit += 25.0 * cb + 25.0 * hb + 20.0 * tb + 20.0 * sb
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


def seed_gene():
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
                       'clr': 0.0, 'hiph': 0.0, 'hip0': 0.0, 'knee': 0.0,
                       'tiltm': 0.0, 'slen': 0.0, 'dsep': 0.0,
                       'nat': 0.0, 'timeout': True}


def clears_v1_bar(met):
    return (met['up'] >= 20.0 and met['path'] >= 150
            and met['steps'] >= 6 and not met['respawn'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', type=int, default=80)
    ap.add_argument('--gens', type=int, default=200)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=2)
    ap.add_argument('--immigrants', type=int, default=4)
    ap.add_argument('--time-budget', type=int, default=2400)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    champ = seed_gene()
    n = len(PARAMS)

    pop = [champ]
    for i in range(args.pop - len(pop)):
        r = i % 5
        if r < 3:      # jittered around the champion
            pop.append([min(1.0, max(0.0, d + rng.gauss(0, 0.15))) for d in champ])
        elif r == 3:   # wider jitter
            pop.append([min(1.0, max(0.0, d + rng.gauss(0, 0.30))) for d in champ])
        else:          # uniform exploration
            pop.append([rng.random() for _ in range(n)])

    logf = open(os.path.join(HERE, 'ga_walk2_progress.log'), 'a', buffering=1)
    logf.write(f'# start pop={args.pop} gens={args.gens} '
               f'fitness=walk-fitness-v2 budget={args.time_budget}s\n')
    best_path = os.path.join(HERE, 'ga_walk2_best.json')
    bestnat_path = os.path.join(HERE, 'ga_walk2_bestnat.json')
    best_fit, best_gene = -1e18, None
    best_nat, best_nat_gene, best_nat_fit = -1.0, None, None
    cache = {}
    pool = Pool(args.workers)
    t_start = time.time()

    def eval_pop(population):
        keys = [tuple(round(x, 4) for x in g) for g in population]
        todo = [g for g, k in zip(population, keys) if k not in cache]
        if todo:
            results = pool.map(evaluate, todo)
            for g, res in zip(todo, results):
                cache[tuple(round(x, 4) for x in g)] = res
        return [cache[k] for k in keys]

    os.makedirs(os.path.join(HERE, 'ga_walk2_gen_best'), exist_ok=True)
    gen = -1
    for gen in range(args.gens):
        if gen > 0 and time.time() - t_start > args.time_budget:
            logf.write(f'# time budget reached at gen {gen}\n')
            print(f'time budget reached at gen {gen}', flush=True)
            break
        t0 = time.time()
        results = eval_pop(pop)
        fits = [r[0] for r in results]
        mets = [r[1] for r in results]
        order = sorted(range(len(pop)), key=lambda i: -fits[i])
        pop = [pop[i] for i in order]
        fits = [fits[i] for i in order]
        mets = [mets[i] for i in order]
        med = fits[len(fits) // 2]
        # track the most natural individual that clears the v1 bar
        for g, f, m in zip(pop, fits, mets):
            if clears_v1_bar(m) and m.get('nat', 0.0) > best_nat:
                best_nat = m['nat']
                best_nat_gene, best_nat_fit = list(g), f
                with open(bestnat_path, 'w') as fh:
                    json.dump({'gen': gen, 'fitness': f, 'nat': best_nat,
                               'params': decode(g), 'metrics': m}, fh, indent=1)
        # --- independent audit of this generation's champion ---
        champ_params = decode(pop[0])
        try:
            raw = run_harness(champ_params)
            audit_fit = audit_fitness_v2(raw)
        except subprocess.TimeoutExpired:
            audit_fit = None
        if audit_fit is None or abs(audit_fit - fits[0]) > 1e-6:
            msg = (f'AUDIT FAIL gen {gen}: reported {fits[0]} vs '
                   f'recomputed {audit_fit} for params {champ_params}')
            logf.write(msg + '\n')
            print(msg, flush=True)
            with open(os.path.join(HERE, 'ga_walk2_audit_fail.json'), 'w') as f:
                json.dump({'gen': gen, 'reported': fits[0],
                           'recomputed': audit_fit,
                           'params': champ_params}, f, indent=1)
            pool.close()
            sys.exit(3)
        with open(os.path.join(HERE, 'ga_walk2_gen_best', f'gen{gen:03d}.json'), 'w') as f:
            json.dump({'gen': gen, 'fitness': fits[0],
                       'params': champ_params, 'metrics': mets[0],
                       'audit': 'OK'}, f, indent=1)
        if fits[0] > best_fit:
            best_fit, best_gene = fits[0], list(pop[0])
            with open(best_path, 'w') as f:
                json.dump({'gen': gen, 'fitness': best_fit,
                           'params': decode(best_gene),
                           'metrics': mets[0]}, f, indent=1)
        m0 = mets[0]
        logf.write(f'gen {gen}: best {fits[0]:.2f} median {med:.2f} '
                   f'champ up {m0["up"]:.1f} steps {m0["steps"]} '
                   f'path {m0["path"]} falls {m0["falls"]} '
                   f'nat {m0.get("nat", 0):.1f} clr {m0.get("clr", 0):.1f} '
                   f'hiph {m0.get("hiph", 0):.1f}/{m0.get("hip0", 0):.1f} '
                   f'tiltm {m0.get("tiltm", 0):.3f} slen {m0.get("slen", 0):.1f} '
                   f'bestnat {best_nat:.1f} '
                   f'({time.time() - t0:.0f}s) audit OK\n')
        print(f'gen {gen}: best {fits[0]:.2f} median {med:.2f} '
              f'nat {m0.get("nat", 0):.1f}', flush=True)
        # next generation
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
    logf.write(f'# done best {best_fit:.2f} bestnat {best_nat:.2f} '
               f'(fit {best_nat_fit})\n')
    print(f'done best {best_fit:.2f} bestnat {best_nat:.2f}', flush=True)


if __name__ == '__main__':
    main()
