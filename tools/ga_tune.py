#!/usr/bin/env python3
"""GA tuning of the v10 get-up controller parameters.

Evolves the GA_* parameters exposed by src/v10_main.cpp against the
native harness (tools/v10_native), scoring all gravity orientations
at once: stand quality at the end of each run, get-up catches,
penalties for respawns, headstand locks, spins and disassembly.

Usage: ga_tune.py [--pop 36] [--gens 200] [--workers 2] [--seed 1]
Writes ga_progress.log and ga_best.json next to this script.
"""
import argparse, json, math, os, random, re, subprocess, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, 'v10_native', 'v10_native')
CWD = os.path.join(HERE, 'v10_native')

# name, default, min, max, log-scale?
PARAMS = [
    ('GA_ROLLK',     250000, 50000,   600000, True),
    ('GA_ROLLD',     120000, 20000,   400000, True),
    ('GA_ROLLCAP',   400000, 150000,  800000, True),
    ('GA_RISEK1',    250000, 50000,   600000, True),
    ('GA_RISEK2',    700000, 200000, 1200000, True),
    ('GA_RISED',     220000, 40000,   600000, True),
    ('GA_RISECAP1',  400000, 150000,  800000, True),
    ('GA_RISECAP2',  550000, 200000, 1000000, True),
    ('GA_DTUCK',        0.9,    0.5,      1.4, False),
    ('GA_DPUSH',        0.9,    0.4,      1.4, False),
    ('GA_DKNEEL',       0.8,    0.4,      1.4, False),
    ('GA_STEPDUR',      0.4,   0.25,      0.7, False),
    ('GA_SAHIP',    6000000, 2000000, 12000000, True),
    ('GA_SAKNEE',   2000000,  800000,  6000000, True),
    ('GA_SBHIP',    4000000, 1500000, 10000000, True),
    ('GA_SBKNEE',   3500000, 1000000,  8000000, True),
    ('GA_TUCKHIP',     -1.9,   -2.1,     -1.5, False),
    ('GA_TUCKKNEE',     2.0,    1.6,      2.1, False),
    ('GA_KNEELHIP',   -1.55,   -1.9,     -1.2, False),
    ('GA_PLANTOFFL',     -4,    -16,        4, False),
    ('GA_PLANTOFFR',     12,      4,       24, False),
    ('GA_DIZZYW',       6.0,    3.0,     10.0, False),
]
# name, stub env, max scored recoveries (= number of external falls:
# pokes / tip / rotation). KPI v3: recovering from a SELF-fall earns
# nothing, so falling on purpose can never beat staying up.
# Round 2 (user's reframing, 2026-11-29): in the gravity frame a
# "rotation" only changes the floor width -- 270 (DOWN/ROT180) or
# 480 (ROT90). ROT-90 is ROT90 mirrored and TIP is a transient
# variant, so both are dropped. ROT180 stays, reframed as what it
# actually tests: a head-first landing on the 270 floor.
SCENARIOS = [
    ('DOWN', {}, 2),
    ('ROT90',  {'FAKE_ROT': '90'}, 1),
    ('ROT180', {'FAKE_ROT': '180'}, 1),
]
TILT_RE = re.compile(r'tilt (-?[\d.]+) w (-?[\d.]+) mode (\d+) .* perr (\d+)')


# Round 2 dimension reduction: parameters whose +/-0.15 gene
# perturbation moved fitness by < 2.0 in the sensitivity analysis
# (ga_sens.py, 2026-11-29) are frozen at the champion's values.
# Their genes are ignored by decode().
FROZEN = {}
_fp = os.path.join(HERE, 'ga_frozen.json')
if os.path.exists(_fp):
    FROZEN = json.load(open(_fp))


def decode(gene):
    out = {}
    for (name, dflt, lo, hi, lg), g in zip(PARAMS, gene):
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
    for (name, dflt, lo, hi, lg) in PARAMS:
        if lg:
            g.append((math.log(dflt) - math.log(lo)) / (math.log(hi) - math.log(lo)))
        else:
            g.append((dflt - lo) / (hi - lo))
    return g


def analyze(text):
    """Split the run into segments at poke markers and measure standing.

    KPI v4: a recovery is confirmed only when the body has been down in
    the segment, gets up, and then STAYS up until the segment ends (the
    next poke or the end of the run). Standing >= 3 s and then falling
    over on its own earns nothing; a wedged lean ends down, so it never
    confirms. Returns (segments, confirmed, final_run)."""
    segs = [[]]
    for line in text.splitlines():
        if '[v10] poke' in line:
            segs.append([])
            continue
        m = TILT_RE.search(line)
        if m:
            segs[-1].append((float(m.group(1)), float(m.group(2)),
                             int(m.group(3)), int(m.group(4))))
    confirmed = 0
    rec_down = []
    overshoots = 0
    partial_pts = []
    for seg in segs:
        fall_sign = 0
        for t, w, md, p in seg:
            if abs(t) > 0.85:
                fall_sign = 1 if t > 0 else -1
                break
        if fall_sign:
            for t, w, md, p in seg:
                if (md == 0 and 0.35 < abs(t) < 1.2
                        and (1 if t > 0 else -1) == -fall_sign):
                    overshoots += 1
                    break
        run, saw_down, down_lines = 0, False, 0
        longest = 0
        for t, w, md, p in seg:
            if md == 0 and abs(t) < 0.2:
                run += 1
                longest = max(longest, run)
            else:
                run = 0
                saw_down = True
                down_lines += 1
        ends_up = bool(seg) and seg[-1][2] == 0 and abs(seg[-1][0]) < 0.2
        if ends_up and run >= 3 and saw_down:
            confirmed += 1
            rec_down.append(down_lines)
        elif saw_down:
            # KPI v11: smooth partial credit, proportional to the
            # longest held stand (1 s grace, +3/s, cap +15) instead
            # of v10's flat +8 cliff at 2 s.
            partial_pts.append(min(15.0, 3.0 * max(0, longest - 1)))
    final_run = 0
    if segs[-1]:
        for t, w, md, p in reversed(segs[-1]):
            if md == 0 and abs(t) < 0.2:
                final_run += 1
            else:
                break
    return segs, confirmed, final_run, rec_down, overshoots, partial_pts


def score_output(text, max_rec=1):
    """KPI v11 (v10 + smooth partial credit proportional to held
    standing time). The scorer, not the controller,
    decides success: a recovery counts only when the body gets up and
    stays up until the next external fall or the end of the run.
    Any respawn fails the scenario outright (no free stand points).
    """
    segs, confirmed, final_run, rec_down, overshoots, partial_pts = analyze(text)
    lines = [row for seg in segs for row in seg]
    if not lines:
        return -30.0
    spin = sum(1 for t, w, m, p in lines if abs(w) > 8)
    if 'respawn' in text:
        return -20.0 - 0.5 * spin
    score = -0.5 * spin
    score -= 1.0 * sum(1 for t, w, m, p in lines if m == 0 and abs(t) > 2.6)
    # KPI v9: wall-leaning is a serious offence, judged by CONTACT,
    # not tilt: a 1 s line counts when the harness reported non-foot
    # wall contact in stand mode for >= 20 of its ~62 frames.
    # -1 per such second, cap -30 per scenario.
    lean_frames = [int(x) for x in
                   re.findall(r'grav -?\d+,-?\d+ lean (\d+)', text)]
    lean = 0
    for i, (t, w, m, p) in enumerate(lines):
        lf = lean_frames[i] if i < len(lean_frames) else 0
        if m == 0 and lf >= 20:
            lean += 1
    score -= min(30.0, 1.0 * lean)
    if max(p for t, w, m, p in lines) > 100:
        score -= 25.0  # disassembly
    for i in range(min(confirmed, max_rec)):
        score += (40.0 if i == 0 else 25.0 if i == 1 else 10.0)
    # KPI v11: partial credit as a stepping stone -- proportional
    # to the longest held stand per segment (cap +15 per segment,
    # at most max_rec segments; a held recovery earns +40).
    score += sum(sorted(partial_pts, reverse=True)[:max_rec])
    # KPI v5 shaping: no credit for wriggling. Each aborted get-up
    # start costs 1 (cap -15), each fully failed attempt costs 2
    # (cap -10), and a confirmed recovery loses 0.25 per second spent
    # down beyond a 6 s grace (cap -10 per recovery).
    score -= min(15.0, 1.0 * text.count('getup abort'))
    score -= min(10.0, 2.0 * text.count('getup failed'))
    for d in rec_down[:max_rec]:
        score -= min(10.0, 0.25 * max(0, d - 6))
        # KPI v6: speed bonus -- reaching 'standing' fast pays up to
        # +14 per recovery (1 pt per second under a 14 s budget).
        score += max(0.0, 14.0 - d)
    # KPI v7: no flopping over to the other side. Crossing to the
    # opposite side of the fall while rising costs 5 per segment.
    score -= 5.0 * overshoots
    last_up = lines[-1][2] == 0 and abs(lines[-1][0]) < 0.2
    if last_up and final_run >= 3 and confirmed >= 1:
        score += min(15.0, float(final_run))  # still standing at the end
    return score


def scenario_facts(text):
    segs, confirmed, final_run, rec_down, overshoots, partial_pts = analyze(text)
    lines = [row for seg in segs for row in seg]
    final_up = (bool(lines) and lines[-1][2] == 0
                and abs(lines[-1][0]) < 0.2 and final_run >= 3)
    return confirmed, ('respawn' in text), final_up


def evaluate(gene):
    params = decode(gene)
    env = dict(os.environ)
    for k, v in params.items():
        env[k] = repr(v)
    total = 0.0
    rows = []
    for name, scen, cap in SCENARIOS:
        e = dict(env)
        e.update(scen)
        try:
            r = subprocess.run([BIN], capture_output=True, text=True,
                               timeout=40, cwd=CWD, env=e)
            sc = score_output(r.stdout, cap)
            nrec, respawn, final_up = scenario_facts(r.stdout)
            nrec = min(nrec, cap)
        except subprocess.TimeoutExpired:
            sc, nrec, respawn, final_up = -20.0, 0, False, False
        total += sc
        rows.append({'scenario': name, 'score': round(sc, 1),
                     'recoveries': nrec, 'respawn': respawn,
                     'final_up': final_up})
    return total, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', type=int, default=36)
    ap.add_argument('--gens', type=int, default=200)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seed-best', action='store_true',
                    help='seed pop[1] from ga_best.json if present')
    ap.add_argument('--start-gen', type=int, default=0,
                    help='generation number to start logging from')
    ap.add_argument('--immigrants', type=int, default=0,
                    help='fresh random individuals injected per generation')
    args = ap.parse_args()
    rng = random.Random(args.seed)
    dflt = default_gene()
    n = len(PARAMS)

    pop = [dflt]
    if args.seed_best:
        bp = os.path.join(HERE, 'ga_best.json')
        if os.path.exists(bp):
            saved = json.load(open(bp)).get('params', {})
            gene = []
            for (name, d, lo, hi, lg) in PARAMS:
                v = saved.get(name, d)
                if lg:
                    g = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
                else:
                    g = (v - lo) / (hi - lo)
                gene.append(min(1.0, max(0.0, g)))
            pop.append(gene)
    for i in range(args.pop - len(pop)):
        if i % 5 < 3:  # jittered around defaults
            pop.append([min(1.0, max(0.0, d + rng.gauss(0, 0.15))) for d in dflt])
        else:          # uniform exploration
            pop.append([rng.random() for _ in range(n)])

    logf = open(os.path.join(HERE, 'ga_progress.log'), 'a', buffering=1)
    logf.write(f'# start gen={args.start_gen} kpi=v11\n')
    best_path = os.path.join(HERE, 'ga_best.json')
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

    os.makedirs(os.path.join(HERE, 'ga_gen_best'), exist_ok=True)
    for gen in range(args.start_gen, args.start_gen + args.gens):
        t0 = time.time()
        results = eval_pop(pop)
        fits = [r[0] for r in results]
        rows_all = [r[1] for r in results]
        order = sorted(range(len(pop)), key=lambda i: -fits[i])
        pop = [pop[i] for i in order]
        fits = [fits[i] for i in order]
        rows_all = [rows_all[i] for i in order]
        med = fits[len(fits) // 2]
        # --- per-generation KPI audit of this generation's champion ---
        problems = []
        for row in rows_all[0]:
            if row['respawn'] and row['score'] > -20.0:
                problems.append(f"{row['scenario']}: respawnなのにスコア{row['score']}")
            if row['score'] > 5 and row['recoveries'] == 0:
                problems.append(f"{row['scenario']}: スコア{row['score']}なのに検証済み回復ゼロ")
            if row['recoveries'] >= 1 and row['score'] <= 0 and not row['respawn']:
                problems.append(f"{row['scenario']}: 回復{row['recoveries']}回あるのにスコア{row['score']}")
        verdict = 'SUSPECT' if problems else 'OK'
        with open(os.path.join(HERE, 'ga_gen_best', f'gen{gen:03d}.json'), 'w') as f:
            json.dump({'gen': gen, 'fitness': fits[0],
                       'params': decode(pop[0]),
                       'audit': {'verdict': verdict, 'problems': problems,
                                 'rows': rows_all[0]}}, f, indent=1)
        if fits[0] > best_fit:
            best_fit, best_gene = fits[0], list(pop[0])
            with open(best_path, 'w') as f:
                json.dump({'gen': gen, 'fitness': best_fit,
                           'params': decode(best_gene)}, f, indent=1)
        logf.write(f'gen {gen}: best {fits[0]:.1f} median {med:.1f} '
                   f'({time.time() - t0:.0f}s) audit {verdict}'
                   + (f": {'; '.join(problems)}" if problems else '') + '\n')
        print(f'gen {gen}: best {fits[0]:.1f} median {med:.1f}', flush=True)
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
        # Diversity: replace the tail with fresh random immigrants
        # (elites at the head are never touched).
        for k in range(min(args.immigrants, args.pop - 3)):
            newpop[args.pop - 1 - k] = [rng.random() for _ in range(n)]
        pop = newpop
    pool.close()


if __name__ == '__main__':
    main()
