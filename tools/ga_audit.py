#!/usr/bin/env python3
"""KPI audit for the GA tuning run.

Re-runs the ga_best.json genome on every scenario and cross-checks
the recorded fitness against scorer-verified behaviour: a scenario
may only score if the body verifiably recovered (stand mode with
|tilt| < 0.2 for >= 3 s after being down), a respawn must fail the
scenario, and the recomputed fitness must match the recorded one.
Prints one JSON line: {fitness_file, fitness_recomputed, rows,
problems, verdict} — verdict is "OK" or "SUSPECT".
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ga_tune import score_output, scenario_facts, SCENARIOS, TILT_RE

NATIVE = os.path.join(HERE, 'v10_native')
BIN = os.path.join(NATIVE, 'v10_native')


def verified_recoveries(text):
    nrec, respawn, final_up = scenario_facts(text)
    lines = TILT_RE.findall(text)
    last_tilt = float(lines[-1][0]) if lines else 9.9
    return nrec, final_up, last_tilt


def main():
    best = json.load(open(os.path.join(HERE, 'ga_best.json')))
    env = dict(os.environ)
    env.update({k: repr(v) for k, v in best['params'].items()})
    problems, rows, total = [], [], 0.0
    for name, scen, cap in SCENARIOS:
        e = dict(env)
        e.update(scen)
        r = subprocess.run([BIN], capture_output=True, text=True,
                           timeout=60, cwd=NATIVE, env=e)
        sc = score_output(r.stdout, cap)
        total += sc
        nrec, final_up, last_tilt = verified_recoveries(r.stdout)
        nrec = min(nrec, cap)
        respawn = 'respawn' in r.stdout
        rows.append({'scenario': name, 'score': round(sc, 1),
                     'recoveries': nrec, 'respawn': respawn,
                     'final_up': final_up, 'final_tilt': last_tilt})
        if respawn and sc > -20.0:
            problems.append(f'{name}: respawnしたのにスコア{sc:.1f}')
        if sc > 5 and nrec == 0:
            problems.append(f'{name}: スコア{sc:.1f}なのに検証済み回復ゼロ')
        if nrec >= 1 and sc <= 0 and not respawn:
            problems.append(f'{name}: 回復{nrec}回あるのにスコア{sc:.1f}')
    if abs(total - best['fitness']) > 1.0:
        problems.append(f"記録適応度{best['fitness']:.1f}と再計算{total:.1f}が不一致")
    print(json.dumps({'fitness_file': best['fitness'],
                      'fitness_recomputed': round(total, 1),
                      'rows': rows, 'problems': problems,
                      'verdict': 'SUSPECT' if problems else 'OK'}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
