#!/usr/bin/env python3
"""Server-side GA gallery publisher (round 2).

Runs ON the Vultr runner next to the GA: builds the gallery status
from the local ga_progress.log / ga_best.json / ga_gen_best, renders
milestone GIFs with ga_anim.py, and pushes both to the muse-body
Worker through its key-gated POST endpoints (no Cloudflare API
token needed on the server).

Writes are change-only (plus a 10 min heartbeat) to stay well
inside KV write quotas: roughly one status write per generation.

Usage: ga_server_publish.py [--loop SECONDS] [--once]
State: tools/ga_server_publish_state.json
"""
import argparse, glob, hashlib, json, os, re, subprocess, sys, time
import urllib.request
from datetime import datetime, timezone, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD = 'https://muse-body.rst34shimizuku.workers.dev'
KEY = 'YOURKEY'
UA = {'User-Agent': 'curl/8.5.0'}
STATE = os.path.join(HERE, 'ga_server_publish_state.json')
ANIM_OUT = os.path.join(HERE, 'ga_anim_out')
GEN_RE = re.compile(
    r'gen (\d+): best (-?[\d.]+) median (-?[\d.]+) \(\d+s\)'
    r'(?: audit (\w+))?')


def post(path, data, ctype):
    req = urllib.request.Request(BOARD + path, data=data, method='POST',
                                 headers={**UA, 'Content-Type': ctype})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.status


def build_status():
    per_gen = {}
    latest = None
    with open(os.path.join(HERE, 'ga_progress.log')) as f:
        for line in f:
            if line.startswith('# start'):
                per_gen = {}
                continue
            m = GEN_RE.search(line)
            if not m:
                continue
            gen = int(m.group(1))
            entry = {'gen': gen, 'best': float(m.group(2)),
                     'median': float(m.group(3)), 'audit': m.group(4)}
            if gen >= 9:
                per_gen[gen] = entry
            latest = entry
    history, run_max = [], None
    for gen in sorted(per_gen):
        b = per_gen[gen]['best']
        run_max = b if run_max is None else max(run_max, b)
        history.append([gen, run_max])
    best = {}
    bp = os.path.join(HERE, 'ga_best.json')
    if os.path.exists(bp):
        best = json.load(open(bp))
    audit = latest.get('audit') if latest else None
    if audit is None and latest:
        gf = os.path.join(HERE, 'ga_gen_best', f"gen{latest['gen']:03d}.json")
        if os.path.exists(gf):
            audit = json.load(open(gf)).get('audit', {}).get('verdict')
    running = subprocess.run(['pgrep', '-f', '[g]a_tune.py'],
                             capture_output=True).returncode == 0
    milestones = []
    if os.path.exists(STATE):
        try:
            milestones.extend(json.load(open(STATE)).get('legacy', []))
        except Exception:
            pass
    seen = {m['gen'] for m in milestones}
    for path in sorted(glob.glob(os.path.join(ANIM_OUT, 'gen*.gif'))):
        gen = int(re.search(r'gen(\d+)\.gif', path).group(1))
        if gen in seen:
            continue
        fit = None
        gf = os.path.join(HERE, 'ga_gen_best', f'gen{gen:03d}.json')
        if os.path.exists(gf):
            fit = json.load(open(gf)).get('fitness')
        milestones.append({'gen': gen, 'fitness': fit})
    milestones.sort(key=lambda m: m['gen'])
    return {
        'gen': latest['gen'] if latest else None,
        'gen_best': latest['best'] if latest else None,
        'median': latest['median'] if latest else None,
        'audit': audit,
        'best_fitness': best.get('fitness'),
        'best_gen': best.get('gen'),
        'running': running,
        'updated': datetime.now(timezone(timedelta(hours=9))).strftime(
            '%Y-%m-%d %H:%M:%S JST'),
        'history': history,
        'milestones': milestones,
    }


def render_milestones(state):
    """Render + upload a GIF for each new 5-gen milestone whose
    per-generation champion file exists."""
    done = state.setdefault('gifs', {})
    latest = build_status()['gen']
    if not latest:
        return
    # Only render milestones from the current era: the first cycle
    # records the current gen as the floor (round-1 GIFs already sit
    # in KV and are listed via the state's legacy entries).
    floor = state.setdefault('floor', latest)
    first = (floor // 5 + 1) * 5
    for gen in range(first, latest + 1, 5):
        gf = os.path.join(HERE, 'ga_gen_best', f'gen{gen:03d}.json')
        if not os.path.exists(gf):
            continue
        out = os.path.join(ANIM_OUT, f'gen{gen:03d}.gif')
        if str(gen) in done and os.path.exists(out):
            continue
        os.makedirs(ANIM_OUT, exist_ok=True)
        r = subprocess.run(
            ['python3', os.path.join(HERE, 'ga_anim.py'),
             '--milestone', str(gen), '--out', out],
            capture_output=True, text=True, timeout=300)
        if r.returncode != 0 or not os.path.exists(out):
            print(f'milestone {gen}: render failed: {r.stdout[-200:]} '
                  f'{r.stderr[-200:]}', flush=True)
            continue
        with open(out, 'rb') as f:
            data = f.read()
        post(f'/ga/gif/{gen}?k={KEY}', data, 'image/gif')
        done[str(gen)] = len(data)
        print(f'milestone {gen}: gif uploaded ({len(data)} B)', flush=True)


def cycle(state):
    render_milestones(state)
    status = build_status()
    payload = json.dumps(status).encode()
    digest = hashlib.md5(payload).hexdigest()
    now = time.time()
    if digest != state.get('digest') or now - state.get('sent_at', 0) > 600:
        post(f'/ga/publish?k={KEY}', payload, 'application/json')
        state['digest'] = digest
        state['sent_at'] = now
        print(f"published gen={status['gen']} best={status['best_fitness']} "
              f"running={status['running']}", flush=True)
    with open(STATE, 'w') as f:
        json.dump(state, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--loop', type=int, default=0,
                    help='repeat every N seconds (0 = one cycle)')
    args = ap.parse_args()
    state = {}
    if os.path.exists(STATE):
        state = json.load(open(STATE))
    while True:
        try:
            cycle(state)
        except Exception as e:
            print(f'cycle failed: {e}', flush=True)
        if not args.loop:
            return 0
        time.sleep(args.loop)


if __name__ == '__main__':
    sys.exit(main())
