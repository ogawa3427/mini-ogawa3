#!/usr/bin/env python3
"""Publish GA progress + milestone animations to the Cloudflare
gallery (Worker muse-body, routes /ga, /ga/api, /ga/gif/<gen>).

Reads ga_progress.log / ga_best.json / ga_gen_best and the milestone
GIFs, uploads new GIFs and a fresh status JSON to KV. Safe to run
repeatedly; unchanged GIFs are skipped via a local state file.
"""
import glob, json, os, re, subprocess, sys, time
from datetime import datetime, timezone, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
CF = os.path.expanduser('~/workspace/custom-connectors/custom.cloudflare/bin/cf.py')
ACCOUNT = '2c3aea30935f231adc0f163401b001ed'
NS = '9dd3f4f90b4445d6acea6deb9d59ed18'
ANIM_DIR = os.path.expanduser(
    '~/workspace/goals/makotalk-japanese-tts-on-m5sticks3/files/ga_anim')
STATE = os.path.join(HERE, 'ga_publish_state.json')
GEN_RE = re.compile(
    r'gen (\d+): best (-?[\d.]+) median (-?[\d.]+) \(\d+s\)'
    r'(?: audit (\w+))?')


def kv_put(key, path):
    r = subprocess.run(['python3', CF, 'kv-put-bin', ACCOUNT, NS, key, path],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f'kv-put {key} failed: {r.stdout[-200:]} {r.stderr[-200:]}')


def main():
    # ---- progress log: v2 era is gen >= 9; keep last line per gen ----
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

    # '[g]a_tune.py' avoids pgrep matching its own invoking shell, whose
    # command line would otherwise contain the literal pattern.
    running = subprocess.run(['pgrep', '-f', '[g]a_tune.py'],
                             capture_output=True).returncode == 0
    remote_checked = False
    if not running:
        # The GA may run on the Vultr runner (ga-runner): check there.
        try:
            r = subprocess.run(
                ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                 '-o', 'ProxyCommand=python3 /home/hatch/workspace/tools/proxy_connect.py %h %p',
                 '-i', '/home/hatch/.ssh/id_ed25519',
                 'root@108.160.136.69', 'pgrep -f [g]a_tune.py'],
                capture_output=True, timeout=25)
            remote_checked = True
            running = r.returncode == 0
        except Exception:
            running = False
    if not running and not remote_checked:
        # Only a best-effort fallback when the remote host could not be
        # reached at all (a definite "no process" from pgrep above must
        # stand). Note the local log mtime is refreshed by ga_sync_back.sh
        # every 5 min, so this is meaningful only when sync is down too.
        log = os.path.join(HERE, 'ga_progress.log')
        if os.path.exists(log):
            age = time.time() - os.path.getmtime(log)
            running = age < 15 * 60

    # ---- milestone GIFs ----
    state = {'gif_sizes': {}}
    if os.path.exists(STATE):
        state = json.load(open(STATE))
    milestones = []
    for path in sorted(glob.glob(os.path.join(ANIM_DIR, 'gen*.gif'))):
        gen = int(re.search(r'gen(\d+)\.gif', path).group(1))
        size = os.path.getsize(path)
        if state['gif_sizes'].get(str(gen)) != size:
            kv_put(f'ga:gif:{gen}', path)
            state['gif_sizes'][str(gen)] = size
        fit = None
        gf = os.path.join(HERE, 'ga_gen_best', f'gen{gen:03d}.json')
        if os.path.exists(gf):
            fit = json.load(open(gf)).get('fitness')
        milestones.append({'gen': gen, 'fitness': fit})

    status = {
        'gen': latest['gen'] if latest else None,
        'gen_best': latest['best'] if latest else None,
        'median': latest['median'] if latest else None,
        'audit': audit,
        'best_fitness': best.get('fitness'),
        'best_gen': best.get('gen'),
        'running': running,
        'updated': datetime.now(timezone(timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S JST'),
        'history': history,
        'milestones': milestones,
    }
    tmp = '/tmp/ga_status.json'
    with open(tmp, 'w') as f:
        json.dump(status, f)
    kv_put('ga:status', tmp)
    with open(STATE, 'w') as f:
        json.dump(state, f)
    print(json.dumps({'published_gen': status['gen'],
                      'milestones': [m['gen'] for m in milestones],
                      'running': running}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
