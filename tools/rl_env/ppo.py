#!/usr/bin/env python3
"""PPO trainer for the v10 get-up policy (HumanUp/HoST-style:
stage-I discovery with randomized fallen-pose inits).

Drives K env_server processes (each hosting NW phys.h worlds) over
the binary pipe protocol. The actor is deliberately small
(53 -> 128 -> 128 -> 11, ~25k params) so the finished policy fits
and runs on the M5StickS3.

Every --eval-every iterations the current policy is scored on the
GA's three scenarios through the env server's eval mode, using the
GA's own KPI scorer (tools/ga_tune.py) -- the number is directly
comparable with the GA champion's.

Usage: ppo.py --procs 2 --worlds 16 --iters 500 [--resume]
Logs: rl_progress.log; checkpoints: rl_last.pt / rl_best.pt
"""
import argparse, os, struct, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
BIN = os.path.join(HERE, 'env_server')
NJ, OBS = 11, 53

import torch
import torch.nn as nn

# RESET mode mix for new episodes (mode, probability):
# fallen on each of the four floors + standing starts (the policy
# must also learn to STAY up, not just get up).
MIX = [(0, 0.40), (4, 0.15), (2, 0.10), (5, 0.10), (1, 0.15), (3, 0.10)]


def sample_mode(rng):
    r = rng.random()
    acc = 0.0
    for mode, p in MIX:
        acc += p
        if r < acc:
            return mode
    return 0


class EnvProc:
    def __init__(self, nw):
        self.nw = nw
        self.p = subprocess.Popen([BIN, str(nw)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE)

    def _rd(self, n):
        b = self.p.stdout.read(n)
        if len(b) != n:
            raise RuntimeError('env server died')
        return b

    def reset(self, w, mode, seed):
        self.p.stdin.write(struct.pack('<Biii', 2, w, mode, seed))
        self.p.stdin.flush()
        return np.frombuffer(self._rd(OBS * 4), dtype=np.float32).copy()

    def step(self, acts):
        self.p.stdin.write(b'\x01' + acts.astype(np.float32).tobytes())
        self.p.stdin.flush()
        obs = np.frombuffer(self._rd(self.nw * OBS * 4),
                            dtype=np.float32).reshape(self.nw, OBS).copy()
        rew = np.frombuffer(self._rd(self.nw * 4), dtype=np.float32).copy()
        done = np.frombuffer(self._rd(self.nw), dtype=np.uint8).copy()
        return obs, rew, done

    def teacher_query(self):
        """Stand controller's targets for the worlds' CURRENT states
        (no stepping) + per-world standing mask (env cmd 8)."""
        self.p.stdin.write(b'\x08')
        self.p.stdin.flush()
        act = np.frombuffer(self._rd(self.nw * NJ * 4),
                            dtype=np.float32).reshape(self.nw, NJ).copy()
        mask = np.frombuffer(self._rd(self.nw), dtype=np.uint8).copy()
        return act, mask

    def eval_begin(self, scen):
        self.p.stdin.write(struct.pack('<Bi', 3, scen))
        self.p.stdin.flush()
        return np.frombuffer(self._rd(OBS * 4), dtype=np.float32).copy()

    def eval_log(self):
        self.p.stdin.write(b'\x04')
        self.p.stdin.flush()
        ln = struct.unpack('<I', self._rd(4))[0]
        return self._rd(ln).decode()

    def close(self):
        try:
            self.p.stdin.write(b'\x09')
            self.p.stdin.flush()
        except Exception:
            pass


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(OBS, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, NJ))
        self.critic = nn.Sequential(
            nn.Linear(OBS, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 1))
        self.log_std = nn.Parameter(torch.full((NJ,), -0.5))

    def dist(self, obs):
        mean = self.actor(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


class ObsNorm:
    def __init__(self):
        self.mean = np.zeros(OBS, dtype=np.float64)
        self.var = np.ones(OBS, dtype=np.float64)
        self.n = 0

    def update(self, x):
        self.n += len(x)
        m = x.mean(axis=0)
        v = x.var(axis=0)
        delta = m - self.mean
        self.mean += delta * len(x) / self.n
        self.var += (v - self.var) * len(x) / self.n + \
            delta ** 2 * (self.n - len(x)) * len(x) / self.n ** 2

    def norm(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8),
                       -5, 5).astype(np.float32)


def run_eval(ev, model, norm, device):
    import ga_tune
    total = 0.0
    rows = []
    with torch.no_grad():
        for scen, cap in [(0, 2), (1, 1), (2, 1)]:
            obs = ev.eval_begin(scen)
            for _ in range(3456):
                o = torch.as_tensor(norm.norm(obs[None]), device=device)
                a = model.actor(o).cpu().numpy()[0]
                obs_all, _, done = ev.step(np.tile(a, (ev.nw, 1)))
                obs = obs_all[0]
                if done[0]:
                    break
            log = ev.eval_log()
            sc = ga_tune.score_output(log, cap)
            total += sc
            rows.append((['DOWN', 'ROT90', 'ROT180'][scen], round(sc, 1)))
    return total, rows


def run_walk_eval(ev, model, norm, device, episodes=8):
    """Walk-task headline metric (drives best-checkpoint saving for
    walk runs): K episodes per standing gravity mode (1 = floor is
    the 270-wide bottom, 3 = floor is the 480-long left wall), 20 s
    each, deterministic mean policy. Distance = cumulative positive
    COM displacement along +gTan accumulated only while upright
    (|tilt| < 0.5, COM height > 55), read from obs[3] (COM tangent
    offset vs world centre, x240). Score = mean of the per-mode mean
    distances (falls truncate episodes, so they already hurt)."""
    import math
    rows = []
    mode_means = []
    with torch.no_grad():
        for mode in (1, 3):
            center_tan = 135.0 if mode == 1 else 240.0
            dists, ups, falls = [], [], 0
            for ep in range(episodes):
                obs = ev.reset(0, mode, 777000 + mode * 1000 + ep)
                prev = float(obs[3]) * 240.0 + center_tan
                dist, up_steps, fell, steps = 0.0, 0, False, 0
                for t in range(1201):
                    o = torch.as_tensor(norm.norm(obs[None]), device=device)
                    a = model.actor(o).cpu().numpy()[0]
                    obs_all, _, done = ev.step(np.tile(a, (ev.nw, 1)))
                    obs = obs_all[0]
                    steps = t + 1
                    th = math.atan2(float(obs[0]), float(obs[1]))
                    h = float(obs[4]) * 120.0
                    cur = float(obs[3]) * 240.0 + center_tan
                    if abs(th) < 0.5 and h > 55.0:
                        up_steps += 1
                        if cur > prev:
                            dist += cur - prev
                    prev = cur
                    if done[0]:
                        fell = t < 1200
                        break
                dists.append(dist)
                ups.append(up_steps / max(steps, 1))
                falls += 1 if fell else 0
            md = float(np.mean(dists))
            mode_means.append(md)
            rows.append((f'mode{mode}', round(md, 1),
                         f'falls {falls}/{episodes}',
                         f'up {float(np.mean(ups)):.2f}'))
    return float(np.mean(mode_means)), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=2)
    ap.add_argument('--worlds', type=int, default=16)
    ap.add_argument('--iters', type=int, default=500)
    ap.add_argument('--rollout', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--eval-every', type=int, default=25)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--tag', default='rl',
                    help='checkpoint/log prefix (<tag>_last.pt etc.)')
    ap.add_argument('--stand-frac', type=float, default=-1.0,
                    help='if >=0, rescale the reset MIX so standing-start '
                         'modes (1, 3) get this total probability')
    ap.add_argument('--init', default='',
                    help='initialize model+obs-norm from this checkpoint '
                         '(fresh optimizer; for fine-tuning rounds)')
    ap.add_argument('--aux-bc', type=float, default=0.0,
                    help='weight of the auxiliary behavior-cloning loss '
                         'toward the firmware stand controller, applied '
                         'only on standing-masked samples (0 = off)')
    ap.add_argument('--walk', action='store_true',
                    help='walk task: standing-start reset mix, walk '
                         'eval drives best-checkpoint saving; requires '
                         'RL_TASK=walk in the env servers (set here)')
    args = ap.parse_args()

    if args.walk:
        global MIX
        os.environ['RL_TASK'] = 'walk'
        # ~85% standing starts on the two floors the walk eval uses,
        # ~15% fallen starts so recovery is not fully forgotten.
        MIX = [(1, 0.425), (3, 0.425), (0, 0.075), (2, 0.075)]
        print('walk task: reset MIX:', MIX, flush=True)

    if args.stand_frac >= 0:
        # (MIX is declared global in the --walk block above)
        st = [(m, w) for m, w in MIX if m in (1, 3)]
        fa = [(m, w) for m, w in MIX if m not in (1, 3)]
        ss = sum(w for _, w in st)
        fs = sum(w for _, w in fa)
        MIX = ([(m, w / fs * (1 - args.stand_frac)) for m, w in fa]
               + [(m, w / ss * args.stand_frac) for m, w in st])
        print('reset MIX:', MIX, flush=True)

    torch.set_num_threads(2)
    device = 'cpu'
    rng = np.random.default_rng(args.seed)
    model = ActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    norm = ObsNorm()
    start_iter = 0
    best_eval = -1e18
    last_path = os.path.join(HERE, f'{args.tag}_last.pt')
    best_path = os.path.join(HERE, f'{args.tag}_best.pt')
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, weights_only=False)
        model.load_state_dict(ck['model'])
        norm.mean, norm.var, norm.n = ck['mean'], ck['var'], ck['n']
        print(f'initialized from {args.init} (iter {ck.get("iter")})',
              flush=True)
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        norm.mean, norm.var, norm.n = ck['mean'], ck['var'], ck['n']
        start_iter = ck['iter']
        best_eval = ck.get('best_eval', -1e18)
        print(f'resumed at iter {start_iter}', flush=True)

    procs = [EnvProc(args.worlds) for _ in range(args.procs)]
    ev = EnvProc(1)
    NW = args.worlds
    obs = np.zeros((args.procs, NW, OBS), dtype=np.float32)
    for pi, ep in enumerate(procs):
        for w in range(NW):
            obs[pi, w] = ep.reset(w, sample_mode(rng),
                                  int(rng.integers(1 << 30)))

    logf = open(os.path.join(HERE, f'{args.tag}_progress.log'), 'a', buffering=1)
    ep_ret, ep_succ = [], []
    cur_ret = np.zeros((args.procs, NW))
    cur_succ = np.zeros((args.procs, NW))
    total_steps = 0
    t0 = time.time()
    gamma, lam, clip = 0.99, 0.95, 0.2

    for it in range(start_iter, start_iter + args.iters):
        # ---- rollout ----
        buf = {k: [] for k in ('obs', 'act', 'logp', 'rew', 'done', 'val')}
        if args.aux_bc > 0:
            buf['tact'] = []
            buf['tmask'] = []
        for t in range(args.rollout):
            flat = obs.reshape(-1, OBS)
            norm.update(flat)
            with torch.no_grad():
                o = torch.as_tensor(norm.norm(flat))
                d = model.dist(o)
                a = d.sample()
                logp = d.log_prob(a).sum(-1)
                v = model.value(o)
            acts = a.numpy().reshape(args.procs, NW, NJ)
            buf['obs'].append(norm.norm(flat))
            buf['act'].append(a.numpy())
            buf['logp'].append(logp.numpy())
            buf['val'].append(v.numpy())
            rews = np.zeros((args.procs, NW), dtype=np.float32)
            dones = np.zeros((args.procs, NW), dtype=np.float32)
            if args.aux_bc > 0:
                tact_all = np.zeros((args.procs, NW, NJ), dtype=np.float32)
                tmask_all = np.zeros((args.procs, NW), dtype=np.float32)
            for pi, ep in enumerate(procs):
                if args.aux_bc > 0:
                    # teacher targets for the state that produced the
                    # stored obs (queried BEFORE this proc steps)
                    ta, tm = ep.teacher_query()
                    tact_all[pi] = ta
                    tmask_all[pi] = tm
                o2, r2, d2 = ep.step(acts[pi])
                obs[pi] = o2
                rews[pi] = r2
                dones[pi] = d2
                cur_ret[pi] += r2
                cur_succ[pi] = np.maximum(cur_succ[pi], r2)
                for w in range(NW):
                    if d2[w]:
                        ep_ret.append(float(cur_ret[pi, w]))
                        ep_succ.append(1.0 if cur_succ[pi, w] > 40 else 0.0)
                        cur_ret[pi, w] = 0
                        cur_succ[pi, w] = 0
                        obs[pi, w] = ep.reset(w, sample_mode(rng),
                                              int(rng.integers(1 << 30)))
            buf['rew'].append(rews.reshape(-1))
            buf['done'].append(dones.reshape(-1))
            if args.aux_bc > 0:
                buf['tact'].append(tact_all.reshape(-1, NJ))
                buf['tmask'].append(tmask_all.reshape(-1))
            total_steps += args.procs * NW
        # ---- GAE ----
        with torch.no_grad():
            o = torch.as_tensor(norm.norm(obs.reshape(-1, OBS)))
            last_v = model.value(o).numpy()
        adv = np.zeros_like(buf['rew'][0])
        rets = []
        for t in reversed(range(args.rollout)):
            delta = (buf['rew'][t] + gamma * last_v * (1 - buf['done'][t])
                     - buf['val'][t])
            adv = delta + gamma * lam * (1 - buf['done'][t]) * adv
            rets.append(adv + buf['val'][t])
            last_v = buf['val'][t]
        rets.reverse()
        O = np.stack(buf['obs']).reshape(-1, OBS)
        A = np.stack(buf['act']).reshape(-1, NJ)
        LP = np.stack(buf['logp']).reshape(-1)
        ADV = np.stack(rets).reshape(-1) - np.stack(buf['val']).reshape(-1)
        RET = np.stack(rets).reshape(-1)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        if args.aux_bc > 0:
            TACT = np.stack(buf['tact']).reshape(-1, NJ)
            TMASK = np.stack(buf['tmask']).reshape(-1)
            mask_frac = float(TMASK.mean())
        # ---- PPO update ----
        n = len(O)
        idx = np.arange(n)
        aux_num, aux_den = 0.0, 0.0
        for _ in range(10):
            rng.shuffle(idx)
            for s in range(0, n, 2048):
                mb = idx[s:s + 2048]
                o = torch.as_tensor(O[mb])
                a = torch.as_tensor(A[mb])
                d = model.dist(o)
                logp = d.log_prob(a).sum(-1)
                ratio = torch.exp(logp - torch.as_tensor(LP[mb]))
                adv_t = torch.as_tensor(ADV[mb], dtype=torch.float32)
                l1 = ratio * adv_t
                l2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t
                v = model.value(o)
                loss = -torch.min(l1, l2).mean() + \
                    0.5 * ((v - torch.as_tensor(RET[mb], dtype=torch.float32)) ** 2).mean() - \
                    0.01 * d.entropy().sum(-1).mean()
                if args.aux_bc > 0:
                    # graft the teacher's narrow-stance style onto the
                    # policy, but only where the body is standing --
                    # get-up behaviour is left entirely to PPO.
                    # The mean is tanh-squashed first: a PPO actor's
                    # raw output is unbounded (rl4's spans -13..+12;
                    # the env clamps it), so a plain MSE against
                    # teacher targets in [-1,1] measured 53.6 and
                    # destroyed rl7 in its first iteration. tanh keeps
                    # the loss bounded (<=4) with nonzero gradient.
                    mean = torch.tanh(model.actor(o))
                    tact_t = torch.as_tensor(TACT[mb], dtype=torch.float32)
                    mask_t = torch.as_tensor(TMASK[mb], dtype=torch.float32)
                    per = ((mean - tact_t) ** 2).mean(-1)
                    aux = (per * mask_t).sum() / mask_t.sum().clamp(min=1.0)
                    loss = loss + args.aux_bc * aux
                    aux_num += float((per * mask_t).sum())
                    aux_den += float(mask_t.sum())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
        mr = float(np.mean(ep_ret[-100:])) if ep_ret else float('nan')
        ms = float(np.mean(ep_succ[-100:])) if ep_succ else 0.0
        msg = (f'iter {it}: steps {total_steps} ep_ret {mr:.1f} '
               f'success {ms:.2f} ({time.time() - t0:.0f}s)')
        if args.aux_bc > 0:
            msg += (f' aux {aux_num / max(aux_den, 1.0):.4f} '
                    f'maskfrac {mask_frac:.2f}')
        print(msg, flush=True)
        logf.write(msg + '\n')
        # ---- eval + checkpoint ----
        if (it + 1) % args.eval_every == 0 or it == start_iter + args.iters - 1:
            if args.walk:
                tot, rows = run_walk_eval(ev, model, norm, device)
                msg = f'  eval iter {it}: WALK dist {tot:.1f} {rows}'
            else:
                tot, rows = run_eval(ev, model, norm, device)
                msg = f'  eval iter {it}: KPI total {tot:.1f} {rows}'
            print(msg, flush=True)
            logf.write(msg + '\n')
            ck = {'model': model.state_dict(), 'opt': opt.state_dict(),
                  'mean': norm.mean, 'var': norm.var, 'n': norm.n,
                  'iter': it + 1, 'best_eval': max(best_eval, tot)}
            torch.save(ck, last_path)
            if tot > best_eval:
                best_eval = tot
                ck['best_eval'] = best_eval
                torch.save(ck, best_path)
    for ep in procs:
        ep.close()
    ev.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
