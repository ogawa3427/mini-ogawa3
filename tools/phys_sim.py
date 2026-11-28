#!/usr/bin/env python3
"""Host physics simulator: a faithful port of the firmware's rigid-body
physics + body controller + behavior brain (src/v6_main.cpp, v9.10).

Used to tune walking/standing/getting-up WITHOUT the device: the Mac
(and its USB bridge) can be closed while this runs. Constants in
PARAMS mirror the firmware literals; when tuning settles, port the
winning values back into the firmware by hand.

Usage: python3 phys_sim.py [scenario] [seconds] [seed] [dt_frame]
Scenarios: stand, side, long, tip, drop, all
"""
import math
import random
import sys

W, H = 135, 240
MX, MY = W / 2 - 3, H / 2 - 3
R, L, INERTIA = 24.0, 31.0, 600.0

# --- tunable parameters (mirror firmware constants) ---
P = dict(
    fric_k=0.9,        # tangential velocity removed per contact substep
    fric_mu=1.6,       # friction clamp = mu * max(j, fric_floor)
    fric_floor=10.0,
    bal_p=75.0,        # balance torque: INERTIA * (bal_p*err - bal_d*w)
    bal_d=11.0,
    bal_cap=26000.0,
    bal_range=1.05,    # balance controller active while |err| <= this
    shift_gain=420.0,  # COM shift force = gain * sin(err)
    land_boost=1.8,
    walk_gain=6.0,     # walk force = gain * (des - cv)
    walk_des=40.0,     # walk target speed cap
    abort_err_w=0.65,  # brain abort thresholds while walking / exercising
    abort_err_e=0.3,
    fric_walk_scale=0.35,  # friction multiplier while the walk state is active
    walk_lean=0.0,        # virtual lean of the stand target toward the walk dir
    walk_gate=0.0,        # if >0: cut the walk drive while |err| exceeds this
    shift_walk=0.0,       # COM-shift force multiplier while walking
    walk_fcap=700.0,      # walk force cap
    walk_prof=1.4,        # desired speed = min(d * walk_prof, walk_des)
    walk_full=0.0,        # 1: walk (nearly) the whole free length each time
    walk_min=26.0,        # minimum cruise speed while far from the target
    walk_arr=14.0,        # arrival radius
    gu_p1=22000.0, gu_p1_err=0.35, gu_d1=3400.0, gu_cap1=26000.0,
    gu_p2=30000.0, gu_const2=4000.0, gu_d2=4200.0, gu_cap2=46000.0, gu_lift2=650.0,
    gu_p3=20000.0, gu_d3=5200.0, gu_cap3=26000.0, gu_lift3=500.0,
    gu_imp=60.0, gu_imp_ang=1.2,
    drag_g=0.6, drag_a=0.15, angdrag_g=2.0, angdrag_a=0.25,
)


def wrap_pi(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class Sim:
    def __init__(self, grav, dt_frame=0.069, seed=1, brain=True):
        self.gx, self.gy = grav
        self.dt_frame = dt_frame
        self.brain_on = brain
        self.trace = False
        self.rng = random.Random(seed)
        self.t = 0  # ms
        # body state
        self.x, self.y = 0.0, 76.0
        self.vx, self.vy = 0.0, 0.0
        self.ang, self.avel = 0.0, 0.0
        self.grounded = False
        self.b_init = False
        # controller state
        self.land_boost_until = 0
        self.stun_until = 0
        self.getup_start = 0
        self.getup_active = False
        self.getup_boost = 1.0
        self.rest_time = 0.0
        self.frame_impact = 0.0
        self.air_time = 0.0
        # brain state
        self.bhv = 0
        self.bhv_at = 0
        self.calm_since = 0
        self.next_action = 0
        self.walk_tx = self.walk_ty = 0.0
        self.step_phase = 0.0
        self.bhv_fx = self.bhv_fy = 0.0
        # metrics
        self.events = []
        self.down_episodes = 0
        self._was_down = False
        self.getup_attempts = 0
        self.getup_success = 0
        self._gu_err0 = 0.0
        self._gu_crossed = False
        self._gu_overshoot = 0.0
        self.gu_overshoots = []
        self.walk_starts = 0
        self.walk_arrived = 0
        self.walk_aborts = 0
        self.walk_dist = 0.0
        self.walk_timeouts = 0
        self.walk_displacements = []
        self.walk_durations = []
        self.slip_sum = 0.0   # during walk: mean |vt| at the feet contact
        self.slip_v_sum = 0.0  # during walk: mean body speed along the floor
        self.slip_frames = 0
        self._walk_x0 = self._walk_y0 = 0.0
        self.err_sq_sum = 0.0
        self.err_samples = 0
        self.ex_starts = 0
        self.ex_done = 0
        self.ex_aborts = 0
        self.stuns = 0

    # ---------- one firmware loop() iteration ----------
    def frame(self):
        dt = self.dt_frame
        t0 = self.t
        gx, gy = self.gx, self.gy
        g_len = math.hypot(gx, gy)
        if g_len > 800:
            ghx, ghy = gx / g_len, gy / g_len
            stand = math.atan2(-ghx, ghy)
            if not self.b_init:
                self.ang = stand
                self.b_init = True
        else:
            stand = 0.0
            ghx, ghy = (gx / g_len, gy / g_len) if g_len > 1 else (0.0, 1.0)

        # ===== controller (once per frame) =====
        ctrl_tq = ctrl_fx = ctrl_fy = 0.0
        imp_x = imp_y = imp_ang = 0.0
        stand_c = stand
        if self.bhv == 1 and P['walk_lean']:
            # lean the balance target toward the walk direction
            # (Segway-style drive): the controller's err is measured
            # against the leaned target; the brain keeps the true stand.
            dxw = self.walk_tx - self.x
            dyw = self.walk_ty - self.y
            dw = math.hypot(dxw, dyw)
            if dw > 1:
                lx = (dxw * math.cos(stand) + dyw * math.sin(stand)) / dw
                stand_c = stand + P['walk_lean'] * lx
        err = wrap_pi(stand_c - self.ang)
        speed = math.hypot(self.vx, self.vy)
        if t0 < self.stun_until:
            ctrl_tq = 0.0
        elif self.getup_active:
            gt = (t0 - self.getup_start) / 1000.0
            gb = self.getup_boost
            sgn = 1.0 if err > 0 else -1.0
            if gt < 0.25:
                tq = P['gu_p1'] * gb * (err * P['gu_p1_err']) - P['gu_d1'] * self.avel
                cap = P['gu_cap1'] * gb
                ctrl_tq = max(-cap, min(cap, tq))
            elif gt < 0.85:
                tq = P['gu_p2'] * gb * err + sgn * P['gu_const2'] * gb - P['gu_d2'] * self.avel
                cap = P['gu_cap2'] * gb
                ctrl_tq = max(-cap, min(cap, tq))
                if g_len > 100 and self.grounded:
                    ctrl_fx = -gx / g_len * P['gu_lift2']
                    ctrl_fy = -gy / g_len * P['gu_lift2']
            else:
                tq = P['gu_p3'] * gb * err - P['gu_d3'] * self.avel
                cap = P['gu_cap3'] * gb
                ctrl_tq = max(-cap, min(cap, tq))
                if g_len > 100 and self.grounded and gt < 1.6:
                    ctrl_fx = -gx / g_len * P['gu_lift3']
                    ctrl_fy = -gy / g_len * P['gu_lift3']
            if gt > 0.7 and abs(err) < 0.3 and abs(self.avel) < 1.2:
                self.getup_active = False
                self.getup_boost = 1.0
                self.getup_success += 1
                self.gu_overshoots.append(self._gu_overshoot)
            elif gt > 2.2:
                self.getup_active = False
                self.gu_overshoots.append(self._gu_overshoot)
                if abs(err) > 0.9 and self.getup_boost < 2.2:
                    self.getup_boost *= 1.35
        elif self.grounded and abs(err) <= P['bal_range']:
            boost = P['land_boost'] if t0 < self.land_boost_until else 1.0
            tq = INERTIA * (P['bal_p'] * err - P['bal_d'] * self.avel) * boost
            cap = P['bal_cap'] * boost
            ctrl_tq = max(-cap, min(cap, tq))
            if g_len > 100:
                s = P['shift_gain'] * math.sin(err) * boost
                if self.bhv == 1:
                    s *= P['shift_walk']
                ctrl_fx = ghy * s
                ctrl_fy = -ghx * s
        if not self.grounded or abs(err) <= 0.9:
            self.rest_time = 0.0
        frame_dt = min(dt, 0.11)
        if (not self.getup_active and t0 >= self.stun_until and self.grounded
                and abs(err) > 0.9 and abs(self.avel) < 0.5 and speed < 30):
            self.rest_time += frame_dt
            if self.rest_time > 0.4:
                self.getup_active = True
                self.getup_start = t0
                self.rest_time = 0.0
                self.getup_attempts += 1
                self._gu_err0 = err
                self._gu_crossed = False
                self._gu_overshoot = 0.0
                imp_x = math.sin(self.ang) * P['gu_imp']
                imp_y = -math.cos(self.ang) * P['gu_imp']
                imp_ang = (1 if err > 0 else -1) * P['gu_imp_ang']
                self.events.append((t0, 'getup'))

        # ===== physics substeps =====
        self.frame_impact = 0.0
        self.dbg = dict(tq=ctrl_tq, fx=ctrl_fx, fy=ctrl_fy, jt=0.0, jn=0.0, slip=0.0, slipn=0)
        h = 1.0 / 120.0
        steps = max(1, min(14, int(frame_dt / h + 0.5)))
        contact_now = False
        for s in range(steps):
            self.vx += gx * h
            self.vy += gy * h
            self.vx += (ctrl_fx + self.bhv_fx) * h
            self.vy += (ctrl_fy + self.bhv_fy) * h
            if self.grounded:
                self.avel += ctrl_tq / INERTIA * h
            if s == 0 and (imp_x or imp_y or imp_ang):
                self.vx += imp_x
                self.vy += imp_y
                self.avel += imp_ang
            self.avel = max(-7.0, min(7.0, self.avel))
            spd = math.hypot(self.vx, self.vy)
            if spd > 700:
                self.vx *= 700 / spd
                self.vy *= 700 / spd
            self.x += self.vx * h
            self.y += self.vy * h
            self.ang += self.avel * h
            upx, upy = math.sin(self.ang), -math.cos(self.ang)
            for c in range(2):
                sgn = 1.0 if c == 0 else -1.0
                ox, oy = upx * L * sgn, upy * L * sgn
                px, py = self.x + ox, self.y + oy
                for w in range(4):
                    nx = ny = pen = 0.0
                    if w == 0:
                        nx = -1.0
                        pen = (px + R) - MX
                    elif w == 1:
                        nx = 1.0
                        pen = (-MX) - (px - R)
                    elif w == 2:
                        ny = -1.0
                        pen = (py + R) - MY
                    else:
                        ny = 1.0
                        pen = (-MY) - (py - R)
                    if pen <= 0:
                        continue
                    contact_now = True
                    self.x += nx * pen
                    self.y += ny * pen
                    px += nx * pen
                    py += ny * pen
                    vpx = self.vx - self.avel * oy
                    vpy = self.vy + self.avel * ox
                    vn = vpx * nx + vpy * ny
                    j = 0.0
                    if vn < 0:
                        if -vn > self.frame_impact:
                            self.frame_impact = -vn
                        rn = ox * ny - oy * nx
                        eff = 1.0 + rn * rn / INERTIA
                        e = 0.22 if vn < -60 else 0.0
                        j = -(1 + e) * vn / eff
                        self.vx += j * nx
                        self.vy += j * ny
                        self.avel += (ox * (j * ny) - oy * (j * nx)) / INERTIA
                    tx, ty = -ny, nx
                    vpx2 = self.vx - self.avel * oy
                    vpy2 = self.vy + self.avel * ox
                    vt = vpx2 * tx + vpy2 * ty
                    rt = ox * ty - oy * tx
                    eff_t = 1.0 + rt * rt / INERTIA
                    fscale = P['fric_walk_scale'] if self.bhv == 1 else 1.0
                    jt = -vt * P['fric_k'] * fscale / eff_t
                    jmax = P['fric_mu'] * max(j, P['fric_floor']) * fscale
                    jt = max(-jmax, min(jmax, jt))
                    self.vx += jt * tx
                    self.vy += jt * ty
                    self.avel += (ox * (jt * ty) - oy * (jt * tx)) / INERTIA
                    self.dbg['jt'] += jt * tx
                    self.dbg['jn'] += j
                    if c == 1:  # feet circle: tangential point speed = slip
                        self.dbg['slip'] += abs(vt)
                        self.dbg['slipn'] += 1
            drag = P['drag_g'] if self.grounded else P['drag_a']
            self.vx *= (1 - drag * h)
            self.vy *= (1 - drag * h)
            self.avel *= (1 - (P['angdrag_g'] if self.grounded else P['angdrag_a']) * h)
            # rest sleep: ONLY at true rest — no behavior force and no
            # controller force active. (The old condition triggered
            # during walking: the friction-locked creep sits under the
            # thresholds, and x0.8/substep strangled the walk drive.)
            if (self.grounded and abs(self.vx) < 6 and abs(self.vy) < 6 and abs(self.avel) < 0.12
                    and abs(self.bhv_fx) + abs(self.bhv_fy) < 1
                    and abs(ctrl_fx) + abs(ctrl_fy) < 1 and not self.getup_active):
                self.vx *= 0.8
                self.vy *= 0.8
                self.avel *= 0.8
        self.grounded = contact_now
        self.ang = wrap_pi(self.ang)

        # ===== landing bookkeeping =====
        if self.grounded:
            if self.air_time > 0.25:
                self.land_boost_until = t0 + 450
                if self.frame_impact > 260:
                    self.stun_until = t0 + 500
                    self.stuns += 1
                    self.events.append((t0, 'stun'))
            self.air_time = 0.0
        else:
            self.air_time += dt

        # ===== metrics: down episodes + get-up overshoot =====
        err_now = wrap_pi(stand - self.ang)
        if self.bhv == 1 and self.dbg['slipn']:
            self.slip_sum += self.dbg['slip'] / self.dbg['slipn']
            self.slip_v_sum += abs(self.vx * -ghy + self.vy * ghx) if g_len > 1 else 0.0
            self.slip_frames += 1
        if self.grounded and abs(err_now) < 0.55:
            self.err_sq_sum += err_now * err_now
            self.err_samples += 1
        down = self.grounded and abs(err_now) > 0.9
        if down and not self._was_down:
            self.down_episodes += 1
            self.events.append((t0, 'down'))
        self._was_down = down
        if self.getup_active:
            if not self._gu_crossed and abs(err_now) < 0.2:
                self._gu_crossed = True
            elif self._gu_crossed and err_now * self._gu_err0 < 0:
                self._gu_overshoot = max(self._gu_overshoot, abs(err_now))

        # ===== behavior brain =====
        if not self.brain_on:
            self.bhv_fx = self.bhv_fy = 0.0
            self.t += int(dt * 1000)
            return
        stunned = t0 < self.stun_until
        standing = (self.grounded and abs(err_now) < 0.3
                    and (abs(self.vx) + abs(self.vy)) < 60
                    and not stunned and not self.getup_active)
        if standing:
            if not self.calm_since:
                self.calm_since = t0
        else:
            self.calm_since = 0
        calm = self.calm_since and (t0 - self.calm_since > 500)
        self.bhv_fx = self.bhv_fy = 0.0
        if self.bhv != 0:
            spd = abs(self.vx) + abs(self.vy)
            ok = (self.grounded and not stunned and not self.getup_active
                  and abs(err_now) < (P['abort_err_w'] if self.bhv == 1 else P['abort_err_e'])
                  and spd < (120 if self.bhv == 1 else 60))
            if not ok:
                if self.bhv == 1:
                    self.walk_aborts += 1
                else:
                    self.ex_aborts += 1
                self.events.append((t0, 'abort'))
                if self.trace:
                    print(f"  abort t={t0} bhv={self.bhv} err={err_now:.2f} spd={spd:.0f} "
                          f"pos=({self.x:.0f},{self.y:.0f}) v=({self.vx:.0f},{self.vy:.0f}) "
                          f"avel={self.avel:.2f} grounded={self.grounded} getup={self.getup_active} stun={stunned}")
                self.bhv = 0
                self.next_action = 0
        if self.bhv == 0:
            if not self.next_action and self.calm_since:
                self.next_action = t0 + 5000 + self.rng.randrange(4000)
            if calm and self.next_action and t0 > self.next_action:
                self.next_action = 0
                if self.rng.randrange(100) < 45:
                    self.bhv = 2
                    self.bhv_at = t0
                    self.ex_starts += 1
                    self.events.append((t0, 'exercise'))
                else:
                    txv, tyv = -ghy, ghx

                    def free_len(dx, dy):
                        tt = 1e9
                        if dx > 1e-6:
                            tt = min(tt, (40.0 - self.x) / dx)
                        elif dx < -1e-6:
                            tt = min(tt, (-40.0 - self.x) / dx)
                        if dy > 1e-6:
                            tt = min(tt, (62.0 - self.y) / dy)
                        elif dy < -1e-6:
                            tt = min(tt, (-62.0 - self.y) / dy)
                        return tt

                    fp = free_len(txv, tyv)
                    fm = free_len(-txv, -tyv)
                    direction = 1.0 if fp >= fm else -1.0
                    free = fp if fp >= fm else fm
                    if free < 30:
                        self.bhv = 2
                        self.bhv_at = t0
                        self.ex_starts += 1
                        self.events.append((t0, 'exercise-noroom'))
                    else:
                        if P['walk_full']:
                            dist_w = (free - 12) * (0.75 + self.rng.random() * 0.25)
                        else:
                            dist_w = 45 + self.rng.randrange(55)
                            if dist_w > free - 12:
                                dist_w = free - 12
                        self.walk_tx = self.x + txv * direction * dist_w
                        self.walk_ty = self.y + tyv * direction * dist_w
                        self.walk_tx = max(-36.0, min(36.0, self.walk_tx))
                        self.walk_ty = max(-100.0, min(100.0, self.walk_ty))
                        self.bhv = 1
                        self.bhv_at = t0
                        self.walk_starts += 1
                        self._walk_x0, self._walk_y0 = self.x, self.y
                        self.events.append((t0, 'walk'))
        elif self.bhv == 1:
            dx = self.walk_tx - self.x
            dy = self.walk_ty - self.y
            d = math.hypot(dx, dy)
            if d < P['walk_arr'] or t0 - self.bhv_at > 6000:
                self.bhv = 0
                self.next_action = t0 + 4000 + self.rng.randrange(4000)
                self.walk_arrived += 1
                if t0 - self.bhv_at > 6000:
                    self.walk_timeouts += 1
                else:
                    self.walk_durations.append((t0 - self.bhv_at) / 1000.0)
                self.walk_displacements.append(math.hypot(self.x - self._walk_x0, self.y - self._walk_y0))
                self.events.append((t0, 'arrived'))
            else:
                ux, uy = dx / d, dy / d
                des = min(d * P['walk_prof'], P['walk_des'])
                if P['walk_min'] and d > P['walk_arr'] + 3:
                    des = max(des, P['walk_min'])
                cv = self.vx * ux + self.vy * uy
                if P['walk_gate'] and abs(err_now) > P['walk_gate']:
                    self.bhv_fx = self.bhv_fy = 0.0  # pause and re-balance
                else:
                    wf = (des - cv) * P['walk_gain']
                    wf = max(-P['walk_fcap'], min(P['walk_fcap'], wf))
                    self.bhv_fx = ux * wf
                    self.bhv_fy = uy * wf
                self.step_phase += abs(cv) * dt * 0.115
                self.walk_dist += abs(cv) * dt
        elif self.bhv == 2:
            et = (t0 - self.bhv_at) / 1000.0
            if et >= 9.0:
                self.bhv = 0
                self.next_action = t0 + 5000 + self.rng.randrange(5000)
                self.ex_done += 1
                self.events.append((t0, 'ex-done'))

        self.t += int(dt * 1000)

    def run(self, seconds):
        n = int(seconds / self.dt_frame)
        for _ in range(n):
            self.frame()
        return self

    def report(self, name):
        ov = self.gu_overshoots
        print(f"[{name}] down={self.down_episodes} getup {self.getup_success}/{self.getup_attempts} "
              f"overshoot_max={max(ov) if ov else 0:.2f} walk {self.walk_arrived} ok / "
              f"{self.walk_starts} starts / {self.walk_aborts} aborts, dist={self.walk_dist:.0f}px "
              f"exercise {self.ex_done}/{self.ex_starts} (abort {self.ex_aborts}) stuns={self.stuns} "
              f"final pos=({self.x:.0f},{self.y:.0f}) err={wrap_pi(self.ang):.2f}")


def place_on_floor(sim, err):
    """Put the body resting on the floor under its gravity, tilted by err."""
    gx, gy = sim.gx, sim.gy
    gl = math.hypot(gx, gy)
    ghx, ghy = gx / gl, gy / gl
    stand = math.atan2(-ghx, ghy)
    sim.ang = stand - err
    sim.b_init = True
    sim.x = ghx * 20
    sim.y = ghy * 20
    sim.vx = sim.vy = sim.avel = 0.0
    for _ in range(30):  # settle into contact
        sim.frame()
    sim.ang = stand - err
    sim.vx = sim.vy = sim.avel = 0.0
    sim.getup_active = False
    sim.rest_time = 0.0
    # reset metrics so only the test itself is measured
    sim.events.clear()
    sim.down_episodes = 0
    sim._was_down = False
    sim.getup_attempts = 0
    sim.getup_success = 0
    sim.gu_overshoots.clear()
    sim.stuns = 0


def main():
    scen = sys.argv[1] if len(sys.argv) > 1 else 'all'
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    dtf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.069

    if scen in ('stand', 'all'):
        s = Sim((0, 1500), dtf, seed).run(120)
        s.report('stand 120s')
    if scen in ('side', 'all'):
        s = Sim((-1500, 0), dtf, seed)
        s.x, s.y = -9.5, 0.0
        s.run(120)
        s.report('side-wall 120s')
    if scen == 'side-trace':
        s = Sim((-1500, 0), dtf, seed)
        s.x, s.y = -9.5, 0.0
        s.trace = True
        s.run(60)
        s.report('side-trace 60s')
        for t, e in s.events[:40]:
            print(f"  {t:>7} ms  {e}")
    if scen in ('tip', 'all'):
        for err in (1.2, 1.8, 2.6, -1.2, -1.8, -2.6):
            s = Sim((0, 1500), dtf, seed, brain=False)
            place_on_floor(s, err)
            s.run(12)
            s.report(f'tip err={err:+.1f}')
    if scen in ('drop', 'all'):
        s = Sim((0, 1500), dtf, seed)
        s.x, s.y, s.vx, s.vy, s.avel = 0, -60, 120, 0, 2.5
        s.run(30)
        s.report('drop 30s')
    if scen in ('long', 'all'):
        s = Sim((0, 1500), dtf, seed).run(600)
        s.report('long 600s')
    if scen == 'suite':
        # multi-seed summary: totals across seeds 1..5
        agg = dict(down=0, gu_ok=0, gu_att=0, w_ok=0, w_st=0, w_ab=0, ex_ok=0, ex_st=0)
        for sd in range(1, 6):
            for grav, x0, y0 in (((0, 1500), 0.0, 76.0), ((-1500, 0), -9.5, 0.0)):
                s = Sim(grav, dtf, sd)
                s.x, s.y = x0, y0
                s.run(300)
                agg['down'] += s.down_episodes
                agg['gu_ok'] += s.getup_success
                agg['gu_att'] += s.getup_attempts
                agg['w_ok'] += s.walk_arrived
                agg['w_st'] += s.walk_starts
                agg['w_ab'] += s.walk_aborts
                agg['ex_ok'] += s.ex_done
                agg['ex_st'] += s.ex_starts
        print(f"SUITE(5 seeds x 300s x floor+wall): down={agg['down']} getup={agg['gu_ok']}/{agg['gu_att']} "
              f"walk={agg['w_ok']}/{agg['w_st']} (abort {agg['w_ab']}) exercise={agg['ex_ok']}/{agg['ex_st']}")


if __name__ == '__main__':
    main()
