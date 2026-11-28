#!/usr/bin/env python3
"""Articulated-body feasibility prototype (v10 / "zenmori" step 1).

Question: can a jointed body (torso/head/arms/thighs/shins/feet with
PD torque motors) stand, get up, and walk in the same 2D world the
capsule firmware uses? Built on pymunk (Chipmunk2D). Coordinates are
y-down screen pixels, stage 270x480, gravity 1500 px/s^2 — the same
numbers as the firmware / phys_sim.py.

Run: body_sim.py [stand|getup|walk|all]
"""
import sys, math
import pymunk

W, H = 270, 480
GRAV = 1500.0
DT = 1 / 240.0

SELF = pymunk.ShapeFilter(group=7)  # body parts don't collide with each other


def box(space, mass, w, h, pos):
    b = pymunk.Body(mass, pymunk.moment_for_box(mass, (w, h)))
    b.position = pos
    s = pymunk.Poly.create_box(b, (w, h), radius=1.5)
    s.friction = 0.9
    s.filter = SELF
    space.add(b, s)
    return b


def ball(space, mass, r, pos):
    b = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, r))
    b.position = pos
    s = pymunk.Circle(b, r)
    s.friction = 0.9
    s.filter = SELF
    space.add(b, s)
    return b


class Joint:
    """Pivot + rotary limit + damped rotary spring whose rest angle is
    the servo target. (Lessons so far: hand PD torques resonate;
    SimpleMotor creeps under load and lets joints wind past pi.
    A spring toward a moving rest angle, solved by the engine, plus
    anatomical hard limits, is the stable primitive.)"""

    def __init__(self, space, a, b, anchor_world, stiff, damp, limits):
        space.add(pymunk.PivotJoint(a, b, anchor_world))
        self.base = b.angle - a.angle
        lo, hi = limits
        space.add(pymunk.RotaryLimitJoint(a, b, self.base + lo, self.base + hi))
        self.spring = pymunk.DampedRotarySpring(a, b, -self.base, stiff, damp)  # Chipmunk measures a-b (unit-tested)
        space.add(self.spring)
        self.a, self.b = a, b
        self.target = 0.0
        self.bias = 0.0

    def rel(self):
        d = self.b.angle - self.a.angle - self.base
        return (d + math.pi) % (2 * math.pi) - math.pi

    def drive(self):
        self.spring.rest_angle = -(self.base + self.target)


class Body:
    def __init__(self, space, x, y, angle=0.0):
        """(x, y) = hip joint center; angle rotates the whole body."""
        ca, sa = math.cos(angle), math.sin(angle)

        def P(dx, dy):  # local (up = -y) -> world
            return (x + dx * ca - dy * sa, y + dx * sa + dy * ca)

        def mk(mkfn, *args, **kw):
            b = mkfn(space, *args, **kw)
            b.angle = angle
            return b

        self.torso = mk(box, 5.0, 30, 54, P(0, -27))
        self.head = mk(ball, 1.2, 17, P(0, -70))
        self.uarmL = mk(box, 0.4, 9, 26, P(-19, -35))
        self.uarmR = mk(box, 0.4, 9, 26, P(19, -35))
        self.farmL = mk(box, 0.3, 8, 24, P(-19, -9))
        self.farmR = mk(box, 0.3, 8, 24, P(19, -9))
        self.thighL = mk(box, 0.8, 11, 27, P(-8, 14))
        self.thighR = mk(box, 0.8, 11, 27, P(8, 14))
        self.shinL = mk(box, 0.6, 10, 26, P(-8, 41))
        self.shinR = mk(box, 0.6, 10, 26, P(8, 41))
        self.footL = mk(box, 0.3, 30, 7, P(-8, 56))
        self.footR = mk(box, 0.3, 30, 7, P(8, 56))
        self.parts = [self.torso, self.head, self.uarmL, self.uarmR,
                      self.farmL, self.farmR, self.thighL, self.thighR,
                      self.shinL, self.shinR, self.footL, self.footR]

        J = {}
        J['neck'] = Joint(space, self.torso, self.head, P(0, -54), 120000, 6000, (-0.7, 0.7))
        J['shL'] = Joint(space, self.torso, self.uarmL, P(-17, -48), 90000, 4500, (-2.6, 2.6))
        J['shR'] = Joint(space, self.torso, self.uarmR, P(17, -48), 90000, 4500, (-2.6, 2.6))
        J['elL'] = Joint(space, self.uarmL, self.farmL, P(-19, -22), 70000, 3500, (-2.3, 0.1))
        J['elR'] = Joint(space, self.uarmR, self.farmR, P(19, -22), 70000, 3500, (-2.3, 0.1))
        J['hipL'] = Joint(space, self.torso, self.thighL, P(-8, 0), 900000, 30000, (-2.1, 0.9))
        J['hipR'] = Joint(space, self.torso, self.thighR, P(8, 0), 900000, 30000, (-2.1, 0.9))
        J['kneeL'] = Joint(space, self.thighL, self.shinL, P(-8, 27), 900000, 30000, (-0.05, 2.1))
        J['kneeR'] = Joint(space, self.thighR, self.shinR, P(8, 27), 900000, 30000, (-0.05, 2.1))
        J['ankL'] = Joint(space, self.shinL, self.footL, P(-8, 54), 700000, 24000, (-0.7, 0.7))
        J['ankR'] = Joint(space, self.shinR, self.footR, P(8, 54), 700000, 24000, (-0.7, 0.7))
        self.j = J

    def com(self):
        m = sum(b.mass for b in self.parts)
        return (sum(b.position.x * b.mass for b in self.parts) / m,
                sum(b.position.y * b.mass for b in self.parts) / m)

    def drive_all(self):
        for j in self.j.values():
            j.drive()

    def set_pose(self, **targets):
        for k, v in targets.items():
            self.j[k].target = v


def make_space():
    space = pymunk.Space()
    space.gravity = (0, GRAV)
    space.iterations = 20
    st = space.static_body
    for a, b in [((4, 4), (4, H - 4)), ((4, H - 4), (W - 4, H - 4)),
                 ((W - 4, H - 4), (W - 4, 4)), ((4, 4), (W - 4, 4))]:
        seg = pymunk.Segment(st, a, b, 4)
        seg.friction = 0.95
        space.add(seg)
    return space


def run(space, body, seconds, control):
    """Step at 480 Hz (two half-steps per DT): the stiff joint springs
    are numerically unstable / inaccurate at 240 Hz (trial-2 lesson:
    the same controller stands at 480 Hz and falls at 240 Hz)."""
    steps = int(seconds / DT)
    log = []
    for i in range(steps):
        t = i * DT
        control(body, t)
        body.drive_all()
        space.step(DT / 2)
        space.step(DT / 2)
        if i % 60 == 0:
            log.append((t, body.torso.angle, body.com()[0], body.torso.position.y))
    return log


# ---------------- controllers ----------------

def stand_targets(body, lean_gain=0.005, hip_gain=1.0, lean_bias=0.0, vel_gain=0.0):
    if vel_gain:
        m = sum(p.mass for p in body.parts)
        vx = sum(p.velocity.x * p.mass for p in body.parts) / m
        lean_bias -= vel_gain * vx
    """Balance: legs stay stiff and straight; the ankles do the work
    (COP torque), the hips only lean the torso mass toward the support.
    (v1 lesson: position-servoing the hips spends its authority moving
    the light legs, and 24px feet roll instead of anchoring.)"""
    th = body.torso.angle
    w = body.torso.angular_velocity
    comx, _ = body.com()
    supx = (body.footL.position.x + body.footR.position.x) / 2
    e = comx - supx
    lean = max(-0.22, min(0.22, -lean_gain * e)) + lean_bias
    hip = max(-0.35, min(0.35, (lean - th) * 0.6))
    body.set_pose(hipL=hip, hipR=hip, kneeL=0.02, kneeR=0.02,
                  neck=-(th) * 0.5, shL=0.0, shR=0.0, elL=0.15, elR=0.15)
    for side in ('L', 'R'):
        rel = body.j['hip' + side].rel() + body.j['knee' + side].rel()
        body.j['ank' + side].target = -(th + rel)
    return lean, e


def test_stand():
    space = make_space()
    b = Body(space, W / 2, H - 68)
    pushed = [False]
    max_tilt = [0.0]

    def ctl(body, t):
        stand_targets(body)
        if t > 2.0 and not pushed[0]:
            pushed[0] = True
            body.torso.apply_impulse_at_local_point((160, 0), (0, -40))
        max_tilt[0] = max(max_tilt[0], abs(body.torso.angle))

    log = run(space, b, 10, ctl)
    fell = abs(b.torso.angle) > 0.9 or b.torso.position.y > H - 90
    print(f"STAND: fell={fell} max_tilt={max_tilt[0]:.2f} rad, "
          f"final tilt={b.torso.angle:+.2f}, com_x drift={b.com()[0] - W / 2:+.0f}px")
    return not fell


# ---------------- get-up (trial 2: staged sequence, WORKS) ----------------
# Quasi-static keyframes alone failed (the light legs fold, the heavy
# torso stays down). What works, in stages:
#   1. tuck + arm push + a moderate layer-2 root torque rolls the
#      curled body up into a propped deep crouch (tilt ~ -0.5),
#   2. STEP each foot to a fixed spot under the COM (comx-4 / comx+12)
#      -- foot placement relative to the COM is what decides whether
#      extension stands the body up or throws it back,
#   3. rise: IK legs as struts on the planted spots + a strong root
#      torque rotates the torso up about the feet (a "deadlift"),
#   4. stand_targets catches at |tilt| < 0.30.
# Root torque = the same layer-2 assist the capsule firmware's get-up
# uses (direct body torque); it is not a layer-1 cheat.
# NOTE on the success threshold: standing torso_y is 384 for this
# Body, so the trial-1 criterion torso_y < H-130 (=350) is
# geometrically unreachable; H-80 (=400) is used instead.

_GU_FLAT = dict(hipL=0, hipR=0, kneeL=0, kneeR=0, shL=0, shR=0,
                elL=0, elR=0, neck=0, ankL=0, ankR=0)
_GU_TUCK = dict(hipL=-1.9, hipR=-1.9, kneeL=2.0, kneeR=2.0,
                shL=0.3, shR=0.3, elL=-0.3, elR=-0.3, neck=0.3,
                ankL=0.4, ankR=0.4)
_GU_PUSH = dict(hipL=-1.9, hipR=-1.9, kneeL=2.0, kneeR=2.0,
                shL=1.6, shR=1.6, elL=-0.15, elR=-0.15, neck=0.3,
                ankL=0.4, ankR=0.4)
_GU_KNEEL = dict(hipL=-1.55, hipR=-1.55, kneeL=2.0, kneeR=2.0,
                 shL=0.4, shR=0.4, elL=-0.3, elR=-0.3, neck=0.2,
                 ankL=0.5, ankR=0.5)
_GU_PHASES = [(0.9, _GU_TUCK), (1.8, _GU_PUSH), (2.6, _GU_KNEEL)]


def _gu_pose_at(t):
    prev_t, prev_p = 0.0, _GU_FLAT
    for t1, p1 in _GU_PHASES:
        if t <= t1:
            k = (t - prev_t) / (t1 - prev_t)  # linear: matches trial 2
            return {key: prev_p[key] + (p1[key] - prev_p[key]) * k
                    for key in prev_p}
        prev_t, prev_p = t1, p1
    return dict(_GU_KNEEL)


def _leg_ik(body, side, tx, ty):
    """Two-link IK: set hip/knee/ankle targets so the ankle goes to
    (tx, ty) with the foot flat. Leg segment lengths are 27 + 27."""
    torso = body.torso
    T = torso.angle
    hx, hy = torso.local_to_world((-8 if side == 'L' else 8, 27))
    vx, vy = tx - hx, ty - hy
    c, s = math.cos(T), math.sin(T)
    px = vx * c + vy * s
    py = -vx * s + vy * c
    d = max(12.0, min(54.0, math.hypot(px, py)))
    phi = math.atan2(-px, py)
    alpha = math.acos(max(-1.0, min(1.0, d / 54.0)))
    body.j['hip' + side].target = phi - alpha
    body.j['knee' + side].target = 2 * alpha
    body.j['ank' + side].target = -(T + (phi - alpha) + 2 * alpha)


def test_getup():
    space = make_space()
    b = Body(space, W / 2, H - 24, angle=-math.pi / 2)
    for side in ('L', 'R'):
        # sit-up needs >340k of hip torque (torso+head+arms about the
        # hip at full horizontal); 6M/90k hips, 2M knees for the tuck.
        b.j['hip' + side].spring.stiffness = 6000000
        b.j['hip' + side].spring.damping = 90000
        b.j['knee' + side].spring.stiffness = 2000000
        b.j['knee' + side].spring.damping = 60000
        b.j['sh' + side].spring.stiffness = 400000
        b.j['el' + side].spring.stiffness = 300000
        b.j['ank' + side].spring.stiffness = 1500000

    st = {'planted': None, 'targets': None, 'caught': None, 'from': {}}
    at6 = [None]

    def ctl(body, t):
        th = body.torso.angle
        w = body.torso.angular_velocity
        if t < 2.6:
            body.set_pose(**_gu_pose_at(t))
            if t >= 0.9:  # roll assist
                tau = -(250e3 * th + 40e3 * w)
                body.torso.torque += max(-400e3, min(400e3, tau))
            return
        if st['planted'] is None:
            comx = body.com()[0]
            st['targets'] = {'L': comx - 4, 'R': comx + 12}
            st['planted'] = {'L': body.footL.position.x,
                             'R': body.footR.position.x}
            for side in ('L', 'R'):
                body.j['hip' + side].spring.stiffness = 4.0e6
                body.j['hip' + side].spring.damping = 120e3
                body.j['knee' + side].spring.stiffness = 3.5e6
                body.j['knee' + side].spring.damping = 100e3
                body.j['ank' + side].spring.stiffness = 2.5e6
                body.j['ank' + side].spring.damping = 80e3
        if st['caught'] is None and abs(th) < 0.30 and t > 3.4:
            st['caught'] = t
        if st['caught'] is not None:
            stand_targets(body)
            return
        # stepping re-plant: L during 2.6-3.0, R during 3.0-3.4
        for side, (s0, s1) in (('L', (2.6, 3.0)), ('R', (3.0, 3.4))):
            fx = st['planted'][side]
            tx = st['targets'][side]
            if t < s0:
                _leg_ik(body, side, fx, 466.0)
            elif t < s1:
                if side not in st['from']:
                    f = body.footL if side == 'L' else body.footR
                    st['from'][side] = f.position.x
                p = (t - s0) / (s1 - s0)
                sm = p * p * (3 - 2 * p)
                x = st['from'][side] + (tx - st['from'][side]) * sm
                _leg_ik(body, side, x, 466.0 - 14 * math.sin(math.pi * p))
            else:
                _leg_ik(body, side, tx, 466.0)
        if th < -0.35:  # keep the L arm propped while still low
            body.set_pose(shL=1.2, shR=0.4, elL=-0.1, elR=-0.3, neck=0.2)
        else:
            body.set_pose(shL=0.1, shR=0.1, elL=0.15, elR=0.15,
                          neck=-th * 0.5)
        K = 700e3 if t > 3.4 else 250e3
        cap = 800e3 if t > 3.4 else 400e3
        tau = -(K * th + 60e3 * w)
        body.torso.torque += max(-cap, min(cap, tau))

    def ctl_track(body, t):
        ctl(body, t)
        if at6[0] is None and t >= 6.0:
            at6[0] = (body.torso.angle, body.torso.position.y)

    log = run(space, b, 8, ctl_track)
    up = abs(b.torso.angle) < 0.25 and b.torso.position.y < H - 80
    a6 = at6[0] or (float('nan'), float('nan'))
    print(f"GETUP: upright={up} at t=6s tilt={a6[0]:+.2f} torso_y={a6[1]:.0f}; "
          f"final tilt={b.torso.angle:+.2f}, torso_y={b.torso.position.y:.0f} "
          f"(standing 384), caught_at={st['caught']}")
    return up


# ---------------- walk (trial 2: event gait; stability yes, travel no) ----
# Trial-2 findings (23 lab variants): the open-loop sinusoid and
# several capture-point IK gaits all pitch forward and fall within
# 2-9 s; the killer is a support foot stranded >35 px from the COM
# (or landing toe-down and spiking), which pole-vaults the body --
# ankle COP + root torque cannot overpower that strut. The one
# walker that survives 20 s is this gentle event gait on the SOFT
# springs: stance-referenced balance (lean aims the capture point at
# the support foot), joint-space swing steps to a capture-point
# landing angle. It steps in place in a stable -0.33 rad lean-back
# limit cycle and travels only ~+7 px in 20 s: the balance loop
# never commits the COM past the support, so there is no travel.
# Sustained travel >=150 px / 20 s is NOT achieved yet; the missing
# piece is a real weight-shift phase (COM fully over the stance foot
# before liftoff) so the swing foot actually unloads and lands flat
# ahead of the capture point. See docs/physics-roadmap.md (trial 2).

def _walk_balance(body, supx, xi, k_lean=0.006):
    th = body.torso.angle
    lean = max(-0.22, min(0.22, -k_lean * (xi - supx)))
    hip = max(-0.35, min(0.35, (lean - th) * 0.6))
    body.set_pose(hipL=hip, hipR=hip, kneeL=0.02, kneeR=0.02,
                  neck=-th * 0.5, shL=0.0, shR=0.0, elL=0.15, elR=0.15)
    for side in ('L', 'R'):
        rel = body.j['hip' + side].rel() + body.j['knee' + side].rel()
        body.j['ank' + side].target = -(th + rel)


class _EventWalker:
    def __init__(self, body, t_sw=0.36, margin=6.0):
        self.t_sw = t_sw
        self.margin = margin
        self.mode = {'L': 'stance', 'R': 'stance'}
        self.stance_t = {'L': 9.0, 'R': 9.0}
        self.swing = {}

    def step(self, body, t, dt):
        comx, comy = body.com()
        m = sum(p.mass for p in body.parts)
        vx = sum(p.velocity.x * p.mass for p in body.parts) / m
        h = max(40.0, (H - 8) - comy)
        xi = comx + vx / math.sqrt(GRAV / h)
        other = {'L': 'R', 'R': 'L'}
        feet = {'L': body.footL, 'R': body.footR}
        if self.mode['L'] == 'swing':
            supx = feet['R'].position.x
        elif self.mode['R'] == 'swing':
            supx = feet['L'].position.x
        else:
            supx = (feet['L'].position.x + feet['R'].position.x) / 2
        _walk_balance(body, supx, xi)
        for side in ('L', 'R'):
            o = other[side]
            if self.mode[side] == 'stance':
                self.stance_t[side] += dt
                if self.mode[o] == 'stance' and self.stance_t[o] > 0.06:
                    fx = feet[side].position.x
                    if (fx < comx - 4 and self.stance_t[side] > 0.15) \
                            or self.stance_t[side] > 0.55:
                        land = xi + self.margin
                        land = max(feet[o].position.x + 12, min(250.0, land))
                        land = max(fx + 16, land)
                        hx = body.torso.local_to_world(
                            (-8 if side == 'L' else 8, 27))[0]
                        land_hip = -math.asin(max(-0.85, min(0.85,
                                                  (land - hx) / 59.0)))
                        self.swing[side] = (t, body.j['hip' + side].rel(),
                                            land_hip)
                        self.mode[side] = 'swing'
            else:
                t0, hip0, land_hip = self.swing[side]
                prog = (t - t0) / self.t_sw
                if prog >= 1.0:
                    self.mode[side] = 'stance'
                    self.stance_t[side] = 0.0
                else:
                    sm = prog * prog * (3 - 2 * prog)
                    hip_t = hip0 + (land_hip - hip0) * sm
                    knee_t = 0.05 + 0.95 * math.sin(math.pi * prog)
                    th = body.torso.angle
                    body.j['hip' + side].target = hip_t
                    body.j['knee' + side].target = knee_t
                    body.j['ank' + side].target = -(th + hip_t + knee_t) \
                        + 0.2 * math.sin(math.pi * prog)


def test_walk():
    x0 = 35
    space = make_space()
    b = Body(space, x0, H - 68)
    walker = [None]
    fell_at = [None]

    def ctl(body, t):
        if t < 1.0:
            stand_targets(body)
            if walker[0] is None and t > 0.9:
                walker[0] = _EventWalker(body)
        else:
            walker[0].step(body, t, DT)
        if (abs(body.torso.angle) > 0.9 or body.torso.position.y > H - 90) \
                and fell_at[0] is None:
            fell_at[0] = t

    log = run(space, b, 21, ctl)
    dx = b.com()[0] - x0
    ok = fell_at[0] is None and dx >= 150
    print(f"WALK: fell_at={fell_at[0]} com moved {dx:+.0f}px in 20s "
          f"(goal +150), final tilt={b.torso.angle:+.2f} -- "
          f"stable stepping in place; sustained travel not achieved")
    return ok


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('stand', 'all'):
        test_stand()
    if which in ('getup', 'all'):
        test_getup()
    if which in ('walk', 'all'):
        test_walk()
