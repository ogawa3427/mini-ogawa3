// phys.h — hand-written 2D rigid-body physics for the v10 body.
// Written from scratch for this project (no physics library).
//
// Scope (exactly what the articulated body needs):
//   - dynamic boxes vs 4 static AABB walls (bodies never collide with
//     each other, mirroring the old self-collision-off setup)
//   - pivot joints with anatomical rotary limits
//   - damped rotary springs driving the joints (target angle)
//   - direct torque / impulse hooks for the layer-2 controller
//
// Method: semi-implicit Euler at a fixed substep (480 Hz from the
// caller), sequential impulses for contacts and pivot velocity
// constraints, split positional projection for penetration and
// pivot separation. Springs act as plain torques in the force stage.
#pragma once
#include <math.h>
#include <string.h>
#include <stdlib.h>

namespace phys {

struct Vec {
  float x, y;
  Vec() : x(0), y(0) {}
  Vec(float x_, float y_) : x(x_), y(y_) {}
  Vec operator+(Vec o) const { return Vec(x + o.x, y + o.y); }
  Vec operator-(Vec o) const { return Vec(x - o.x, y - o.y); }
  Vec operator*(float s) const { return Vec(x * s, y * s); }
};
inline float dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y; }
inline float cross(Vec a, Vec b) { return a.x * b.y - a.y * b.x; }
inline Vec cross(float w, Vec r) { return Vec(-w * r.y, w * r.x); }  // w x r
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float wrapA(float a) {
  if (!isfinite(a)) return 0;
  while (a > (float)M_PI) a -= 2 * (float)M_PI;
  while (a < -(float)M_PI) a += 2 * (float)M_PI;
  return a;
}

struct Body {
  Vec p;          // center position (world)
  float a;        // angle
  Vec v;          // linear velocity
  float w;        // angular velocity
  float m, invM;  // mass / inverse
  float I, invI;  // inertia / inverse
  float hw, hh;   // half extents of the box
  float rad;      // >0: circle with this radius (hw/hh unused)
  Vec f;          // force accumulator
  float tq;       // torque accumulator
  bool isStatic;
  void addBox(float mass, float w_, float h_, Vec pos) {
    p = pos; a = 0; v = Vec(); w = 0; f = Vec(); tq = 0;
    rad = 0;
    hw = w_ * 0.5f; hh = h_ * 0.5f;
    isStatic = mass <= 0;
    if (isStatic) { m = 0; invM = 0; I = 0; invI = 0; }
    else {
      m = mass; invM = 1.0f / mass;
      I = mass * (w_ * w_ + h_ * h_) / 12.0f; invI = 1.0f / I;
    }
  }
  Vec localToWorld(Vec l) const {
    float c = cosf(a), s = sinf(a);
    return Vec(p.x + l.x * c - l.y * s, p.y + l.x * s + l.y * c);
  }
  Vec worldToLocal(Vec wpt) const {
    float c = cosf(a), s = sinf(a);
    Vec d = wpt - p;
    return Vec(d.x * c + d.y * s, -d.x * s + d.y * c);
  }
  Vec velAt(Vec r) const { return v + cross(w, r); }  // r = world - p
  void applyImpulse(Vec j, Vec r) {
    v = v + j * invM;
    w += invI * cross(r, j);
  }
};

struct Joint {
  int a, b;          // body indices (a = parent, b = child)
  Vec la, lb;        // pivot anchor in each body's local frame
  float minRel, maxRel;  // rotary limits on wrap(b.a - a.a)
  float stiff, damp;     // rotary spring
  float target;          // spring target for wrap(b.a - a.a)
};

struct Contact {
  int body;         // dynamic body index (walls are implicit)
  Vec pt;           // contact point (world)
  Vec n;            // normal, pointing out of the wall into the play area
  float pen;        // penetration depth
  float jn, jt;     // accumulated impulses (warm start)
  float massN, massT;
  Vec r;
};

constexpr int MAXB = 16;
constexpr int MAXJ = 16;
constexpr int MAXC = 64;

struct World {
  Body bodies[MAXB];
  int nb;
  Joint joints[MAXJ];
  int nj;
  Body walls[4];    // static AABBs: L, R, T, B (as bodies with hw/hh)
  Vec gravity;
  Contact contacts[MAXC];
  int nc;
  float friction;   // Coulomb coefficient for contacts
  float restitution;

  void init(Vec grav, float fric, float rest) {
    nb = 0; nj = 0; nc = 0;
    gravity = grav; friction = fric; restitution = rest;
    memset(bodies, 0, sizeof(bodies));
    memset(joints, 0, sizeof(joints));
  }
  int addBody(float mass, float w, float h, Vec pos) {
    int i = nb++;
    bodies[i].addBox(mass, w, h, pos);
    return i;
  }
  int addCircle(float mass, float r, Vec pos) {
    int i = nb++;
    Body& b = bodies[i];
    b.addBox(mass, r * 2, r * 2, pos);
    b.rad = r;
    if (!b.isStatic) { b.I = 0.5f * mass * r * r; b.invI = 1.0f / b.I; }
    return i;
  }
  void setWall(int i, Vec center, float w, float h) {
    walls[i].addBox(0, w, h, center);
  }
  int addJoint(int a, int b, Vec anchorWorld, float mn, float mx, float stiff, float damp) {
    int i = nj++;
    Joint& j = joints[i];
    j.a = a; j.b = b;
    j.la = bodies[a].worldToLocal(anchorWorld);
    j.lb = bodies[b].worldToLocal(anchorWorld);
    j.minRel = mn; j.maxRel = mx;
    j.stiff = stiff; j.damp = damp; j.target = 0;
    return i;
  }

  // ---- contact generation: dynamic box (OBB) vs static AABB wall ----
  void collideCircleWall(Body& b, int bi, const Body& w) {
    float cx = clampf(b.p.x, w.p.x - w.hw, w.p.x + w.hw);
    float cy = clampf(b.p.y, w.p.y - w.hh, w.p.y + w.hh);
    Vec d = b.p - Vec(cx, cy);
    float dist = hypotf(d.x, d.y);
    if (dist >= b.rad) return;
    Vec n;
    float pen;
    if (dist > 1e-6f) { n = d * (1.0f / dist); pen = b.rad - dist; }
    else {  // center inside the wall: push out along the min axis
      float lx = w.hw - fabsf(b.p.x - w.p.x), ly = w.hh - fabsf(b.p.y - w.p.y);
      if (lx < ly) { n = Vec(b.p.x < w.p.x ? -1 : 1, 0); pen = lx + b.rad; }
      else { n = Vec(0, b.p.y < w.p.y ? -1 : 1); pen = ly + b.rad; }
      cx = b.p.x - n.x * b.rad; cy = b.p.y - n.y * b.rad;
    }
    if (nc < MAXC) {
      Contact& c = contacts[nc++];
      c.body = bi; c.pt = Vec(cx, cy); c.n = n; c.pen = pen;
      c.jn = 0; c.jt = 0;
    }
  }

  void collideWall(Body& b, int bi, const Body& w) {
    if (b.rad > 0) { collideCircleWall(b, bi, w); return; }
    // transform the wall AABB into the body's local frame is overkill;
    // SAT on 4 axes: world x, world y, body x, body y.
    float bc = cosf(b.a), bs = sinf(b.a);
    Vec ax[4] = {Vec(1, 0), Vec(0, 1), Vec(bc, bs), Vec(-bs, bc)};
    Vec d = b.p - w.p;
    float bestPen = 1e9f;
    Vec bestN;
    for (int i = 0; i < 4; i++) {
      Vec n = ax[i];
      float rb = b.hw * fabsf(dot(n, ax[2])) + b.hh * fabsf(dot(n, ax[3]));
      float rw = w.hw * fabsf(n.x) + w.hh * fabsf(n.y);
      float dist = dot(d, n);
      float pen = rb + rw - fabsf(dist);
      if (pen < 0) return;  // separated
      if (pen < bestPen) { bestPen = pen; bestN = dist < 0 ? n * -1.0f : n; }
    }
    // contact points: body corners inside the wall AABB
    int before = nc;
    float cs = cosf(b.a), sn = sinf(b.a);
    for (int k = 0; k < 4; k++) {
      Vec lc((k & 1) ? b.hw : -b.hw, (k & 2) ? b.hh : -b.hh);
      Vec wp(b.p.x + lc.x * cs - lc.y * sn, b.p.y + lc.x * sn + lc.y * cs);
      float lx = wp.x - w.p.x, ly = wp.y - w.p.y;
      if (fabsf(lx) <= w.hw && fabsf(ly) <= w.hh && nc < MAXC) {
        Contact& c = contacts[nc++];
        c.body = bi; c.pt = wp; c.n = bestN; c.pen = bestPen;
        c.jn = 0; c.jt = 0;
      }
    }
    if (nc == before && nc < MAXC) {
      // overlap but no corner inside (edge cross): center fallback
      Contact& c = contacts[nc++];
      c.body = bi; c.pt = b.p - bestN * (bestPen * 0.5f); c.n = bestN;
      c.pen = bestPen; c.jn = 0; c.jt = 0;
    }
  }

  void genContacts() {
    nc = 0;
    for (int i = 0; i < nb; i++) {
      if (bodies[i].isStatic) continue;
      for (int k = 0; k < 4; k++) collideWall(bodies[i], i, walls[k]);
    }
    for (int i = 0; i < nc; i++) {
      Contact& c = contacts[i];
      Body& b = bodies[c.body];
      c.r = c.pt - b.p;
      // effective mass along normal/tangent (point constraint)
      float kn = b.invM + b.invI * (cross(c.r, c.n) * cross(c.r, c.n));
      Vec t(-c.n.y, c.n.x);
      float kt = b.invM + b.invI * (cross(c.r, t) * cross(c.r, t));
      c.massN = kn > 0 ? 1.0f / kn : 0;
      c.massT = kt > 0 ? 1.0f / kt : 0;
    }
  }

  void applyForces(float dt) {
    for (int i = 0; i < nb; i++) {
      Body& b = bodies[i];
      if (b.isStatic) continue;
      b.f = b.f + gravity * b.m;
    }
    // Rescue tether: if a pivot has ALREADY failed (anchor error
    // > 20 px -- the fall-scatter failure, where friction locks the
    // parts apart against the velocity-level pivot), a stiff
    // spring-damper on the anchor points creeps the parts back
    // together. Inactive in all normal operation (errors < 5 px).
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      Vec pa = A.localToWorld(j.la);
      Vec pb = B.localToWorld(j.lb);
      Vec err = pb - pa;
      float d = hypotf(err.x, err.y);
      if (d > 20.0f) {
        Vec ra = pa - A.p, rb = pb - B.p;
        Vec rv = B.velAt(rb) - A.velAt(ra);
        Vec F = err * -3000.0f - rv * 60.0f;  // toward each other!
        float fl = hypotf(F.x, F.y);
        if (fl > 80000.0f) { F.x *= 80000.0f / fl; F.y *= 80000.0f / fl; }
        B.f = B.f + F; B.tq += cross(rb, F);
        A.f = A.f - F; A.tq -= cross(ra, F);
      }
    }
    // rotary springs: torque on b +, on a -
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      float rel = wrapA(B.a - A.a);
      float tau = j.stiff * (j.target - rel) - j.damp * (B.w - A.w);
      B.tq += tau;
      A.tq -= tau;
    }
    for (int i = 0; i < nb; i++) {
      Body& b = bodies[i];
      if (b.isStatic) continue;
      b.v = b.v + b.f * (b.invM * dt);
      b.w += b.tq * b.invI * dt;
      b.f = Vec(); b.tq = 0;
      // safety rails while the solver is young
      float sp = hypotf(b.v.x, b.v.y);
      if (sp > 1200.0f) { b.v.x *= 1200.0f / sp; b.v.y *= 1200.0f / sp; }
      if (b.w > 30.0f) b.w = 30.0f;
      if (b.w < -30.0f) b.w = -30.0f;
    }
  }

  // All constraints are solved at the velocity level with Baumgarte
  // bias (Box2D-lite style): positional error is fed back as a target
  // velocity inside the same impulse solve. (A separate position
  // projection fought the pivots and pumped energy into the body.)
  void solveContacts(float dt) {
    for (int i = 0; i < nc; i++) {
      Contact& c = contacts[i];
      Body& b = bodies[c.body];
      Vec rv = b.velAt(c.r);
      float vn = dot(rv, c.n);
      float bias = 0.2f / dt * fmaxf(0.0f, c.pen - 0.5f);
      if (bias > 200.0f) bias = 200.0f;
      if (vn < -60.0f) bias = fmaxf(bias, -restitution * vn);
      float lambda = c.massN * (bias - vn);
      float old = c.jn;
      c.jn = fmaxf(0.0f, old + lambda);
      lambda = c.jn - old;
      b.applyImpulse(c.n * lambda, c.r);
      // friction
      rv = b.velAt(c.r);
      Vec t(-c.n.y, c.n.x);
      float vt = dot(rv, t);
      float lt = -vt * c.massT;
      float maxF = friction * c.jn;
      float oldT = c.jt;
      c.jt = clampf(oldT + lt, -maxF, maxF);
      lt = c.jt - oldT;
      b.applyImpulse(t * lt, c.r);
    }
  }

  void solvePivots(float dt) {
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      Vec pa = A.localToWorld(j.la);
      Vec pb = B.localToWorld(j.lb);
      Vec ra = pa - A.p, rb = pb - B.p;
      Vec err = pb - pa;
      Vec bias = err * (-0.2f / dt);  // Baumgarte: rv -> -(beta/dt)*err (approach!)
      float bl = hypotf(bias.x, bias.y);
      if (bl > 300.0f) { bias.x *= 300.0f / bl; bias.y *= 300.0f / bl; }
      Vec rv = B.velAt(rb) - A.velAt(ra);
      float kxx = A.invM + B.invM + A.invI * ra.y * ra.y + B.invI * rb.y * rb.y;
      float kyy = A.invM + B.invM + A.invI * ra.x * ra.x + B.invI * rb.x * rb.x;
      float kxy = -A.invI * ra.x * ra.y - B.invI * rb.x * rb.y;
      float det = kxx * kyy - kxy * kxy;
      if (fabsf(det) < 1e-9f) continue;
      Vec rhs = bias - rv;
      Vec imp((kyy * rhs.x - kxy * rhs.y) / det, (-kxy * rhs.x + kxx * rhs.y) / det);
      A.applyImpulse(imp * -1.0f, ra);
      B.applyImpulse(imp, rb);
      // rotary limit: one-sided, with the same bias feedback
      float rel = wrapA(B.a - A.a);
      if (rel < j.minRel || rel > j.maxRel) {
        float over = (rel < j.minRel) ? (j.minRel - rel) : (j.maxRel - rel);
        float want = 0.2f / dt * over;
        if (want > 8.0f) want = 8.0f;
        if (want < -8.0f) want = -8.0f;
        float wrel = B.w - A.w;
        float invSum = A.invI + B.invI;
        if (invSum > 0 && ((over > 0 && wrel < want) || (over < 0 && wrel > want))) {
          float limp = (want - wrel) / invSum;
          A.w -= A.invI * limp;
          B.w += B.invI * limp;
        }
      }
    }
  }

  void step(float dt) {
    applyForces(dt);
    genContacts();
    int iters = 4;
    if (const char* e = getenv("PHYS_ITER")) iters = atoi(e);
    for (int it = 0; it < iters; it++) {
      solvePivots(dt);
      solveContacts(dt);
    }
    for (int i = 0; i < nb; i++) {
      Body& b = bodies[i];
      if (b.isStatic) continue;
      b.p = b.p + b.v * dt;
      b.a = wrapA(b.a + b.w * dt);
    }
  }

  // Deadbanded rescue: errors below minErr are left to the velocity
  // solver (an always-on projection slid the friction-planted feet
  // and ratcheted the standing legs into a squat). Only catastrophic
  // separations -- the fall-scatter failure -- get projected back.
  void projectPivots(float cap, float minErr) {
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      float wA = A.invM, wB = B.invM, ws = wA + wB;
      if (ws <= 0) continue;
      Vec pa = A.localToWorld(j.la);
      Vec pb = B.localToWorld(j.lb);
      Vec err = pb - pa;
      float d = hypotf(err.x, err.y);
      if (d < minErr) continue;
      float corr = (d - minErr) > cap ? cap : (d - minErr);
      Vec dir = err * (corr / d);
      A.p = A.p + dir * (wA / ws);
      B.p = B.p - dir * (wB / ws);
    }
  }

  void clampLimits() {
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      float rel = wrapA(B.a - A.a);
      if (rel >= j.minRel && rel <= j.maxRel) continue;
      float over = (rel < j.minRel) ? (j.minRel - rel) : (j.maxRel - rel);
      // capped per-substep correction: at 480 Hz a 0.02 rad cap still
      // eats any violation within a frame or two at render time, but
      // never fights the dynamics the way a full projection did.
      if (over > 0.02f) over = 0.02f;
      if (over < -0.02f) over = -0.02f;
      float invSum = A.invI + B.invI;
      if (invSum <= 0) continue;
      A.a = wrapA(A.a - A.invI / invSum * over);
      B.a = wrapA(B.a + B.invI / invSum * over);
      float wrel = B.w - A.w;
      if ((over > 0 && wrel < 0) || (over < 0 && wrel > 0)) {
        float limp = -wrel / invSum;
        A.w -= A.invI * limp;
        B.w += B.invI * limp;
      }
    }
  }
};

}  // namespace phys
