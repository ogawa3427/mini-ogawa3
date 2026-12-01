// phys.h — hand-written 2D rigid-body physics for the v10 body.
// Written from scratch for this project (no physics library).
//
// Scope (exactly what the articulated body needs):
//   - dynamic boxes vs 4 static AABB walls
//   - optional capsule self-collision between bodies (World::selfCol,
//     default OFF; only the ACTING build enables it, for ragdoll)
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
  bool implicit;         // walk mode: spring solved Chipmunk-style
                         // (preStepSprings + solveSpringsImplicit)
                         // instead of an explicit force-stage torque
  float dampTgt;         // damping ratchet target (wrn units)
  float wCoef;           // per-step damping fraction 1-exp(-c*dt*invSum)
  bool expDamp;          // walk mode: keep the explicit stiffness
                         // torque but replace the damping TERM with
                         // the bounded exponential form (World::
                         // expDampWalk gates the behaviour)
  bool loopSpring;       // walk mode: spring solved as a velocity
                         // constraint inside the iteration loop
                         // (World::loopSprings gates the behaviour)
  float loopWTgt;        // per-substep bias velocity for the loop
                         // spring (preStepLoopSprings)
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

// Body-vs-body contact (self-collision). Two dynamic bodies, normal
// pointing from a to b, impulse applied -n to a and +n to b.
struct SelfContact {
  int a, b;
  Vec pt;           // contact point (world, between the surfaces)
  Vec n;            // unit normal from a toward b
  float pen;        // capsule overlap depth
  float jn, jt;     // accumulated impulses (within one substep)
  float massN, massT;
  Vec ra, rb;
};

constexpr int MAXB = 16;
constexpr int MAXJ = 16;
constexpr int MAXC = 64;
constexpr int MAXSC = 48;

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
  // Walk-mode joint stiffening (controller-gated; false everywhere
  // else, and every use below is behind these flags so non-walk
  // stepping is instruction-identical to the unmodified engine):
  //  - projWalk: after each substep's position integration, run a
  //    position-level pivot projection (projectPivotsWalk).
  //  - implicitSprings: leg rotary springs act as solver soft
  //    constraints (solveSpringsImplicit) instead of explicit
  //    force-stage torques, and are skipped in applyForces.
  //  - expDampWalk: for joints flagged expDamp, the stiffness
  //    torque stays explicit but the damping term is replaced by
  //    a bounded exponential velocity removal (applyForces).
  //  - loopSprings: for joints flagged loopSpring, the spring is
  //    removed from the force stage entirely and solved as a
  //    velocity constraint inside the iteration loop
  //    (preStepLoopSprings + solveLoopSprings).
  bool projWalk;
  float projStrength;
  bool implicitSprings;
  bool expDampWalk;
  bool loopSprings;
  // Self-collision (body parts vs each other), OFF by default so
  // the staged controller and the RL env keep bit-identical
  // stepping; the ACTING build enables it (ragdoll piles then rest
  // limbs ON the body instead of sinking through it). Bodies are
  // approximated as capsules (segment along the long axis, radius
  // = half the smaller dimension; circles stay circles). Pairs
  // sharing a pivot joint are excluded (they would fight the
  // pivots), as are pairs already overlapping at the rest pose
  // (the 30 px feet on 16 px ankles overlap by design). The pair
  // topology is fixed by buildWorld's construction order, so the
  // exclusion mask is computed once and deliberately NOT cleared
  // by init() -- buildWorld rebuilds the identical body.
  SelfContact scontacts[MAXSC];
  int nsc;
  bool selfCol;
  int selfColTick;      // substep counter for the solve stride
  float selfFriction;   // body-on-body friction (default 0: skin slides)
  bool selfMaskReady;
  bool selfExcl[MAXB][MAXB];

  void init(Vec grav, float fric, float rest) {
    nb = 0; nj = 0; nc = 0; nsc = 0;
    gravity = grav; friction = fric; restitution = rest;
    projWalk = false; projStrength = 0.5f; implicitSprings = false;
    expDampWalk = false; loopSprings = false;
    selfCol = false; selfColTick = 0; selfFriction = 0.0f;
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

  // ---- self-collision: capsules, pair set, contacts ----
  // Capsule of a body in world space: segment [ca, cb] + radius r.
  // The segment runs along the body's long axis, inset by r at
  // both ends (r = half the smaller dimension), so the capsule is
  // the box's inscribed "stadium". Circles collapse to a point.
  void capsuleOf(int i, Vec& ca, Vec& cb, float& r) const {
    const Body& b = bodies[i];
    if (b.rad > 0) { ca = b.p; cb = b.p; r = b.rad; return; }
    r = fminf(b.hw, b.hh);
    float c = cosf(b.a), s = sinf(b.a);
    Vec ax;
    float hl;
    if (b.hh >= b.hw) { ax = Vec(-s, c); hl = b.hh - r; }   // long axis = local Y
    else { ax = Vec(c, s); hl = b.hw - r; }                 // long axis = local X (feet)
    ca = b.p - ax * hl;
    cb = b.p + ax * hl;
  }
  static void segSegClosest(Vec p1, Vec q1, Vec p2, Vec q2, Vec& c1, Vec& c2) {
    Vec d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    float s, t;
    if (a <= 1e-9f && e <= 1e-9f) { c1 = p1; c2 = p2; return; }
    if (a <= 1e-9f) { s = 0; t = e > 0 ? clampf(f / e, 0.0f, 1.0f) : 0; }
    else {
      float cc = dot(d1, r);
      if (e <= 1e-9f) { t = 0; s = clampf(-cc / a, 0.0f, 1.0f); }
      else {
        float bb = dot(d1, d2), den = a * e - bb * bb;
        s = den > 1e-9f ? clampf((bb * f - cc * e) / den, 0.0f, 1.0f) : 0.0f;
        t = (bb * s + f) / e;
        if (t < 0) { t = 0; s = clampf(-cc / a, 0.0f, 1.0f); }
        else if (t > 1) { t = 1; s = clampf((bb - cc) / a, 0.0f, 1.0f); }
      }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
  }
  // Capsule overlap depth of a pair (>0 = interpenetrating).
  float pairDepth(int i, int j) const {
    Vec a1, a2, b1, b2;
    float ra, rb;
    capsuleOf(i, a1, a2, ra);
    capsuleOf(j, b1, b2, rb);
    Vec c1, c2;
    segSegClosest(a1, a2, b1, b2, c1, c2);
    Vec d = c2 - c1;
    return ra + rb - hypotf(d.x, d.y);
  }
  // Build the managed pair set: exclude joint-sharing pairs and
  // pairs overlapping at the CURRENT pose (call at the rest/spawn
  // pose). Idempotent; the mask survives init() (see member note).
  void initSelfPairs() {
    memset(selfExcl, 0, sizeof(selfExcl));
    for (int j = 0; j < nj; j++) {
      int a = joints[j].a, b = joints[j].b;
      if (a == b) continue;
      if (a > b) { int t = a; a = b; b = t; }
      if (a >= 0 && a < MAXB && b >= 0 && b < MAXB) selfExcl[a][b] = true;
    }
    for (int i = 0; i < nb; i++) {
      if (bodies[i].isStatic) continue;
      for (int j = i + 1; j < nb; j++) {
        if (bodies[j].isStatic || selfExcl[i][j]) continue;
        if (pairDepth(i, j) > 0.5f) selfExcl[i][j] = true;
      }
    }
    selfMaskReady = true;
  }
  bool pairManaged(int i, int j) const {
    if (i == j || !selfMaskReady) return false;
    if (i > j) { int t = i; i = j; j = t; }
    return !selfExcl[i][j];
  }
  int managedPairCount() const {
    int n = 0;
    for (int i = 0; i < nb; i++)
      for (int j = i + 1; j < nb; j++)
        if (pairManaged(i, j)) n++;
    return n;
  }
  // Interpenetration over the managed pair set at the CURRENT
  // positions (works for simulated and kinematically posed
  // bodies alike -- this is the before/after metric).
  int selfOverlapStats(float& mx, float& mean, int* wi = nullptr, int* wj = nullptr) const {
    mx = 0;
    float sum = 0;
    int ov = 0;
    for (int i = 0; i < nb; i++) {
      if (bodies[i].isStatic) continue;
      for (int j = i + 1; j < nb; j++) {
        if (bodies[j].isStatic || !pairManaged(i, j)) continue;
        float d = pairDepth(i, j);
        if (d > 0) {
          ov++;
          sum += d;
          if (d > mx) { mx = d; if (wi) *wi = i; if (wj) *wj = j; }
        }
      }
    }
    mean = ov ? sum / ov : 0.0f;
    return ov;
  }

  void genSelfContacts() {
    nsc = 0;
    if (!selfMaskReady) initSelfPairs();
    for (int i = 0; i < nb; i++) {
      if (bodies[i].isStatic) continue;
      for (int j = i + 1; j < nb; j++) {
        if (bodies[j].isStatic || selfExcl[i][j]) continue;
        Vec a1, a2, b1, b2;
        float ra, rb;
        capsuleOf(i, a1, a2, ra);
        capsuleOf(j, b1, b2, rb);
        Vec c1, c2;
        segSegClosest(a1, a2, b1, b2, c1, c2);
        Vec d = c2 - c1;
        float dist = hypotf(d.x, d.y);
        float pen = ra + rb - dist;
        if (pen <= 0) continue;
        Vec n;
        if (dist > 1e-6f) n = d * (1.0f / dist);
        else {  // axes concentric: fall back to the centre line
          Vec dc = bodies[j].p - bodies[i].p;
          float dl = hypotf(dc.x, dc.y);
          n = dl > 1e-6f ? dc * (1.0f / dl) : Vec(1, 0);
        }
        if (nsc >= MAXSC) return;
        SelfContact& c = scontacts[nsc++];
        c.a = i; c.b = j;
        Vec surfA = c1 + n * ra, surfB = c2 - n * rb;
        c.pt = (surfA + surfB) * 0.5f;
        c.n = n; c.pen = pen; c.jn = 0; c.jt = 0;
        c.ra = c.pt - bodies[i].p;
        c.rb = c.pt - bodies[j].p;
        float kn = bodies[i].invM + bodies[j].invM
                 + bodies[i].invI * cross(c.ra, n) * cross(c.ra, n)
                 + bodies[j].invI * cross(c.rb, n) * cross(c.rb, n);
        Vec t(-n.y, n.x);
        float kt = bodies[i].invM + bodies[j].invM
                 + bodies[i].invI * cross(c.ra, t) * cross(c.ra, t)
                 + bodies[j].invI * cross(c.rb, t) * cross(c.rb, t);
        c.massN = kn > 0 ? 1.0f / kn : 0;
        c.massT = kt > 0 ? 1.0f / kt : 0;
      }
    }
  }

  // Same velocity-impulse + Baumgarte form as solveContacts (bias
  // sign follows the corrected wall code: bias - vn drives the
  // pair APART along +n from a to b), but two-body and with no
  // restitution -- flesh does not bounce. Friction is the world's
  // selfFriction (default 0): body parts slide on each other
  // instead of friction-locking the pile.
  void solveSelfContacts(float dt) {
    for (int i = 0; i < nsc; i++) {
      SelfContact& c = scontacts[i];
      Body& A = bodies[c.a];
      Body& B = bodies[c.b];
      Vec rv = B.velAt(c.rb) - A.velAt(c.ra);
      float vn = dot(rv, c.n);
      // Softer than the wall bias (0.2 / cap 200): a stack of
      // parts resting on each other is re-solved every substep,
      // and the full wall gain pumps the pile (parts creep and
      // jitter, the ragdoll settle detector never sees a quiet
      // body). 0.1 / cap 100 still clears a 3 px overlap in
      // ~40 ms at 480 Hz.
      float bias = 0.1f / dt * fmaxf(0.0f, c.pen - 0.5f);
      if (bias > 100.0f) bias = 100.0f;
      float lambda = c.massN * (bias - vn);
      float old = c.jn;
      c.jn = fmaxf(0.0f, old + lambda);
      lambda = c.jn - old;
      A.applyImpulse(c.n * -lambda, c.ra);
      B.applyImpulse(c.n * lambda, c.rb);
      if (selfFriction > 0.0f) {
        rv = B.velAt(c.rb) - A.velAt(c.ra);
        Vec t(-c.n.y, c.n.x);
        float vt = dot(rv, t);
        float lt = -vt * c.massT;
        float maxF = selfFriction * c.jn;
        float oldT = c.jt;
        c.jt = clampf(oldT + lt, -maxF, maxF);
        lt = c.jt - oldT;
        A.applyImpulse(t * -lt, c.ra);
        B.applyImpulse(t * lt, c.rb);
      }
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
      if (implicitSprings && j.implicit) continue;  // solved Chipmunk-style
      if (loopSprings && j.loopSpring) continue;    // solved in the loop
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      float rel = wrapA(B.a - A.a);
      float tau = j.stiff * (j.target - rel);
      // expDamp joints drop the explicit damping term here; it is
      // applied as a bounded velocity removal after integration.
      if (!(expDampWalk && j.expDamp)) tau -= j.damp * (B.w - A.w);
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
    // Exponential damping (walk mode only, gated by expDampWalk +
    // per-joint expDamp): the explicit damping torque above scales
    // the relative angular velocity by (1 - c*invSum*dt) per
    // substep; at walk stiffness that factor is 1 - 4.57 (hip),
    // 1 - 9.0 (knee), 1 - 11.3 (ankle) -- a sign-flipping
    // AMPLIFICATION that rings the torso at +-2-3.7 rad/s in every
    // walk trace. Chipmunk's DampedRotarySpring instead removes
    // the bounded fraction f = 1 - exp(-c*dt*invSum) (~0.99) of
    // wrel per step via its ratchet: it can brake to a stop but
    // can never overshoot zero or pump energy. Same removal here,
    // once per substep after force integration; the stiffness
    // torque above stays exactly the explicit k*err. The impulse
    // only moves the two w's toward each other, so the |w| rails
    // above stay valid without re-clamping.
    if (expDampWalk) {
      for (int i = 0; i < nj; i++) {
        Joint& j = joints[i];
        if (!j.expDamp) continue;
        if (implicitSprings && j.implicit) continue;
        if (loopSprings && j.loopSpring) continue;
        Body& A = bodies[j.a];
        Body& B = bodies[j.b];
        float invSum = A.invI + B.invI;
        if (invSum <= 0) continue;
        float f = 1.0f - expf(-j.damp * dt * invSum);
        float jd = f * (B.w - A.w) / invSum;
        A.w += jd * A.invI;
        B.w -= jd * B.invI;
      }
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

  // Position-level pivot projection (walk mode only, gated by
  // projWalk). The velocity-level pivot keeps anchors together
  // through impulses, but under the dynamic load of single support
  // the explicit torque springs let the child body hang off its
  // anchor by pixels that the Baumgarte bias (capped at 300 px/s)
  // only slowly reels back. This pass runs AFTER position
  // integration and directly removes a fraction (projStrength) of
  // the anchor error beyond a small slop, solving the same 2x2
  // effective-mass system as the velocity pivot so the correction
  // is distributed over both bodies' translation AND rotation by
  // inverse mass/inertia. Velocities are not touched; the next
  // substep's velocity solve sees the reduced error. (An earlier
  // version of this idea was removed while the pivot bias sign
  // was still inverted; with the sign fixed it is re-derived here
  // on top of the corrected solver.)
  void projectPivotsWalk() {
    const float slop = 0.5f;
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      Vec pa = A.localToWorld(j.la);
      Vec pb = B.localToWorld(j.lb);
      Vec ra = pa - A.p, rb = pb - B.p;
      Vec err = pb - pa;
      float d = hypotf(err.x, err.y);
      if (d <= slop) continue;
      float kxx = A.invM + B.invM + A.invI * ra.y * ra.y + B.invI * rb.y * rb.y;
      float kyy = A.invM + B.invM + A.invI * ra.x * ra.x + B.invI * rb.x * rb.x;
      float kxy = -A.invI * ra.x * ra.y - B.invI * rb.x * rb.y;
      float det = kxx * kyy - kxy * kxy;
      if (fabsf(det) < 1e-9f) continue;
      // Desired relative anchor displacement: shrink err by
      // projStrength * (d - slop) along its own direction.
      float s = -projStrength * (d - slop) / d;
      Vec C = err * s;
      Vec lam((kyy * C.x - kxy * C.y) / det, (-kxy * C.x + kxx * C.y) / det);
      A.p = A.p - lam * A.invM;
      A.a = wrapA(A.a - A.invI * cross(ra, lam));
      B.p = B.p + lam * B.invM;
      B.a = wrapA(B.a + B.invI * cross(rb, lam));
    }
  }

  // Implicit rotary springs (walk mode only, gated by
  // implicitSprings + per-joint implicit flag): a faithful port of
  // Chipmunk's cpDampedRotarySpring, whose solver behaviour is the
  // one thing the Chipmunk body had that this engine lacked.
  // Reading lib/Chipmunk/src/cpDampedRotarySpring.c changed the
  // diagnosis: the STIFFNESS there is not implicit at all -- it is
  // the same k*err*dt impulse as ours, applied once in preStep.
  // The difference is the DAMPING. Ours is an explicit torque:
  // per substep it scales wrel by (1 - c*invSum*dt) = 1 - 4.57,
  // i.e. it AMPLIFIES the joint velocity 3.6x with a sign flip
  // every substep -- the 0.1-0.3 rad lag/ringing seen in every
  // walk trace. Chipmunk instead removes a bounded fraction
  // w_coef = 1 - exp(-c*dt*invSum) (~0.99 here) of the relative
  // angular velocity per STEP, via a ratcheted target so the
  // total is independent of the iteration count. It can brake
  // hard but can never overshoot or pump energy.
  // (Two textbook backward-Euler spring formulations were tried
  // first and both fell backward in 1.9 s: dividing the stiffness
  // impulse by 1+dt*invSum*(dt*k+c) ~ 5.9 softens the legs ~6x.
  // Chipmunk does NOT weaken the stiffness impulse.)
  void preStepSprings(float dt) {
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      if (!j.implicit) continue;
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      float invSum = A.invI + B.invI;
      if (invSum <= 0) continue;
      j.wCoef = 1.0f - expf(-j.damp * dt * invSum);
      j.dampTgt = 0;
      float rel = wrapA(B.a - A.a);
      float js = j.stiff * (j.target - rel) * dt;  // = Chipmunk j_spring
      A.w -= js * A.invI;
      B.w += js * B.invI;
    }
  }
  void solveSpringsImplicit(float dt) {
    (void)dt;  // damping fraction was precomputed in preStepSprings
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      if (!j.implicit) continue;
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      float invSum = A.invI + B.invI;
      if (invSum <= 0) continue;
      float wrn = A.w - B.w;  // Chipmunk's sign convention
      float wDamp = (j.dampTgt - wrn) * j.wCoef;
      j.dampTgt = wrn + wDamp;
      float jd = wDamp / invSum;
      A.w += jd * A.invI;
      B.w -= jd * B.invI;
    }
  }

  // Loop springs (walk mode only, gated by loopSprings + per-joint
  // loopSpring): the rotary spring leaves the force stage entirely
  // and is solved as a velocity constraint INSIDE the iteration
  // loop, interleaved with the pivot/contact passes -- the
  // structural feature Chipmunk's solver has and rounds 2-4 kept
  // circling: a spring applied ONCE per substep (explicit torque,
  // one-shot preStep impulse, or one force-stage exponential
  // removal) cannot defend the joint angle, because the remaining
  // solver passes then re-inject relative angular velocity
  // unchecked (measured round 4: ~6 rad/s of buckling rotation
  // into the knee per substep; force-stage exp damping froze the
  // spring's tracker rate to ~0.04/s at the knee and posture
  // collapsed in ~5 frames).
  // Formulation: once per substep, precompute the bias velocity
  // the joint SHOULD end the substep with -- the end-of-step
  // relative angular velocity of the implicit (backward-Euler)
  // spring-damper,
  //   w' = (wrel + invSum*dt*k*err) / (1 + invSum*dt*(k*dt + c)),
  // err = target - rel. As a one-shot impulse that response is
  // ~6-10x softened at walk stiffness (round 2's backward-Euler
  // failure), but as an in-loop velocity TARGET it is re-imposed
  // after every pivot/contact pass of the substep, so disturbances
  // injected mid-solve are answered within the same substep and
  // the joint actually tracks the implicit trajectory. The solve
  // itself is the scalar velocity projection already used by the
  // pivot limit above: lambda = (wTgt - wrel) / invSum, applied
  // +lambda to b, -lambda to a. No accumulated impulse is needed:
  // the projection is idempotent, and later passes simply re-drive
  // wrel to the same target. wTgt is clamped to +-25 rad/s (inside
  // the |w| <= 30 rail) so a transient multi-radian error cannot
  // tear the pivots the way the round-2 preStep impulse did.
  void preStepLoopSprings(float dt) {
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      if (!j.loopSpring) continue;
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      float invSum = A.invI + B.invI;
      if (invSum <= 0) continue;
      float rel = wrapA(B.a - A.a);
      float err = j.target - rel;
      float wrel = B.w - A.w;
      float num = wrel + invSum * dt * j.stiff * err;
      float den = 1.0f + invSum * dt * (j.stiff * dt + j.damp);
      j.loopWTgt = clampf(num / den, -25.0f, 25.0f);
    }
  }
  void solveLoopSprings() {
    for (int i = 0; i < nj; i++) {
      Joint& j = joints[i];
      if (!j.loopSpring) continue;
      Body& A = bodies[j.a];
      Body& B = bodies[j.b];
      float invSum = A.invI + B.invI;
      if (invSum <= 0) continue;
      float wrel = B.w - A.w;
      float lambda = (j.loopWTgt - wrel) / invSum;
      A.w -= lambda * A.invI;
      B.w += lambda * B.invI;
    }
  }

  void step(float dt) {
    applyForces(dt);
    if (implicitSprings) {
      preStepSprings(dt);
      // The explicit springs pass through applyForces' |w| <= 30
      // safety rail because their torque is integrated there; the
      // preStep impulse lands after that rail, so re-apply it --
      // one transient 2 rad target error at walk stiffness would
      // otherwise inject ~300 rad/s in a single substep and tear
      // the pivots apart (measured: perr 51 px, w +/-15).
      for (int i = 0; i < nb; i++) {
        Body& b = bodies[i];
        if (b.isStatic) continue;
        if (b.w > 30.0f) b.w = 30.0f;
        if (b.w < -30.0f) b.w = -30.0f;
      }
    }
    if (loopSprings) preStepLoopSprings(dt);
    genContacts();
    // Self-collision: generated once per (strided) substep and
    // solved inside the iteration loop between the pivots and the
    // wall contacts, so the walls get the last word each pass.
    // PHYS_SELF_STRIDE (host experiment) solves every Nth substep;
    // default 1 = every substep.
    int selfStride = 1;
    if (const char* e = getenv("PHYS_SELF_STRIDE")) selfStride = atoi(e);
    if (selfStride < 1) selfStride = 1;
    bool doSelf = selfCol && (selfColTick % selfStride == 0);
    if (doSelf) genSelfContacts();
    selfColTick++;
    int iters = 4;
    if (const char* e = getenv("PHYS_ITER")) iters = atoi(e);
    for (int it = 0; it < iters; it++) {
      solvePivots(dt);
      if (implicitSprings) solveSpringsImplicit(dt);
      if (loopSprings) solveLoopSprings();
      if (doSelf) solveSelfContacts(dt);
      solveContacts(dt);
    }
    for (int i = 0; i < nb; i++) {
      Body& b = bodies[i];
      if (b.isStatic) continue;
      b.p = b.p + b.v * dt;
      b.a = wrapA(b.a + b.w * dt);
    }
    if (projWalk) projectPivotsWalk();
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
