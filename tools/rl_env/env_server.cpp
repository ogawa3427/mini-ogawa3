// env_server.cpp -- RL environment server for the v10 articulated
// body. Hosts N independent phys.h worlds and drives them over a
// binary stdin/stdout protocol from a Python PPO trainer.
//
// The body, joints, stiffnesses, tilt definition, poke and log-line
// formats are copied from src/v10_main.cpp so that (a) training sees
// the exact device physics and (b) a learned policy can be scored
// with the GA's KPI scorer (tools/ga_tune.py score_output) on equal
// footing.
//
// Protocol (little-endian):
//   cmd 1 STEP:       in  float32 actions[NW*11]
//                     out float32 obs[NW*OBS], float32 rew[NW],
//                         uint8 done[NW]
//   cmd 2 RESET:      in  int32 world, int32 mode, int32 seed
//                     out float32 obs[OBS]
//   cmd 3 EVAL_BEGIN: in  int32 scenario (0=DOWN 1=ROT90 2=ROT180)
//                     out float32 obs[OBS]   (world 0 enters eval)
//   cmd 4 EVAL_LOG:   out uint32 len, bytes (firmware-format log)
//   cmd 5 POSES:      out float32 poses[NW*NP*3] (x, y, angle per part,
//                     in part-enum order) -- for the progress viewer
//   cmd 6 TEACHER_BEGIN: in int32 world, int32 mode, int32 seed
//                     out float32 obs[OBS] (world enters teacher mode)
//   cmd 7 TEACHER_STEP: steps every teacher-active world once (60 Hz)
//                     out float32 obs[NW*OBS], float32 act[NW*11]
//                         (teacher targets mapped to [-1,1]),
//                         uint8 flags[NW] (bit0 standing-stable now,
//                         bit1 in get-up, bit2 respawned this step)
//   cmd 8 TEACHER_QUERY: stand controller's targets for the CURRENT
//                     state of every world, WITHOUT stepping
//                     out float32 act[NW*11] (mapped to [-1,1]),
//                         uint8 mask[NW] (1 = standing by the reward
//                         code's upright criterion) -- for ppo.py's
//                         auxiliary BC loss on policy-driven worlds
//   cmd 10 POKE:      in  int32 world, int32 dir (firmware poke impulse)
//   cmd 11 POKEF:     in  int32 world, float32 impulse (signed tangent
//                     impulse; up component = impulse/12, the firmware
//                     poke's ratio) -- graded disturbances for demos
//   cmd 9 QUIT
// RESET modes: 0 fallen/grav-down   1 standing/grav-down
//              2 fallen/grav-left   3 standing/grav-left
//              4 fallen/grav-up     5 fallen/grav-right
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include "../../src/phys.h"

using phys::Vec;
static const float WW = 270.0f, WH = 480.0f;
static const float GRAV = 1500.0f;
static const float DT = 1.0f / 480.0f;
static const int SUB = 8;              // 8 substeps = 60 Hz control
static const int NP = 12, NJ = 11;
static const int OBS = 53;

// Walk task (RL_TASK=walk): the reward pays for +tangent travel
// while upright instead of the get-up objective, episodes start
// standing (with a runway shift), and there is no held-stand
// success termination. Parsed in main().
static bool TASK_WALK = false;

enum { P_TORSO, P_HEAD, P_UARML, P_UARMR, P_FARML, P_FARMR,
       P_THIGHL, P_THIGHR, P_SHINL, P_SHINR, P_FOOTL, P_FOOTR };
enum { J_NECK, J_SHL, J_SHR, J_ELL, J_ELR, J_HIPL, J_HIPR,
       J_KNEEL, J_KNEER, J_ANKL, J_ANKR };

struct WS {
  phys::World W;
  int bp[NP], jj[NJ];
  float jlo[NJ], jhi[NJ];
  Vec gDown{0, 1}, gUp{0, -1}, gTan{1, 0};
  float prevA[NJ] = {};
  float filtA[NJ] = {};
  bool filtInit = false;
  float epT = 0, heldT = 0, prevH = 0;
  float fallT = 0, lowT = 0;   // walk task: sustained-fall timers
  uint32_t rng = 1;
  bool eval = false;
  int evalScen = 0;
  float evalT = 0, downT = 0;
  int pokeDir = 1, pokesDone = 0, leanFrames = 0;
  float nextLog = 1.0f;
  std::string log;
  // ---- teacher (firmware staged controller) state ----
  bool tActive = false;
  int tMode = 0;               // 0 = stand, 1 = get-up (firmware gMode)
  float tNow = 0, tModeT = 0;  // teacher clock / get-up clock (s)
  float tDownT = 0;            // fall-trigger accumulation (s)
  float tAbortCool = 99.0f;    // s since last phase-0 abort
  float tSlideStart = 0;       // tNow when the current attempt began
  bool tPlanted = false, tFromSet[2] = {false, false};
  Vec tPlantP[2], tTargetP[2], tFromP[2];
  int tFails = 0;
  float tRootTau = 0;
  float tTgt[NJ] = {};
  bool tRespawned = false;
};

static float frand(WS& s) {  // xorshift32 -> [0,1)
  s.rng ^= s.rng << 13; s.rng ^= s.rng >> 17; s.rng ^= s.rng << 5;
  return (s.rng >> 8) * (1.0f / 16777216.0f);
}
static float frange(WS& s, float lo, float hi) { return lo + frand(s) * (hi - lo); }

static void buildBody(WS& s, Vec grav) {
  phys::World& W = s.W;
  W.init(grav, 0.92f, 0.0f);
  W.setWall(0, Vec(-8, WH / 2), 32, WH + 32);
  W.setWall(1, Vec(WW + 8, WH / 2), 32, WH + 32);
  W.setWall(2, Vec(WW / 2, -8), WW + 32, 32);
  W.setWall(3, Vec(WW / 2, WH + 8), WW + 32, 32);
  const float hx = WW / 2, hy = WH - 68;
  auto box = [&](int idx, float mass, float w, float h, float dx, float dy) {
    int b = W.addBody(mass, w, h, Vec(hx + dx, hy + dy));
    s.bp[idx] = b;
    return b;
  };
  int torso = box(P_TORSO, 5.0, 30, 54, 0, -27);
  int headB = W.addCircle(1.2, 17, Vec(hx, hy - 70));
  s.bp[P_HEAD] = headB;
  int uarmL = box(P_UARML, 0.4, 9, 26, -19, -35);
  int uarmR = box(P_UARMR, 0.4, 9, 26, 19, -35);
  int farmL = box(P_FARML, 0.3, 8, 24, -19, -9);
  int farmR = box(P_FARMR, 0.3, 8, 24, 19, -9);
  int thighL = box(P_THIGHL, 0.8, 11, 27, -8, 14);
  int thighR = box(P_THIGHR, 0.8, 11, 27, 8, 14);
  int shinL = box(P_SHINL, 0.6, 10, 26, -8, 41);
  int shinR = box(P_SHINR, 0.6, 10, 26, 8, 41);
  int footL = box(P_FOOTL, 0.3, 30, 7, -8, 56);
  int footR = box(P_FOOTR, 0.3, 30, 7, 8, 56);
  auto J = [&](int idx, int a, int b, float dx, float dy,
               float stiff, float damp, float lo, float hi) {
    int j = W.addJoint(a, b, Vec(hx + dx, hy + dy), lo, hi, stiff, damp);
    s.jj[idx] = j;
    s.jlo[idx] = lo;
    s.jhi[idx] = hi;
  };
  J(J_NECK, torso, headB, 0, -54, 120000, 6000, -0.7, 0.7);
  J(J_SHL, torso, uarmL, -17, -48, 90000, 4500, -2.6, 2.6);
  J(J_SHR, torso, uarmR, 17, -48, 90000, 4500, -2.6, 2.6);
  J(J_ELL, uarmL, farmL, -19, -22, 70000, 3500, -2.3, 0.1);
  J(J_ELR, uarmR, farmR, 19, -22, 70000, 3500, -2.3, 0.1);
  J(J_HIPL, torso, thighL, -8, 0, 900000, 30000, -2.1, 0.9);
  J(J_HIPR, torso, thighR, 8, 0, 900000, 30000, -2.1, 0.9);
  J(J_KNEEL, thighL, shinL, -8, 27, 900000, 30000, -0.05, 2.1);
  J(J_KNEER, thighR, shinR, 8, 27, 900000, 30000, -0.05, 2.1);
  J(J_ANKL, shinL, footL, -8, 54, 700000, 24000, -0.7, 0.7);
  J(J_ANKR, shinR, footR, 8, 54, 700000, 24000, -0.7, 0.7);
}

static float rel(const WS& s, int j) {
  const phys::Joint& pj = s.W.joints[s.jj[j]];
  return phys::wrapA(s.W.bodies[pj.b].a - s.W.bodies[pj.a].a);
}
static float relW(const WS& s, int j) {
  const phys::Joint& pj = s.W.joints[s.jj[j]];
  return s.W.bodies[pj.b].w - s.W.bodies[pj.a].w;
}
static Vec com(const WS& s) {
  float m = 0;
  Vec c(0, 0);
  for (int i = 0; i < NP; i++) {
    const phys::Body& b = s.W.bodies[s.bp[i]];
    m += b.m;
    c = c + b.p * b.m;
  }
  return c * (1.0f / m);
}
static float tilt(const WS& s) {
  float beta = s.W.bodies[s.bp[P_TORSO]].a - (float)M_PI / 2;
  float phi = atan2f(s.gUp.y, s.gUp.x);
  return phys::wrapA(beta - phi);
}
static float maxPivotErr(const WS& s) {
  float mx = 0;
  for (int i = 0; i < s.W.nj; i++) {
    const phys::Joint& j = s.W.joints[i];
    Vec pa = s.W.bodies[j.a].localToWorld(j.la);
    Vec pb = s.W.bodies[j.b].localToWorld(j.lb);
    float d = hypotf(pb.x - pa.x, pb.y - pa.y);
    if (d > mx) mx = d;
  }
  return mx;
}
// Floor plane in s = dot(p, gDown) coordinates.
static float floorS(const WS& s) {
  if (fabsf(s.gDown.x) > fabsf(s.gDown.y))
    return s.gDown.x > 0 ? (WW - 8) : -8.0f;
  return s.gDown.y > 0 ? (WH - 8) : -8.0f;
}
static float comH(const WS& s) {  // COM height above the gravity floor
  Vec c = com(s);
  return floorS(s) - phys::dot(c, s.gDown);
}
static float partRadius(const phys::Body& b) {
  if (b.rad > 0) return b.rad;
  return 0.5f * hypotf(b.hw * 2, b.hh * 2);
}
static void dropToFloor(WS& s) {
  float F = floorS(s);
  float mx = -1e9f;
  for (int i = 0; i < NP; i++) {
    const phys::Body& b = s.W.bodies[s.bp[i]];
    float v = phys::dot(b.p, s.gDown) + partRadius(b);
    if (v > mx) mx = v;
  }
  float shift = (F - 1.0f) - mx;
  for (int i = 0; i < NP; i++) {
    phys::Body& b = s.W.bodies[s.bp[i]];
    b.p = b.p + s.gDown * shift;
  }
}
static void rigidRotate(WS& s, Vec center, float dA) {
  float c = cosf(dA), sn = sinf(dA);
  for (int i = 0; i < NP; i++) {
    phys::Body& b = s.W.bodies[s.bp[i]];
    Vec d = b.p - center;
    b.p = center + Vec(d.x * c - d.y * sn, d.x * sn + d.y * c);
    b.a = phys::wrapA(b.a + dA);
    b.v = Vec(); b.w = 0;
  }
}
static void setGrav(WS& s, Vec down) {
  s.gDown = down;
  s.gUp = Vec(-down.x, -down.y);
  s.gTan = Vec(down.y, -down.x);
  s.W.gravity = down * GRAV;
}

static void resetWorld(WS& s, int mode, uint32_t seed) {
  s.filtInit = false;
  s.rng = seed * 2654435761u ^ 0x9E3779B9u;
  if (s.rng == 0) s.rng = 1;
  Vec down = (mode <= 1) ? Vec(0, 1) : (mode <= 3) ? Vec(-1, 0)
             : (mode == 4) ? Vec(0, -1) : Vec(1, 0);
  buildBody(s, down * GRAV);
  setGrav(s, down);
  s.eval = false;
  s.epT = 0; s.heldT = 0; s.fallT = 0; s.lowT = 0;
  memset(s.prevA, 0, sizeof(s.prevA));
  bool standing = (mode == 1 || mode == 3);
  // Orient the down-frame spawn into the gravity frame.
  float phi = atan2f(s.gUp.y, s.gUp.x);
  float aUp = phi + (float)M_PI / 2;      // torso angle with tilt == 0
  Vec center = s.W.bodies[s.bp[P_TORSO]].p;
  if (fabsf(aUp) > 1e-6f) rigidRotate(s, center, aUp);
  dropToFloor(s);
  if (standing) {
    if (TASK_WALK) {
      // Runway: shift the standing body up-tangent so +tangent
      // travel has room before the far wall (mode 1 floor is only
      // 270 px wide; a centered start caps travel at ~110 px).
      for (int i = 0; i < NP; i++) {
        phys::Body& b = s.W.bodies[s.bp[i]];
        b.p = b.p - s.gTan * 80.0f;
      }
    }
    s.prevH = comH(s);
    return;
  }
  // Fallen: rigidly rotate the standing body by a sampled fall angle.
  float r = frand(s), th;
  if (r < 0.60f) th = (frand(s) < 0.5f ? 1.0f : -1.0f) * ((float)M_PI / 2) + frange(s, -0.35f, 0.35f);
  else if (r < 0.85f) th = (float)M_PI + frange(s, -0.45f, 0.45f);
  else th = frange(s, -0.9f, 0.9f);
  center = s.W.bodies[s.bp[P_TORSO]].p;
  rigidRotate(s, center, th);
  float u = frange(s, -35.0f, 35.0f);
  for (int i = 0; i < NP; i++) {
    phys::Body& b = s.W.bodies[s.bp[i]];
    b.p = b.p + s.gTan * u;
  }
  dropToFloor(s);
  // Relaxed limb noise, then settle LIMP (springs at 12%): a stiff
  // body balanced on its round head stays in a headstand, but a real
  // fall crumples flat. Restore full stiffness for the episode.
  for (int j = 0; j < NJ; j++) {
    float t = rel(s, j) + frange(s, -0.35f, 0.35f);
    s.W.joints[s.jj[j]].target = phys::clampf(t, s.jlo[j], s.jhi[j]);
  }
  float savedStiff[NJ], savedDamp[NJ];
  for (int j = 0; j < NJ; j++) {
    phys::Joint& pj = s.W.joints[s.jj[j]];
    savedStiff[j] = pj.stiff;
    savedDamp[j] = pj.damp;
    pj.stiff *= 0.12f;
    pj.damp *= 0.3f;
  }
  for (int i = 0; i < 336; i++) s.W.step(DT);   // 0.7 s settle
  for (int j = 0; j < NJ; j++) {
    phys::Joint& pj = s.W.joints[s.jj[j]];
    pj.stiff = savedStiff[j];
    pj.damp = savedDamp[j];
  }
  for (int i = 0; i < NP; i++) {
    phys::Body& b = s.W.bodies[s.bp[i]];
    b.v = Vec(); b.w = 0;
  }
  s.prevH = comH(s);
}

static void contactFlags(const WS& s, bool fl[NP], bool& lean) {
  for (int i = 0; i < NP; i++) fl[i] = false;
  lean = false;
  int footL = s.bp[P_FOOTL], footR = s.bp[P_FOOTR];
  for (int i = 0; i < s.W.nc; i++) {
    int b = s.W.contacts[i].body;
    for (int p = 0; p < NP; p++)
      if (s.bp[p] == b) fl[p] = true;
    if (b != footL && b != footR) lean = true;
  }
}

static void fillObs(const WS& s, float* o) {
  float th = tilt(s);
  Vec c = com(s);
  Vec cv(0, 0);
  float m = 0;
  for (int i = 0; i < NP; i++) {
    const phys::Body& b = s.W.bodies[s.bp[i]];
    cv = cv + b.v * b.m;
    m += b.m;
  }
  cv = cv * (1.0f / m);
  o[0] = sinf(th);
  o[1] = cosf(th);
  o[2] = phys::clampf(s.W.bodies[s.bp[P_TORSO]].w / 10.0f, -3, 3);
  o[3] = phys::clampf((phys::dot(c, s.gTan) - phys::dot(Vec(WW / 2, WH / 2), s.gTan)) / 240.0f, -2, 2);
  o[4] = phys::clampf(comH(s) / 120.0f, -1, 3);
  o[5] = phys::clampf(phys::dot(cv, s.gTan) / 500.0f, -3, 3);
  o[6] = phys::clampf(phys::dot(cv, s.gUp) / 500.0f, -3, 3);
  int k = 7;
  for (int j = 0; j < NJ; j++) o[k++] = phys::clampf(rel(s, j) / (float)M_PI, -1, 1);
  for (int j = 0; j < NJ; j++) o[k++] = phys::clampf(relW(s, j) / 10.0f, -3, 3);
  bool fl[NP], lean;
  contactFlags(s, fl, lean);
  for (int p = 0; p < NP; p++) o[k++] = fl[p] ? 1.0f : 0.0f;
  o[k++] = lean ? 1.0f : 0.0f;
  for (int j = 0; j < NJ; j++) o[k++] = s.prevA[j];
}

// Inference-side action smoothing (EMA low-pass), env RL_FILTER_ALPHA.
// 1.0 = no filtering (round-1/2 behaviour). Smaller = smoother but laggier.
static float FILTER_ALPHA = 1.0f;

static void applyAction(WS& s, const float* a) {
  for (int j = 0; j < NJ; j++) {
    float raw = phys::clampf(a[j], -1.0f, 1.0f);
    if (!s.filtInit) s.filtA[j] = raw;
    s.filtA[j] += FILTER_ALPHA * (raw - s.filtA[j]);
    float v = s.filtA[j];
    float mid = (s.jlo[j] + s.jhi[j]) * 0.5f;
    float half = (s.jhi[j] - s.jlo[j]) * 0.5f;
    s.W.joints[s.jj[j]].target = mid + v * half;
  }
  s.filtInit = true;
}

// Stage-II reward shaping (round 2 fine-tune), set via env vars.
// Defaults reproduce the round-1 reward exactly.
static float ACT_W = 0.001f;    // RL_ACT_W: action-rate penalty
static float VEL_W = 0.0f;      // RL_VEL_W: joint-velocity penalty (upright)
static float STANCE_W = 0.0f;   // RL_STANCE_W: natural-stance bonus (upright)
static float PROP_W = 0.0f;     // RL_PROP_W: proportional natural-stand
                                // penalties (round 5) — no saturation, so the
                                // gradient never vanishes at wide stances.
static float NAT_W = 0.0f;      // RL_NAT_W: natural upright stand (round 4):
                                // feet together under the COM, legs straight,
                                // arms down — centered bonus/penalty while up.
static float PROG_W = 0.6f;     // RL_PROG_W: walk progress reward weight
                                // (paid on actual +tangent COM displacement
                                // while upright, capped at 1.2 px/step).

// Walk task step (RL_TASK=walk). Differences from the get-up task:
//  - progress = actual COM displacement along +gTan during the step,
//    paid ONLY while upright (|tilt| < 0.5 and COM height > 55) and
//    capped at 1.2 px/step (~72 px/s) so diving/sliding cannot farm
//    it; backward or falling motion earns nothing.
//  - the get-up upright bonuses are kept at the same scale.
//  - NO held-stand success termination; episodes run to a 20 s
//    timeout. Falling (|tilt| > 1.0 or COM height < 30, either
//    sustained 0.5 s) ends the episode at -10.
static float stepWalk(WS& s, const float* a, bool& done) {
  float dAct = 0;
  for (int j = 0; j < NJ; j++) dAct += fabsf(phys::clampf(a[j], -1, 1) - s.prevA[j]);
  Vec c0 = com(s);
  applyAction(s, a);
  for (int j = 0; j < NJ; j++) s.prevA[j] = phys::clampf(a[j], -1, 1);
  for (int i = 0; i < SUB; i++) s.W.step(DT);
  s.epT += 1.0f / 60.0f;
  done = false;
  float th = tilt(s);
  float h = comH(s);
  s.prevH = h;
  bool upright = fabsf(th) < 0.5f && h > 55.0f;
  float rew = 0;
  if (upright) {
    float dTan = phys::dot(com(s) - c0, s.gTan);
    if (dTan > 0) rew += PROG_W * fminf(dTan, 1.2f) / 1.2f;
  }
  if (fabsf(th) < 0.35f && h > 55.0f) rew += 0.2f;
  if (fabsf(th) < 0.2f && h > 55.0f) {
    s.heldT += 1.0f / 60.0f;
    rew += 0.3f;
  } else s.heldT = 0;
  rew -= ACT_W * dAct;
  if (fabsf(th) > 1.0f) s.fallT += 1.0f / 60.0f; else s.fallT = 0;
  if (h < 30.0f) s.lowT += 1.0f / 60.0f; else s.lowT = 0;
  if (s.fallT >= 0.5f || s.lowT >= 0.5f) { rew -= 10.0f; done = true; }
  if (!isfinite(th) || !isfinite(h)) { rew -= 10.0f; done = true; }
  if (maxPivotErr(s) > 80.0f) { rew -= 10.0f; done = true; }
  if (s.epT > 20.0f) done = true;
  return rew;
}

static float stepTrain(WS& s, const float* a, bool& done) {
  if (TASK_WALK) return stepWalk(s, a, done);
  float dAct = 0;
  for (int j = 0; j < NJ; j++) dAct += fabsf(phys::clampf(a[j], -1, 1) - s.prevA[j]);
  applyAction(s, a);
  for (int j = 0; j < NJ; j++) s.prevA[j] = phys::clampf(a[j], -1, 1);
  for (int i = 0; i < SUB; i++) s.W.step(DT);
  s.epT += 1.0f / 60.0f;
  done = false;
  float th = tilt(s);
  float h = comH(s);
  bool fl[NP], lean;
  contactFlags(s, fl, lean);
  float rew = 0;
  float dh = h - s.prevH;
  s.prevH = h;
  rew += dh * 0.04f;
  if (fabsf(th) < 0.35f && h > 55.0f) rew += 0.2f;
  if (fabsf(th) < 0.2f && h > 55.0f) {
    s.heldT += 1.0f / 60.0f;
    rew += 0.3f;
  } else s.heldT = 0;
  if (s.heldT >= 3.0f) { rew += 50.0f; done = true; }
  if (lean && fabsf(th) < 1.0f) rew -= 0.03f;
  if (fabsf(s.W.bodies[s.bp[P_TORSO]].w) > 6.0f) rew -= 0.02f;
  rew -= ACT_W * dAct;
  // Stage II: while upright, discourage joint jitter and reward a
  // natural stance (feet under the hips, arms hanging down).
  if (VEL_W > 0 && fabsf(th) < 0.35f && h > 55.0f) {
    float sv = 0;
    for (int j = 0; j < NJ; j++) sv += fabsf(relW(s, j));
    rew -= VEL_W * sv;
  }
  if (STANCE_W > 0 && fabsf(th) < 0.2f && h > 55.0f) {
    float tt = phys::dot(s.W.bodies[s.bp[P_TORSO]].p, s.gTan);
    float fl = phys::dot(s.W.bodies[s.bp[P_FOOTL]].p, s.gTan);
    float fr = phys::dot(s.W.bodies[s.bp[P_FOOTR]].p, s.gTan);
    float err = fabsf(fl - (tt - 8)) + fabsf(fr - (tt + 8));
    err += 25.0f * (fabsf(rel(s, J_SHL)) + fabsf(rel(s, J_SHR))
                  + fabsf(rel(s, J_ELL) + 0.15f) + fabsf(rel(s, J_ELR) + 0.15f));
    rew += STANCE_W * phys::clampf(1.0f - err / 60.0f, 0.0f, 1.0f);
  }
  if (NAT_W > 0 && fabsf(th) < 0.3f && h > 55.0f) {
    float ct = phys::dot(com(s), s.gTan);
    float fl = phys::dot(s.W.bodies[s.bp[P_FOOTL]].p, s.gTan);
    float fr = phys::dot(s.W.bodies[s.bp[P_FOOTR]].p, s.gTan);
    float err = fabsf(fl - ct) + fabsf(fr - ct);
    err += 30.0f * (fabsf(rel(s, J_HIPL)) + fabsf(rel(s, J_HIPR))
                  + fabsf(rel(s, J_KNEEL)) + fabsf(rel(s, J_KNEER)));
    err += 25.0f * (fabsf(rel(s, J_SHL)) + fabsf(rel(s, J_SHR))
                  + fabsf(rel(s, J_ELL) + 0.15f) + fabsf(rel(s, J_ELR) + 0.15f));
    float q = phys::clampf(1.0f - err / 55.0f, 0.0f, 1.0f);
    rew += NAT_W * (q - 0.5f);
  }
  if (PROP_W > 0 && fabsf(th) < 0.3f && h > 55.0f) {
    float ct = phys::dot(com(s), s.gTan);
    float fl = phys::dot(s.W.bodies[s.bp[P_FOOTL]].p, s.gTan);
    float fr = phys::dot(s.W.bodies[s.bp[P_FOOTR]].p, s.gTan);
    float pen = 0.004f * (fabsf(fl - ct) + fabsf(fr - ct));
    pen += 0.05f * (fabsf(rel(s, J_HIPL)) + fabsf(rel(s, J_HIPR))
                  + fabsf(rel(s, J_KNEEL)) + fabsf(rel(s, J_KNEER)));
    pen += 0.05f * (fabsf(rel(s, J_SHL)) + fabsf(rel(s, J_SHR))
                  + fabsf(rel(s, J_ELL) + 0.15f) + fabsf(rel(s, J_ELR) + 0.15f));
    rew -= PROP_W * pen;
  }
  rew -= 0.01f;
  if (!isfinite(th) || !isfinite(h)) { rew -= 10.0f; done = true; }
  if (maxPivotErr(s) > 80.0f) { rew -= 10.0f; done = true; }
  if (s.epT > 12.0f) done = true;
  return rew;
}

// ---------------- eval mode (GA-scenario replay on world 0) ----------------
static void evalBegin(WS& s, int scen) {
  resetWorld(s, 1, 12345);           // standing, gravity down
  s.eval = true;
  s.evalScen = scen;
  s.evalT = 0;
  s.pokeDir = 1;
  s.pokesDone = 0;
  s.leanFrames = 0;
  s.downT = 0;
  s.nextLog = 1.0f;
  s.log.clear();
}
static float stepEval(WS& s, const float* a, bool& done) {
  applyAction(s, a);
  for (int j = 0; j < NJ; j++) s.prevA[j] = phys::clampf(a[j], -1, 1);
  // gravity schedule
  if (s.evalScen == 0) {
    setGrav(s, Vec(0, 1));
  } else {
    float target = (s.evalScen == 1) ? (float)M_PI / 2 : (float)M_PI;
    float f = phys::clampf((s.evalT - 2.0f) / 2.0f, 0.0f, 1.0f);
    float al = target * f;
    setGrav(s, Vec(-sinf(al), cosf(al)));
  }
  for (int i = 0; i < SUB; i++) s.W.step(DT);
  s.evalT += 1.0f / 60.0f;
  // pokes (DOWN): t = 3 s and 19 s, direction flips each time
  if (s.evalScen == 0) {
    float pt = (s.pokesDone == 0) ? 3.0f : 19.0f;
    if (s.pokesDone < 2 && s.evalT >= pt) {
      s.pokeDir = -s.pokeDir;
      phys::Body& tb = s.W.bodies[s.bp[P_TORSO]];
      Vec r = tb.localToWorld(Vec(0, -24)) - tb.p;
      tb.applyImpulse(s.gTan * (6000.0f * s.pokeDir) + s.gUp * 500.0f, r);
      char buf[64];
      snprintf(buf, sizeof(buf), "[v10] poke dir=%d\n", s.pokeDir);
      s.log += buf;
      s.pokesDone++;
    }
  }
  bool fl[NP], lean;
  contactFlags(s, fl, lean);
  if (lean) s.leanFrames++;
  float th = tilt(s);
  if (fabsf(th) > 1.25f) s.downT += 1.0f / 60.0f; else s.downT = 0;
  if (s.downT > 25.0f) {
    s.log += "[v10] respawn (safety)\n";
    Vec down = s.gDown;
    buildBody(s, down * GRAV);
    setGrav(s, down);
    dropToFloor(s);
    s.downT = 0;
  }
  if (s.evalT >= s.nextLog) {
    s.nextLog += 1.0f;
    char buf[256];
    snprintf(buf, sizeof(buf),
             "[v10] tilt %.3f w %.2f mode 0 hip %.2f knee %.2f tau 0 perr %.0f grav %.0f,%.0f lean %d\n",
             th, s.W.bodies[s.bp[P_TORSO]].w, rel(s, J_HIPL), rel(s, J_KNEEL),
             maxPivotErr(s), s.gDown.x * GRAV, s.gDown.y * GRAV, s.leanFrames);
    s.log += buf;
    s.leanFrames = 0;
  }
  done = s.evalT >= 57.6f;
  return 0.0f;
}

// ---------------- teacher: firmware staged controller ----------------
// Faithful port of src/v10_main.cpp's standControl / getupControl /
// legIK / enterGetup, driven at the env's 60 Hz control rate.
// Parameters come from GA_* env vars exactly like the firmware's P()
// (defaults = hand-tuned values); the demo driver sets them from
// tools/ga_best.json (GA round-2 champion).
//
// Two honesty switches, because the student policy has neither:
//   TEACHER_ROOT=1  apply the firmware's external root torque
//                   (roll assist + rise PD) to the torso. DEFAULT 0:
//                   demos must not secretly rely on it.
//   TEACHER_STIFF=1 let the teacher switch joint stiffnesses
//                   (stiffGetupA/B) as the firmware does. Default 1.
// The firmware's un-wedge hop at enterGetup is an external impulse
// the student cannot reproduce either, so it is NOT ported: cornered
// or inverted starts simply fail and are filtered out downstream.
static bool TEACHER_ROOT = false;
static bool TEACHER_STIFF = true;
// TEACHER_ENTER=1: for fallen begins, enter the get-up immediately
// instead of waiting for the fall trigger. The trigger is a fall
// DETECTOR for a device that starts standing; demo episodes that
// start fallen already know. The controller itself is unchanged --
// this only skips the 500 ms of standControl that pole-vaults
// side-lying resets into the headstand trap before the trigger fires.
static bool TEACHER_ENTER = false;
// TEACHER_HOP=1: also port the firmware's un-wedge hop (external
// impulse at get-up entry). DIAGNOSTIC ONLY -- the student cannot
// reproduce it, so demos must never be collected with this on.
static bool TEACHER_HOP = false;

struct TParams {
  float rollK, rollD, rollCap, riseK1, riseK2, riseD, riseCap1, riseCap2;
  float dTuck, dPush, dKneel, stepDur;
  float stiffAHip, stiffAKnee, stiffBHip, stiffBKnee;
  float tuckHip, tuckKnee, kneelHip, plantOffL, plantOffR;
  float catchTilt, catchW, dizzyW;
};
static float envF(const char* name, float dflt) {
  const char* e = getenv(name);
  return e ? (float)atof(e) : dflt;
}
static const TParams& TP() {
  static TParams p = {
    envF("GA_ROLLK", 250000), envF("GA_ROLLD", 120000), envF("GA_ROLLCAP", 400000),
    envF("GA_RISEK1", 250000), envF("GA_RISEK2", 700000), envF("GA_RISED", 220000),
    envF("GA_RISECAP1", 400000), envF("GA_RISECAP2", 550000),
    envF("GA_DTUCK", 0.9f), envF("GA_DPUSH", 0.9f), envF("GA_DKNEEL", 0.8f), envF("GA_STEPDUR", 0.4f),
    envF("GA_SAHIP", 6000000), envF("GA_SAKNEE", 2000000), envF("GA_SBHIP", 4000000), envF("GA_SBKNEE", 3500000),
    envF("GA_TUCKHIP", -1.9f), envF("GA_TUCKKNEE", 2.0f), envF("GA_KNEELHIP", -1.55f),
    envF("GA_PLANTOFFL", -4), envF("GA_PLANTOFFR", 12),
    envF("GA_CATCHTILT", 0.32f), envF("GA_CATCHW", 3.0f), envF("GA_DIZZYW", 6.0f),
  };
  return p;
}

static void tSetStiff(WS& s, int j, float k, float d) {
  if (!TEACHER_STIFF) return;
  s.W.joints[s.jj[j]].stiff = k;
  s.W.joints[s.jj[j]].damp = d;
}
static void tStiffStand(WS& s) {
  tSetStiff(s, J_HIPL, 900000, 30000); tSetStiff(s, J_HIPR, 900000, 30000);
  tSetStiff(s, J_KNEEL, 900000, 30000); tSetStiff(s, J_KNEER, 900000, 30000);
  tSetStiff(s, J_ANKL, 700000, 24000); tSetStiff(s, J_ANKR, 700000, 24000);
  tSetStiff(s, J_SHL, 90000, 4500); tSetStiff(s, J_SHR, 90000, 4500);
  tSetStiff(s, J_ELL, 70000, 3500); tSetStiff(s, J_ELR, 70000, 3500);
}
static void tStiffGetupA(WS& s) {
  const TParams& p = TP();
  tSetStiff(s, J_HIPL, p.stiffAHip, p.stiffAHip * 0.015f); tSetStiff(s, J_HIPR, p.stiffAHip, p.stiffAHip * 0.015f);
  tSetStiff(s, J_KNEEL, p.stiffAKnee, p.stiffAKnee * 0.03f); tSetStiff(s, J_KNEER, p.stiffAKnee, p.stiffAKnee * 0.03f);
  tSetStiff(s, J_ANKL, 1500000, 24000); tSetStiff(s, J_ANKR, 1500000, 24000);
  tSetStiff(s, J_SHL, 400000, 4500); tSetStiff(s, J_SHR, 400000, 4500);
  tSetStiff(s, J_ELL, 300000, 3500); tSetStiff(s, J_ELR, 300000, 3500);
}
static void tStiffGetupB(WS& s) {
  const TParams& p = TP();
  tSetStiff(s, J_HIPL, p.stiffBHip, p.stiffBHip * 0.03f); tSetStiff(s, J_HIPR, p.stiffBHip, p.stiffBHip * 0.03f);
  tSetStiff(s, J_KNEEL, p.stiffBKnee, p.stiffBKnee * 0.0286f); tSetStiff(s, J_KNEER, p.stiffBKnee, p.stiffBKnee * 0.0286f);
  tSetStiff(s, J_ANKL, 2500000, 80000); tSetStiff(s, J_ANKR, 2500000, 80000);
}

// pose order = joint enum order (firmware GU_JMAP is the identity)
static const float GU_FLAT[11] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
static const float GU_TUCK[11] = {0.3f, 0.3f, 0.3f, -0.3f, -0.3f, -1.9f, -1.9f, 2.0f, 2.0f, 0.4f, 0.4f};
static const float GU_PUSH[11] = {0.3f, 1.6f, 1.6f, -0.15f, -0.15f, -1.9f, -1.9f, 2.0f, 2.0f, 0.4f, 0.4f};
static const float GU_KNEEL[11] = {0.2f, 0.4f, 0.4f, -0.3f, -0.3f, -1.55f, -1.55f, 2.0f, 2.0f, 0.5f, 0.5f};

static Vec tFloorPoint(const WS& s, Vec from) {
  return from + s.gDown * (floorS(s) - phys::dot(from, s.gDown));
}

static void tStandControl(WS& s) {
  float th = tilt(s);
  Vec c = com(s);
  float comT = phys::dot(c, s.gTan);
  Vec fm = (s.W.bodies[s.bp[P_FOOTL]].p + s.W.bodies[s.bp[P_FOOTR]].p) * 0.5f;
  float supT = phys::dot(fm, s.gTan);
  float e = comT - supT;
  float lean = phys::clampf(-0.005f * e, -0.22f, 0.22f);
  float hip = phys::clampf((lean - th) * 0.6f, -0.35f, 0.35f);
  s.tTgt[J_HIPL] = hip;
  s.tTgt[J_HIPR] = hip;
  s.tTgt[J_KNEEL] = 0.02f;
  s.tTgt[J_KNEER] = 0.02f;
  s.tTgt[J_NECK] = -th * 0.5f;
  s.tTgt[J_ELL] = 0.15f;
  s.tTgt[J_ELR] = 0.15f;
  float aT = s.W.bodies[s.bp[P_TORSO]].a;
  float footWorld = atan2f(s.gTan.y, s.gTan.x);
  s.tTgt[J_ANKL] = phys::wrapA(footWorld - (aT + rel(s, J_HIPL) + rel(s, J_KNEEL)));
  s.tTgt[J_ANKR] = phys::wrapA(footWorld - (aT + rel(s, J_HIPR) + rel(s, J_KNEER)));
}

static void tLegIK(WS& s, int side, float tx, float ty) {  // side 0=L, 1=R
  const phys::Body& torso = s.W.bodies[s.bp[P_TORSO]];
  float T = phys::wrapA(torso.a);
  Vec hp = torso.localToWorld(Vec(side == 0 ? -8 : 8, 27));
  float vx = tx - hp.x, vy = ty - hp.y;
  float c = cosf(T), sn = sinf(T);
  float px = vx * c + vy * sn, py = -vx * sn + vy * c;
  float d = phys::clampf(hypotf(px, py), 12.0f, 54.0f);
  float phi = atan2f(-px, py);
  float alpha = acosf(phys::clampf(d / 54.0f, -1.0f, 1.0f));
  float hip = phi - alpha, knee = 2 * alpha;
  s.tTgt[side == 0 ? J_HIPL : J_HIPR] = hip;
  s.tTgt[side == 0 ? J_KNEEL : J_KNEER] = knee;
  float footWorld = atan2f(s.gTan.y, s.gTan.x);
  s.tTgt[side == 0 ? J_ANKL : J_ANKR] = phys::wrapA(footWorld - (T + hip + knee));
}

static void tEnterGetup(WS& s) {
  s.tMode = 1;
  s.tModeT = 0;
  s.tPlanted = false;
  s.tSlideStart = s.tNow;
  s.tRootTau = 0;
  tStiffGetupA(s);
  if (TEACHER_HOP) {  // firmware's un-wedge hop, verbatim
    Vec c = com(s);
    float comT = phys::dot(c, s.gTan);
    float lo = 8, hi = (fabsf(s.gDown.y) > fabsf(s.gDown.x)) ? WW - 8 : WH - 8;
    float at = fabsf(tilt(s));
    bool cornered = (comT - lo < 55 || hi - comT < 55);
    if (cornered || at > 2.4f) {
      phys::Body& tb = s.W.bodies[s.bp[P_TORSO]];
      float dirC = (comT - lo < hi - comT) ? 1.0f : -1.0f;
      Vec r = tb.localToWorld(Vec(0, -24)) - tb.p;
      tb.applyImpulse(s.gUp * (tb.m * 150.0f) + s.gTan * (dirC * tb.m * 100.0f), r);
    }
  }
}

static void tGetupControl(WS& s, float t) {
  const TParams& P = TP();
  if (t < 0.7f) {  // phase 0: flatten and settle first
    for (int i = 0; i < NJ; i++) s.tTgt[i] = 0;
    s.tRootTau = 0;
    float th0 = tilt(s);
    if (fabsf(th0) < 0.55f) {  // recovered on its own (hysteresis)
      s.tMode = 0;
      tStiffStand(s);
      s.tAbortCool = 0;
      return;
    }
    if (fabsf(s.W.bodies[s.bp[P_TORSO]].w) > 1.0f &&
        s.tNow - s.tSlideStart < 3.0f)
      s.tModeT = 0;  // slide the phase clock while still swinging
    return;
  }
  t -= 0.7f;
  float th = tilt(s);
  float w = s.W.bodies[s.bp[P_TORSO]].w;
  s.tRootTau = 0;
  if (fabsf(w) > P.dizzyW) {  // dizzy guard
    for (int i = 0; i < NJ; i++) s.tTgt[i] = 0;
    return;
  }
  const float b1 = P.dTuck, b2 = b1 + P.dPush, b3 = b2 + P.dKneel;
  if (t < b3) {
    const float* p0 = GU_FLAT;
    const float* p1 = GU_TUCK;
    float t0 = 0, t1 = b1;
    if (t >= b1 && t < b2) { p0 = GU_TUCK; p1 = GU_PUSH; t0 = b1; t1 = b2; }
    if (t >= b2) { p0 = GU_PUSH; p1 = GU_KNEEL; t0 = b2; t1 = b3; }
    float k = (t - t0) / (t1 - t0);
    for (int i = 0; i < NJ; i++) {
      if (i >= 5 && i <= 8) continue;  // hips/knees: GA keyframes below
      s.tTgt[i] = p0[i] + (p1[i] - p0[i]) * k;
    }
    float hipT, kneeT = P.tuckKnee;
    if (t < b1) { float kk = t / b1; hipT = P.tuckHip * kk; kneeT = P.tuckKnee * kk; }
    else if (t < b2) { hipT = P.tuckHip; }
    else { float kk = (t - b2) / (b3 - b2); hipT = P.tuckHip + (P.kneelHip - P.tuckHip) * kk; }
    s.tTgt[J_HIPL] = s.tTgt[J_HIPR] = hipT;
    s.tTgt[J_KNEEL] = s.tTgt[J_KNEER] = kneeT;
    if (t >= b1) {
      float tau = -(P.rollK * th + P.rollD * w);
      s.tRootTau = phys::clampf(tau, -P.rollCap, P.rollCap);
    }
    return;
  }
  if (!s.tPlanted) {
    Vec base = tFloorPoint(s, com(s)) - s.gDown * 6.0f;  // ankle rest line
    s.tTargetP[0] = base + s.gTan * P.plantOffL;
    s.tTargetP[1] = base + s.gTan * P.plantOffR;
    for (int side = 0; side < 2; side++) {
      Vec fp = s.W.bodies[s.bp[side == 0 ? P_FOOTL : P_FOOTR]].p;
      float u = phys::dot(fp - base, s.gTan);
      s.tPlantP[side] = base + s.gTan * u;  // foot's spot ON the floor line
    }
    s.tFromSet[0] = s.tFromSet[1] = false;
    s.tPlanted = true;
    tStiffGetupB(s);
  }
  if (fabsf(th) < P.catchTilt && fabsf(w) < P.catchW && t > b3 &&
      maxPivotErr(s) < 12.0f) {  // caught (assembled)
    s.tMode = 0;
    tStiffStand(s);
    s.tFails = 0;
    return;
  }
  for (int side = 0; side < 2; side++) {
    float s0 = b3 + side * P.stepDur, s1 = s0 + P.stepDur;
    if (t < s0) {
      tLegIK(s, side, s.tPlantP[side].x, s.tPlantP[side].y);
    } else if (t < s1) {
      if (!s.tFromSet[side]) {
        s.tFromP[side] = s.W.bodies[s.bp[side == 0 ? P_FOOTL : P_FOOTR]].p;
        s.tFromSet[side] = true;
      }
      float p = (t - s0) / (s1 - s0);
      float sm = p * p * (3 - 2 * p);
      Vec pt = s.tFromP[side] + (s.tTargetP[side] - s.tFromP[side]) * sm
               + s.gUp * (14.0f * sinf((float)M_PI * p));
      tLegIK(s, side, pt.x, pt.y);
    } else {
      tLegIK(s, side, s.tTargetP[side].x, s.tTargetP[side].y);
    }
  }
  if (th < -0.35f) {
    s.tTgt[J_SHL] = 1.2f; s.tTgt[J_SHR] = 0.4f;
    s.tTgt[J_ELL] = -0.1f; s.tTgt[J_ELR] = -0.3f;
    s.tTgt[J_NECK] = 0.2f;
  } else {
    s.tTgt[J_SHL] = 0.1f; s.tTgt[J_SHR] = 0.1f;
    s.tTgt[J_ELL] = 0.15f; s.tTgt[J_ELR] = 0.15f;
    s.tTgt[J_NECK] = -th * 0.5f;
  }
  bool late = t > b3 + 2 * P.stepDur;
  float K = late ? P.riseK2 : P.riseK1;
  float cap = late ? P.riseCap2 : P.riseCap1;
  float tau = -(K * th + P.riseD * w);
  s.tRootTau = phys::clampf(tau, -cap, cap);
}

// One 60 Hz teacher step: control, write targets, physics. Fills
// actOut with the commanded targets mapped through applyAction's
// [-1,1] mapping (clamped, as the student's commands would be) and
// returns the flags byte.
static uint8_t teacherStep(WS& s, float* actOut) {
  const float dt = 1.0f / 60.0f;
  s.tNow += dt;
  s.tAbortCool += dt;
  s.tRespawned = false;
  if (s.tMode == 0) {
    tStandControl(s);
    float th = fabsf(tilt(s));
    float w = fabsf(s.W.bodies[s.bp[P_TORSO]].w);
    if (th > 0.85f && w < 1.2f) {
      s.tDownT += dt;
      if (s.tDownT > 0.5f && s.tAbortCool > 2.5f) {
        tEnterGetup(s);
        s.tDownT = 0;
      }
    } else s.tDownT = 0;
  } else {
    s.tModeT += dt;
    tGetupControl(s, s.tModeT);
    if (s.tMode == 1 && s.tModeT > 10.0f) {  // failed attempt
      s.tFails++;
      if (s.tFails >= 2) {  // firmware: respawn
        Vec down = s.gDown;
        buildBody(s, down * GRAV);
        setGrav(s, down);
        dropToFloor(s);
        s.tMode = 0;
        s.tFails = 0;
        s.tRespawned = true;
        tStiffStand(s);
        tStandControl(s);
      } else {
        tEnterGetup(s);
      }
    }
  }
  for (int j = 0; j < NJ; j++) {
    s.W.joints[s.jj[j]].target = s.tTgt[j];
    float mid = (s.jlo[j] + s.jhi[j]) * 0.5f;
    float half = (s.jhi[j] - s.jlo[j]) * 0.5f;
    actOut[j] = phys::clampf((s.tTgt[j] - mid) / half, -1.0f, 1.0f);
    s.prevA[j] = actOut[j];
  }
  for (int i = 0; i < SUB; i++) {
    if (TEACHER_ROOT && s.tMode == 1 && s.tRootTau != 0)
      s.W.bodies[s.bp[P_TORSO]].tq += s.tRootTau;
    s.W.step(DT);
  }
  uint8_t flags = 0;
  if (s.tMode == 0 && fabsf(tilt(s)) < 0.2f && comH(s) > 55.0f) flags |= 1;
  if (s.tMode == 1) flags |= 2;
  if (s.tRespawned) flags |= 4;
  return flags;
}

static void teacherBegin(WS& s, int mode, uint32_t seed) {
  resetWorld(s, mode, seed);
  s.tActive = true;
  s.tMode = 0;
  s.tNow = 0; s.tModeT = 0; s.tDownT = 0;
  s.tAbortCool = 99.0f;
  s.tPlanted = false;
  s.tFails = 0;
  s.tRootTau = 0;
  for (int j = 0; j < NJ; j++) s.tTgt[j] = 0;
  tStiffStand(s);
  if (TEACHER_ENTER && mode != 1 && mode != 3) tEnterGetup(s);
}

// ---------------- protocol ----------------
static bool readFull(void* buf, size_t n) {
  return fread(buf, 1, n, stdin) == n;
}
static void writeFull(const void* buf, size_t n) {
  fwrite(buf, 1, n, stdout);
  fflush(stdout);
}

int main(int argc, char** argv) {
  if (const char* e = getenv("RL_FILTER_ALPHA")) FILTER_ALPHA = (float)atof(e);
  if (const char* e = getenv("RL_ACT_W")) ACT_W = (float)atof(e);
  if (const char* e = getenv("RL_VEL_W")) VEL_W = (float)atof(e);
  if (const char* e = getenv("RL_STANCE_W")) STANCE_W = (float)atof(e);
  if (const char* e = getenv("RL_NAT_W")) NAT_W = (float)atof(e);
  if (const char* e = getenv("RL_PROP_W")) PROP_W = (float)atof(e);
  if (const char* e = getenv("RL_PROG_W")) PROG_W = (float)atof(e);
  if (const char* e = getenv("RL_TASK")) TASK_WALK = strcmp(e, "walk") == 0;
  if (const char* e = getenv("TEACHER_ROOT")) TEACHER_ROOT = atoi(e) != 0;
  if (const char* e = getenv("TEACHER_STIFF")) TEACHER_STIFF = atoi(e) != 0;
  if (const char* e = getenv("TEACHER_ENTER")) TEACHER_ENTER = atoi(e) != 0;
  if (const char* e = getenv("TEACHER_HOP")) TEACHER_HOP = atoi(e) != 0;
  int NW = argc > 1 ? atoi(argv[1]) : 32;
  std::vector<WS> ws(NW);
  for (int i = 0; i < NW; i++) resetWorld(ws[i], 0, 1000 + i);
  std::vector<float> actions(NW * NJ), obs(NW * OBS), rew(NW);
  std::vector<uint8_t> done(NW);
  bool evalActive = false;
  while (true) {
    uint8_t cmd;
    if (!readFull(&cmd, 1)) return 0;
    if (cmd == 9) return 0;
    if (cmd == 1) {
      if (!readFull(actions.data(), actions.size() * 4)) return 0;
      if (evalActive) {
        bool d;
        rew[0] = stepEval(ws[0], actions.data(), d);
        done[0] = d;
        fillObs(ws[0], obs.data());
        for (int i = 1; i < NW; i++) { rew[i] = 0; done[i] = 1; }
      } else {
        for (int i = 0; i < NW; i++) {
          bool d;
          rew[i] = stepTrain(ws[i], &actions[i * NJ], d);
          done[i] = d;
          fillObs(ws[i], &obs[i * OBS]);
        }
      }
      writeFull(obs.data(), obs.size() * 4);
      writeFull(rew.data(), rew.size() * 4);
      writeFull(done.data(), done.size());
    } else if (cmd == 2) {
      int32_t v[3];
      if (!readFull(v, 12)) return 0;
      evalActive = false;
      ws[v[0]].tActive = false;
      resetWorld(ws[v[0]], v[1], (uint32_t)v[2]);
      float o[OBS];
      fillObs(ws[v[0]], o);
      writeFull(o, sizeof(o));
    } else if (cmd == 3) {
      int32_t scen;
      if (!readFull(&scen, 4)) return 0;
      evalActive = true;
      evalBegin(ws[0], scen);
      float o[OBS];
      fillObs(ws[0], o);
      writeFull(o, sizeof(o));
    } else if (cmd == 4) {
      uint32_t len = (uint32_t)ws[0].log.size();
      writeFull(&len, 4);
      writeFull(ws[0].log.data(), len);
      evalActive = false;
    } else if (cmd == 5) {
      std::vector<float> poses(NW * NP * 3);
      for (int i = 0; i < NW; i++)
        for (int p = 0; p < NP; p++) {
          const phys::Body& b = ws[i].W.bodies[ws[i].bp[p]];
          poses[(i * NP + p) * 3 + 0] = b.p.x;
          poses[(i * NP + p) * 3 + 1] = b.p.y;
          poses[(i * NP + p) * 3 + 2] = b.a;
        }
      writeFull(poses.data(), poses.size() * 4);
    } else if (cmd == 6) {
      int32_t v[3];
      if (!readFull(v, 12)) return 0;
      evalActive = false;
      teacherBegin(ws[v[0]], v[1], (uint32_t)v[2]);
      float o[OBS];
      fillObs(ws[v[0]], o);
      writeFull(o, sizeof(o));
    } else if (cmd == 7) {
      std::vector<float> tact(NW * NJ);
      std::vector<uint8_t> tflags(NW);
      for (int i = 0; i < NW; i++) {
        if (ws[i].tActive) {
          tflags[i] = teacherStep(ws[i], &tact[i * NJ]);
        } else {
          tflags[i] = 0;
          for (int j = 0; j < NJ; j++) tact[i * NJ + j] = 0;
        }
        fillObs(ws[i], &obs[i * OBS]);
      }
      writeFull(obs.data(), obs.size() * 4);
      writeFull(tact.data(), tact.size() * 4);
      writeFull(tflags.data(), tflags.size());
    } else if (cmd == 8) {
      // standControl is a pure function of the physics state, so its
      // targets can be evaluated on policy-driven worlds too (this
      // clobbers tTgt, which only teacher-active worlds consume, and
      // teacherStep recomputes it every step anyway). No stepping.
      std::vector<float> tact(NW * NJ);
      std::vector<uint8_t> tmask(NW);
      for (int i = 0; i < NW; i++) {
        tStandControl(ws[i]);
        for (int j = 0; j < NJ; j++) {
          float mid = (ws[i].jlo[j] + ws[i].jhi[j]) * 0.5f;
          float half = (ws[i].jhi[j] - ws[i].jlo[j]) * 0.5f;
          tact[i * NJ + j] = phys::clampf(
              (ws[i].tTgt[j] - mid) / half, -1.0f, 1.0f);
        }
        tmask[i] = (fabsf(tilt(ws[i])) < 0.35f && comH(ws[i]) > 55.0f)
                       ? 1 : 0;
      }
      writeFull(tact.data(), tact.size() * 4);
      writeFull(tmask.data(), tmask.size());
    } else if (cmd == 10) {
      int32_t v[2];
      if (!readFull(v, 8)) return 0;
      WS& s = ws[v[0]];
      phys::Body& tb = s.W.bodies[s.bp[P_TORSO]];
      Vec r = tb.localToWorld(Vec(0, -24)) - tb.p;
      tb.applyImpulse(s.gTan * (6000.0f * (float)v[1]) + s.gUp * 500.0f, r);
    } else if (cmd == 11) {
      int32_t w;
      float imp;
      if (!readFull(&w, 4)) return 0;
      if (!readFull(&imp, 4)) return 0;
      WS& s = ws[w];
      phys::Body& tb = s.W.bodies[s.bp[P_TORSO]];
      Vec r = tb.localToWorld(Vec(0, -24)) - tb.p;
      tb.applyImpulse(s.gTan * imp + s.gUp * (imp / 12.0f), r);
    }
  }
}
