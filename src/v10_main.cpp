// v10: articulated-body firmware (the "zenmori" physics overhaul).
//
// The c20 body as 12 rigid parts (torso, head, arms x4, legs x6) in a
// hand-written physics world (src/phys.h, no physics library), joints
// driven by damped rotary springs toward
// target angles with anatomical rotary limits — the exact model that
// tools/body_sim.py validated on the host (stand: rock solid; get-up:
// solved in trial 2; walk travel: still open). World coordinates are
// the sim's: 270x480, gravity 1500 px/s^2 from the IMU, rendered at
// half scale onto the 135x240 display.
//
// This first build ships: the body + stand/balance controller +
// skeleton rendering + OTA. Get-up and gestures are ported next.
#include <M5Unified.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <esp_heap_caps.h>
#include "phys.h"
#include "ota_net.h"
#include "model_c20_mdl7.h"
#ifdef POLICY_RL8
#include "policy_rl8.h"
#endif

// Voice (FW 100112, MakoTalk): implemented further down, after the
// acting-layer globals (the say path needs gAct for the sleep
// drop). These are no-ops in builds without -DVOICE -- in
// particular the native harness, whose behaviour must not change.
static void voiceSetup();
static void voiceSerialPoll();
static void voiceBoardSay(const char* text);
static bool actIsSleeping();  // defined with the acting globals (false without ACTING)
static volatile bool gSpeaking = false;  // TTS playing; read by the acting head bob

static const float WW = 270.0f, WH = 480.0f;   // world (sim scale)
static const float RS = 0.5f;                  // render scale
static const float GRAV = 1500.0f;
static const float DT = 1.0f / 480.0f;         // stiff springs need 480 Hz

static M5Canvas canvas(&M5.Display);
static phys::World gW;

struct Part {
  int b;              // body index in gW
  float w, h, r;      // box w/h or circle r
  bool circle;
  uint16_t color;
};
struct Joint {
  int j;              // joint index in gW
  float target;
};
using phys::Vec;

static Part gParts[12];
static Joint gJoints[11];
enum { P_TORSO, P_HEAD, P_UARML, P_UARMR, P_FARML, P_FARMR,
       P_THIGHL, P_THIGHR, P_SHINL, P_SHINR, P_FOOTL, P_FOOTR };
enum { J_NECK, J_SHL, J_SHR, J_ELL, J_ELR, J_HIPL, J_HIPR,
       J_KNEEL, J_KNEER, J_ANKL, J_ANKR };
static phys::Body& PB(int part) { return gW.bodies[gParts[part].b]; }
#ifdef ACTING
static bool gActFade = false;  // render() blackout flag (acting layer below)
#endif

static float wrapA(float a) {
  while (a > (float)M_PI) a -= 2 * (float)M_PI;
  while (a < -(float)M_PI) a += 2 * (float)M_PI;
  return a;
}
static float rel(const Joint& j) {
  const phys::Joint& pj = gW.joints[j.j];
  return wrapA(gW.bodies[pj.b].a - gW.bodies[pj.a].a);
}

static void mkJoint(int idx, int a, int b, float ax, float ay,
                    float stiff, float damp, float lo, float hi) {
  int j = gW.addJoint(a, b, Vec(ax, ay), lo, hi, stiff, damp);
  gJoints[idx] = {j, 0.0f};
}

static void buildWorld() {
  gW.init(Vec(0, GRAV), 0.92f, 0.0f);
  // walls as static AABBs; inner faces at 8 (the old segments inset 4
  // with radius 4 presented the same surface).
  gW.setWall(0, Vec(-8, WH / 2), 32, WH + 32);
  gW.setWall(1, Vec(WW + 8, WH / 2), 32, WH + 32);
  gW.setWall(2, Vec(WW / 2, -8), WW + 32, 32);
  gW.setWall(3, Vec(WW / 2, WH + 8), WW + 32, 32);
  const float hx = WW / 2, hy = WH - 68;  // hip spawn (sim: H-68)
  auto box = [&](int idx, float mass, float w, float h, float dx, float dy, uint16_t col) {
    int b = gW.addBody(mass, w, h, Vec(hx + dx, hy + dy));
    gParts[idx] = {b, w, h, 0, false, col};
    return b;
  };
  const uint16_t SKIN = canvas.color565(243, 230, 218);
  const uint16_t SLEEVE = canvas.color565(232, 226, 218);
  const uint16_t VEST = canvas.color565(125, 90, 60);
  const uint16_t PANTS = canvas.color565(58, 70, 100);
  const uint16_t SHOE = canvas.color565(44, 44, 52);
  int torso = box(P_TORSO, 5.0, 30, 54, 0, -27, VEST);
  int headB = gW.addCircle(1.2, 17, Vec(hx, hy - 70));
  gParts[P_HEAD] = {headB, 0, 0, 17, true, SKIN};
  int uarmL = box(P_UARML, 0.4, 9, 26, -19, -35, SLEEVE);
  int uarmR = box(P_UARMR, 0.4, 9, 26, 19, -35, SLEEVE);
  int farmL = box(P_FARML, 0.3, 8, 24, -19, -9, SKIN);
  int farmR = box(P_FARMR, 0.3, 8, 24, 19, -9, SKIN);
  int thighL = box(P_THIGHL, 0.8, 11, 27, -8, 14, PANTS);
  int thighR = box(P_THIGHR, 0.8, 11, 27, 8, 14, PANTS);
  int shinL = box(P_SHINL, 0.6, 10, 26, -8, 41, PANTS);
  int shinR = box(P_SHINR, 0.6, 10, 26, 8, 41, PANTS);
  int footL = box(P_FOOTL, 0.3, 30, 7, -8, 56, SHOE);
  int footR = box(P_FOOTR, 0.3, 30, 7, 8, 56, SHOE);
  auto J = [&](int idx, int a, int b, float dx, float dy,
               float stiff, float damp, float lo, float hi) {
    mkJoint(idx, a, b, hx + dx, hy + dy, stiff, damp, lo, hi);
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

static float bodyComX();
static float gravTilt();
static phys::Vec bodyCom();
static phys::Vec floorPoint(phys::Vec from);
static phys::Vec gGrav = phys::Vec(0, GRAV);
static phys::Vec gDown = phys::Vec(0, 1), gUp = phys::Vec(0, -1), gTan = phys::Vec(1, 0);

// Balance controller, ported from body_sim.py stand_targets().
static void standControl() {
  float th = gravTilt();
  Vec com = bodyCom();
  float comT = com.x * gTan.x + com.y * gTan.y;
  Vec fm = (PB(P_FOOTL).p + PB(P_FOOTR).p) * 0.5f;
  float supT = fm.x * gTan.x + fm.y * gTan.y;
  float e = comT - supT;
  float lean = fmaxf(-0.22f, fminf(0.22f, -0.005f * e));
  float hip = fmaxf(-0.35f, fminf(0.35f, (lean - th) * 0.6f));
  gJoints[J_HIPL].target = hip;
  gJoints[J_HIPR].target = hip;
  gJoints[J_KNEEL].target = 0.02f;
  gJoints[J_KNEER].target = 0.02f;
  gJoints[J_NECK].target = -th * 0.5f;
  gJoints[J_ELL].target = 0.15f;
  gJoints[J_ELR].target = 0.15f;
  float aT = PB(P_TORSO).a;
  float footWorld = atan2f(gTan.y, gTan.x);
  gJoints[J_ANKL].target = wrapA(footWorld - (aT + rel(gJoints[J_HIPL]) + rel(gJoints[J_KNEEL])));
  gJoints[J_ANKR].target = wrapA(footWorld - (aT + rel(gJoints[J_HIPR]) + rel(gJoints[J_KNEER])));
}


// ---------------- get-up (ported from body_sim.py trial 2) ----------------
// Staged: tuck/push keyframes + roll-assist torque -> step each foot
// to a fixed spot under the COM -> rise with IK legs as struts +
// strong root torque -> stand control catches at |tilt| < 0.30.
static int gMode = 0;  // 0 = stand, 1 = get-up
static uint32_t gModeMs = 0, gDownMs = 0;
static float gRootTau = 0;
static Vec gPlantP[2], gTargetP[2], gFromP[2];
static bool gPlanted = false, gFromSet[2] = {false, false};
static int gGetupFails = 0;

// ---- GA-tunable controller parameters (host evolution; on device
// getenv returns NULL and every parameter takes its default).
// Get-up defaults = the hand-tuned seed values; GA_WALK_* defaults
// = the GA walk round-2 champion (walk-fitness v2 = 300.0, baked
// 2026-11-30 for FW 100103). ----
struct Params {
  float rollK, rollD, rollCap, riseK1, riseK2, riseD, riseCap1, riseCap2;
  float dTuck, dPush, dKneel, stepDur;
  float stiffAHip, stiffAKnee, stiffBHip, stiffBKnee;
  float tuckHip, tuckKnee, kneelHip, plantOffL, plantOffR;
  float catchTilt, catchW, dizzyW;
  float walkStepLen, walkKneeSwing, walkSwingDur, walkPlantDur, walkClear;
  float walkShiftTol, walkShiftTimeout, walkLeanK, walkCrouch;
  float walkPush, walkMargin, walkWallMargin, walkHipGain, walkCrouchHip;
  float walkRootK, walkRootD, walkRootCap;
  float walkGate;
};
static float envF(const char* name, float dflt) {
  const char* e = getenv(name);
  return e ? (float)atof(e) : dflt;
}
static const Params& P() {
  static Params p = {
    envF("GA_ROLLK", 250000), envF("GA_ROLLD", 120000), envF("GA_ROLLCAP", 400000),
    envF("GA_RISEK1", 250000), envF("GA_RISEK2", 700000), envF("GA_RISED", 220000),
    envF("GA_RISECAP1", 400000), envF("GA_RISECAP2", 550000),
    envF("GA_DTUCK", 0.9f), envF("GA_DPUSH", 0.9f), envF("GA_DKNEEL", 0.8f), envF("GA_STEPDUR", 0.4f),
    envF("GA_SAHIP", 6000000), envF("GA_SAKNEE", 2000000), envF("GA_SBHIP", 4000000), envF("GA_SBKNEE", 3500000),
    envF("GA_TUCKHIP", -1.9f), envF("GA_TUCKKNEE", 2.0f), envF("GA_KNEELHIP", -1.55f),
    envF("GA_PLANTOFFL", -4), envF("GA_PLANTOFFR", 12),
    envF("GA_CATCHTILT", 0.32f), envF("GA_CATCHW", 3.0f), envF("GA_DIZZYW", 6.0f),
    envF("GA_WALK_STEPLEN", 30), envF("GA_WALK_KNEESW", 0.95f), envF("GA_WALK_SWING", 0.30528291750472375f), envF("GA_WALK_PLANT", 0.15f), envF("GA_WALK_CLEAR", 9.29210473954008f),
    envF("GA_WALK_SHIFTTOL", 12), envF("GA_WALK_SHIFTMO", 1.6f), envF("GA_WALK_LEANK", 0.010672509226378891f), envF("GA_WALK_CROUCH", 0.12f),
    envF("GA_WALK_PUSH", 52.93600235176456f), envF("GA_WALK_MARGIN", 6), envF("GA_WALK_WALL", 25), envF("GA_WALK_HIPGAIN", 0.45191980725524056f),
    envF("GA_WALK_CROUCHHIP", 0), envF("GA_WALK_ROOTK", 1000000), envF("GA_WALK_ROOTD", 160000), envF("GA_WALK_ROOTCAP", 400000),
    envF("GA_WALK_GATE", -2.3954511119726645f),
  };
  return p;
}

static void setStiff(int j, float k, float d) {
  gW.joints[gJoints[j].j].stiff = k;
  gW.joints[gJoints[j].j].damp = d;
}
static void stiffStand() {
  setStiff(J_HIPL, 900000, 30000); setStiff(J_HIPR, 900000, 30000);
  setStiff(J_KNEEL, 900000, 30000); setStiff(J_KNEER, 900000, 30000);
  setStiff(J_ANKL, 700000, 24000); setStiff(J_ANKR, 700000, 24000);
  setStiff(J_SHL, 90000, 4500); setStiff(J_SHR, 90000, 4500);
  setStiff(J_ELL, 70000, 3500); setStiff(J_ELR, 70000, 3500);
}
static void stiffGetupA() {
  setStiff(J_HIPL, P().stiffAHip, P().stiffAHip * 0.015f); setStiff(J_HIPR, P().stiffAHip, P().stiffAHip * 0.015f);
  setStiff(J_KNEEL, P().stiffAKnee, P().stiffAKnee * 0.03f); setStiff(J_KNEER, P().stiffAKnee, P().stiffAKnee * 0.03f);
  setStiff(J_ANKL, 1500000, 24000); setStiff(J_ANKR, 1500000, 24000);
  setStiff(J_SHL, 400000, 4500); setStiff(J_SHR, 400000, 4500);
  setStiff(J_ELL, 300000, 3500); setStiff(J_ELR, 300000, 3500);
}
// Walk stiffness: getup-B class. The stand springs (900k) are
// tuned for a static posture; in dynamic single support every
// trace shows the leg joints lagging/overshooting their targets
// by 0.1-0.3 rad, which is where the pitch divergence starts.
// The get-up's rise phase is the same kind of dynamic balance
// act and it only works at these stiffnesses.
static void stiffWalk() {
  setStiff(J_HIPL, 4000000, 120000); setStiff(J_HIPR, 4000000, 120000);
  setStiff(J_KNEEL, 3500000, 100000); setStiff(J_KNEER, 3500000, 100000);
  setStiff(J_ANKL, 2500000, 80000); setStiff(J_ANKR, 2500000, 80000);
  setStiff(J_SHL, 90000, 4500); setStiff(J_SHR, 90000, 4500);
  setStiff(J_ELL, 70000, 3500); setStiff(J_ELR, 70000, 3500);
}
static void stiffGetupB() {
  setStiff(J_HIPL, P().stiffBHip, P().stiffBHip * 0.03f); setStiff(J_HIPR, P().stiffBHip, P().stiffBHip * 0.03f);
  setStiff(J_KNEEL, P().stiffBKnee, P().stiffBKnee * 0.0286f); setStiff(J_KNEER, P().stiffBKnee, P().stiffBKnee * 0.0286f);
  setStiff(J_ANKL, 2500000, 80000); setStiff(J_ANKR, 2500000, 80000);
}
// pose order: neck, shL, shR, elL, elR, hipL, hipR, kneeL, kneeR, ankL, ankR
static const float GU_FLAT[11] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
static const float GU_TUCK[11] = {0.3f, 0.3f, 0.3f, -0.3f, -0.3f, -1.9f, -1.9f, 2.0f, 2.0f, 0.4f, 0.4f};
static const float GU_PUSH[11] = {0.3f, 1.6f, 1.6f, -0.15f, -0.15f, -1.9f, -1.9f, 2.0f, 2.0f, 0.4f, 0.4f};
static const float GU_KNEEL[11] = {0.2f, 0.4f, 0.4f, -0.3f, -0.3f, -1.55f, -1.55f, 2.0f, 2.0f, 0.5f, 0.5f};
static const int GU_JMAP[11] = {J_NECK, J_SHL, J_SHR, J_ELL, J_ELR, J_HIPL, J_HIPR, J_KNEEL, J_KNEER, J_ANKL, J_ANKR};

static float bodyComX() {
  float m = 0, cx = 0;
  for (auto& p : gParts) {
    float pm = gW.bodies[p.b].m;
    m += pm;
    cx += gW.bodies[p.b].p.x * pm;
  }
  return cx / m;
}

static void legIK(int side, float tx, float ty) {  // side 0=L, 1=R
  phys::Body& torso = PB(P_TORSO);
  float T = wrapA(torso.a);
  Vec hp = torso.localToWorld(Vec(side == 0 ? -8 : 8, 27));
  float vx = tx - hp.x, vy = ty - hp.y;
  float c = cosf(T), sn = sinf(T);
  float px = vx * c + vy * sn, py = -vx * sn + vy * c;
  float d = hypotf(px, py);
  d = fmaxf(12.0f, fminf(54.0f, d));
  float phi = atan2f(-px, py);
  float ac = fmaxf(-1.0f, fminf(1.0f, d / 54.0f));
  float alpha = acosf(ac);
  float hip = phi - alpha, knee = 2 * alpha;
  gJoints[side == 0 ? J_HIPL : J_HIPR].target = hip;
  gJoints[side == 0 ? J_KNEEL : J_KNEER].target = knee;
  float footWorld = atan2f(gTan.y, gTan.x);
  gJoints[side == 0 ? J_ANKL : J_ANKR].target = wrapA(footWorld - (T + hip + knee));
}

// ---- self-collision interpenetration metric (host only) ----
// Samples the managed-pair capsule overlap (phys.h) once per
// frame and reports per-second aggregates in a [selfm] line:
// max depth, mean total depth per sample, mean overlapping-pair
// count, worst pair (body indices). Works on simulated AND posed
// positions, so it measures the ragdoll solver and the acting
// layer's posing clamps with the same ruler. Inert unless
// SELF_METRICS is set; never prints on device.
static bool selfMetOn() { static bool on = getenv("SELF_METRICS") != nullptr; return on; }
static float gSmMax = 0, gSmTotSum = 0;
static int gSmSamples = 0, gSmOvSum = 0, gSmWorstA = -1, gSmWorstB = -1;
static void selfMetricsTick() {
  if (!selfMetOn() || !gW.selfMaskReady) return;
  float mx, mean;
  int wi = -1, wj = -1;
  int ov = gW.selfOverlapStats(mx, mean, &wi, &wj);
  if (mx > gSmMax) { gSmMax = mx; gSmWorstA = wi; gSmWorstB = wj; }
  gSmTotSum += mean * ov;
  gSmOvSum += ov;
  gSmSamples++;
}
static void selfMetricsPrint() {
  if (!selfMetOn()) return;
  if (getenv("SELF_PAIRS")) {
    for (int i = 0; i < gW.nb; i++)
      for (int j = i + 1; j < gW.nb; j++) {
        if (!gW.pairManaged(i, j)) continue;
        float d = gW.pairDepth(i, j);
        if (d > 1.0f) Serial.printf("[selfpair] %d-%d %.1f\n", i, j, d);
      }
  }
  Serial.printf("[selfm] max %.1f tot %.1f pairs %.1f worst %d-%d mode %d\n",
                gSmMax, gSmSamples ? gSmTotSum / gSmSamples : 0.0f,
                gSmSamples ? (float)gSmOvSum / gSmSamples : 0.0f,
                gSmWorstA, gSmWorstB, gMode);
  gSmMax = 0; gSmTotSum = 0; gSmOvSum = 0; gSmSamples = 0;
  gSmWorstA = gSmWorstB = -1;
}

static float maxPivotErr() {
  float mx = 0;
  for (int i = 0; i < gW.nj; i++) {
    phys::Joint& j = gW.joints[i];
    Vec pa = gW.bodies[j.a].localToWorld(j.la);
    Vec pb = gW.bodies[j.b].localToWorld(j.lb);
    float d = hypotf(pb.x - pa.x, pb.y - pa.y);
    if (d > mx) mx = d;
  }
  return mx;
}

static uint32_t gSlideMs = 0;
static uint32_t gAbortMs = 0;  // last phase-0 abort (re-entry cooldown)
static void getupControl(float t, uint32_t now) {
  // Phase 0 (0.7 s): normalize to the flat pose first. The sequence
  // was tuned from a canonical lying pose; falls that end tangled
  // (arm trapped, knee stressed) defeat it, so untangle first.
  // The phase clock only advances once the body is truly down and
  // settled: starting the timed sequence mid-swing (a poke that
  // merely crossed the trigger zone) wrecked the plant geometry.
  if (t < 0.7f) {
    for (int i = 0; i < 11; i++) gJoints[GU_JMAP[i]].target = 0;
    gRootTau = 0;
    float th0 = gravTilt();
    // Hysteresis: abort only on a CLEAR self-recovery (< 0.55), not at
    // the 0.85 entry threshold -- a body wedged at ~0.85 used to flap
    // start/abort dozens of times without ever attempting the rise.
    // The |w| condition matters too: a body flailing THROUGH upright
    // at speed is not recovered (seen in long runs: abort declared
    // at tilt -0.7 a second before it hit the floor again). Device
    // builds only (FIXED_TICK): one of the host baseline's aborts
    // is itself a fast pass-through, so gating the condition on
    // the host would change the regression run.
#ifdef FIXED_TICK
    if (fabsf(th0) < 0.55f && fabsf(PB(P_TORSO).w) < 1.0f) {  // it recovered on its own: stand back up
#else
    if (fabsf(th0) < 0.55f) {  // it recovered on its own: stand back up
#endif
      gMode = 0;
      stiffStand();
      gAbortMs = now;
      Serial.println("[v10] getup abort (recovered)");
      return;
    }
    if (fabsf(PB(P_TORSO).w) > 1.0f && now - gSlideMs < 3000) gModeMs = now;
    return;
  }
  t -= 0.7f;
  float th = gravTilt();
  float w = PB(P_TORSO).w;
  gRootTau = 0;
  // Dizzy guard: a spinning body gets no root torque and a flat
  // pose until it settles -- the rise PD otherwise pumps the spin.
  if (fabsf(w) > P().dizzyW) {
    for (int i = 0; i < 11; i++) gJoints[GU_JMAP[i]].target = 0;
    return;
  }
  const float b1 = P().dTuck, b2 = b1 + P().dPush, b3 = b2 + P().dKneel;
  if (t < b3) {
    const float* p0 = GU_FLAT;
    const float* p1 = GU_TUCK;
    float t0 = 0, t1 = b1;
    if (t >= b1 && t < b2) { p0 = GU_TUCK; p1 = GU_PUSH; t0 = b1; t1 = b2; }
    if (t >= b2) { p0 = GU_PUSH; p1 = GU_KNEEL; t0 = b2; t1 = b3; }
    float k = (t - t0) / (t1 - t0);
    for (int i = 0; i < 11; i++) {
      if (i >= 5 && i <= 8) continue;  // hips/knees: GA keyframes below
      gJoints[GU_JMAP[i]].target = p0[i] + (p1[i] - p0[i]) * k;
    }
    float hipT, kneeT = P().tuckKnee;
    if (t < b1) { float kk = t / b1; hipT = P().tuckHip * kk; kneeT = P().tuckKnee * kk; }
    else if (t < b2) { hipT = P().tuckHip; }
    else { float kk = (t - b2) / (b3 - b2); hipT = P().tuckHip + (P().kneelHip - P().tuckHip) * kk; }
    gJoints[J_HIPL].target = gJoints[J_HIPR].target = hipT;
    gJoints[J_KNEEL].target = gJoints[J_KNEER].target = kneeT;
    if (t >= b1) {
      float tau = -(P().rollK * th + P().rollD * w);
      gRootTau = fmaxf(-P().rollCap, fminf(P().rollCap, tau));
    }
    return;
  }
  if (!gPlanted) {
    Vec base = floorPoint(bodyCom()) - gDown * 6.0f;  // ankle rest line
    gTargetP[0] = base + gTan * P().plantOffL;
    gTargetP[1] = base + gTan * P().plantOffR;
    for (int side = 0; side < 2; side++) {
      Vec fp = PB(side == 0 ? P_FOOTL : P_FOOTR).p;
      float u = (fp.x - base.x) * gTan.x + (fp.y - base.y) * gTan.y;
      gPlantP[side] = base + gTan * u;  // foot's tangent spot, ON the floor line
    }
    gFromSet[0] = gFromSet[1] = false;
    gPlanted = true;
    stiffGetupB();
  }
  if (fabsf(th) < P().catchTilt && fabsf(w) < P().catchW && t > b3 && maxPivotErr() < 12.0f) {  // caught (assembled!)
    gMode = 0;
    stiffStand();
    gGetupFails = 0;
    Serial.println("[v10] getup caught");
    return;
  }
  for (int side = 0; side < 2; side++) {
    float s0 = b3 + side * P().stepDur, s1 = s0 + P().stepDur;
    if (t < s0) {
      legIK(side, gPlantP[side].x, gPlantP[side].y);
    } else if (t < s1) {
      if (!gFromSet[side]) {
        gFromP[side] = PB(side == 0 ? P_FOOTL : P_FOOTR).p;
        gFromSet[side] = true;
      }
      float p = (t - s0) / (s1 - s0);
      float sm = p * p * (3 - 2 * p);
      Vec pt = gFromP[side] + (gTargetP[side] - gFromP[side]) * sm + gUp * (14.0f * sinf((float)M_PI * p));
      legIK(side, pt.x, pt.y);
    } else {
      legIK(side, gTargetP[side].x, gTargetP[side].y);
    }
  }
  if (th < -0.35f) {
    gJoints[J_SHL].target = 1.2f; gJoints[J_SHR].target = 0.4f;
    gJoints[J_ELL].target = -0.1f; gJoints[J_ELR].target = -0.3f;
    gJoints[J_NECK].target = 0.2f;
  } else {
    gJoints[J_SHL].target = 0.1f; gJoints[J_SHR].target = 0.1f;
    gJoints[J_ELL].target = 0.15f; gJoints[J_ELR].target = 0.15f;
    gJoints[J_NECK].target = -th * 0.5f;
  }
  bool late = t > b3 + 2 * P().stepDur;
  float K = late ? P().riseK2 : P().riseK1;
  float cap = late ? P().riseCap2 : P().riseCap1;
  float tau = -(K * th + P().riseD * w);
  gRootTau = fmaxf(-cap, fminf(cap, tau));
}

// Engine stiffening for walk mode (see phys.h): the gait's
// dynamic single-support loads defeat the plain explicit springs,
// so while gMode==2 the world runs a position-level pivot
// projection and (optionally) solver-implicit leg springs. Both
// are switched OFF the moment walk mode is left, and buildWorld's
// init() also resets them, so stand/get-up stepping is untouched.
// Host sweep knobs: PHYS_PROJ=<strength> (default 0.5, 0 = off),
// PHYS_IMPLICIT=1 (implicit leg springs on), PHYS_EXPDAMP=1
// (explicit stiffness kept; leg-joint damping term replaced by
// the bounded exponential form -- see phys.h applyForces),
// PHYS_LOOPSPRING (leg springs solved as velocity constraints
// inside the iteration loop -- see phys.h preStepLoopSprings):
// DEFAULT ON in walk mode since FW 100103 -- the GA-tuned gait
// was evolved with loopSprings and cannot hold its joints without
// it. Set PHYS_LOOPSPRING=0 on host to disable for experiments;
// on device getenv returns NULL, so it is always on there.
static void setWalkEngine(bool on) {
  static const int legJ[6] = {J_HIPL, J_HIPR, J_KNEEL, J_KNEER, J_ANKL, J_ANKR};
  if (on) {
    const char* pe = getenv("PHYS_PROJ");
    float s = pe ? (float)atof(pe) : 0.5f;
    gW.projStrength = s;
    gW.projWalk = s > 0.0f;
    const char* ie = getenv("PHYS_IMPLICIT");
    gW.implicitSprings = ie && ie[0] == '1';
    if (gW.implicitSprings) {
      for (int k = 0; k < 6; k++) gW.joints[gJoints[legJ[k]].j].implicit = true;
    }
    const char* ee = getenv("PHYS_EXPDAMP");
    gW.expDampWalk = ee && ee[0] == '1';
    if (gW.expDampWalk) {
      for (int k = 0; k < 6; k++) gW.joints[gJoints[legJ[k]].j].expDamp = true;
    }
    const char* le = getenv("PHYS_LOOPSPRING");
    gW.loopSprings = !le || le[0] == '1';
    if (gW.loopSprings) {
      for (int k = 0; k < 6; k++) gW.joints[gJoints[legJ[k]].j].loopSpring = true;
    }
  } else {
    gW.projWalk = false;
    gW.implicitSprings = false;
    gW.expDampWalk = false;
    gW.loopSprings = false;
    for (int i = 0; i < gW.nj; i++) gW.joints[i].implicit = false;
    for (int i = 0; i < gW.nj; i++) gW.joints[i].expDamp = false;
    for (int i = 0; i < gW.nj; i++) gW.joints[i].loopSpring = false;
  }
}

static void enterGetup(uint32_t now) {
  setWalkEngine(false);
  gMode = 1;
  gModeMs = now;
  gPlanted = false;
  gSlideMs = now;
  stiffGetupA();
  // Un-wedge hop: corner-piled or inverted rest poses defeat the
  // sequence geometry, so toss the body toward open space first and
  // let it land flat; the phases then run in the clear.
  Vec com = bodyCom();
  float comT = com.x * gTan.x + com.y * gTan.y;
  float lo = 8, hi = (fabsf(gDown.y) > fabsf(gDown.x)) ? WW - 8 : WH - 8;
  float tilt = fabsf(gravTilt());
  bool cornered = (comT - lo < 55 || hi - comT < 55);
#ifdef FIXED_TICK
  if (cornered || tilt > 2.4f || gGetupFails >= 1) {
#else
  if (cornered || tilt > 2.4f) {
#endif
    phys::Body& tb = PB(P_TORSO);
    float dirC = (comT - lo < hi - comT) ? 1.0f : -1.0f;
#ifdef FIXED_TICK
    // Device builds: toss the WHOLE body toward the room centre
    // -- every part gets the same velocity change through its own
    // centre (no spin anywhere), so the assembly translates
    // ballistically and lands in open space. Tossing only the
    // torso (the original hop, and a torso-only version of this)
    // does not relocate a wall pile: the other eleven parts stay
    // friction-anchored to the wall and the body settles back
    // into the same side-lying pose (long-run traces: lean ~63
    // through both get-up attempts, all failed). Retries always
    // toss: a failed attempt means the current spot is hopeless.
    {
      Vec dv = gUp * 210.0f + gTan * (dirC * 250.0f);
      for (auto& part : gParts) {
        phys::Body& b = gW.bodies[part.b];
        b.applyImpulse(dv * b.m, Vec(0, 0));
      }
    }
#else
    Vec r = tb.localToWorld(Vec(0, -24)) - tb.p;
    tb.applyImpulse(gUp * (tb.m * 150.0f) + gTan * (dirC * tb.m * 100.0f), r);
#endif
    Serial.println("[v10] getup hop (un-wedge)");
  }
  Serial.println("[v10] getup start");
}

// ---------------- walk (procedural IK gait, staged controller) -------
// Per-step state machine: SHIFT (lean the COM over the support foot
// while both feet stay planted; proceed only once the COM is over
// the support foot and that foot is in contact) -> SWING (the free
// foot follows a leg-IK trajectory: up by walkStepH, forward by
// walkStepLen along the walk direction, down to the floor line)
// -> PLANT (brief both-feet settle) -> swap support, repeat.
// Direction is along the gravity tangent toward the longer free
// stretch of floor, reversed when the wall ahead gets close -- all
// in the gravity frame, so the same code walks on a side wall.
// The SHIFT phase is the weight-shift whose absence killed every
// body_sim gait (trial 2): a swing foot that still carries weight
// drags and sticks, and a support foot left >35 px behind the COM
// pole-vaults the body over itself.
static bool wmOn() { static bool on = getenv("WALK_METRICS") != nullptr; return on; }
static int gWalkPhase = 0;  // 0 = SHIFT, 1 = SWING, 2 = PLANT
static uint32_t gWalkPhaseMs = 0;
static int gWalkSup = 0;    // support side (0 = L, 1 = R)
static float gWalkDir = 1;  // +1 = along +gTan, -1 = against
static float gWalkFromU = 0, gWalkTgtU = 0;
static uint32_t gWalkAirMs = 0;  // when the swing-side foot last left the floor
static bool gWalkCmdUsed = false;
static uint32_t gWalkStartMs = 0;  // when the current walk bout began
static uint32_t gCalmMs = 0;       // AUTO_WALK: calm-standing since (0 = not calm)

static float tanOf(Vec p) { return p.x * gTan.x + p.y * gTan.y; }
static bool footOnFloor(int side) {
  int fb = gParts[side == 0 ? P_FOOTL : P_FOOTR].b;
  for (int i = 0; i < gW.nc; i++)
    if (gW.contacts[i].body == fb &&
        gW.contacts[i].n.x * gUp.x + gW.contacts[i].n.y * gUp.y > 0.5f)
      return true;
  return false;
}
static void floorExtent(float& lo, float& hi) {
  lo = 8;
  hi = (fabsf(gDown.y) > fabsf(gDown.x)) ? WW - 8 : WH - 8;
}
// Ankle joint world position (the foot body rotates about it; at
// spawn it sits 2 px above the foot center along the body-up axis).
static Vec anklePos(int side) {
  return PB(side == 0 ? P_FOOTL : P_FOOTR).localToWorld(Vec(0, -2));
}
// Height of a point above the floor face, measured along gravity-up.
static float heightAboveFloor(Vec p) {
  Vec f = floorPoint(p);
  return (p.x - f.x) * gUp.x + (p.y - f.y) * gUp.y;
}
// Foot clearance: foot-center height above its flat-on-floor rest
// height (center is 4 px above the face when planted flat).
static float footClearance(int side) {
  return heightAboveFloor(PB(side == 0 ? P_FOOTL : P_FOOTR).p) - 4.0f;
}

// Walk: stand-style joint balance (the proven standControl math)
// referenced to the SUPPORT foot instead of the feet midpoint,
// with the error taken on the CAPTURE POINT (COM + velocity term)
// rather than the raw COM, plus a deliberate push offset that
// holds the capture point slightly past the support foot in the
// walk direction -- the commitment whose absence kept body_sim's
// walker in place. The swing is FOOT-SPACE (round 3): the ankle
// follows a prescribed arc in the gravity frame through legIK.
// (Rounds 1-2 swung in joint space -- hip interpolation + knee
// fold -- but the hip rotation cancelled the knee's lift, leaving
// ~2 px of foot clearance and a dragging foot; see walkControl.)
static Vec bodyComVel() {
  float m = 0;
  Vec c(0, 0);
  for (auto& p : gParts) {
    float pm = gW.bodies[p.b].m;
    m += pm;
    c = c + gW.bodies[p.b].v * pm;
  }
  return c * (1.0f / m);
}
static float captureXi(Vec com, float& hgtOut) {
  Vec fp = floorPoint(com);
  float hgt = (fp.x - com.x) * gDown.x + (fp.y - com.y) * gDown.y;
  hgt = fmaxf(60.0f, fminf(140.0f, hgt));
  hgtOut = hgt;
  return tanOf(com) + tanOf(bodyComVel()) / sqrtf(GRAV / hgt);
}
static void walkBalance(float refT) {
  float th = gravTilt();
  float hgt;
  float e = captureXi(bodyCom(), hgt) - refT;
  float lean = fmaxf(-0.22f, fminf(0.22f, -P().walkLeanK * e));
  float hip = fmaxf(-0.35f, fminf(0.35f, (lean - th) * P().walkHipGain));
  // Optional squat: hip -C / knee +2C drops the hip a few px so
  // the legs work mid-range instead of at full extension (at
  // spawn the feet barely reach the floor; a straight support
  // leg has zero extension reserve to catch with). The flat-
  // ankle formula below compensates the foot angle for free.
  hip -= P().walkCrouchHip;
  gJoints[J_HIPL].target = hip;
  gJoints[J_HIPR].target = hip;
  float kneeT = P().walkCrouchHip > 0.01f ? 2 * P().walkCrouchHip : P().walkCrouch;
  gJoints[J_KNEEL].target = kneeT;
  gJoints[J_KNEER].target = kneeT;
  gJoints[J_NECK].target = -th * 0.5f;
  gJoints[J_SHL].target = 0;
  gJoints[J_SHR].target = 0;
  gJoints[J_ELL].target = 0.15f;
  gJoints[J_ELR].target = 0.15f;
  float aT = PB(P_TORSO).a;
  float footWorld = atan2f(gTan.y, gTan.x);
  gJoints[J_ANKL].target = wrapA(footWorld - (aT + rel(gJoints[J_HIPL]) + rel(gJoints[J_KNEEL])));
  gJoints[J_ANKR].target = wrapA(footWorld - (aT + rel(gJoints[J_HIPR]) + rel(gJoints[J_KNEER])));
}

static bool gEvSwing[2] = {false, false};
static float gEvStanceT[2] = {0, 0};
static uint32_t gEvSwingMs[2] = {0, 0};
// Foot-space swing state (round 3): the swing prescribes the ANKLE
// path in the gravity frame -- tangent u from lift-off to the
// landing spot, height v above the floor face -- and legIK turns
// it into hip/knee targets every frame. gEvFloorF is a fixed point
// ON the floor face captured at swing start (the frame origin).
static float gEvFromU[2] = {0, 0}, gEvFromV[2] = {0, 0}, gEvLandU[2] = {0, 0};
static Vec gEvFloorF[2];
static float gEvFloorU[2] = {0, 0};
static int gEvSwingIdx[2] = {0, 0};
static int gSwingCount = 0;
// Lift-off gate state (round 6): a normal step may only start once
// the capture point has crossed the SUPPORT foot in the walk
// direction -- (xi - fT[support]) * gWalkDir >= -P().walkGate.
// Round 5's trace showed steps starting with xi still behind the
// support foot, so the body pivoted backward over the support
// contact as a rigid body the moment the rear foot lifted. The
// emergency catch step is never gated. A step that stays blocked
// for > 1.2 s is released anyway (deadlock failsafe) and counted.
static uint32_t gGateSince[2] = {0, 0};  // when the current block began (0 = none)
static int gGateEpisodes = 0;            // block episodes begun
static int gGateReleases = 0;            // failsafe releases
static float gGateBlockedT = 0;          // total seconds a due step spent blocked
static int gWmReach = 0;  // swings whose landing spot exceeded legIK reach
static uint32_t gEvLastMs = 0;
static void enterWalk(uint32_t now) {
  gMode = 2;
  gWalkStartMs = now;
  // Host experiment: WALK_STANDSTIFF=1 keeps the stand springs
  // (900k/30k) instead of stiffWalk's getup-B values -- body_sim's
  // surviving _EventWalker ran on Chipmunk at exactly the stand
  // stiffness; the 4M walk stiffness was this port's own guess.
  if (getenv("WALK_STANDSTIFF")) stiffStand(); else stiffWalk();
  setWalkEngine(true);
  gRootTau = 0;
  gWalkPhase = 0;
  gWalkPhaseMs = now;
  gWalkAirMs = 0;
  gEvSwing[0] = gEvSwing[1] = false;
  gEvStanceT[0] = gEvStanceT[1] = 0;
  gGateSince[0] = gGateSince[1] = 0;
  gGateEpisodes = 0;
  gGateReleases = 0;
  gGateBlockedT = 0;
  float comT = tanOf(bodyCom());
  float fL = tanOf(PB(P_FOOTL).p), fR = tanOf(PB(P_FOOTR).p);
  gWalkSup = (fabsf(comT - fL) <= fabsf(comT - fR)) ? 0 : 1;
  float lo, hi;
  floorExtent(lo, hi);
  gWalkDir = (hi - comT >= comT - lo) ? 1.0f : -1.0f;
  Serial.println("[v10] walk start");
}
static void exitWalk() {
  setWalkEngine(false);
  gMode = 0;
  stiffStand();
  gRootTau = 0;
  Serial.println("[v10] walk stop");
}

// Event gait, ported from tools/body_sim.py's _EventWalker (the
// only walker that has ever survived 20 s on this body): no
// explicit SHIFT/PLANT phases. Every frame, balance aims the
// capture point at the support reference (the swinging foot's
// partner, or the feet midpoint in double support); a foot steps
// when it is the one left behind the COM (or has stood 0.55 s),
// swinging in foot space (legIK arc) to the capture-point
// landing spot.
static void walkControl(uint32_t now) {
  Vec com = bodyCom();
  float comT = tanOf(com);
  float fT[2] = {tanOf(PB(P_FOOTL).p), tanOf(PB(P_FOOTR).p)};
  bool fc[2] = {footOnFloor(0), footOnFloor(1)};
  float lo, hi;
  floorExtent(lo, hi);
  // Optional root PD (same device the get-up's roll assist uses):
  // cancels the swing reaction torque directly instead of making
  // the support hip arrest the pitch and shove the COM backward
  // in the process. Default 0 = off.
  {
    float rt = -(P().walkRootK * gravTilt() + P().walkRootD * PB(P_TORSO).w);
    float cap = P().walkRootCap;
    gRootTau = rt > cap ? cap : (rt < -cap ? -cap : rt);
  }
  float dt = gEvLastMs ? (now - gEvLastMs) / 1000.0f : 0.016f;
  if (dt > 0.05f) dt = 0.05f;
  gEvLastMs = now;
  // Reverse when the wall ahead gets close -- but only while
  // the body is slow. Flipping direction mid-runaway made the
  // walker step BACKWARD under a body falling forward at
  // +100 px/s (face-plant at the wall); while fast, keep the
  // old direction and let the capture-point steps brake first.
  float vT = tanOf(bodyComVel());
  if (fabsf(vT) < 30 && fabsf(gravTilt()) < 0.25f) {
    if (gWalkDir > 0 && hi - comT < P().walkWallMargin) gWalkDir = -1;
    if (gWalkDir < 0 && comT - lo < P().walkWallMargin) gWalkDir = 1;
  }

  int swingSide = gEvSwing[0] ? 0 : (gEvSwing[1] ? 1 : -1);
  float supx = swingSide >= 0 ? fT[1 - swingSide] : (fT[0] + fT[1]) * 0.5f;
  walkBalance(supx + gWalkDir * P().walkPush);
  gWalkSup = swingSide >= 0 ? 1 - swingSide : (fabsf(comT - fT[0]) <= fabsf(comT - fT[1]) ? 0 : 1);
  gWalkPhase = swingSide >= 0 ? 1 : 0;

  float hgt;
  float xi = captureXi(com, hgt);
  for (int side = 0; side < 2; side++) {
    int o = 1 - side;
    int hipJ = side == 0 ? J_HIPL : J_HIPR;
    int kneeJ = side == 0 ? J_KNEEL : J_KNEER;
    int ankJ = side == 0 ? J_ANKL : J_ANKR;
    if (!gEvSwing[side]) {  // stance: maybe start a swing
      gEvStanceT[side] += dt;
      if (!gEvSwing[o] && gEvStanceT[o] > 0.06f) {
        bool behind = (comT - fT[side]) * gWalkDir > 4;
        // Emergency catch: the capture point has escaped ahead
        // of BOTH feet -- the rear foot steps NOW, not after its
        // stance timer. Without this, a forward runaway builds
        // +100 px/s between timed steps and passes the point of
        // no return (xi 75 px ahead of the support) in <1 s.
        bool emergency = (fT[o] - fT[side]) * gWalkDir > 0 &&
                         (xi - fT[o]) * gWalkDir > 15;
        bool due = (behind && gEvStanceT[side] > 0.15f) || gEvStanceT[side] > 0.55f;
        // Lift-off gate (round 6): a NORMAL step waits until the
        // capture point has crossed the support foot (the other
        // foot, o) in the walk direction. While blocked, the body
        // stays in double support and walkBalance (feet-midpoint
        // reference + push) keeps driving the shift. The emergency
        // catch step is never gated. A block lasting > 1.2 s is
        // released anyway (deadlock failsafe) and counted.
        float gateVal = (xi - fT[o]) * gWalkDir;
        bool released = false;
        bool blocked = false;
        if (due && !emergency && gateVal < -P().walkGate) {
          if (!gGateSince[side]) { gGateSince[side] = now; gGateEpisodes++; }
          gGateBlockedT += dt;
          if (now - gGateSince[side] > 1200) {
            released = true;
            gGateReleases++;
            gGateSince[side] = 0;
            if (wmOn()) Serial.printf("[walk] gate failsafe %s gv %.0f v %.0f\n",
                                      side == 0 ? "L" : "R", gateVal, vT);
          } else blocked = true;
        }
        if ((due && !blocked) || emergency) {
          float land = xi + gWalkDir * P().walkMargin;
          float minLand = fT[o] + gWalkDir * 12;
          float ownMin = fT[side] + gWalkDir * 16;
          minLand = gWalkDir > 0 ? fmaxf(minLand, ownMin) : fminf(minLand, ownMin);
          land = gWalkDir > 0 ? fmaxf(land, minLand) : fminf(land, minLand);
          if (land < lo + 12) land = lo + 12;
          if (land > hi - 12) land = hi - 12;
          // Foot-space swing setup: capture the ankle's lift-off
          // spot in the gravity frame; the landing spot is the
          // capture-point target `land` on the ankle rest line
          // (floor face + 6, the get-up's line). Reach check:
          // legIK clamps hip->target distance to [12, 54]; a spot
          // beyond that gets a shortened full-extension leg.
          // Logged (and counted) -- the target logic above stays
          // untouched either way.
          Vec apos = anklePos(side);
          gEvFloorF[side] = floorPoint(apos);
          gEvFloorU[side] = tanOf(gEvFloorF[side]);
          gEvFromU[side] = tanOf(apos);
          gEvFromV[side] = heightAboveFloor(apos);
          gEvLandU[side] = land;
          gEvSwingIdx[side] = ++gSwingCount;
          {
            Vec hp = PB(P_TORSO).localToWorld(Vec(side == 0 ? -8 : 8, 27));
            Vec lp = gEvFloorF[side] + gTan * (land - gEvFloorU[side]) + gUp * 6.0f;
            float rd = hypotf(lp.x - hp.x, lp.y - hp.y);
            if (rd > 53.5f) {
              gWmReach++;
              if (wmOn()) Serial.printf("[walk] reach clamp %s dist %.0f land %.0f\n",
                                        side == 0 ? "L" : "R", rd, land);
            }
          }
          gEvSwing[side] = true;
          gEvSwingMs[side] = now;
          gWalkFromU = fT[side];
          gWalkTgtU = land;
          gGateSince[side] = 0;
          if (wmOn()) Serial.printf("[walk] swing %s from %.0f tgt %.0f (stance %.2fs behind=%d xi %.0f gv %.0f v %.0f emg %d rel %d)\n",
                                    side == 0 ? "L" : "R", fT[side], land,
                                    gEvStanceT[side], (int)behind, xi, gateVal, vT,
                                    (int)emergency, (int)released);
        }
      }
    } else {  // swing: foot-space trajectory through legIK
      float p = (now - gEvSwingMs[side]) / 1000.0f / P().walkSwingDur;
      if (p >= 1) {
        gEvSwing[side] = false;
        gEvStanceT[side] = 0;
      } else {
        // Tangent: smoothstep from lift-off to the landing spot.
        // Height: smoothstep between the lift-off height and the
        // ankle rest line (6), plus a raised-cosine clearance bump
        // (GA_WALK_CLEAR) peaking at mid-swing with zero slope at
        // both ends, so lift-off and touchdown are gentle. legIK
        // supplies whatever hip/knee coordination the arc needs --
        // the joint-space swing this replaces folded the knee but
        // let the hip rotation cancel the lift, leaving ~2 px of
        // clearance and a dragging foot (round-2 forensics).
        float sm = p * p * (3 - 2 * p);
        float u = gEvFromU[side] + (gEvLandU[side] - gEvFromU[side]) * sm;
        float v = gEvFromV[side] + (6.0f - gEvFromV[side]) * sm +
                  P().walkClear * 0.5f * (1.0f - cosf(2.0f * (float)M_PI * p));
        Vec tgt = gEvFloorF[side] + gTan * (u - gEvFloorU[side]) + gUp * v;
        legIK(side, tgt.x, tgt.y);
        if (wmOn() && gEvSwingIdx[side] <= 8)
          Serial.printf("[walkc] %c #%d p %.2f u %.0f v %.1f clr %.1f fc %d\n",
                        side == 0 ? 'L' : 'R', gEvSwingIdx[side], p, u, v,
                        footClearance(side), (int)fc[side]);
      }
    }
  }
  int sup = gWalkSup;
  if (wmOn()) {
    static uint32_t dbgMs = 0;
    if (now - dbgMs >= 250) {
      dbgMs = now;
      Vec tp = PB(P_TORSO).p;
      Serial.printf("[walkd] ph %d sup %d com %.0f fL %.0f fR %.0f th %.2f fc %d%d depth %.0f\n",
                    gWalkPhase, sup, comT, fT[0], fT[1], gravTilt(),
                    (int)fc[0], (int)fc[1], tp.x * gDown.x + tp.y * gDown.y);
    }
  }
  if (getenv("WALK_TRACE")) {
    Serial.printf("[walkt] %u ph %d sup %d com %.1f v %.0f th %.3f w %.2f fL %.1f fR %.1f fc %d%d hipL %.2f kneeL %.2f hipR %.2f kneeR %.2f kneeTL %.2f kneeTR %.2f dhL %.2f dkL %.2f daL %.2f dhR %.2f dkR %.2f daR %.2f\n",
                  now, gWalkPhase, sup, comT, tanOf(bodyComVel()), gravTilt(),
                  PB(P_TORSO).w, fT[0], fT[1], (int)fc[0], (int)fc[1],
                  rel(gJoints[J_HIPL]), rel(gJoints[J_KNEEL]),
                  rel(gJoints[J_HIPR]), rel(gJoints[J_KNEER]),
                  gJoints[J_KNEEL].target, gJoints[J_KNEER].target,
                  rel(gJoints[J_HIPL]) - gJoints[J_HIPL].target,
                  rel(gJoints[J_KNEEL]) - gJoints[J_KNEEL].target,
                  rel(gJoints[J_ANKL]) - gJoints[J_ANKL].target,
                  rel(gJoints[J_HIPR]) - gJoints[J_HIPR].target,
                  rel(gJoints[J_KNEER]) - gJoints[J_KNEER].target,
                  rel(gJoints[J_ANKR]) - gJoints[J_ANKR].target);
  }
}

// ---- walk metrics (host verification; inert unless WALK_METRICS) --
// Counts what "walking" has to mean: COM path along the tangent,
// steps as foot plants after real air time (with L/R alternation),
// single-support fraction, mean foot separation. Both-feet-glued
// sliding shows up here as zero steps and zero single support.
static int gWmPrevMode = 0;
static float gWmPrevComT = 0, gWmStartComT = 0, gWmNet = 0;
static float gWmPath = 0, gWmTime = 0, gWmSepSum = 0;
static float gWmUpRun = 0, gWmUpMax = 0;  // continuous upright seconds
static int gWmFrames = 0, gWmSingle = 0;
static int gWmAir[2] = {0, 0};
static int gWmSteps = 0, gWmAlt = 0, gWmLastSide = -1, gWmFalls = 0;
// Tightened step bookkeeping (round 3): an air episode only becomes
// a step if it lasted >= 3 consecutive frames AND the foot's peak
// clearance during it reached >= 6 px. gWmLoose keeps the old
// air>=2 count so the tightening effect is visible in the report.
static float gWmAirPeak[2] = {0, 0};
static int gWmLoose = 0, gWmStepAirSum = 0;
static float gWmStepClrSum = 0, gWmClrMax = 0;
static float gWmPerrMax = 0, gWmPerrSum = 0;  // pivot error under walk load
static int gWmPerrN = 0;
// Naturalness bookkeeping (walk-fitness v2): hip height above the
// floor while walking vs a standing reference accumulated in mode 0,
// mean stance knee bend, mean |tilt| while walking, mean step length
// (foot separation at each tightened plant) and mean foot separation
// restricted to double-support frames.
static float gWmHipSum = 0, gWmHipStandSum = 0;
static int gWmHipN = 0, gWmHipStandN = 0;
static float gWmKneeSum = 0;
static int gWmKneeN = 0;
static float gWmTiltSum = 0;
static float gWmStepLenSum = 0;
static float gWmDSepSum = 0;
static int gWmDSepN = 0;
static float hipHeightNow() {
  return heightAboveFloor(PB(P_TORSO).localToWorld(Vec(0, 27)));
}
static void walkMetricsTick(float frame) {
  if (!wmOn()) return;
  // Standing hip-height reference (naturalness denominator).
  if (gMode == 0 && fabsf(gravTilt()) < 0.2f) {
    gWmHipStandSum += hipHeightNow();
    gWmHipStandN++;
  }
  float comT = tanOf(bodyCom());
  // UPRIGHT GATE: everything below counts only while the torso is
  // within 0.35 rad of upright. A fallen body churning its legs on
  // the floor makes contacts too -- an earlier version of this
  // harness counted exactly that as "85 steps of walking". Never
  // again.
  bool up = fabsf(gravTilt()) < 0.35f;
  if (gMode == 2) {
    float pe = maxPivotErr();
    if (pe > gWmPerrMax) gWmPerrMax = pe;
    gWmPerrSum += pe;
    gWmPerrN++;
    if (gWmPrevMode != 2) { gWmStartComT = comT; gWmPrevComT = comT; }
    gWmNet = comT - gWmStartComT;
    if (up) {
      gWmPath += fabsf(comT - gWmPrevComT);
      gWmTime += frame;
      gWmUpRun += frame;
      if (gWmUpRun > gWmUpMax) gWmUpMax = gWmUpRun;
      gWmFrames++;
      gWmHipSum += hipHeightNow();
      gWmHipN++;
      gWmTiltSum += fabsf(gravTilt());
      bool fc[2] = {footOnFloor(0), footOnFloor(1)};
      if (fc[0] != fc[1]) gWmSingle++;
      gWmSepSum += fabsf(tanOf(PB(P_FOOTL).p) - tanOf(PB(P_FOOTR).p));
      if (fc[0] && fc[1]) {
        gWmDSepSum += fabsf(tanOf(PB(P_FOOTL).p) - tanOf(PB(P_FOOTR).p));
        gWmDSepN++;
      }
      for (int s = 0; s < 2; s++) {
        if (fc[s]) {
          gWmKneeSum += fabsf(rel(gJoints[s == 0 ? J_KNEEL : J_KNEER]));
          gWmKneeN++;
        }
      }
      for (int s = 0; s < 2; s++) {
        if (!fc[s]) {
          gWmAir[s]++;
          float cl = footClearance(s);
          if (cl > gWmAirPeak[s]) gWmAirPeak[s] = cl;
        } else {
          if (gWmAir[s] >= 2) gWmLoose++;  // old loose count, for comparison
          if (gWmAir[s] >= 3 && gWmAirPeak[s] >= 6.0f) {  // TIGHTENED step
            gWmSteps++;
            if (gWmLastSide >= 0 && gWmLastSide != s) gWmAlt++;
            gWmLastSide = s;
            gWmStepLenSum += fabsf(tanOf(PB(P_FOOTL).p) - tanOf(PB(P_FOOTR).p));
            gWmStepClrSum += gWmAirPeak[s];
            gWmStepAirSum += gWmAir[s];
            if (gWmAirPeak[s] > gWmClrMax) gWmClrMax = gWmAirPeak[s];
          }
          gWmAir[s] = 0;
          gWmAirPeak[s] = 0;
        }
      }
    } else {
      gWmUpRun = 0;
      gWmAir[0] = gWmAir[1] = 0;
      gWmAirPeak[0] = gWmAirPeak[1] = 0;
    }
  } else if (gWmPrevMode == 2 && gMode == 1) {
    gWmFalls++;
  }
  gWmPrevComT = comT;
  gWmPrevMode = gMode;
}
static void walkMetricsPrint() {
  if (!wmOn()) return;
  Serial.printf("[walkm] t %.1f up %.1f path %.0f net %+.0f steps %d alt %d loose %d clr %.1f/%.1f airf %.1f ss %.2f sep %.0f falls %d mode %d perr %.1f/%.1f reach %d gate %d rel %d bt %.1f hiph %.1f hip0 %.1f knee %.2f tiltm %.3f slen %.1f dsep %.1f\n",
                gWmTime, gWmUpMax, gWmPath, gWmNet, gWmSteps, gWmAlt, gWmLoose,
                gWmSteps ? gWmStepClrSum / gWmSteps : 0.0f, gWmClrMax,
                gWmSteps ? (float)gWmStepAirSum / gWmSteps : 0.0f,
                gWmFrames ? (float)gWmSingle / gWmFrames : 0.0f,
                gWmFrames ? gWmSepSum / gWmFrames : 0.0f, gWmFalls, gMode,
                gWmPerrMax, gWmPerrN ? gWmPerrSum / gWmPerrN : 0.0f, gWmReach,
                gGateEpisodes, gGateReleases, gGateBlockedT,
                gWmHipN ? gWmHipSum / gWmHipN : 0.0f,
                gWmHipStandN ? gWmHipStandSum / gWmHipStandN : 0.0f,
                gWmKneeN ? gWmKneeSum / gWmKneeN : 0.0f,
                gWmFrames ? gWmTiltSum / gWmFrames : 0.0f,
                gWmSteps ? gWmStepLenSum / gWmSteps : 0.0f,
                gWmDSepN ? gWmDSepSum / gWmDSepN : 0.0f);
}

static void updateGravity() {
  float ax, ay, az;
  if (M5.Imu.getAccel(&ax, &ay, &az)) {
    float gx = -ax, gy = ay;  // screen frame (measured, v6): gx right, gy down
    float mag = sqrtf(gx * gx + gy * gy);
    if (mag > 0.25f) {
      gGrav = Vec(gx / mag * GRAV, gy / mag * GRAV);
      gDown = Vec(gx / mag, gy / mag);
      gUp = Vec(-gDown.x, -gDown.y);
      gTan = Vec(gDown.y, -gDown.x);
    }
  }
  gW.gravity = gGrav;
}
// Signed angle of the body's up axis away from gravity-up (0 = standing
// on whichever wall gravity points at).
static float gravTilt() {
  float beta = PB(P_TORSO).a - (float)M_PI / 2;
  float phi = atan2f(gUp.y, gUp.x);
  return wrapA(beta - phi);
}
static Vec bodyCom() {
  float m = 0;
  Vec c(0, 0);
  for (auto& p : gParts) {
    float pm = gW.bodies[p.b].m;
    m += pm;
    c = c + gW.bodies[p.b].p * pm;
  }
  return c * (1.0f / m);
}
// Where the gravity ray from `from` meets the room boundary (the floor).
static Vec floorPoint(Vec from) {
  float best = 1e9f;
  if (gDown.x > 0.01f) { float t = (WW - 8 - from.x) / gDown.x; if (t > 0 && t < best) best = t; }
  if (gDown.x < -0.01f) { float t = (8 - from.x) / gDown.x; if (t > 0 && t < best) best = t; }
  if (gDown.y > 0.01f) { float t = (WH - 8 - from.y) / gDown.y; if (t > 0 && t < best) best = t; }
  if (gDown.y < -0.01f) { float t = (8 - from.y) / gDown.y; if (t > 0 && t < best) best = t; }
  if (best > 1e8f) best = 0;
  return from + gDown * best;
}

#ifdef POLICY_RL8
// ---------------- RL policy (rl8_best) ----------------
// The 53-dim observation mirrors tools/rl_env/env_server.cpp's
// fillObs field by field, in its part/joint enum order -- which is
// identical to this file's P_*/J_* enums and joint limits (both were
// copied from the same buildBody). The action path mirrors the env's
// applyAction: clamp to [-1,1], EMA filter (alpha 0.45, the value
// rl8 was evaluated with), then target = mid + v*half over the
// joint's [minRel, maxRel]. polPrevA stores the clamped RAW action
// (the trainer's bookkeeping), not the filtered one.
static float polPrevA[11];
static float polFilt[11];
static bool polFiltInit = false;

static void policyReset() {
  for (int j = 0; j < 11; j++) polPrevA[j] = 0;
  polFiltInit = false;
}
static float relW(int idx) {
  const phys::Joint& pj = gW.joints[gJoints[idx].j];
  return gW.bodies[pj.b].w - gW.bodies[pj.a].w;
}
static float policyFloorS() {  // env floorS(): floor plane in dot(p, gDown)
  if (fabsf(gDown.x) > fabsf(gDown.y)) return gDown.x > 0 ? (WW - 8) : -8.0f;
  return gDown.y > 0 ? (WH - 8) : -8.0f;
}
static void policyObs(float* o) {
  float th = gravTilt();
  Vec c = bodyCom();
  Vec cv(0, 0);
  float m = 0;
  for (auto& p : gParts) {
    const phys::Body& b = gW.bodies[p.b];
    cv = cv + b.v * b.m;
    m += b.m;
  }
  cv = cv * (1.0f / m);
  o[0] = sinf(th);
  o[1] = cosf(th);
  o[2] = phys::clampf(PB(P_TORSO).w / 10.0f, -3, 3);
  o[3] = phys::clampf(((c.x * gTan.x + c.y * gTan.y) -
                       (WW / 2 * gTan.x + WH / 2 * gTan.y)) / 240.0f, -2, 2);
  o[4] = phys::clampf((policyFloorS() - (c.x * gDown.x + c.y * gDown.y)) / 120.0f, -1, 3);
  o[5] = phys::clampf((cv.x * gTan.x + cv.y * gTan.y) / 500.0f, -3, 3);
  o[6] = phys::clampf((cv.x * gUp.x + cv.y * gUp.y) / 500.0f, -3, 3);
  int k = 7;
  for (int j = 0; j < 11; j++) o[k++] = phys::clampf(rel(gJoints[j]) / (float)M_PI, -1, 1);
  for (int j = 0; j < 11; j++) o[k++] = phys::clampf(relW(j) / 10.0f, -3, 3);
  bool fl[12];
  for (int p = 0; p < 12; p++) fl[p] = false;
  bool lean = false;
  int footLb = gParts[P_FOOTL].b, footRb = gParts[P_FOOTR].b;
  for (int i = 0; i < gW.nc; i++) {
    int b = gW.contacts[i].body;
    for (int p = 0; p < 12; p++) if (gParts[p].b == b) fl[p] = true;
    if (b != footLb && b != footRb) lean = true;
  }
  for (int p = 0; p < 12; p++) o[k++] = fl[p] ? 1.0f : 0.0f;
  o[k++] = lean ? 1.0f : 0.0f;
  for (int j = 0; j < 11; j++) o[k++] = polPrevA[j];
}
static void policyForward(const float* x, float* out) {
  float h0[128], h1[128];
  for (int i = 0; i < 128; i++) {
    float s = POL_B0[i];
    for (int j = 0; j < 53; j++) s += POL_W0[i * 53 + j] * x[j];
    h0[i] = tanhf(s);
  }
  for (int i = 0; i < 128; i++) {
    float s = POL_B1[i];
    for (int j = 0; j < 128; j++) s += POL_W1[i * 128 + j] * h0[j];
    h1[i] = tanhf(s);
  }
  for (int i = 0; i < 11; i++) {
    float s = POL_B2[i];
    for (int j = 0; j < 128; j++) s += POL_W2[i * 128 + j] * h1[j];
    out[i] = s;
  }
}
static void policyControl() {
  float o[53], xn[53], a[11];
  policyObs(o);
  for (int i = 0; i < 53; i++)
    xn[i] = phys::clampf((o[i] - POL_OBS_MEAN[i]) / sqrtf(POL_OBS_VAR[i] + 1e-8f), -5, 5);
  policyForward(xn, a);
  for (int j = 0; j < 11; j++) {
    float raw = phys::clampf(a[j], -1.0f, 1.0f);
    if (!polFiltInit) polFilt[j] = raw;
    polFilt[j] += 0.45f * (raw - polFilt[j]);
    const phys::Joint& pj = gW.joints[gJoints[j].j];
    float mid = (pj.minRel + pj.maxRel) * 0.5f;
    float half = (pj.maxRel - pj.minRel) * 0.5f;
    gJoints[j].target = mid + polFilt[j] * half;
    polPrevA[j] = raw;
  }
  polFiltInit = true;
}
#endif  // POLICY_RL8

static void drawPart(const Part& p) {
  Vec pos = gW.bodies[p.b].p;
  float a = gW.bodies[p.b].a;
  if (!isfinite(pos.x) || !isfinite(pos.y) || !isfinite(a)) return;
  if (pos.x < -500 || pos.x > WW + 500 || pos.y < -500 || pos.y > WH + 500) return;
  float x = (float)pos.x * RS, y = (float)pos.y * RS;
  if (p.circle) {
    canvas.fillCircle((int)x, (int)y, (int)(p.r * RS), p.color);
    return;
  }
  float hw = p.w / 2 * RS, hh = p.h / 2 * RS;
  float ca = cosf(a), sa = sinf(a);
  float xs[4], ys[4];
  const float cx[4] = {-1, 1, 1, -1}, cy[4] = {-1, -1, 1, 1};
  for (int i = 0; i < 4; i++) {
    float lx = cx[i] * hw, ly = cy[i] * hh;
    xs[i] = x + lx * ca - ly * sa;
    ys[i] = y + lx * sa + ly * ca;
  }
  canvas.fillTriangle((int)xs[0], (int)ys[0], (int)xs[1], (int)ys[1], (int)xs[2], (int)ys[2], p.color);
  canvas.fillTriangle((int)xs[0], (int)ys[0], (int)xs[2], (int)ys[2], (int)xs[3], (int)ys[3], p.color);
}


// ---------------- MDL7 mesh skinning ----------------
// Each vertex follows its segment's physics part; vertices near a
// joint pivot additionally blend toward the segment across the
// joint (per-vertex seg2/weight baked by tools/glb_convert.py).
// Hard segment ids alone made bends separate outside / pinch
// inside -- background holes and jagged notches ("lotus root").
// Anchors and per-region scales were calibrated in
// tools/skin_check.py (hip line splits the scale: 144 px/unit
// above, 208.8 below). MDL6 blobs (no blend arrays) still load.
static const int RW = 135, RH = 240;
static int16_t* zbuf = nullptr;
static uint32_t gNv = 0, gNt = 0;
static const int16_t* gVerts = nullptr;
static const uint8_t* gTris = nullptr;
static const uint8_t* gSeg = nullptr;
static const uint8_t* gSeg2 = nullptr;  // MDL7 only
static const uint8_t* gW2 = nullptr;    // MDL7 only: blend weight 0..255
static float gInvScale = 1.0f;
static uint16_t* gTriColor = nullptr;  // pre-shaded (nz is z-rot invariant)
static int16_t* gScrX = nullptr;       // per-vertex screen coords x16
static int16_t* gScrY = nullptr;
static float* gScrZ = nullptr;
static bool gMeshOk = false;

struct Anchor { float x, y, ppu; };
static const Anchor ANCH[12] = {
  {0.000f, 0.0275f, 144.0f}, {0.000f, 0.326f, 144.0f},
  {-0.132f, 0.083f, 144.0f}, {0.132f, 0.083f, 144.0f},
  {-0.132f, -0.0975f, 144.0f}, {0.132f, -0.0975f, 144.0f},
  {-0.038f, -0.227f, 208.8f}, {0.038f, -0.227f, 208.8f},
  {-0.038f, -0.356f, 208.8f}, {0.038f, -0.356f, 208.8f},
  {-0.038f, -0.428f, 208.8f}, {0.038f, -0.428f, 208.8f},
};

static inline uint16_t swap565(uint16_t c) { return (uint16_t)((c >> 8) | (c << 8)); }

static bool loadModel6() {
  const uint8_t* p = kModelC20Mdl7;
  const bool m7 = memcmp(p, "MDL7", 4) == 0;
  if (!m7 && memcmp(p, "MDL6", 4) != 0) return false;
  memcpy(&gNv, p + 4, 4);
  memcpy(&gNt, p + 8, 4);
  memcpy(&gInvScale, p + 24, 4);
  gVerts = (const int16_t*)(p + 28);
  gTris = p + 28 + gNv * 6;
  gSeg = gTris + gNt * 14 + gNv * 3;
  if (m7) { gSeg2 = gSeg + gNv; gW2 = gSeg2 + gNv; }
  gTriColor = (uint16_t*)malloc(gNt * 2);
  gScrX = (int16_t*)malloc(gNv * 2);
  gScrY = (int16_t*)malloc(gNv * 2);
  gScrZ = (float*)malloc(gNv * 4);
  if (!gTriColor || !gScrX || !gScrY || !gScrZ) return false;
  for (uint32_t t = 0; t < gNt; t++) {
    const uint8_t* r = gTris + t * 14;
    uint16_t col;
    memcpy(&col, r + 6, 2);
    int nz = (int8_t)r[10];
    float b = 0.78f + 0.22f * (nz / 127.0f);
    if (b < 0.55f) b = 0.55f;
    if (b > 1.0f) b = 1.0f;
    int rr = (int)(((col >> 11) & 31) * b), gg = (int)(((col >> 5) & 63) * b), bb = (int)((col & 31) * b);
    gTriColor[t] = (uint16_t)((rr << 11) | (gg << 5) | bb);
  }
  return true;
}

// Fixed-point edge-function rasterizer (from the v6 engine).
static void rasterize(int32_t x0, int32_t y0, float z0,
                      int32_t x1, int32_t y1, float z1,
                      int32_t x2, int32_t y2, float z2, uint16_t color, int alpha) {
  int minx = (int)((std::min(std::min(x0, x1), x2)) >> 4);
  int maxx = (int)((std::max(std::max(x0, x1), x2)) >> 4);
  int miny = (int)((std::min(std::min(y0, y1), y2)) >> 4);
  int maxy = (int)((std::max(std::max(y0, y1), y2)) >> 4);
  if (minx < 0) minx = 0;
  if (miny < 0) miny = 0;
  if (maxx > RW - 1) maxx = RW - 1;
  if (maxy > RH - 1) maxy = RH - 1;
  if (minx > maxx || miny > maxy) return;
  int32_t px = minx * 16 + 8, py = miny * 16 + 8;
  int32_t e0 = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1);
  int32_t e1 = (px - x2) * (y0 - y2) - (py - y2) * (x0 - x2);
  int32_t e2 = (px - x0) * (y1 - y0) - (py - y0) * (x1 - x0);
  int32_t e0dx = (y2 - y1) * 16, e0dy = -(x2 - x1) * 16;
  int32_t e1dx = (y0 - y2) * 16, e1dy = -(x0 - x2) * 16;
  int32_t e2dx = (y1 - y0) * 16, e2dy = -(x1 - x0) * 16;
  float fx0 = x0 / 16.0f, fy0 = y0 / 16.0f, fx1 = x1 / 16.0f, fy1 = y1 / 16.0f;
  float fx2 = x2 / 16.0f, fy2 = y2 / 16.0f;
  float a2 = (fx1 - fx0) * (fy2 - fy0) - (fy1 - fy0) * (fx2 - fx0);
  if (a2 == 0) return;
  float dzdx = ((z1 - z0) * (fy2 - fy0) - (z2 - z0) * (fy1 - fy0)) / a2;
  float dzdy = ((z2 - z0) * (fx1 - fx0) - (z1 - z0) * (fx2 - fx0)) / a2;
  int32_t zStepX = (int32_t)(dzdx * 8000.0f * 256.0f);
  int32_t zStepY = (int32_t)(dzdy * 8000.0f * 256.0f);
  int32_t zRow = (int32_t)((z0 + dzdx * (minx + 0.5f - fx0) + dzdy * (miny + 0.5f - fy0)) * 8000.0f * 256.0f);
  uint16_t* fb = (uint16_t*)canvas.getBuffer();
  uint16_t pix = swap565(color);
  const bool blend = alpha < 250;
  const int sr = (color >> 11) & 31, sg = (color >> 5) & 63, sb = color & 31;
  for (int y = miny; y <= maxy; y++) {
    int32_t ee0 = e0, ee1 = e1, ee2 = e2;
    int32_t zz = zRow;
    int idx = y * RW + minx;
    for (int x = minx; x <= maxx; x++, idx++) {
      if (ee0 >= 0 && ee1 >= 0 && ee2 >= 0) {
        int16_t z = (int16_t)(zz >> 8);
        if (z < zbuf[idx]) {
          if (!blend) {
            zbuf[idx] = z;
            fb[idx] = pix;
          } else {
            uint16_t dst = swap565(fb[idx]);
            int ia = 255 - alpha;
            int r = (sr * alpha + ((dst >> 11) & 31) * ia) / 255;
            int g = (sg * alpha + ((dst >> 5) & 63) * ia) / 255;
            int b = (sb * alpha + (dst & 31) * ia) / 255;
            fb[idx] = swap565((uint16_t)((r << 11) | (g << 5) | b));
          }
        }
      }
      ee0 += e0dx; ee1 += e1dx; ee2 += e2dx;
      zz += zStepX;
    }
    e0 += e0dy; e1 += e1dy; e2 += e2dy;
    zRow += zStepY;
  }
}

static void renderMesh() {
  uint16_t* fb = (uint16_t*)canvas.getBuffer();
  for (int y = 0; y < RH; y++) {
    int t = y * 255 / (RH - 1);
    int r = (0x1C + (0x30 - 0x1C) * t / 255) >> 3;
    int g = (0x26 + (0x3A - 0x26) * t / 255) >> 2;
    int b = (0x47 + (0x63 - 0x47) * t / 255) >> 3;
    uint16_t bg = swap565((uint16_t)((r << 11) | (g << 5) | b));
    uint16_t* row = fb + y * RW;
    uint32_t bg32 = (uint32_t)bg | ((uint32_t)bg << 16);
    uint32_t* row32 = (uint32_t*)row;
    for (int x = 0; x < RW / 2; x++) row32[x] = bg32;
    row[RW - 1] = bg;
  }
  memset(zbuf, 0x7F, RW * RH * 2);
  // per-part transforms
  float pcos[12], psin[12], ppx[12], ppy[12];
  for (int i = 0; i < 12; i++) {
    Vec pos = gW.bodies[gParts[i].b].p;
    float a = gW.bodies[gParts[i].b].a;
    pcos[i] = cosf(a); psin[i] = sinf(a);
    ppx[i] = pos.x; ppy[i] = pos.y;
  }
  for (uint32_t i = 0; i < gNv; i++) {
    int sg = gSeg[i];
    const Anchor& an = ANCH[sg];
    float vx = gVerts[i * 3 + 0] * gInvScale;
    float vy = gVerts[i * 3 + 1] * gInvScale;
    float vz = gVerts[i * 3 + 2] * gInvScale;
    float lx = (vx - an.x) * an.ppu;
    float ly = -(vy - an.y) * an.ppu;
    float wx = ppx[sg] + lx * pcos[sg] - ly * psin[sg];
    float wy = ppy[sg] + lx * psin[sg] + ly * pcos[sg];
    if (gW2 && gW2[i]) {  // smooth skinning: blend across the joint
      int s2 = gSeg2[i];
      const Anchor& a2 = ANCH[s2];
      float lx2 = (vx - a2.x) * a2.ppu;
      float ly2 = -(vy - a2.y) * a2.ppu;
      float wx2 = ppx[s2] + lx2 * pcos[s2] - ly2 * psin[s2];
      float wy2 = ppy[s2] + lx2 * psin[s2] + ly2 * pcos[s2];
      float t = gW2[i] * (1.0f / 255.0f);
      wx += (wx2 - wx) * t;
      wy += (wy2 - wy) * t;
    }
    gScrX[i] = (int16_t)(wx * RS * 16);
    gScrY[i] = (int16_t)(wy * RS * 16);
    gScrZ[i] = -(vz * 8.0f);  // depth in model units, scaled to fit the int16 z-buffer
  }
  static uint32_t tlist[2048];
  int tn = 0;
  for (int pass = 0; pass < 2; pass++) {
    uint32_t lim = pass == 0 ? gNt : (uint32_t)tn;
    for (uint32_t li = 0; li < lim; li++) {
      uint32_t t = pass == 0 ? li : tlist[li];
      const uint8_t* r = gTris + t * 14;
      int alpha = r[12];
      if (pass == 0 && alpha < 250) { if (tn < 2048) tlist[tn++] = t; continue; }
      uint16_t i0, i1, i2;
      memcpy(&i0, r, 2); memcpy(&i1, r + 2, 2); memcpy(&i2, r + 4, 2);
      rasterize(gScrX[i0], gScrY[i0], gScrZ[i0], gScrX[i1], gScrY[i1], gScrZ[i1],
                gScrX[i2], gScrY[i2], gScrZ[i2], gTriColor[t], alpha);
    }
  }
}

static void render() {
#ifdef ACTING
  if (gActFade) {  // fade-respawn blackout (see actFrame)
    canvas.fillScreen(0);
    canvas.pushSprite(0, 0);
    return;
  }
#endif
  if (gMeshOk) {
    renderMesh();
    canvas.setTextSize(1);
    canvas.setTextColor(TFT_WHITE);
    canvas.setCursor(2, 2);
    canvas.print(otaStatusText());
    canvas.setCursor(2, 12);
    canvas.printf("v10 tilt %.2f", gravTilt());
    canvas.pushSprite(0, 0);
    return;
  }
  canvas.fillScreen(canvas.color565(28, 36, 64));
  static const int order[12] = {P_FOOTL, P_FOOTR, P_SHINL, P_SHINR, P_THIGHL, P_THIGHR,
                                P_FARML, P_FARMR, P_UARML, P_UARMR, P_TORSO, P_HEAD};
  for (int i : order) drawPart(gParts[i]);
  canvas.setTextSize(1);
  canvas.setTextColor(TFT_WHITE);
  canvas.setCursor(2, 2);
  canvas.print(otaStatusText());
  canvas.setCursor(2, 12);
    canvas.printf("v10 tilt %.2f", gravTilt());
  canvas.pushSprite(0, 0);
}

// ---------------- voice: MakoTalk (VOICEVOX ずんだもん) ----------------
// FW 100112: the body speaks standalone -- no Mac needed. Speech
// synthesis is MakoTalk (offline Japanese TTS, kana input only):
//   MakoTalk／原著作者：まこと
//   https://github.com/airuyoshii-ai/makotalk-arduino
// vendored under lib/MakoTalk; the voice image carries its own
// credit data and the library speaks the credit on first use.
// Wiring mirrors the proven v6 line exactly: mbegin() FIRST, then
// the ES8311 register set + the M5PM1 amp bit. Synthesis runs on
// its own FreeRTOS task fed by a queue, so mspeak() never blocks
// the render/physics loop (at worst FIXED_TICK turns a synthesis
// burst into a brief slow-motion hiccup). Volume 70: the battery
// rule for this speaker is < 75%.
//   Serial (Mac bridge): say:<kana> / voice:on / voice:off / wifireset
//   Board (Mac-free):    ota_net polls the Worker's D1 /say queue
//                        on the /ota cadence -> voiceBoardSay().
// While ACT_SLEEP the body does not speak: items are dropped with
// a log line (an utterance already playing finishes).
#ifdef VOICE
#include <MakoTalk.h>
#include <MakoTalkVoiceDefault.h>

static constexpr uint8_t kVoiceCodecAddr = 0x18;  // ES8311
static constexpr uint8_t kVoicePmicAddr = 0x6E;   // M5PM1

static void voiceCodecAndAmpOn() {
  static constexpr uint8_t kRegs[][2] = {
    {0x00, 0x80}, {0x01, 0xB5}, {0x02, 0x18}, {0x0D, 0x01},
    {0x12, 0x00}, {0x13, 0x10}, {0x32, 0xA7}, {0x37, 0x08},
  };
  for (auto& r : kRegs) {
    M5.In_I2C.writeRegister8(kVoiceCodecAddr, r[0], r[1], 100000);
  }
  M5.In_I2C.bitOn(kVoicePmicAddr, 0x11, 0b00001000, 100000);
}

struct VoiceSayItem { char text[192]; };
static QueueHandle_t gSayQueue = nullptr;
static bool gVoiceOn = true;   // FW 100112: voice default ON (the user asked for voice)

static void voiceSpeakTask(void*) {
  VoiceSayItem item;
  while (true) {
    if (xQueueReceive(gSayQueue, &item, portMAX_DELAY) == pdTRUE) {
      gSpeaking = true;
      Serial.printf("[voice] speak: %s\n", item.text);
      mspeak(item.text);
      gSpeaking = false;
    }
  }
}

static void voiceQueueSpeak(const char* text) {
  if (!gVoiceOn) { Serial.println("[voice] say ignored (voice off)"); return; }
  if (!gSayQueue || !text || !*text) return;
  VoiceSayItem item;
  strncpy(item.text, text, sizeof(item.text) - 1);
  item.text[sizeof(item.text) - 1] = '\0';
  if (xQueueSend(gSayQueue, &item, 0) != pdTRUE)
    Serial.println("[voice] say queue full, dropped");
}

// Shared entry for serial and board speech: asleep = drop + log.
static void voiceSayChecked(const char* text) {
  if (actIsSleeping()) {
    Serial.printf("[voice] say dropped (sleep): %s\n", text);
    otaLog("[voice] say dropped (sleep)");
    return;
  }
  voiceQueueSpeak(text);
}

static void voiceSetup() {
  if (!mbegin(MAKOTALK_VOICE_DEFAULT, 17, 15, 14, I2S_NUM_1)) {
    Serial.printf("[voice] mbegin failed: %s\n", mlastError());
    return;
  }
  voiceCodecAndAmpOn();
  msetVolume(70);
  gSayQueue = xQueueCreate(4, sizeof(VoiceSayItem));
  xTaskCreatePinnedToCore(voiceSpeakTask, "speak", 8192, nullptr, 1, nullptr, 0);
  Serial.println("[voice] audio ready (MakoTalk, vol 70, default on)");
  otaLog("[voice] audio ready");
}

static void voiceBoardSay(const char* text) {
  Serial.printf("[voice] board say: %s\n", text);
  voiceSayChecked(text);
}

static void voiceHandleLine(char* line) {
  if (strncmp(line, "say:", 4) == 0) {
    voiceSayChecked(line + 4);
  } else if (strncmp(line, "voice:on", 8) == 0) {
    gVoiceOn = true;
    Serial.println("[voice] voice on");
  } else if (strncmp(line, "voice:off", 9) == 0) {
    gVoiceOn = false;
    Serial.println("[voice] voice off");
  } else if (strncmp(line, "wifireset", 9) == 0) {
    otaClearWifi();
  }
}

static void voiceSerialPoll() {
  static char buf[224];
  static int len = 0;
  while (Serial.available() > 0) {
    int c = Serial.read();
    if (c < 0) break;
    if (c == '\n' || c == '\r') {
      if (len > 0) { buf[len] = '\0'; voiceHandleLine(buf); len = 0; }
    } else if (len < (int)sizeof(buf) - 1) {
      buf[len++] = (char)c;
    }
  }
}
#else
static void voiceSetup() {}
static void voiceSerialPoll() {}
static void voiceBoardSay(const char*) {}
#endif  // VOICE
#ifndef ACTING
static bool actIsSleeping() { return false; }
#endif

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  M5.Display.setRotation(0);
  canvas.setPsram(false);
  canvas.createSprite(135, 240);
  zbuf = (int16_t*)heap_caps_malloc(RW * RH * 2, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!zbuf) zbuf = (int16_t*)ps_malloc(RW * RH * 2);
  gMeshOk = zbuf && loadModel6();
  Serial.printf("[v10] mesh %s (nv=%u nt=%u)\n", gMeshOk ? "ok" : "FAILED", gNv, gNt);
  Serial.begin(115200);
  otaSetup();
  voiceSetup();
#ifdef VOICE
  otaSetSayCallback(voiceBoardSay);
#endif
  buildWorld();
#ifdef ACTING
  // Self-collision pair topology, measured at the spawn pose
  // (joint-sharing pairs + rest-overlap pairs excluded). The mask
  // survives buildWorld() rebuilds -- same body every time.
  gW.initSelfPairs();
  if (getenv("SELF_DEBUG")) {
    Serial.printf("[self] managed pairs %d of %d\n", gW.managedPairCount(),
                  gW.nb * (gW.nb - 1) / 2);
    for (int i = 0; i < gW.nb; i++)
      for (int j = i + 1; j < gW.nb; j++)
        if (gW.selfExcl[i][j])
          Serial.printf("[self] excl %d-%d depth %.1f\n", i, j, gW.pairDepth(i, j));
  }
#endif
  otaLoop();
  Serial.println("[v10] articulated body up");
}

#ifdef ACTING
// ---------------- kinematic acting layer (FW 100105) ----------------
// The physics cores (staged springs, RL policy) both fail the
// actual product use case: the device is HELD in a hand, so the
// gravity direction in the screen frame wanders (+/-10-45 deg),
// trembles and occasionally swings (host benchmark, FAKE_HAND
// profiles P1-P3: staged upright 0-7% at static tilts, policy
// 1-13% at -15/-30/+30 deg static -- lean equilibria, wall
// wedges, corner piles; see tools/hand_bench.py). A held
// character must simply STAND, so the default state here is a
// kinematic performance: the skeleton is POSED every tick in the
// gravity frame (feet on whichever wall gravity points at), and
// physics only takes over as a reaction layer (poke, violent
// shake) until the body settles, whereupon a keyframed GETUP
// clip -- which cannot wedge, because it is not simulated --
// returns it to the performance. No root torque, no un-wedge
// hop, no safety respawn in this layer.
enum ActState { ACT_IDLE, ACT_WALK, ACT_GETUP, ACT_RAGDOLL, ACT_STUMBLE, ACT_EMOTE, ACT_SLEEP };
static ActState gAct = ACT_IDLE;
static bool actIsSleeping() { return gAct == ACT_SLEEP; }
static uint32_t gActMs = 0;          // state entry time
static bool gActInit = false;
static float gActU = 135;            // root tangent coord (absolute)
static Vec gActHipPrev(0, 0);        // teleport guard reference
static uint32_t gFadeUntil = 0;      // fade-respawn blackout end
// Gravity shake monitoring: phi = angle of gDown from screen
// down; heavily low-passed so P3 tremor (~8 Hz, <=3 deg) stays
// invisible while real swings pass. P3 wander peaks ~0.45 rad/s
// (LP ~0.7 with tremor), its 35 deg/0.4 s step tilts peak ~1.3.
static float gPhiLP = 0, gPhiVelLP = 0, gPhiPrev = 0;
static bool gPhiInit = false;
static uint32_t gPhiHotMs = 0;
static float gPhiVelS = 0;             // signed LP angular velocity
static float gPhiHist[64];             // phiLP ring (~0.6 s window)
static int gPhiHistI = 0, gPhiHistN = 0;
// Smoothed gravity frame for POSING (tau ~0.35 s). Near a corner
// the floor geometry is a high-gain function of the gravity
// angle, so raw hand tremor (+/-3 deg at 8 Hz) would throw the
// posed root tens of px per tick; the smoothed frame makes the
// character ride the tremor instead of chasing it. Wander
// (5-11 s periods) passes with a small lag that reads as body
// compliance. Handover detection keeps using the RAW frame.
static Vec gADn(0, 1);
static bool gADnInit = false;
// Head secondary motion (v9-style springy lag).
static float gHeadOff = 0, gHeadVel = 0;
// Idle / walk performance clocks.
static float gIdleT = 0;
static uint32_t gIdleCalmMs = 0;
static float gActWalkT = 0, gActWalkDir = 1, gActWalkDist = 0;
static uint32_t gActTurnMs = 0;
// Get-up clip (performance space: tangent offsets from the
// clip-start root coord, heights above the gravity floor).
struct ActKey {
  float t, du, h, ang, fDu[2], fH[2], hDu[2], hH[2], neck;
};
static ActKey gActKeys[6];
static int gActNKeys = 0;
static float gActClipDur = 0, gActClipU0 = 135;
static uint32_t gActSettleMs = 0;
static bool gActPosed = false;  // teleport guard armed (prev tick posed)
// Sampled world points at clip start (segment-0 blend anchors).
static Vec gClipHip0(0, 0), gClipFoot0[2], gClipHand0[2];
static float gClipSide = 1;  // fall side s of the current clip
// ---- FW 100106 performance polish ----
// Smoothed-frame angle statistics (phiS = angle of the posing
// frame gADn from screen down), for the stumble detector and
// the compliance lean. Updated in actFrame (which owns gADn).
static float gPhiS = 0, gPhiSPrev = 0, gOmegaS = 0, gDPhiS = 0;
static float gPhiSRing[64];
static int gPhiSRingI = 0;
static bool gPhiSInit = false;
static float gExcMag = 0;  // |phiLP excursion| over ~0.6 s (actGravShake)
// Compliance lean: the torso leans a few degrees INTO a recent
// frame tilt (difference between the posing frame and a slow
// 2.5 s baseline of it), springed, instead of staying rigidly
// frame-locked. Zero at any sustained tilt.
static float gPhiSlow = 0, gLeanOff = 0, gLeanVel = 0;
// Stumble (mid-tier reaction between frame-following and
// ragdoll): lean + catch steps downhill + arms out, ~1.15 s.
static uint32_t gStumbleMs = 0, gStumbleEndMs = 0;
static float gStumbleDir = 1, gStumblePhi0 = 0;
static Vec gStumbleAnchorW(0, 0), gStumbleFootW[2];
static int gStumbleCount = 0;
// Idle weight shift bookkeeping (counter-compensated sway, see
// actIdlePose) and head look-around scheduling.
static float gSwayPrev = 0;
static bool gSwayInit = false;
static float gLookNextT = 5.0f, gLookStartT = -1.0f, gLookDir = 1.0f;
// Settle squash spring (GETUP -> STAND landing): x'' = -260x
// - 16x', kicked to ~0.45 peak compression (~4.5 px hip dip).
static float gSquashX = 0, gSquashV = 0;
// Walk phase (cycle-normalised, replaces time-derived phase so
// speed ramps and turn cycles can change the cycle length) and
// the stop-ramp timer.
static float gActWalkPh = 0;
static uint32_t gWalkStopMs = 0;
// ---- FW 100108 emotes ----
// Little autonomous performances from IDLE (the v9-era
// behaviours the user liked: wave, exercise, BtnA-style
// gestures), played as kinematic keyframe clips on the gravity
// floor in the smoothed frame -- feet planted except where the
// emote itself hops. Scheduled every ~15-35 s of idle time
// (gIdleT domain), only while calm; a stumble trigger, a poke
// or a hard shake interrupts immediately (the shared handover
// checks run before the state dispatch), and walk entry waits
// until the emote finishes. Harness-only knobs: ACT_EMOTE_DT
// fixes the interval in seconds (capture/counting), and
// ACT_EMOTE_CYCLE=1 makes the picker walk the repertoire in
// order instead of weighted-random. Device defaults: unset.
enum Emote { EM_WAVE, EM_BOW, EM_STRETCH, EM_HOP, EM_NOD, EM_COUNT };
static const char* kEmoteNames[EM_COUNT] = {"wave", "bow", "stretch",
                                            "hop", "nod"};
static const float kEmoteDur[EM_COUNT] = {1.8f, 1.7f, 1.9f, 1.05f, 0.95f};
static int gEmote = EM_WAVE;
static float gEmoteDur = 0;
static int gEmoteFlags = 0;      // bit 0: landing squash kicked
static float gEmoteNextT = 20.0f;  // gIdleT time of the next autonomous emote
static int gEmoteCycleIdx = 0;
static uint32_t gRandS = 22222;
static float actRand() {
  gRandS = gRandS * 1664525u + 1013904223u;
  return (float)(gRandS >> 8) / 16777216.0f;
}

// ---- FW 100109 sleep mode (おやすみモード) ----
// The user takes the device to bed: a good bedside companion
// lies down, breathes quietly and stops glowing. Toggled by
// HOLDING BtnB (~0.8 s) -- BtnB is otherwise unused in this
// build (BtnA is the poke), and a held check keeps casual
// handling (brushing the button while picking the device up)
// from toggling it. While asleep the character is posed lying
// on the current gravity floor (status mode 9, so /logs can
// confirm it), the display dims to ~10%, and the only motion
// is slow breathing plus a rare small stir. Waking (BtnB hold,
// BtnA press, or a hard shake) stands it up through a short
// sit-up clip -- never into ragdoll.
static float gBright = 255.0f, gBrightTgt = 255.0f;  // backlight ramp
static bool gSleepDim = false;      // render-rate halving while dim
static bool gGetupWake = false;     // current GETUP clip is a wake-up
static uint32_t gWakeCalmUntil = 0; // shake-detector cooldown after a wake
static uint32_t gBtnBHeldMs = 0;
static bool gBtnBFired = false;
static bool gSleepPending = false;  // walk ramp-down ends in sleep
static float gSleepSide = 1;        // lie direction: head toward side*gTan
static float gSleepDrift = 0;       // entry tangent drift to a roomier spot
static Vec gSleepAnchorW(0, 0);     // entry hip point (lie-down anchor)
static Vec gSleepFoot0[2], gSleepHand0[2];  // sampled entry points
static float gSleepAng0 = 0;        // sampled entry torso offset angle
static float gSleepStirNext = 50;   // s after lying down: first stir
static float gSleepStirStart = -1;  // sleep-time of the current stir
static float gSleepStirDir = 1;
// Lie-down keys in anchor space (offsets from the entry hip
// point, drift folded in): stand -> sit -> lie on the side.
struct SleepKey {
  float t, hipDu, hipH, ang, fDu[2], fH, hDu[2], hH, neck;
};
static SleepKey gSleepKeys[3];

// Display brightness ramp (~1 s full sweep), run every acting
// tick so sleep entry/exit fades instead of snapping. The code
// never touched brightness before FW 100109; the panel default
// is full (255), sleep target is 25 (~10%).
static void actBrightTick(float frame) {
  if (fabsf(gBright - gBrightTgt) < 0.6f) {
    if (gBright != gBrightTgt) {
      gBright = gBrightTgt;
      M5.Display.setBrightness((uint8_t)(gBright + 0.5f));
    }
    return;
  }
  float dir = gBrightTgt > gBright ? 1.0f : -1.0f;
  gBright += dir * 260.0f * frame;
  if ((dir > 0 && gBright > gBrightTgt) || (dir < 0 && gBright < gBrightTgt))
    gBright = gBrightTgt;
  M5.Display.setBrightness((uint8_t)(gBright + 0.5f));
}
// BtnB hold edge: true once per hold, at the 0.8 s crossing.
static bool actBtnBToggle(float frame) {
  if (M5.BtnB.isPressed()) {
    gBtnBHeldMs += (uint32_t)(frame * 1000.0f);
    if (gBtnBHeldMs >= 800 && !gBtnBFired) { gBtnBFired = true; return true; }
  } else { gBtnBHeldMs = 0; gBtnBFired = false; }
  return false;
}

static Vec rotV(Vec v, float a) {
  float c = cosf(a), s = sinf(a);
  return Vec(v.x * c - v.y * s, v.x * s + v.y * c);
}
static float ss01(float u) {
  u = u < 0 ? 0 : (u > 1 ? 1 : u);
  return u * u * (3 - 2 * u);
}
// Torso-up unit vector for a torso offset `off` from gravity-up.
static Vec frameUp(float off) { return gUp * cosf(off) + gTan * sinf(off); }
static float angForUp(Vec U) { return atan2f(U.x, -U.y); }
// Point at absolute tangent coord uAbs, height h above the
// gravity floor (the wall the gravity ray from above it hits).
// The probe is built from the room CENTRE (always inside) and
// clamped into the box: anchoring it on floorPoint(centre)
// instead slides the probe outside the room at diagonal
// gravities (the centre's floor point walks past the corner),
// and the ray from outside never lands on the right wall.
// Anchored floor point: the point at tangent offset `du` from
// `anchor`, height h above the gravity floor. The probe starts
// ~30 px above the anchor's own height, so the floor ray is
// SHORT. (The previous absolute-u version probed from the room
// centre: the ~300 px ray of a root near a corner flips between
// the bottom and side wall planes with huge positional gain --
// a few degrees of frame rotation teleported the posed root
// >70 px in one tick. Anchoring on the body's current point,
// the way the physics controllers use floorPoint(com), keeps
// the floor following the body continuously.)
static Vec floorAtA(Vec anchor, float du, float h) {
  float ha = heightAboveFloor(anchor);
  Vec probe = anchor + gTan * du + gUp * (h - ha + 30.0f);
  probe.x = fmaxf(12.0f, fminf(WW - 12, probe.x));
  probe.y = fmaxf(12.0f, fminf(WH - 12, probe.y));
  Vec F = floorPoint(probe);
  if (getenv("ACT_TRACE"))
    Serial.printf("[trace] du %.0f h %.0f probe %.0f,%.0f F %.0f,%.0f g %.2f,%.2f\n",
                  du, h, probe.x, probe.y, F.x, F.y, gDown.x, gDown.y);
  return F + gUp * h;
}
static void actSyncU() {
  Vec hipP = PB(P_TORSO).p + rotV(Vec(0, 27), PB(P_TORSO).a);
  float u = hipP.x * gTan.x + hipP.y * gTan.y;
  float lo, hi;
  floorExtent(lo, hi);
  gActU = fmaxf(lo + 18, fminf(hi - 18, u));
  gActHipPrev = hipP;  // teleport guard re-baseline
}
static void actEnter(ActState s, uint32_t now) {
  if ((s == ACT_IDLE || s == ACT_EMOTE) && gAct == ACT_GETUP)
    gSquashV = 9.0f;  // landing squash kick (also into a flourish emote)
  if (s == ACT_IDLE) gSwayInit = false;  // re-baseline the idle sway
  gAct = s;
  gActMs = now;
  gActPosed = false;  // first pose in the new state re-baselines
                      // the teleport guard (a legitimate re-plant
                      // -- spawn under tilted gravity, a clip
                      // starting in a corner -- is not a jump)
  gMode = s == ACT_IDLE || s == ACT_STUMBLE || s == ACT_EMOTE ? 0
          : s == ACT_GETUP ? 1 : s == ACT_WALK ? 2 : s == ACT_SLEEP ? 9 : 3;
  Serial.printf("[act] -> %s\n", s == ACT_IDLE ? "idle" : s == ACT_GETUP ? "getup"
                                 : s == ACT_WALK ? "walk" : s == ACT_STUMBLE ? "stumble"
                                 : s == ACT_EMOTE ? "emote" : s == ACT_SLEEP ? "sleep" : "ragdoll");
}
static bool actAutoWalk() {
#ifdef AUTO_WALK
  return true;
#else
  static const bool aw = getenv("FAKE_WALK") != nullptr;
  return aw;
#endif
}
// Updates the gravity filters; returns true while the gravity
// motion is in shake territory. Two detectors:
//  - SIGNED angular velocity, low-passed (tau 0.25 s): tremor is
//    zero-mean and cancels (an LP of |velocity| would rectify
//    P3's +/-3 deg 8 Hz tremor into a permanent ~1.2-1.7 rad/s
//    "shake" -- that misread fired handovers constantly). Wander
//    (<= ~0.45 rad/s) passes but stays under threshold; a real
//    swing (35 deg in 0.4 s = 1.5 rad/s) pokes through.
//  - Excursion: |phiLP now - phiLP ~0.6 s ago| > 0.5 rad, a
//    backstop that catches fast tilts even if the velocity LP
//    lags. Wander moves <= ~0.27 rad in 0.6 s.
static bool actGravShake(float frame) {
  float phi = atan2f(gDown.x, gDown.y);
  if (!gPhiInit) { gPhiLP = phi; gPhiPrev = phi; gPhiInit = true; }
  float inst = frame > 0 ? wrapA(phi - gPhiPrev) / frame : 0;
  gPhiPrev = phi;
  float kV = 1.0f - expf(-frame / 0.25f);
  gPhiVelS += kV * (inst - gPhiVelS);
  float kM = 1.0f - expf(-frame / 0.12f);
  gPhiVelLP += kM * (fabsf(inst) - gPhiVelLP);
  float kP = 1.0f - expf(-frame / 0.20f);
  gPhiLP += kP * wrapA(phi - gPhiLP);
  gPhiHist[gPhiHistI & 63] = gPhiLP;
  float old = gPhiHist[(gPhiHistI - 38) & 63];
  gExcMag = gPhiHistN > 38 ? fabsf(wrapA(gPhiLP - old)) : 0.0f;
  bool exc = gExcMag > 0.5f;
  gPhiHistI++;
  if (gPhiHistN < 1000) gPhiHistN++;
  if (getenv("ACT_DEBUG"))
    Serial.printf("[actdbg] phi %.2f velS %.2f velM %.2f exc %d\n",
                  phi, gPhiVelS, gPhiVelLP, (int)exc);
  return fabsf(gPhiVelS) > 1.05f || exc;
}

struct ActPoseIn {
  Vec hip;
  float torsoA;
  Vec foot[2];   // ankle targets (world)
  float footPitch[2];  // ankle pitch offset from floor-flat (walk toe-off etc.)
  Vec hand[2];   // wrist targets (world)
  float neck;    // neck rel angle (head lag already added)
  Vec elbowPref; // preferred elbow offset direction (world)
};
// FK/IK posing: writes every part's transform from the skeleton
// and zeroes velocities, so the physics world (and the renderer,
// and any later handover) sees exactly the performed pose. Legs
// use legIK's own two-bone math (reach 54 = 27+27, knee bends
// toward torso-local +x, flat ankle on the gravity floor); arms
// use the same solver shape (26+24) with an elbow-side preference.
static void actPose(const ActPoseIn& in) {
  float A = in.torsoA;
  phys::Body& torso = PB(P_TORSO);
  torso.p = in.hip + rotV(Vec(0, -27), A);
  torso.a = A;
  Vec neckP = torso.p + rotV(Vec(0, -27), A);  // torso-local anchor (0,-27)
  float neckA = fmaxf(-0.65f, fminf(0.65f, in.neck));  // phys limit +-0.7, margin
  float hA = A + neckA;
  PB(P_HEAD).p = neckP - rotV(Vec(0, 16), hA);
  PB(P_HEAD).a = hA;
  gJoints[J_NECK].target = neckA;
  for (int s = 0; s < 2; s++) {  // legs
    Vec hp = torso.p + rotV(Vec(s == 0 ? -8.0f : 8.0f, 27), A);
    Vec tgt = in.foot[s];
    float vx = tgt.x - hp.x, vy = tgt.y - hp.y;
    float c = cosf(A), sn = sinf(A);
    float px = vx * c + vy * sn, py = -vx * sn + vy * c;
    float rawD = hypotf(px, py);
    // Anatomical clamps (FW 100111; the phys joint limits from
    // buildWorld, which the kinematic layer previously ignored --
    // measured on FW 100110: knees folding to 2.68 rad and
    // ankles compensating to +-2.8 rad in the floor clips).
    // Knee: kneeRel = 2*acos(d/54) <= 2.1 requires d >= 26.9;
    // a closer target lands the foot at max anatomical bend
    // along its ray instead of folding past the limit.
    float d = fmaxf(26.9f, fminf(54.0f, rawD));
    float phi = atan2f(-px, py);
    float alpha = acosf(fmaxf(-1.0f, fminf(1.0f, d / 54.0f)));
    float hipRel = phi - alpha, kneeRel = 2 * alpha;
    // Hip: clamp to (-2.1, 0.9) by rotating the target ray, so
    // the chain (and the ankle placement below) stays consistent.
    hipRel = fmaxf(-2.1f, fminf(0.9f, hipRel));
    float phiEff = hipRel + alpha;
    float thA = A + hipRel;
    Vec K = hp + rotV(Vec(0, 27), thA);
    int thi = s == 0 ? P_THIGHL : P_THIGHR;
    int shi = s == 0 ? P_SHINL : P_SHINR;
    int foi = s == 0 ? P_FOOTL : P_FOOTR;
    PB(thi).p = hp + rotV(Vec(0, 14), thA);   // hip anchor local (0,-14)
    PB(thi).a = thA;
    float shA = thA + kneeRel;
    PB(shi).p = K + rotV(Vec(0, 14), shA);    // knee anchor local (0,-14)
    PB(shi).a = shA;
    float footWorld = atan2f(gTan.y, gTan.x);
    float ankRel = wrapA(footWorld - (A + hipRel + kneeRel)) + in.footPitch[s];
    // Ankle: the flat-foot compensation over a deeply folded leg
    // demanded up to +-2.8 rad; the joint only has +-0.7. The
    // foot points (toe/heel) instead of bending impossibly --
    // the ankle POSITION is unaffected.
    ankRel = fmaxf(-0.7f, fminf(0.7f, ankRel));
    float fA = A + hipRel + kneeRel + ankRel;
    // Place the foot at the ankle the IK actually reaches, not
    // at the raw target: a target beyond the 54 px leg reach
    // (a floor-branch flip throws one across the room in a
    // corner) would otherwise tear the ankle anchor by the
    // overshoot -- measured up to ~95 px of pivot error and a
    // visibly detached foot. The torso-frame ray at phiEff,
    // distance d (identical to scaling the raw target whenever
    // the hip clamp did not engage).
    Vec ank = hp + rotV(Vec(-d * sinf(phiEff), d * cosf(phiEff)), A);
    PB(foi).p = ank + rotV(Vec(0, 2), fA);
    PB(foi).a = fA;
    gJoints[s == 0 ? J_HIPL : J_HIPR].target = hipRel;
    gJoints[s == 0 ? J_KNEEL : J_KNEER].target = kneeRel;
    gJoints[s == 0 ? J_ANKL : J_ANKR].target = ankRel;
  }
  for (int s = 0; s < 2; s++) {  // arms
    Vec S = torso.p + rotV(Vec(s == 0 ? -17.0f : 17.0f, -21), A);  // torso-local (∓17,-21)
    Vec dv = in.hand[s] - S;
    float dl = hypotf(dv.x, dv.y);
    Vec dir = dl > 0.01f ? dv * (1.0f / dl) : gDown;
    // Elbow flexion cap (FW 100111): |elRel| = pi - (interior
    // angle at E), which grows as the wrist target nears the
    // shoulder; dc >= 21 keeps flexion <= ~2.28 rad (phys elbow
    // limit 2.3, with margin). A closer target lands the wrist
    // at 21 px along the ray (hand-near-face poses) instead of
    // folding the forearm back on the upper arm (measured 2.83).
    float dc = fmaxf(21.0f, fminf(49.5f, dl));
    Vec We = S + dir * dc;
    float cg = (26 * 26 + dc * dc - 24 * 24) / (2 * 26 * dc);
    float gam = acosf(fmaxf(-1.0f, fminf(1.0f, cg)));
    Vec cand[2] = {S + rotV(dir, gam) * 26.0f, S + rotV(dir, -gam) * 26.0f};
    int uai = s == 0 ? P_UARML : P_UARMR;
    int fai = s == 0 ? P_FARML : P_FARMR;
    auto branchOf = [&](Vec E, float& uaO, float& faO, float& elO) {
      Vec eD = (E - S) * (1.0f / 26.0f);
      uaO = atan2f(-eD.x, eD.y);
      Vec wD = (We - E) * (1.0f / 24.0f);
      faO = atan2f(-wD.x, wD.y);
      elO = wrapA(faO - uaO);
    };
    float uaC[2], faC[2], elC[2], penC[2];
    {
      // Forearm-capsule penetration of the torso capsule and
      // head circle per branch (the FW 100107 guard, kept as a
      // veto inside the branch choice below).
      Vec tA = torso.p + rotV(Vec(0, -12), A);
      Vec tB = torso.p + rotV(Vec(0, 12), A);
      Vec hC = neckP - rotV(Vec(0, 16), hA);
      for (int ci = 0; ci < 2; ci++) {
        branchOf(cand[ci], uaC[ci], faC[ci], elC[ci]);
        Vec c1, c2;
        phys::World::segSegClosest(cand[ci], We, tA, tB, c1, c2);
        float dT = 19.0f - hypotf(c2.x - c1.x, c2.y - c1.y);  // 15 + 4 radii
        Vec ab = We - cand[ci];
        float tt = dot(hC - cand[ci], ab) / fmaxf(1.0f, dot(ab, ab));
        tt = fmaxf(0.0f, fminf(1.0f, tt));
        Vec cp = cand[ci] + ab * tt;
        float dH = 21.0f - hypotf(hC.x - cp.x, hC.y - cp.y);  // 17 + 4 radii
        penC[ci] = fmaxf(0.0f, dT) + fmaxf(0.0f, dH);
      }
    }
    // Branch choice: elbow preference + penetration veto (the
    // FW 100107 scheme). A continuity-first rule was tried in
    // FW 100111 and REJECTED on visual evidence: seeded from the
    // idle fold, it carried the stretch/wave arms up the
    // fold-across branch (forearms hidden behind the head, hands
    // poking over it), while the preference scheme picks the
    // elbows-out branch those performances were keyframed for.
    // What actually made FW 100110's elbows sweep +-2.8 rad was
    // not the choice rule but the geometry: hand targets blend
    // straight past the shoulder, dc collapsed to ~8 px and the
    // flexion blew past the limit. The dc >= 21 cap above bounds
    // flexion to ~2.28 rad regardless of branch; switches during
    // a through-shoulder pass remain possible but are bounded
    // and brief (and were present in the approved FW 100108
    // emotes).
    int pick = 0;
    {
      float sc[2];
      for (int ci = 0; ci < 2; ci++) {
        sc[ci] = (cand[ci].x - S.x) * in.elbowPref.x
               + (cand[ci].y - S.y) * in.elbowPref.y;
        if (penC[ci] < penC[1 - ci] - 0.5f) sc[ci] += 1000.0f;
        else if (penC[1 - ci] < penC[ci] - 0.5f) sc[1 - ci] += 1000.0f;
      }
      pick = sc[1] > sc[0] ? 1 : 0;
    }
    Vec E = cand[pick];
    float ua = uaC[pick], fa = faC[pick];
    // Shoulder clamp (phys limit +-2.6; stretch measured 2.98):
    // rotate elbow + wrist rigidly about the shoulder back to
    // the limit. The elbow angle is preserved; the hand lands a
    // few px off target instead of the arm pointing impossible.
    float shRel = wrapA(ua - A);
    if (fabsf(shRel) > 2.6f) {
      float corr = (shRel > 0 ? 2.6f : -2.6f) - shRel;
      E = S + rotV(E - S, corr);
      We = S + rotV(We - S, corr);
      float elTmp;
      branchOf(E, ua, fa, elTmp);
    }
    // uarm-local shoulder anchor is (±2,-13), forearm-local
    // elbow anchor is (0,-13) -- place centres accordingly.
    PB(uai).p = S - rotV(Vec(s == 0 ? 2.0f : -2.0f, -13), ua);
    PB(uai).a = ua;
    Vec wDir = (We - E) * (1.0f / 24.0f);
    PB(fai).p = E + wDir * 13.0f;
    PB(fai).a = fa;
    gJoints[s == 0 ? J_SHL : J_SHR].target = wrapA(ua - A);
    gJoints[s == 0 ? J_ELL : J_ELR].target = wrapA(fa - ua);
  }
  for (auto& part : gParts) {
    phys::Body& b = gW.bodies[part.b];
    b.v = Vec(0, 0);
    b.w = 0;
  }
}

static int gActWhy = 0;  // 1 poke, 2 shake, 3 teleport guard
static void actEnterRagdoll(uint32_t now, bool poke) {
  Serial.printf("[act] ragdoll why=%d velS %.2f\n", gActWhy, gPhiVelS);
  for (int j = 0; j < 11; j++) gJoints[j].target = rel(gJoints[j]);
  // Limp: ~3% of stand stiffness, targets frozen at entry pose.
  static const float lk[11] = {3000, 2500, 2500, 2000, 2000, 25000,
                               25000, 25000, 25000, 20000, 20000};
  for (int j = 0; j < 11; j++) {
    phys::Joint& pj = gW.joints[gJoints[j].j];
    pj.stiff = lk[j];
    pj.damp = lk[j] * 0.033f;
  }
  gRootTau = 0;
  gPhiHotMs = 0;
  gActSettleMs = 0;
  if (poke) {
    static int pokeDir = 1;
    pokeDir = -pokeDir;
    phys::Body& tb = PB(P_TORSO);
    Vec r = tb.localToWorld(Vec(0, -24)) - tb.p;
    tb.applyImpulse(gTan * (6000.0f * pokeDir) + gUp * 500.0f, r);
    Serial.printf("[v10] poke dir=%d\n", pokeDir);
  }
  actEnter(ACT_RAGDOLL, now);
}

// Build the GETUP clip in performance space. Key 0 is the body's
// actual settled pose sampled from the physics state, so the
// clip starts exactly where the ragdoll left it. A body that
// settled on its feet gets a 0.6 s blend to IDLE instead of the
// full 3.6 s floor routine (FLAT -> TUCK -> KNEEL -> RISE ->
// STAND, timings from the staged get-up's phases).
static void actBuildClip() {
  gGetupWake = false;  // a ragdoll get-up is not a wake-up
  phys::Body& torso = PB(P_TORSO);
  Vec hipP = torso.p + rotV(Vec(0, 27), torso.a);
  float u0 = hipP.x * gTan.x + hipP.y * gTan.y;
  float lo, hi;
  floorExtent(lo, hi);
  u0 = fmaxf(lo + 20, fminf(hi - 20, u0));
  gActClipU0 = u0;
  gActHipPrev = hipP;  // teleport guard re-baseline: the clip
                       // legitimately starts where the body lies
  float ang0 = gravTilt();
  Vec headP = PB(P_HEAD).p;
  float s = ((headP.x - torso.p.x) * gTan.x + (headP.y - torso.p.y) * gTan.y) >= 0 ? 1.0f : -1.0f;
  gClipSide = s;
  ActKey& k0 = gActKeys[0];
  k0.t = 0; k0.du = 0;
  k0.h = heightAboveFloor(hipP);
  k0.ang = ang0;
  gClipHip0 = hipP;
  for (int sd = 0; sd < 2; sd++) {
    Vec ank = anklePos(sd);
    k0.fDu[sd] = (ank.x * gTan.x + ank.y * gTan.y) - u0;
    k0.fH[sd] = heightAboveFloor(ank);
    gClipFoot0[sd] = ank;
    Vec hp2 = PB(sd == 0 ? P_FARML : P_FARMR).localToWorld(Vec(0, 12));
    k0.hDu[sd] = (hp2.x * gTan.x + hp2.y * gTan.y) - u0;
    k0.hH[sd] = heightAboveFloor(hp2);
    gClipHand0[sd] = hp2;
  }
  k0.neck = rel(gJoints[J_NECK]);
  if (fabsf(ang0) < 0.5f) {  // stayed on its feet: short blend
    gActNKeys = 2;
    gActClipDur = 0.6f;
    ActKey& k1 = gActKeys[1];
    k1.t = 0.6f; k1.du = 0; k1.h = 60; k1.ang = 0;
    k1.fDu[0] = -8; k1.fDu[1] = 8; k1.fH[0] = k1.fH[1] = 6;
    k1.hDu[0] = -19; k1.hDu[1] = 19; k1.hH[0] = k1.hH[1] = 43;
    k1.neck = 0;
    return;
  }
  gActNKeys = 6;
  gActClipDur = 3.6f;
  auto K = [&](int i, float t, float h, float ang, float f0, float f1,
               float fh, float hd0, float hd1, float hh, float neck) {
    ActKey& k = gActKeys[i];
    k.t = t; k.du = 0; k.h = h; k.ang = ang;
    k.fDu[0] = f0; k.fDu[1] = f1; k.fH[0] = k.fH[1] = fh;
    k.hDu[0] = hd0; k.hDu[1] = hd1; k.hH[0] = k.hH[1] = hh;
    k.neck = neck;
  };
  K(1, 0.6f, 16.5f, s * 1.50f, -s * 46, -s * 58, 6, s * 2, -s * 14, 5, -s * 0.15f);    // FLAT
  K(2, 1.5f, 19.0f, s * 1.02f, -s * 16, -s * 34, 8, s * 14, s * 26, 2, 0.2f);           // TUCK (hands plant by the chest)
  K(3, 2.4f, 33.0f, s * 0.52f, -13, 11, 6, s * 18, s * 30, 2, 0.05f);                   // KNEEL/push (hands bear weight)
  K(4, 3.1f, 53.0f, s * 0.15f, -8, 8, 6, -16, 16, 26, 0);                               // RISE
  K(5, 3.6f, 60.0f, 0, -8, 8, 6, -19, 19, 43, 0);                                       // STAND (= IDLE)
  // Keep the angle interpolation on the short branch from K0.
  float d = gActKeys[1].ang - gActKeys[0].ang;
  float shift = d > (float)M_PI ? -2 * (float)M_PI : (d < -(float)M_PI ? 2 * (float)M_PI : 0);
  if (shift != 0)
    for (int i = 1; i < gActNKeys; i++) gActKeys[i].ang += shift;
}
// Push a point out of a capsule (segment a-b, keep-out radius
// rMin) along the closest-point direction; fb is the fallback
// direction if the point sits exactly on the axis.
static Vec clampOutSeg(Vec pt, Vec a, Vec b, float rMin, Vec fb) {
  Vec ab = b - a;
  float L2 = dot(ab, ab);
  float t = L2 > 0 ? phys::clampf(dot(pt - a, ab) / L2, 0.0f, 1.0f) : 0.0f;
  Vec cp = a + ab * t;
  Vec d = pt - cp;
  float dl = hypotf(d.x, d.y);
  if (dl >= rMin) return pt;
  if (dl < 1e-4f) {
    d = fb;
    dl = hypotf(d.x, d.y);
    if (dl < 1e-4f) { d = Vec(1, 0); dl = 1.0f; }
  }
  return cp + d * (rMin / dl);
}
// Keep a wrist target out of the torso capsule (r 15 + forearm
// r 4 + 1 margin) and the head circle (17 + 4 + 1). A hand
// planted beside the chest in a push-up sits right at the
// keep-out surface, which is exactly where it should rest.
static Vec actClampHandOut(Vec hand, Vec hip, float A, float neck, int sd) {
  Vec C = hip + rotV(Vec(0, -27), A);            // torso centre
  Vec ax = rotV(Vec(0, 1), A);
  Vec fb = rotV(Vec(sd == 0 ? -1.0f : 1.0f, 0), A);  // out to the hand's own side
  hand = clampOutSeg(hand, C - ax * 12.0f, C + ax * 12.0f, 20.0f, fb);
  Vec neckP = C + rotV(Vec(0, -27), A);
  Vec hc = neckP - rotV(Vec(0, 16), A + neck);
  Vec d = hand - hc;
  float dl = hypotf(d.x, d.y);
  if (dl < 22.0f) {
    if (dl < 1e-4f) d = fb;
    else d = d * (1.0f / dl);
    hand = hc + d * 22.0f;
  }
  return hand;
}

static void actClipPose(float t, ActPoseIn& in) {
  int i = 0;
  while (i < gActNKeys - 2 && t > gActKeys[i + 1].t) i++;
  const ActKey& a = gActKeys[i];
  const ActKey& b = gActKeys[i + 1];
  float u = ss01((t - a.t) / fmaxf(0.01f, b.t - a.t));
  auto L = [&](float x, float y) { return x + (y - x) * u; };
  // All clip keys are tangent offsets from the clip-start hip
  // point -- anchor the floor probes there (short rays, the
  // floor follows the body, no corner teleporting).
  in.hip = floorAtA(gClipHip0, L(a.du, b.du), L(a.h, b.h));
  in.torsoA = angForUp(frameUp(L(a.ang, b.ang)));
  for (int sd = 0; sd < 2; sd++) {
    in.foot[sd] = floorAtA(gClipHip0, L(a.fDu[sd], b.fDu[sd]), L(a.fH[sd], b.fH[sd]));
    in.hand[sd] = floorAtA(gClipHip0, L(a.hDu[sd], b.hDu[sd]), L(a.hH[sd], b.hH[sd]));
  }
  if (i == 0) {
    // Segment 0 blends from the EXACT sampled world points so
    // the clip starts precisely where physics left the body.
    in.hip = gClipHip0 + (in.hip - gClipHip0) * u;
    for (int sd = 0; sd < 2; sd++) {
      in.foot[sd] = gClipFoot0[sd] + (in.foot[sd] - gClipFoot0[sd]) * u;
      in.hand[sd] = gClipHand0[sd] + (in.hand[sd] - gClipHand0[sd]) * u;
    }
  }
  // The head LEADS the rise: sample the neck track ~0.15 s
  // ahead of the torso track.
  {
    float tn = fminf(t + 0.15f, gActClipDur);
    int j = 0;
    while (j < gActNKeys - 2 && tn > gActKeys[j + 1].t) j++;
    const ActKey& na = gActKeys[j];
    const ActKey& nb = gActKeys[j + 1];
    float un = ss01((tn - na.t) / fmaxf(0.01f, nb.t - na.t));
    in.neck = na.neck + (nb.neck - na.neck) * un + gHeadOff;
  }
  // During TUCK->KNEEL->RISE the hands are planted and pushing:
  // elbows point back toward the feet side and down, the
  // push-up branch of the arm IK. Other segments keep the
  // relaxed elbows-up preference.
  if (i >= 2 && i <= 3)
    in.elbowPref = gDown * 0.25f - gTan * (gClipSide * 0.85f);
  else
    in.elbowPref = gUp * 1.0f + gTan * 0.2f;
  // Self-collision clamp: wrists stay out of the torso capsule
  // and head circle. In segment 0 the clip still blends from the
  // ragdoll's actual (possibly tangled) hand positions, so the
  // clamp fades in with the blend instead of popping the hands
  // out of the body on the first clip frame.
  {
    float scale = (i == 0) ? u : 1.0f;
    for (int sd = 0; sd < 2; sd++) {
      Vec cl = actClampHandOut(in.hand[sd], in.hip, in.torsoA, in.neck, sd);
      in.hand[sd] = in.hand[sd] + (cl - in.hand[sd]) * scale;
    }
  }
}

static void actIdlePose(float frame, ActPoseIn& in) {
  gIdleT += frame;
  float t = gIdleT;
  float bob = 1.1f * sinf(2 * (float)M_PI * t / 3.4f);
  float sway = 1.8f * sinf(2 * (float)M_PI * t / 5.1f + 1.0f);
  // Weight shifting foot to foot: the hip sways +/-4 px over
  // an 8 s cycle while the feet stay planted in the world. The
  // pose helpers anchor on the PREVIOUS hip point, so the hip
  // gets only the per-tick sway increment and the feet get the
  // counter-compensation (-sway at the previous tick): their
  // absolute tangent coordinate then never moves (the squash
  // spread B is the one deliberate exception).
  float wsh = 4.0f * sinf(2 * (float)M_PI * t / 8.0f);
  if (!gSwayInit) { gSwayPrev = wsh; gSwayInit = true; }
  float dWsh = wsh - gSwayPrev, prevWsh = gSwayPrev;
  gSwayPrev = wsh;
  in.hip = floorAtA(gActHipPrev, dWsh, 59.2f + bob - gSquashX * 10.0f);
  in.torsoA = angForUp(frameUp(0.022f * sinf(2 * (float)M_PI * t / 4.3f)
                               + gLeanOff + wsh * 0.004f));
  float B = 8.0f + gSquashX * 3.0f;
  in.foot[0] = floorAtA(gActHipPrev, -B - prevWsh, 6);
  in.foot[1] = floorAtA(gActHipPrev, B - prevWsh, 6);
  Vec torsoP = in.hip + rotV(Vec(0, -27), in.torsoA);
  for (int sd = 0; sd < 2; sd++) {
    Vec S = torsoP + rotV(Vec(sd == 0 ? -17.0f : 17.0f, -21), in.torsoA);
    Vec hang = S + gDown * 43.0f + gTan * ((sd == 0 ? -3.0f : 3.0f) + sway * 0.8f);
    in.hand[sd] = hang;
  }
  // (The v9-era hand wave lives in the emote repertoire now --
  // see actEmotePose, EM_WAVE.)
  // Occasional head look-around: glance +/-0.2 rad, hold
  // ~1.5 s, every ~6-9 s, smoothstep in/out.
  float look = 0;
  if (gLookStartT < 0 && t > gLookNextT) { gLookStartT = t; gLookDir = -gLookDir; }
  if (gLookStartT >= 0) {
    float lt = t - gLookStartT;
    if (lt > 1.5f) {
      gLookStartT = -1;
      gLookNextT = t + 6.0f + 3.0f * fabsf(sinf(t * 0.37f));
    } else {
      look = 0.2f * gLookDir * ss01(fminf(lt / 0.3f, (1.5f - lt) / 0.3f));
    }
  }
  in.neck = gHeadOff + 0.03f * sinf(2 * (float)M_PI * t / 3.4f) + look;
  in.elbowPref = gDown * 0.6f - gTan * 0.4f;
}

// Ankle pitch over one foot's gait cycle (q in [0,1), swing on
// [0,SW), stance on [SW,1)): toe-off at the end of stance (heel
// rises, toe stays down), a relaxed toe through early swing,
// slight toe-up just before the plant, flat through stance.
// +pitch rotates the toe downward (see actPose).
static float walkFootPitch(float q, float SW) {
  if (q < SW) {
    if (q < 0.18f) return 0.50f - 0.35f * ss01(q / 0.18f);
    if (q < 0.30f) return 0.15f - 0.25f * ss01((q - 0.18f) / 0.12f);
    return -0.10f + 0.10f * ss01((q - 0.30f) / 0.08f);
  }
  if (q < 0.88f) return 0.0f;
  return 0.50f * ss01((q - 0.88f) / 0.12f);
}

static void actWalkPose(uint32_t now, float frame, ActPoseIn& in) {
  const float T = 1.1f;        // full gait cycle (2 steps)
  const float spd = 34.0f;     // root speed px/s (GA walk: ~18 px steps)
  const float stride = spd * T;
  const float clear = 8.0f;    // GA round-2 mean clearance 8.5
  float lo, hi;
  floorExtent(lo, hi);
  gActU = fmaxf(lo + 14, fminf(hi - 14, gActU));
  // Ease in/out: speed, cadence, stride and clearance all scale
  // with one envelope -- 0.5 s ramp up on entry, 0.35 s ramp
  // down once a stop has been requested (gWalkStopMs). At e=0
  // the stride is 0 and the feet sit at the idle stance, so
  // entering and leaving the walk no longer pops a foot.
  float e = gWalkStopMs ? 1.0f - (now - gWalkStopMs) / 350.0f
                        : fminf(1.0f, (now - gActMs) / 500.0f);
  e = fmaxf(0.0f, fminf(1.0f, e));
  float adv = 0;  // root advance this tick (anchored posing)
  float cyc = T, strd = stride * e, clr = 3.0f + 5.0f * e;
  bool turning = gActTurnMs != 0;
  float turnW = 0;
  if (turning) {
    float tp = (now - gActTurnMs) / 600.0f;
    if (tp >= 1) { gActTurnMs = 0; turning = false; }
    else {
      // Turn as two quick short steps in the NEW direction
      // (the direction flips at turn start) instead of the old
      // in-place beat: mini cycle, small stride, slow advance.
      turnW = sinf((float)M_PI * tp);
      cyc = 0.55f; strd = 13.0f; clr = 6.0f;
      adv = gActWalkDir * spd * 0.22f * frame;
      gActU += adv;
    }
  }
  if (!turning) {
    if ((gActWalkDir > 0 && gActU > hi - 45) || (gActWalkDir < 0 && gActU < lo + 45)) {
      gActTurnMs = now;  // wall ahead: step-turn, direction flips now
      gActWalkDir = -gActWalkDir;
      turning = true;
      turnW = 0;
      cyc = 0.55f; strd = 13.0f; clr = 6.0f;
      adv = gActWalkDir * spd * 0.22f * frame;
      gActU += adv;
    } else {
      adv = gActWalkDir * spd * e * frame;
      gActU += adv;
      gActWalkDist += spd * e * frame;
    }
  }
  gActWalkPh = fmodf(gActWalkPh + frame * (turning ? 1.0f : e) / cyc, 1.0f);
  float ph = gActWalkPh;
  in.hip = floorAtA(gActHipPrev, adv, 58.6f + 1.1f * e * sinf(4 * (float)M_PI * ph + 0.5f) - 1.5f * turnW);
  float roll = 0.05f * sinf(2 * (float)M_PI * ph) * (turning ? 0.4f : e) + 0.06f * turnW * gActWalkDir + gLeanOff;
  in.torsoA = angForUp(frameUp(roll));
  const float SW = 0.38f;  // swing fraction of each foot's cycle
  float duOf[2], hhOf[2];
  bool swingOf[2];
  for (int sd = 0; sd < 2; sd++) {
    float q = fmodf(ph + (sd ? 0.5f : 0.0f), 1.0f);
    float off, hh = 6;
    swingOf[sd] = q < SW;
    if (q < SW) {
      float p = q / SW;
      off = -strd / 2 + strd * (p * p * (3 - 2 * p));
      hh = 6 + clr * 0.5f * (1.0f - cosf(2 * (float)M_PI * p));
    } else {
      float p = (q - SW) / (1 - SW);
      off = strd / 2 - strd * p;  // stance: foot fixed in world
    }
    duOf[sd] = adv + (sd ? 8.0f : -8.0f) + gActWalkDir * off;
    hhOf[sd] = hh;
    in.foot[sd] = floorAtA(gActHipPrev, duOf[sd], hh);
    in.footPitch[sd] = walkFootPitch(q, SW);
  }
  // Self-collision: in 2D the swing foot cannot pass BESIDE the
  // stance leg, only over it -- when the swing foot's tangent
  // position crosses the stance foot's, hold it at least 8 px
  // above the stance ankle so it steps over the stance shin
  // instead of sweeping through it.
  if (swingOf[0] != swingOf[1]) {
    int sw = swingOf[0] ? 0 : 1, st = 1 - sw;
    if (fabsf(duOf[sw] - duOf[st]) < 14.0f && hhOf[sw] < hhOf[st] + 8.0f)
      in.foot[sw] = floorAtA(gActHipPrev, duOf[sw], hhOf[st] + 8.0f);
  }
  Vec torsoP = in.hip + rotV(Vec(0, -27), in.torsoA);
  for (int sd = 0; sd < 2; sd++) {
    Vec S = torsoP + rotV(Vec(sd == 0 ? -17.0f : 17.0f, -21), in.torsoA);
    float swing = (sd ? 1.0f : -1.0f) * 9.0f * sinf(2 * (float)M_PI * ph) * e * (1.0f - turnW);
    in.hand[sd] = S + gDown * 43.0f + gTan * (swing + (sd ? 3.0f : -3.0f));
  }
  in.neck = gHeadOff;
  in.elbowPref = gDown * 0.6f - gTan * 0.4f;
}

static float gActWalkPhi0 = 0;
static void actEnterWalk(uint32_t now) {
  float lo, hi;
  floorExtent(lo, hi);
  gActWalkDir = (hi - gActU >= gActU - lo) ? 1.0f : -1.0f;
  gActWalkT = 0;
  gActWalkPh = 0;
  gWalkStopMs = 0;
  gActWalkDist = 0;
  gActTurnMs = 0;
  gIdleCalmMs = 0;
  gActWalkPhi0 = atan2f(gDown.x, gDown.y);  // smoothed frame
  actEnter(ACT_WALK, now);
}

// Stumble: the mid-tier reaction. Entered when the gravity
// frame shifts fast enough that pure frame-following would
// look like the character is being carried, but far below
// ragdoll violence: a person on a lurching train leans into
// the lurch, throws both arms out and takes one or two quick
// catch steps downhill, then settles. All targets are offsets
// from the entry hip point (fixed anchor, clip-style), so the
// feet start exactly where they are.
static void actEnterStumble(uint32_t now, float dir) {
  gStumbleMs = now;
  gStumbleDir = dir;
  gStumblePhi0 = gPhiS;
  gStumbleCount++;
  gStumbleAnchorW = gActHipPrev;
  for (int sd = 0; sd < 2; sd++) gStumbleFootW[sd] = anklePos(sd);
  gIdleCalmMs = 0;
  gWalkStopMs = 0;
  gActTurnMs = 0;
  actEnter(ACT_STUMBLE, now);
  Serial.printf("[act] stumble n=%d dir=%.0f dphi %.2f om %.2f\n",
                gStumbleCount, dir, gDPhiS, gOmegaS);
}
static void actStumblePose(uint32_t now, ActPoseIn& in) {
  const float DUR = 1.15f;
  float t = (now - gStumbleMs) / 1000.0f;
  float s = gStumbleDir;
  float glide = 10.0f * ss01(t / 0.9f);                       // root glides downhill
  float dip = 3.5f * sinf((float)M_PI * fminf(t / 0.85f, 1.0f));  // crouch
  in.hip = floorAtA(gStumbleAnchorW, glide * s, 59.2f - dip);
  float lean = s * 0.22f * sinf((float)M_PI * fminf(t / 0.85f, 1.0f));
  in.torsoA = angForUp(frameUp(lean + gLeanOff * 0.5f));
  int dh = s > 0 ? 1 : 0, oh = 1 - dh;  // downhill / uphill foot
  const float base[2] = {-8.0f, 8.0f};
  float duA[2], liftA[2], settleA = ss01((t - 0.82f) / 0.30f);
  for (int sd = 0; sd < 2; sd++) {
    float t0 = sd == dh ? 0.06f : 0.42f;  // downhill foot steps first
    float p = ss01((t - t0) / 0.40f);
    liftA[sd] = sinf((float)M_PI * fmaxf(0.0f, fminf((t - t0) / 0.40f, 1.0f)));
    float stepped = base[sd] + s * 19.0f * p;                  // catch step downhill
    duA[sd] = stepped + (glide + base[sd] - stepped) * settleA;  // re-form stance
  }
  // Self-collision: the catch steps preserve left/right order by
  // construction; keep it as a hard guarantee (min separation).
  if (duA[0] > duA[1] - 10.0f) {
    float sh = (duA[0] - (duA[1] - 10.0f)) * 0.5f;
    duA[0] -= sh;
    duA[1] += sh;
  }
  for (int sd = 0; sd < 2; sd++) {
    Vec tgt = floorAtA(gStumbleAnchorW, duA[sd], 6.0f + 10.0f * liftA[sd] * (1.0f - settleA));
    float b = ss01(t / 0.22f);  // start from the actual feet
    in.foot[sd] = gStumbleFootW[sd] + (tgt - gStumbleFootW[sd]) * b;
    in.footPitch[sd] = 0.3f * liftA[sd] * (1.0f - settleA);
  }
  // Arms out to the sides for balance, then back to the hang.
  Vec torsoP = in.hip + rotV(Vec(0, -27), in.torsoA);
  float armEnv = ss01(fminf(t / 0.15f, (0.95f - t) / 0.30f));
  for (int sd = 0; sd < 2; sd++) {
    Vec S = torsoP + rotV(Vec(sd == 0 ? -17.0f : 17.0f, -21), in.torsoA);
    Vec hang = S + gDown * 43.0f + gTan * (sd ? 3.0f : -3.0f);
    Vec out = S + gTan * (sd ? 30.0f : -30.0f) + gUp * 10.0f;
    in.hand[sd] = hang + (out - hang) * armEnv;
  }
  in.neck = gHeadOff + lean * 0.4f;
  in.elbowPref = gDown * 0.8f;
}

// Emote scheduling: interval between autonomous emotes, in
// gIdleT seconds. ACT_EMOTE_DT (harness only) pins it for
// capture/counting; the device default is a fresh 15-35 s roll.
static float actEmoteInterval() {
  static float knob = -1;
  if (knob < 0) {
    const char* e = getenv("ACT_EMOTE_DT");
    knob = e ? (float)atof(e) : 0.0f;
  }
  if (knob > 0) return knob;
  return 15.0f + 20.0f * actRand();
}
static bool actEmoteCycle() {
  static int c = -1;
  if (c < 0) c = getenv("ACT_EMOTE_CYCLE") ? 1 : 0;
  return c != 0;
}
// Weighted pick. ACT_EMOTE_CYCLE walks the repertoire in
// order so a capture can show every emote. (A jump-spin was
// tried and dropped: pivoting a full 2pi turn around the hip
// swept the head through the floor region and read as falling
// over and rolling, not as a pirouette.)
static int actPickEmote() {
  if (actEmoteCycle()) return (gEmoteCycleIdx++) % EM_COUNT;
  float r = actRand() * 100.0f;
  if (r < 24) return EM_WAVE;
  if (r < 46) return EM_BOW;
  if (r < 68) return EM_STRETCH;
  if (r < 85) return EM_HOP;
  return EM_NOD;
}
static void actEnterEmote(uint32_t now, int which, bool autonomous) {
  gEmote = which;
  gEmoteDur = kEmoteDur[which];
  gEmoteFlags = 0;
  gIdleCalmMs = 0;  // walk entry waits for the emote to finish
  if (autonomous) gEmoteNextT = gIdleT + gEmoteDur + actEmoteInterval();
  actEnter(ACT_EMOTE, now);
  Serial.printf("[act] emote %s\n", kEmoteNames[which]);
}
// One emote tick: the idle base pose (planted feet, breathing,
// weight shift) with the emote's own keyframed modifications on
// top. All offsets are in the smoothed gravity frame.
static void actEmotePose(uint32_t now, float frame, ActPoseIn& in) {
  actIdlePose(frame, in);
  float te = (now - gActMs) / 1000.0f;
  auto shoulderOf = [&](int sd) {
    Vec tp = in.hip + rotV(Vec(0, -27), in.torsoA);
    return tp + rotV(Vec(sd == 0 ? -17.0f : 17.0f, -21), in.torsoA);
  };
  auto bump = [&](float x) {
    return (x >= 0.0f && x <= 1.0f) ? sinf((float)M_PI * x) : 0.0f;
  };
  auto torsoOff = [&]() { return wrapA(in.torsoA - angForUp(gUp)); };
  switch (gEmote) {
    case EM_WAVE: {
      float env = ss01(fminf(te / 0.25f, (gEmoteDur - te) / 0.25f));
      Vec S = shoulderOf(1);
      Vec wave = S + gUp * 22.0f + gTan * (8.0f + 5.5f * sinf(2 * (float)M_PI * 2.4f * te));
      in.hand[1] = in.hand[1] + (wave - in.hand[1]) * env;
      in.neck += 0.10f * env;
      break;
    }
    case EM_BOW: {
      // Pitch ~0.5 rad over 0.45 s, hold 0.4 s, return over
      // 0.85 s. Arms re-hang from the pitched shoulders (they
      // stay vertical, drifting slightly back), hip dips 3 px
      // for knee slack, head counter-rotates a fraction of the
      // pitch (the head-lag spring adds the rest of the lag).
      float e = te < 0.45f ? ss01(te / 0.45f)
                : (te < 0.85f ? 1.0f : 1.0f - ss01((te - 0.85f) / 0.85f));
      in.torsoA = angForUp(frameUp(torsoOff() + 0.5f * e));
      in.hip = in.hip + gDown * (3.0f * e);
      for (int sd = 0; sd < 2; sd++) {
        Vec S = shoulderOf(sd);
        in.hand[sd] = S + gDown * 43.0f + gTan * ((sd == 0 ? -3.0f : 3.0f) - 4.0f * e);
      }
      in.neck += -0.18f * e;
      break;
    }
    case EM_STRETCH: {
      // Both arms overhead, body extends: hip and ankles rise
      // 4 px together (leg geometry unchanged) with a strong
      // toe-down ankle pitch = on tiptoes, slight back arch.
      float e = ss01(fminf(te / 0.45f, (gEmoteDur - te) / 0.45f));
      in.hip = in.hip + gUp * (4.0f * e);
      in.torsoA = angForUp(frameUp(torsoOff() - 0.07f * e));
      float swayA = 1.5f * sinf(2 * (float)M_PI * (te - 0.45f) / 0.9f) * e;
      for (int sd = 0; sd < 2; sd++) {
        in.foot[sd] = in.foot[sd] + gUp * (4.0f * e);
        in.footPitch[sd] = 0.45f * e;
        Vec S = shoulderOf(sd);
        Vec up = S + gUp * 46.0f + gTan * ((sd == 0 ? 4.0f : -4.0f) + swayA);
        in.hand[sd] = in.hand[sd] + (up - in.hand[sd]) * e;
      }
      in.neck += 0.10f * e;
      break;
    }
    case EM_HOP: {
      // Posed jump (NOT the abolished un-wedge hop -- no
      // physics impulse, the root is keyframed): crouch
      // anticipation, airborne with tucked legs, land on the
      // same tangent spots into the settle squash.
      float crouch = bump(te / 0.25f);
      float air = bump((te - 0.25f) / 0.40f);
      in.hip = in.hip + gUp * (18.0f * air - 6.0f * crouch);
      for (int sd = 0; sd < 2; sd++) {
        in.foot[sd] = in.foot[sd] + gUp * (13.0f * air);
        in.footPitch[sd] = 0.35f * air;
        Vec S = shoulderOf(sd);
        Vec back = in.hand[sd] - gTan * (6.0f * crouch);
        Vec up = S + gTan * (sd == 0 ? -22.0f : 22.0f) + gUp * 16.0f;
        in.hand[sd] = back + (up - back) * air;
      }
      if (te >= 0.65f && !(gEmoteFlags & 1)) {
        gEmoteFlags |= 1;
        gSquashV = 9.0f;  // landing squash
      }
      break;
    }
    case EM_NOD: {
      float fade = bump(te / gEmoteDur);
      float nod = (0.5f - 0.5f * cosf(2 * (float)M_PI * 2.0f * te / gEmoteDur)) * fade;
      in.neck += 0.26f * nod;
      in.torsoA = angForUp(frameUp(torsoOff() + 0.05f * nod));
      in.hip = in.hip + gDown * (1.5f * nod);
      break;
    }
    default: break;
  }
}

// Sleep entry: sample the current pose (segment 0 of the
// lie-down blends from the exact points, like the GETUP clip),
// pick the lying side toward the roomier half of the floor,
// and drift the root during the lie-down if the body is too
// close to a wall for the ~100 px lying span (head ~62 px one
// way, feet ~55 px the other).
static void actEnterSleep(uint32_t now) {
  phys::Body& torso = PB(P_TORSO);
  Vec hipP = torso.p + rotV(Vec(0, 27), torso.a);
  gSleepAnchorW = hipP;
  gSleepAng0 = wrapA(torso.a - angForUp(gUp));
  for (int sd = 0; sd < 2; sd++) {
    gSleepFoot0[sd] = anklePos(sd);
    gSleepHand0[sd] = PB(sd == 0 ? P_FARML : P_FARMR).localToWorld(Vec(0, 12));
  }
  float u = hipP.x * gTan.x + hipP.y * gTan.y;
  float lo, hi;
  floorExtent(lo, hi);
  float s = (hi - u >= u - lo) ? 1.0f : -1.0f;
  gSleepSide = s;
  float uT = u;
  if (s > 0) { uT = fminf(u, hi - 62.0f); uT = fmaxf(uT, lo + 55.0f); }
  else       { uT = fmaxf(u, lo + 62.0f); uT = fminf(uT, hi - 55.0f); }
  float d = uT - u;
  gSleepDrift = d;
  SleepKey& k0 = gSleepKeys[0];  // stand (entry pose)
  k0.t = 0; k0.hipDu = 0; k0.hipH = 59.2f; k0.ang = gSleepAng0;
  k0.fDu[0] = -8; k0.fDu[1] = 8; k0.fH = 6;
  k0.hDu[0] = -20; k0.hDu[1] = 20; k0.hH = 64; k0.neck = 0;
  SleepKey& k1 = gSleepKeys[1];  // sit: feet forward, hands plant beside hips
  k1.t = 0.55f; k1.hipDu = d * 0.3f; k1.hipH = 25; k1.ang = s * 0.55f;
  k1.fDu[0] = d * 0.3f + s * 16; k1.fDu[1] = d * 0.3f + s * 27; k1.fH = 6;
  k1.hDu[0] = d * 0.3f - 15; k1.hDu[1] = d * 0.3f + 15; k1.hH = 10; k1.neck = 0.05f;
  SleepKey& k2 = gSleepKeys[2];  // lie on the side, legs extended away from the head
  k2.t = 1.2f; k2.hipDu = d; k2.hipH = 17; k2.ang = s * 1.42f;
  k2.fDu[0] = d - s * 50; k2.fDu[1] = d - s * 44; k2.fH = 7;
  int hs = s > 0 ? 1 : 0;  // head-side hand rests up by the face
  k2.hDu[hs] = d + s * 38; k2.hDu[1 - hs] = d + s * 8;
  k2.hH = 10; k2.neck = 0;
  gSleepStirNext = 45.0f + 40.0f * actRand();
  gSleepStirStart = -1;
  gIdleCalmMs = 0;
  gBrightTgt = 25.0f;  // dim to ~10%
  gSleepDim = true;
  actEnter(ACT_SLEEP, now);
  Serial.println("[act] sleep on");
}

// One sleep tick. Phase A (first 1.2 s): the baked lie-down
// keys, anchored on the entry hip point. Steady state: the
// lying pose anchored on the previous hip (idle-style), so a
// slowly rolling gravity frame re-plants the sleeper on the
// new floor by itself -- it never stands up, never ragdolls.
// Motion is breathing only (~4.5 s, ~1 px, quieter than idle)
// plus a rare tiny stir every 40-80 s.
static void actSleepPose(uint32_t now, ActPoseIn& in) {
  float t = (now - gActMs) / 1000.0f;
  float s = gSleepSide;
  if (t < 1.2f) {
    int i = t < gSleepKeys[1].t ? 0 : 1;
    const SleepKey& a = gSleepKeys[i];
    const SleepKey& b = gSleepKeys[i + 1];
    float u = ss01((t - a.t) / fmaxf(0.01f, b.t - a.t));
    auto L = [&](float x, float y) { return x + (y - x) * u; };
    in.hip = floorAtA(gSleepAnchorW, L(a.hipDu, b.hipDu), L(a.hipH, b.hipH));
    in.torsoA = angForUp(frameUp(L(a.ang, b.ang)));
    for (int sd = 0; sd < 2; sd++) {
      in.foot[sd] = floorAtA(gSleepAnchorW, L(a.fDu[sd], b.fDu[sd]), L(a.fH, b.fH));
      in.hand[sd] = floorAtA(gSleepAnchorW, L(a.hDu[sd], b.hDu[sd]), L(a.hH, b.hH));
      in.footPitch[sd] = 0.45f * ss01((t - 0.55f) / 0.65f);
    }
    in.neck = L(a.neck, b.neck) + gHeadOff;
    if (i == 0) {  // start exactly where the body was
      for (int sd = 0; sd < 2; sd++) {
        in.foot[sd] = gSleepFoot0[sd] + (in.foot[sd] - gSleepFoot0[sd]) * u;
        in.hand[sd] = gSleepHand0[sd] + (in.hand[sd] - gSleepHand0[sd]) * u;
      }
    }
  } else {
    float st = t - 1.2f;
    float br = sinf(2 * (float)M_PI * st / 4.5f);  // breathing phase
    float stirEnv = 0;
    if (gSleepStirStart < 0 && st > gSleepStirNext) {
      gSleepStirStart = st;
      gSleepStirDir = -gSleepStirDir;
    }
    if (gSleepStirStart >= 0) {
      float p = (st - gSleepStirStart) / 1.4f;
      if (p >= 1) {
        gSleepStirStart = -1;
        gSleepStirNext = st + 40.0f + 40.0f * actRand();
      } else stirEnv = sinf((float)M_PI * p);
    }
    in.hip = floorAtA(gActHipPrev, 0, 17.0f + 0.9f * br);
    in.torsoA = angForUp(frameUp(s * 1.42f + 0.012f * br));
    in.foot[0] = floorAtA(gActHipPrev, -s * 50.0f, 7);
    in.foot[1] = floorAtA(gActHipPrev, -s * 44.0f, 7);
    in.footPitch[0] = in.footPitch[1] = 0.45f;
    int hs = s > 0 ? 1 : 0;
    in.hand[hs] = floorAtA(gActHipPrev, s * (38.0f + 7.0f * stirEnv * gSleepStirDir), 10);
    in.hand[1 - hs] = floorAtA(gActHipPrev, s * 8.0f, 9);
    in.neck = gHeadOff + 0.02f * sinf(2 * (float)M_PI * st / 4.5f - 0.5f)
              + 0.16f * stirEnv * gSleepStirDir;
  }
  in.elbowPref = gDown * 0.6f - gTan * 0.4f;
}

// Wake-up clip: the GETUP clip machinery with wake keys --
// lie -> sit up -> crouch -> stand in 1.6 s, starting from the
// sleeper's actual posed points. Played as ACT_GETUP with
// gGetupWake set (no shake-ragdoll, stretch flourish at the
// end -- see actFrameInner).
static void actBuildWakeClip() {
  phys::Body& torso = PB(P_TORSO);
  Vec hipP = torso.p + rotV(Vec(0, 27), torso.a);
  float u0 = hipP.x * gTan.x + hipP.y * gTan.y;
  float lo, hi;
  floorExtent(lo, hi);
  u0 = fmaxf(lo + 20, fminf(hi - 20, u0));
  gActClipU0 = u0;
  gActHipPrev = hipP;  // teleport guard re-baseline
  gClipHip0 = hipP;
  float s = gSleepSide;
  gClipSide = s;
  ActKey& k0 = gActKeys[0];
  k0.t = 0; k0.du = 0;
  k0.h = heightAboveFloor(hipP);
  k0.ang = gravTilt();
  for (int sd = 0; sd < 2; sd++) {
    Vec ank = anklePos(sd);
    k0.fDu[sd] = (ank.x * gTan.x + ank.y * gTan.y) - u0;
    k0.fH[sd] = heightAboveFloor(ank);
    gClipFoot0[sd] = ank;
    Vec hp2 = PB(sd == 0 ? P_FARML : P_FARMR).localToWorld(Vec(0, 12));
    k0.hDu[sd] = (hp2.x * gTan.x + hp2.y * gTan.y) - u0;
    k0.hH[sd] = heightAboveFloor(hp2);
    gClipHand0[sd] = hp2;
  }
  k0.neck = rel(gJoints[J_NECK]);
  gActNKeys = 4;
  gActClipDur = 1.6f;
  auto K = [&](int i, float t, float h, float ang, float f0, float f1,
               float fh, float hd0, float hd1, float hh, float neck) {
    ActKey& k = gActKeys[i];
    k.t = t; k.du = 0; k.h = h; k.ang = ang;
    k.fDu[0] = f0; k.fDu[1] = f1; k.fH[0] = k.fH[1] = fh;
    k.hDu[0] = hd0; k.hDu[1] = hd1; k.hH[0] = k.hH[1] = hh;
    k.neck = neck;
  };
  K(1, 0.7f, 25.0f, s * 0.55f, s * 16, s * 27, 6, -15, 15, 10, 0.05f);  // sit up
  K(2, 1.25f, 42.0f, s * 0.18f, -8, 8, 6, -17, 17, 30, 0);              // crouch
  K(3, 1.6f, 60.0f, 0, -8, 8, 6, -19, 19, 43, 0);                       // stand
  float d = gActKeys[1].ang - gActKeys[0].ang;
  float shift = d > (float)M_PI ? -2 * (float)M_PI : (d < -(float)M_PI ? 2 * (float)M_PI : 0);
  if (shift != 0)
    for (int i = 1; i < gActNKeys; i++) gActKeys[i].ang += shift;
}
static void actEnterWake(uint32_t now) {
  Serial.println("[act] sleep off (wake)");
  gBrightTgt = 255.0f;  // restore full brightness (ramps up)
  gSleepDim = false;
  gPhiHotMs = 0;  // the waking shake is consumed, not an attack
  gIdleCalmMs = 0;
  // Detector cooldown covering the clip + ~1.2 s: the shake's
  // return leg and the excursion window's tail are still
  // "extreme" on paper when the clip ends, and the character
  // just woke up -- it should stand there blinking, not get
  // ragdolled by the echo of the event that woke it.
  gWakeCalmUntil = now + 2800;
  // Re-sync the posing frame to the RAW gravity: asleep, the
  // frame followed at tau 0.9 s, so a waking shake leaves it
  // mid-excursion, and its swing back to true was misread by
  // the (awake) stumble detector as a fresh violent event --
  // measured: shake wake -> clip -> idle -> stumble -> rolled
  // -> ragdoll. The clip blends from the actual body points,
  // so snapping the frame here is invisible.
  {
    float gl = hypotf(gGrav.x, gGrav.y);
    if (gl > 1e-6f) gADn = gGrav * (1.0f / gl);
    gPhiSInit = false;  // re-baseline the frame statistics
    gOmegaS = 0;
    gDPhiS = 0;
    // Same for the RAW shake detector: its 0.6 s excursion
    // window still reads "extreme" for ~0.5 s after the shake
    // ends, which outlasts the 1.6 s wake clip and ragdolled
    // the freshly-woken character (measured: why=2 at velS
    // -0.69, i.e. pure excursion tail). The shake was the
    // wake signal; consume it fully.
    float phi = atan2f(gGrav.x, gGrav.y);
    gPhiLP = phi;
    gPhiPrev = phi;
    gPhiVelS = 0;
    gPhiVelLP = 0;
    gExcMag = 0;
    for (int i = 0; i < 64; i++) gPhiHist[i] = phi;
    gPhiHistN = 0;
  }
  actBuildWakeClip();
  stiffStand();  // consistent stiffness for the next handover
  gGetupWake = true;
  actEnter(ACT_GETUP, now);
}

// One acting tick (inner; runs under the smoothed frame -- see
// the actFrame wrapper). Returns via gAct whether the shared
// step loop should run physics this frame (ragdoll only).
static void actFrameInner(uint32_t now, float frame, bool shake) {
  if (!gActInit) {
    gActInit = true;
    gRandS = 0x9E3779B9u ^ (uint32_t)(now * 2654435761u);
    gEmoteNextT = actEmoteInterval();
    actSyncU();
    gActHipPrev = PB(P_TORSO).p + rotV(Vec(0, 27), PB(P_TORSO).a);
    actEnter(ACT_IDLE, now);
  }
  gActFade = (gFadeUntil && now < gFadeUntil);
  if (gAct == ACT_RAGDOLL) {
    // Pure ragdoll (limp joints, frozen targets): wait for the
    // body to settle, then hand it to the GETUP clip. A wedged
    // rocking body may never read as settled -- the 7 s timeout
    // starts the clip anyway, and the clip cannot wedge.
    phys::Body& tb = PB(P_TORSO);
    if (!isfinite(tb.p.x) || !isfinite(tb.p.y)) {
      buildWorld();
      gFadeUntil = now + 300;
      Serial.println("[v10] fade respawn (NaN)");
      actSyncU();
      actEnter(ACT_IDLE, now);
      return;
    }
    float mv = 0, mw = 0;
    for (auto& part : gParts) {
      phys::Body& b = gW.bodies[part.b];
      float sp = hypotf(b.v.x, b.v.y);
      if (sp > mv) mv = sp;
      if (fabsf(b.w) > mw) mw = fabsf(b.w);
    }
    if (mv < 45.0f && mw < 1.6f) {
      if (!gActSettleMs) gActSettleMs = now;
    } else gActSettleMs = 0;
    if ((gActSettleMs && now - gActSettleMs > 700) || now - gActMs > 5000) {
      actBuildClip();
      stiffStand();  // consistent stiffness for the next handover
      actEnter(ACT_GETUP, now);
    }
    return;
  }
  actBrightTick(frame);
  if (shake) gPhiHotMs += (uint32_t)(frame * 1000.0f);
  else gPhiHotMs = 0;
  bool pressed = M5.BtnA.wasPressed();
  bool sleepTgl = actBtnBToggle(frame);
  // Tiered handover (FW 100106): a poke or a genuinely violent
  // frame motion goes straight to ragdoll. A merely FAST frame
  // shift (the P3 step tilts peak |velS| ~1.3) first buys a
  // stumble; it escalates only if the motion turns extreme
  // (|velS| > 2.3 or excursion > 0.9), the frame keeps rolling
  // away mid-stumble, or shake persists past the stumble.
  bool extreme = fabsf(gPhiVelS) > 2.3f || gExcMag > 0.9f;
  // Sleep is checked BEFORE the ragdoll handover: asleep, a
  // BtnA press, a BtnB hold or a hard shake WAKE the character
  // (sit-up clip, no ragdoll). During the wake clip a shake
  // never ragdolls (the waking shake's own return step is
  // just as fast as its onset -- measured: it re-tripped the
  // handover at clip t~0.9 s), and a poke is ignored for the
  // first 0.9 s (the press that woke it, or a fumble).
  bool inWakeClip = gGetupWake && gAct == ACT_GETUP;
  bool wakeGrace = inWakeClip && (now - gActMs < 900);
  bool postWake = now < gWakeCalmUntil;
  if (gAct == ACT_SLEEP) {
    if (pressed || sleepTgl || extreme) {
      actEnterWake(now);
#ifdef VOICE
      if (pressed) voiceSayChecked("こんにちは");  // BtnA wake-up greeting
#endif
    }
  } else if ((pressed && !wakeGrace) || (extreme && !inWakeClip && !postWake)) {  // handover to physics
    gActWhy = pressed ? 1 : 2;
    actEnterRagdoll(now, pressed);
#ifdef VOICE
    if (pressed) voiceSayChecked("こんにちは");  // BtnA poke greeting (FW 100113)
#endif
    return;
  }
  // Settle-squash spring (kicked on GETUP -> IDLE in actEnter).
  gSquashV += (-260.0f * gSquashX - 16.0f * gSquashV) * frame;
  gSquashX += gSquashV * frame;
  if (gSquashX < -0.2f) gSquashX = -0.2f;
  ActPoseIn in;
  in.footPitch[0] = in.footPitch[1] = 0;
  if (gAct == ACT_SLEEP) {
    actSleepPose(now, in);
  } else if (gAct == ACT_STUMBLE) {
    float t = (now - gStumbleMs) / 1000.0f;
    bool rolled = fabsf(wrapA(gPhiS - gStumblePhi0)) > 0.8f;
    bool badEnd = gPhiHotMs > 400 || fabsf(gPhiVelS) > 1.05f || gExcMag > 0.5f;
    if (rolled || (t >= 1.15f && badEnd)) {
      gActWhy = 2;
      actEnterRagdoll(now, false);
      return;
    }
    if (t >= 1.15f) {
      gStumbleEndMs = now;
      actSyncU();
      actEnter(ACT_IDLE, now);
      actIdlePose(frame, in);
    } else {
      actStumblePose(now, in);
    }
  } else if (gAct == ACT_IDLE || gAct == ACT_WALK || gAct == ACT_EMOTE) {
    // Stumble triggers: T1 = the raw signed-LP velocity
    // crossing the old ragdoll threshold (a fast shift, caught
    // early); T2 = the smoothed frame moving > ~14 deg within
    // 0.4 s with real speed (a medium shift, caught mid-event).
    // Tremor (zero-mean, smoothed away) and slow wander
    // (<= ~0.45 rad/s, <= ~0.17 rad per 0.4 s) stay under both.
    // An emote is interrupted by a stumble trigger exactly like
    // idle/walk are (pokes and extreme shakes already returned
    // to ragdoll above, for every performed state).
    bool trig = false;
    float dir = 0;
    if (fabsf(gPhiVelS) > 1.05f) { trig = true; dir = gPhiVelS > 0 ? 1.0f : -1.0f; }
    else if (fabsf(gDPhiS) > 0.24f && fabsf(gOmegaS) > 0.30f) { trig = true; dir = gDPhiS > 0 ? 1.0f : -1.0f; }
    if (trig && !postWake && now - gStumbleEndMs > 600) {
      actEnterStumble(now, dir);
      actStumblePose(now, in);
    } else if (gPhiHotMs > 80 && !postWake) {  // backstop (excursion-only events)
      gActWhy = 2;
      actEnterRagdoll(now, false);
      return;
    } else if (gAct == ACT_EMOTE) {
      float te = (now - gActMs) / 1000.0f;
      if (sleepTgl) {  // BtnB hold interrupts the emote: bedtime
        actEnterSleep(now);
        actSleepPose(now, in);
      } else if (te >= gEmoteDur) {
        actEnter(ACT_IDLE, now);
        actIdlePose(frame, in);
      } else {
        actEmotePose(now, frame, in);
      }
    } else if (gAct == ACT_IDLE) {
      // Sleep toggle wins over emotes and walking: bedtime.
      if (sleepTgl) {
        actEnterSleep(now);
        actSleepPose(now, in);
      }
      // Emotes: due every ~15-35 s of idle time, only while
      // calm. A due emote wins over walk entry -- the walk is
      // postponed until the emote finishes (actEnterEmote also
      // resets the calm timer).
      else if (gIdleT >= gEmoteNextT && fabsf(gPhiVelS) < 0.55f) {
        actEnterEmote(now, actPickEmote(), true);
        actEmotePose(now, frame, in);
      } else {
        actIdlePose(frame, in);
        // Calm = gravity not swinging (wander up to ~0.45 rad/s
        // is fine -- the kinematic walker re-plants continuously).
        if (actAutoWalk() && fabsf(gPhiVelS) < 0.55f) {
          if (!gIdleCalmMs) gIdleCalmMs = now;
          if (now - gIdleCalmMs > 6000) actEnterWalk(now);
        } else gIdleCalmMs = 0;
      }
    } else {  // ACT_WALK
      // Sleep toggle: wind the stroll down first (the ramp
      // re-plants the feet at the idle stance), then lie down
      // instead of idling.
      if (sleepTgl && !gWalkStopMs) { gWalkStopMs = now; gSleepPending = true; }
      // Walking in a tilting frame is out of scope: if the hand
      // has rotated the (smoothed) gravity > ~24 deg away from
      // where the walk started, or the stroll cap hits, wind
      // the walk down (0.35 s ramp) and re-plant as IDLE.
      float phiNow = atan2f(gDown.x, gDown.y);
      if (!gWalkStopMs && fabsf(wrapA(phiNow - gActWalkPhi0)) > 0.42f) gWalkStopMs = now;
      if (!gWalkStopMs && now - gActMs > 60000) gWalkStopMs = now;
      if (gWalkStopMs && now - gWalkStopMs >= 350) {
        if (gSleepPending) {
          gSleepPending = false;
          actEnterSleep(now);
          actSleepPose(now, in);
        } else {
          actSyncU();
          actEnter(ACT_IDLE, now);
          actIdlePose(frame, in);
        }
      } else {
        actWalkPose(now, frame, in);
      }
    }
  } else {  // ACT_GETUP
    if (gPhiHotMs > 80 && !gGetupWake) {
      gActWhy = 2;
      actEnterRagdoll(now, false);
      return;
    }
    float t = (now - gActMs) / 1000.0f;
    if (t >= gActClipDur) {
      gActU = gActClipU0;
      // Wake-up: half the time it ends in a big stretch.
      if (gGetupWake) {
        gGetupWake = false;
        gPhiHotMs = 0;  // the waking shake's hot time must not
                        // trip the IDLE shake backstop next tick
        if (actRand() < 0.5f) {
          actEnterEmote(now, EM_STRETCH, false);
          actEmotePose(now, frame, in);
        } else {
          actEnter(ACT_IDLE, now);
          actIdlePose(frame, in);
        }
      }
      // Flourish: 30% of get-ups end in a little "phew, I'm up"
      // emote (stretch or nod) instead of plain idle. Does not
      // touch the autonomous emote schedule.
      else if (actRand() < 0.30f) {
        actEnterEmote(now, actRand() < 0.5f ? EM_STRETCH : EM_NOD, false);
        actEmotePose(now, frame, in);
      } else {
        actEnter(ACT_IDLE, now);
        actIdlePose(frame, in);
      }
    } else {
      actClipPose(t, in);
    }
  }
  // Self-collision clamps for the performed states (GETUP
  // clamps its own hands inside actClipPose, faded in over
  // segment 0): wrists stay out of the torso capsule and head
  // circle, and in IDLE the feet keep left/right order with a
  // minimum tangent separation -- no crossed stance after a
  // transition hands the body back.
  if (gAct != ACT_GETUP) {
    for (int sd = 0; sd < 2; sd++)
      in.hand[sd] = actClampHandOut(in.hand[sd], in.hip, in.torsoA, in.neck, sd);
  }
  if (gAct == ACT_IDLE) {
    float d0 = (in.foot[0] - in.hip).x * gTan.x + (in.foot[0] - in.hip).y * gTan.y;
    float d1 = (in.foot[1] - in.hip).x * gTan.x + (in.foot[1] - in.hip).y * gTan.y;
    if (d0 > d1 - 10.0f) {
      float sh = (d0 - (d1 - 10.0f)) * 0.5f;
      in.foot[0] = in.foot[0] - gTan * sh;
      in.foot[1] = in.foot[1] + gTan * sh;
    }
  }
  // Head lag: soft spring countering torso angular velocity.
  {
    float off = wrapA(in.torsoA - angForUp(gUp));
    static float prevOff = 0;
    float vel = frame > 0 ? wrapA(off - prevOff) / frame : 0;
    prevOff = off;
    float target = fmaxf(-0.35f, fminf(0.35f, -vel * 0.045f));
    if (gSpeaking) {
      // Talking nod (FW 100112): a gentle ~2.2 Hz bob while TTS
      // plays. Zero contribution whenever gSpeaking is false, so
      // silent behaviour (and every host benchmark) is unchanged.
      static float spkPh = 0;
      spkPh += frame * 6.28318f * 2.2f;
      target += 0.05f * sinf(spkPh);
    }
    gHeadVel += (55.0f * (target - gHeadOff) - 11.0f * gHeadVel) * frame;
    gHeadOff += gHeadVel * frame;
  }
  // Root rate limit: a performer's root cannot teleport. Near
  // a corner the floor branch under the probe can still flip
  // as the frame wanders; clamping the per-tick root motion
  // turns that into a fast re-plant glide instead of a snap.
  if (gActPosed) {
    Vec d = in.hip - gActHipPrev;
    float dl = hypotf(d.x, d.y);
    if (dl > 14.0f) in.hip = gActHipPrev + d * (14.0f / dl);
  }
  actPose(in);
  // Teleport guard: if posing would have to jump the root (the
  // gravity floor flipped discontinuously), fall physically
  // instead of snapping across the room. Armed only between
  // consecutive posed ticks (see actEnter).
  Vec hipNow = PB(P_TORSO).p + rotV(Vec(0, 27), PB(P_TORSO).a);
  if (gActPosed && hypotf(hipNow.x - gActHipPrev.x, hipNow.y - gActHipPrev.y) > 60.0f) {
    if (getenv("ACT_DEBUG"))
      Serial.printf("[actdbg] guard jump %.0f hip %.0f,%.0f prev %.0f,%.0f u %.0f state %d\n",
                    hypotf(hipNow.x - gActHipPrev.x, hipNow.y - gActHipPrev.y),
                    hipNow.x, hipNow.y, gActHipPrev.x, gActHipPrev.y, gActU, (int)gAct);
    gActWhy = 3;
    actEnterRagdoll(now, false);
    return;
  }
  gActPosed = true;
  gActHipPrev = hipNow;
}

// actFrame: handover detection on the RAW gravity frame first,
// then the whole acting tick runs with the SMOOTHED frame
// installed in gDown/gUp/gTan (all posing helpers are shared
// with the staged path and read those globals). The raw frame
// is restored on exit so physics, the status log and the staged
// code never see the smoothed one.
static void actFrame(uint32_t now, float frame) {
  bool shake = actGravShake(frame);
  if (!gADnInit) { gADn = gDown; gADnInit = true; }
  // Asleep, the posing frame follows three times slower: a
  // user rolling over in bed re-plants the sleeper onto the
  // new floor as a seconds-long glide, not a chase.
  float kF = 1.0f - expf(-frame / (gAct == ACT_SLEEP ? 0.9f : 0.35f));
  gADn = gADn + (gDown - gADn) * kF;
  float gl = sqrtf(gADn.x * gADn.x + gADn.y * gADn.y);
  if (gl > 1e-6f) gADn = gADn * (1.0f / gl);
  // Smoothed-frame angle statistics for the stumble detector
  // (T2) and the compliance lean: signed LP angular velocity
  // (tau 0.13 s), the angle's travel over the last ~0.4 s, and
  // a slow (2.5 s) baseline whose difference from the frame
  // drives the lean spring.
  {
    float phiS = atan2f(gADn.x, gADn.y);
    if (!gPhiSInit) {
      gPhiS = gPhiSPrev = phiS;
      gPhiSlow = phiS;
      for (int i = 0; i < 64; i++) gPhiSRing[i] = phiS;
      gPhiSInit = true;
    }
    float instS = frame > 0 ? wrapA(phiS - gPhiSPrev) / frame : 0;
    gPhiSPrev = phiS;
    gPhiS = phiS;
    float kO = 1.0f - expf(-frame / 0.13f);
    gOmegaS += kO * (instS - gOmegaS);
    gPhiSRing[gPhiSRingI & 63] = phiS;
    int lag = (int)lroundf(0.4f / fmaxf(frame, 0.001f));
    lag = lag < 1 ? 1 : (lag > 63 ? 63 : lag);
    gDPhiS = wrapA(phiS - gPhiSRing[(gPhiSRingI - lag) & 63]);
    gPhiSRingI++;
    float kSlow = 1.0f - expf(-frame / 2.5f);
    gPhiSlow += kSlow * wrapA(phiS - gPhiSlow);
    // Velocity-driven compliance: lean INTO the frame motion
    // while it is moving (peak ~0.05 rad on a step tilt), zero
    // at swing extremes and at any sustained tilt -- a
    // displacement-driven lean cost upright margin on the P2
    // swing, where the extremes are exactly where it is tight.
    float leanTgt = fmaxf(-0.05f, fminf(0.05f, 0.06f * gOmegaS
                                        + 0.05f * wrapA(phiS - gPhiSlow)));
    gLeanVel += (28.0f * (leanTgt - gLeanOff) - 9.5f * gLeanVel) * frame;
    gLeanOff += gLeanVel * frame;
  }
  Vec rawDn = gDown, rawUp = gUp, rawTan = gTan;
  gDown = gADn;
  gUp = gADn * -1.0f;
  gTan = Vec(gADn.y, -gADn.x);
  actFrameInner(now, frame, shake);
  gDown = rawDn; gUp = rawUp; gTan = rawTan;
}
#endif  // ACTING

// ---- JOINT_DUMP: host-only, log-only joint-angle audit ----
// Samples the joint angles actually rendered (relative body
// angles, J_ enum order) once per frameBody, bucketed by acting
// scenario, and flags excursions beyond the phys joint limits
// baked in buildWorld. Inert unless JOINT_DUMP is set (getenv
// is NULL on device). JDUMP_POS additionally traces joint pivot
// world positions every 100 ms for frame-level silhouette
// measurement. Pure observation: no behaviour change.
// Elbow limits are MIRRORED per side: in the acting layer's
// convention the left elbow flexes negative and the right elbow
// positive (the symmetric idle pose measures elL -1.06 / elR
// +1.06). The phys table gives both elbows (-2.3, +0.1) because
// the physics stand target sits near +0.15; for the performed
// poses the anatomical pair is elL (-2.3, +0.1) / elR (-0.1, +2.3).
static const float kJLimLo[11] = {-0.7f, -2.6f, -2.6f, -2.3f, -0.1f,
                                  -2.1f, -2.1f, -0.05f, -0.05f, -0.7f, -0.7f};
static const float kJLimHi[11] = {0.7f, 2.6f, 2.6f, 0.1f, 2.3f,
                                  0.9f, 0.9f, 2.1f, 2.1f, 0.7f, 0.7f};
static const char* kJName[11] = {"neck", "shL", "shR", "elL", "elR",
                                 "hipL", "hipR", "kneeL", "kneeR", "ankL", "ankR"};
static void jointDumpTick(uint32_t now) {
  static float mn[32][11], mx[32][11];
  static bool seen[32] = {};
  static uint32_t excN[32][11] = {};
  static int prevKey = -1;
  static uint32_t sumMs = 0, posMs = 0;
  static const int child[11] = {P_HEAD, P_UARML, P_UARMR, P_FARML, P_FARMR,
                                P_THIGHL, P_THIGHR, P_SHINL, P_SHINR, P_FOOTL, P_FOOTR};
  static const int par[11] = {P_TORSO, P_TORSO, P_TORSO, P_UARML, P_UARMR,
                              P_TORSO, P_TORSO, P_THIGHL, P_THIGHR, P_SHINL, P_SHINR};
  float rel[11];
  for (int j = 0; j < 11; j++)
    rel[j] = wrapA(PB(child[j]).a - PB(par[j]).a);
  int key = 0;
  char label[40];
#ifdef ACTING
  if (gAct == ACT_EMOTE) {
    key = 10 + gEmote;
    snprintf(label, sizeof(label), "emote:%s", kEmoteNames[gEmote]);
  } else {
    key = (int)gAct;
    snprintf(label, sizeof(label), "%s", gAct == ACT_IDLE ? "idle" : gAct == ACT_WALK ? "walk"
                                   : gAct == ACT_GETUP ? "getup" : gAct == ACT_RAGDOLL ? "ragdoll"
                                   : gAct == ACT_STUMBLE ? "stumble" : "sleep");
  }
#else
  key = gMode;
  snprintf(label, sizeof(label), "mode%d", gMode);
#endif
  // Skip the first tick in a state: actEnter switches the label
  // before the new state's first pose is written (e.g. the tick
  // that hands a settled ragdoll to GETUP still shows physics
  // angles), which would contaminate the bucket with the
  // previous state's extremes.
  bool entryTick = key != prevKey;
  prevKey = key;
  if (!seen[key] && !entryTick) {
    seen[key] = true;
    for (int j = 0; j < 11; j++) mn[key][j] = mx[key][j] = rel[j];
  }
  float t = (now - 30000) / 1000.0f;
  for (int j = 0; j < 11; j++) {
    if (rel[j] < kJLimLo[j] - 0.01f || rel[j] > kJLimHi[j] + 0.01f) {
      if (!entryTick) excN[key][j]++;
      bool newExt = rel[j] < mn[key][j] || rel[j] > mx[key][j];
      if (newExt && !entryTick)
        Serial.printf("[jd] EXC t=%.1f %s %s %.2f (limit %.2f..%.2f)\n",
                      t, label, kJName[j], rel[j], kJLimLo[j], kJLimHi[j]);
    }
    if (!entryTick) {
      if (rel[j] < mn[key][j]) mn[key][j] = rel[j];
      if (rel[j] > mx[key][j]) mx[key][j] = rel[j];
    }
  }
  if (getenv("JDUMP_POS") && now - posMs >= 100) {
    posMs = now;
    auto lw = [](int part, float lx, float ly) {
      return PB(part).localToWorld(Vec(lx, ly));
    };
    Vec kL = lw(P_SHINL, 0, -14), kR = lw(P_SHINR, 0, -14);
    Vec eL = lw(P_FARML, 0, -13), eR = lw(P_FARMR, 0, -13);
    Serial.printf("[jdp] t=%.2f %s kneeL %.2f piv %.0f,%.0f th %.0f,%.0f sh %.0f,%.0f "
                  "kneeR %.2f piv %.0f,%.0f th %.0f,%.0f sh %.0f,%.0f "
                  "elL %.2f piv %.0f,%.0f ua %.0f,%.0f fa %.0f,%.0f "
                  "elR %.2f piv %.0f,%.0f ua %.0f,%.0f fa %.0f,%.0f\n",
                  t, label, rel[J_KNEEL], kL.x, kL.y, PB(P_THIGHL).p.x, PB(P_THIGHL).p.y,
                  PB(P_SHINL).p.x, PB(P_SHINL).p.y,
                  rel[J_KNEER], kR.x, kR.y, PB(P_THIGHR).p.x, PB(P_THIGHR).p.y,
                  PB(P_SHINR).p.x, PB(P_SHINR).p.y,
                  rel[J_ELL], eL.x, eL.y, PB(P_UARML).p.x, PB(P_UARML).p.y,
                  PB(P_FARML).p.x, PB(P_FARML).p.y,
                  rel[J_ELR], eR.x, eR.y, PB(P_UARMR).p.x, PB(P_UARMR).p.y,
                  PB(P_FARMR).p.x, PB(P_FARMR).p.y);
  }
  if (now - sumMs >= 10000) {
    sumMs = now;
    for (int k = 0; k < 32; k++) {
      if (!seen[k]) continue;
      char lb[40];
#ifdef ACTING
      if (k >= 10) snprintf(lb, sizeof(lb), "emote:%s", kEmoteNames[k - 10]);
      else snprintf(lb, sizeof(lb), "%s", k == ACT_IDLE ? "idle" : k == ACT_WALK ? "walk"
                                     : k == ACT_GETUP ? "getup" : k == ACT_RAGDOLL ? "ragdoll"
                                     : k == ACT_STUMBLE ? "stumble" : "sleep");
#else
      snprintf(lb, sizeof(lb), "mode%d", k);
#endif
      Serial.printf("[jd] SUM %s n[%.2f,%.2f] sL[%.2f,%.2f] sR[%.2f,%.2f] eL[%.2f,%.2f] eR[%.2f,%.2f] "
                    "hL[%.2f,%.2f] hR[%.2f,%.2f] kL[%.2f,%.2f] kR[%.2f,%.2f] aL[%.2f,%.2f] aR[%.2f,%.2f]\n",
                    lb, mn[k][0], mx[k][0], mn[k][1], mx[k][1], mn[k][2], mx[k][2],
                    mn[k][3], mx[k][3], mn[k][4], mx[k][4], mn[k][5], mx[k][5],
                    mn[k][6], mx[k][6], mn[k][7], mx[k][7], mn[k][8], mx[k][8],
                    mn[k][9], mx[k][9], mn[k][10], mx[k][10]);
      char cnt[256];
      int co = snprintf(cnt, sizeof(cnt), "[jd] CNT %s", lb);
      bool any = false;
      for (int j = 0; j < 11; j++)
        if (excN[k][j]) {
          co += snprintf(cnt + co, sizeof(cnt) - co, " %s:%u", kJName[j], excN[k][j]);
          any = true;
        }
      if (!any) snprintf(cnt + co, sizeof(cnt) - co, " none");
      Serial.printf("%s\n", cnt);
    }
  }
}

// One frame of the original loop() body, parameterised on the
// clock: `now` is the millisecond clock every controller phase
// timer runs on, `frame` the frame length the physics step count
// is derived from. The historical caller (and the native harness
// regression path) passes millis() and the measured frame; the
// FIXED_TICK scheduler in loop() passes a virtual clock in exact
// 16 ms quanta instead (see there for why).
static void frameBody(uint32_t now, float frame, bool doRender) {
  static uint32_t logMs = 0, fallMs = 0, hardMs = 0;

  otaLoop();
  updateGravity();
  float tiltNow = fabsf(gravTilt());
  float wNow = fabsf(PB(P_TORSO).w);
  bool skipStep = false;
#if defined(ACTING)
  actFrame(now, frame);
  skipStep = (gAct != ACT_RAGDOLL);
#elif defined(POLICY_RL8)
  // The RL policy drives the joints every frame; the staged state
  // machine (and its root torque) is not used. gMode stays 0, so
  // the 1-s log line keeps the exact env-eval format. Joint
  // stiffnesses stay at the buildWorld (stand) values the policy
  // was trained with -- nothing here calls stiffGetupA/B.
  policyControl();
  if (tiltNow > 1.25f) {  // last-resort safety net, same as staged
    if (!fallMs) fallMs = now;
    if (now - fallMs > 25000) { buildWorld(); policyReset(); fallMs = 0; Serial.println("[v10] respawn (safety)"); }
  } else fallMs = 0;
#else
  if (gMode == 0) {
    standControl();
    if (tiltNow > 0.85f && wNow < 1.2f) {
      if (!gDownMs) gDownMs = now;
      // Cooldown after an abort: the body must stay down for 2.5 s
      // before a new attempt is allowed (anti-flapping).
      if (now - gDownMs > 500 && now - gAbortMs > 2500) { enterGetup(now); gDownMs = 0; }
    } else gDownMs = 0;
    // Wedge escape: a body wedged upside-down in a corner keeps
    // rocking, so |w| spikes above 1.2 reset the trigger above
    // forever -- it lies there thrashing (tilt ~+/-pi, lean ~35)
    // until the 25 s safety net below respawns it. Found by a
    // 576 s host run at perfect fixed dt: stand has no centering
    // force, drifts to a wall over ~3 min, tips into the wedge;
    // the 57.6 s harness window never exposed it, the always-on
    // device hits it every few minutes. |tilt| > 1.25 sustained
    // 3 s is unambiguously down, so start the get-up regardless
    // of w -- enterGetup's un-wedge hop exists for this pose.
    if (tiltNow > 1.25f) {
      if (!hardMs) hardMs = now;
      if (now - hardMs > 3000 && now - gAbortMs > 2500) { enterGetup(now); gDownMs = 0; hardMs = 0; }
    } else hardMs = 0;
    // last-resort safety net if the body stays down for very long
    if (tiltNow > 1.25f) {
      if (!fallMs) fallMs = now;
      if (now - fallMs > 25000) { buildWorld(); fallMs = 0; Serial.println("[v10] respawn (safety)"); }
    } else fallMs = 0;
    // Host-test hook (inert on device: getenv returns NULL there).
    // FAKE_WALK=1 enters walk mode once, shortly after start, and
    // only while the body is standing; a fall goes through get-up
    // and back to stand, and walk does not auto-resume.
    static const bool walkEnv = getenv("FAKE_WALK") != nullptr;
    if (walkEnv && !gWalkCmdUsed && now >= 32500 && tiltNow < 0.3f && wNow < 0.5f) {
      gWalkCmdUsed = true;
      enterWalk(now);
    }
#ifdef AUTO_WALK
    // Device autonomy (device build only, so host harness runs
    // stay byte-identical): after ~6 s of calm standing the body
    // strolls off on its own. Re-arms after every return to stand,
    // which is the intended autonomous loop.
    if (gMode == 0 && tiltNow < 0.2f && wNow < 0.5f) {
      if (!gCalmMs) gCalmMs = now;
      if (now - gCalmMs > 6000) { gCalmMs = 0; enterWalk(now); }
    } else gCalmMs = 0;
#endif
  } else if (gMode == 2) {
    walkControl(now);
    bool fell = false;
    // Tilt-only gate: the walk controller itself keeps a fallen
    // body churning (leg swings hold |w| up), which defeats the
    // stand mode's |w| < 1.2 condition and leaves it lying in walk
    // mode until the 25 s safety net. 300 ms of tilt is enough.
    if (tiltNow > 0.85f) {  // fell: hand over to get-up
      if (!gDownMs) gDownMs = now;
      if (now - gDownMs > 300 && now - gAbortMs > 2500) { enterGetup(now); gDownMs = 0; fell = true; }
    } else gDownMs = 0;
    if (!fell) {  // safety net, same as stand
      if (tiltNow > 1.25f) {
        if (!fallMs) fallMs = now;
        if (now - fallMs > 25000) { buildWorld(); gMode = 0; stiffStand(); gRootTau = 0; fallMs = 0; Serial.println("[v10] respawn (safety)"); }
      } else fallMs = 0;
    }
#ifdef AUTO_WALK
    // Device: a stroll lasts at most 60 s, then back to stand
    // (it may set off again after another calm period).
    if (gMode == 2 && now - gWalkStartMs > 60000) exitWalk();
#endif
  } else {
    float t = (now - gModeMs) / 1000.0f;
    getupControl(t, now);
    if (gMode == 1 && t > 10.0f) {  // failed attempt
      gGetupFails++;
      if (gGetupFails >= 2) { buildWorld(); gMode = 0; stiffStand(); gGetupFails = 0; Serial.println("[v10] getup failed x2, respawn"); }
      else { enterGetup(now); Serial.println("[v10] getup retry"); }
    }
  }
#endif  // POLICY_RL8
#ifdef ACTING
  // Self-collision is an acting-build feature (the ragdoll layer
  // is the only place the physics runs here); SELF_COL_OFF=1
  // restores the FW 100106 behaviour for A/B measurement.
  { static const bool selfOff = getenv("SELF_COL_OFF") != nullptr;
    gW.selfCol = !selfOff; }
#endif
  for (auto& j : gJoints)
    gW.joints[j.j].target = j.target;
  int steps = skipStep ? 0 : (int)(frame / DT);
  if (steps > 48) steps = 48;
  // Host experiment switch: CTRL_SUBSTEP=1 re-runs the stand/walk
  // controller before every 480 Hz physics substep (body_sim's
  // walker recomputes its balance targets at the full physics
  // rate; the firmware normally holds 60 Hz targets). Inert
  // unless the env is set; never set on device.
  static const bool ctrlSub = getenv("CTRL_SUBSTEP") != nullptr;
  for (int i = 0; i < steps; i++) {
    if (ctrlSub && i > 0) {
      if (gMode == 0) standControl();
      else if (gMode == 2) walkControl(now);
      if (gMode == 0 || gMode == 2)
        for (auto& j : gJoints) gW.joints[j.j].target = j.target;
    }
    if ((gMode == 1 || gMode == 2) && gRootTau != 0) PB(P_TORSO).tq += gRootTau;
    gW.step(DT);
  }
  {
    Vec tp = PB(P_TORSO).p;
    if (!isfinite(tp.x) || !isfinite(tp.y)) {
      Serial.println("[v10] physics NaN, rebuilding");
      buildWorld();
#ifdef POLICY_RL8
      policyReset();
#endif
      return;
    }
  }

  M5.update();
  // Poke: tip the body over. On device (AUTO_WALK) BtnA also
  // interrupts a stroll: exit walk first, then the poke applies.
  // Host builds keep the original stand-only behaviour, because
  // the harness pokes at 33 s/49 s land inside FAKE_WALK runs and
  // the GA metrics were measured with those pokes ignored.
  bool pokeOk = (gMode == 0);
#ifdef AUTO_WALK
  pokeOk = pokeOk || (gMode == 2);
#endif
#ifdef ACTING
  pokeOk = false;  // actFrame owns BtnA (reads it every tick)
#endif
  if (M5.BtnA.wasPressed() && pokeOk) {
    if (gMode == 2) exitWalk();
    static int pokeDir = 1;
    pokeDir = -pokeDir;
    {
      phys::Body& tb = PB(P_TORSO);
      Vec r = tb.localToWorld(Vec(0, -24)) - tb.p;
      tb.applyImpulse(gTan * (6000.0f * pokeDir) + gUp * 500.0f, r);
    }
    Serial.printf("[v10] poke dir=%d\n", pokeDir);
  }

  if (getenv("PERR_DEBUG")) {
    float pe = maxPivotErr();
    if (pe > 20.0f) {
      for (int i = 0; i < gW.nj; i++) {
        phys::Joint& j = gW.joints[i];
        Vec pa = gW.bodies[j.a].localToWorld(j.la);
        Vec pb = gW.bodies[j.b].localToWorld(j.lb);
        float d = hypotf(pb.x - pa.x, pb.y - pa.y);
        if (d > 20.0f)
          Serial.printf("[perrdbg] joint %d bodies %d-%d err %.0f pa %.0f,%.0f pb %.0f,%.0f mode %d\n",
                        i, j.a, j.b, d, pa.x, pa.y, pb.x, pb.y, gMode);
      }
    }
  }
  selfMetricsTick();
  walkMetricsTick(frame);
  { static const bool jdOn = getenv("JOINT_DUMP") != nullptr;
    if (jdOn) jointDumpTick(now); }
  if (doRender) {
#ifdef ACTING
    // Asleep the panel is dimmed to ~10% anyway; halving the
    // render rate halves the mesh cost for the same slow
    // breathing. The FIXED_TICK scheduler is untouched.
    static bool sFlip = false;
    if (gSleepDim) { sFlip = !sFlip; if (sFlip) render(); }
    else render();
#else
    render();
#endif
  }
  // Wall-lean sampling for the KPI scorer: count frames where any
  // non-foot part touches a wall; reported per 1 s log line as lean N
  // (frames out of ~62). Feet touching the floor is just standing.
  static int leanFrames = 0;
  {
    int footLb = gParts[P_FOOTL].b, footRb = gParts[P_FOOTR].b;
    for (int i = 0; i < gW.nc; i++) {
      int b = gW.contacts[i].body;
      if (b != footLb && b != footRb) {
        leanFrames++;
        // Host-only forensics (LEAN_DEBUG=1): which part touches,
        // and along which contact normal (floor vs side wall).
        if (getenv("LEAN_DEBUG") && leanFrames <= 2) {
          int part = -1;
          for (int p = 0; p < 12; p++) if (gParts[p].b == b) part = p;
          Serial.printf("[leandbg] part %d n %.2f,%.2f pt %.0f,%.0f tilt %.3f\n",
                        part, gW.contacts[i].n.x, gW.contacts[i].n.y,
                        gW.contacts[i].pt.x, gW.contacts[i].pt.y, gravTilt());
        }
        break;
      }
    }
  }
  if (now - logMs > 1000) {
    logMs = now;
    char logBuf[192];
    snprintf(logBuf, sizeof(logBuf), "[v10] tilt %.3f w %.2f mode %d hip %.2f knee %.2f tau %.0f perr %.0f grav %.0f,%.0f lean %d\n", gravTilt(),
                  PB(P_TORSO).w, gMode, rel(gJoints[J_HIPL]), rel(gJoints[J_KNEEL]), gRootTau, maxPivotErr(), gGrav.x, gGrav.y, leanFrames);
    Serial.print(logBuf);
    otaLog(logBuf);  // same line into the board's /log ring buffer
    leanFrames = 0;
    selfMetricsPrint();
    walkMetricsPrint();
  }
}

void loop() {
  voiceSerialPoll();
#if defined(FIXED_TICK)
  // Fixed-timestep scheduler (device builds; the pio v10 env
  // defines FIXED_TICK). FW 100103 thrashed and respawn-looped on
  // hardware although every host run was clean: on device the
  // loop period is set by the mesh render (~100 ms) plus TLS
  // stalls, NOT by delay(16), so the controllers ran at ~7-10 Hz
  // instead of the 62.5 Hz they were tuned at, each control
  // output was held for up to 48 physics substeps, and the
  // millisecond phase clocks ran on wall time while physics time
  // was frame-clamped to 0.1 s per loop -- control, phase clocks
  // and physics all decoupled (reproduced on the host with
  // FAKE_JITTER=2: spontaneous stand collapses, get-up failures,
  // respawns; walk, whose timing is mostly self-contained,
  // survived). Here, real elapsed time feeds an accumulator and
  // control+physics advance in exact 16 ms ticks (7 substeps of
  // 1/480) driven by a virtual clock, so the tuned relationship
  // holds at any render rate. Catch-up is capped at 6 ticks per
  // loop; time beyond the cap is dropped, so a TLS stall becomes
  // a brief slow-motion hiccup instead of a desync. Rendering
  // happens once per real loop, on the last tick.
  static uint32_t lastReal = 0, vNow = 0;
  static float acc = 0;
  uint32_t realNow = millis();
  if (!lastReal) { lastReal = realNow; vNow = realNow; }
  float elapsed = (realNow - lastReal) / 1000.0f;
  lastReal = realNow;
  if (elapsed > 0.25f) elapsed = 0.25f;
  if (elapsed < 0.0f) elapsed = 0.0f;
  acc += elapsed;
  int ticks = (int)(acc / 0.016f);
  if (ticks > 6) { ticks = 6; acc = 0.0f; }
  else acc -= ticks * 0.016f;
  for (int t = 0; t < ticks; t++) {
    frameBody(vNow, 0.016f, t == ticks - 1);
    vNow += 16;
  }
  if (ticks == 0) otaLoop();
  delay(1);
#else
  static uint32_t lastMs = 0;
  uint32_t now = millis();
  float frame = (now - lastMs) / 1000.0f;
  lastMs = now;
  if (frame > 0.1f) frame = 0.1f;
  if (frame <= 0) frame = 0.001f;
  frameBody(now, frame, true);
  delay(16);
#endif
}
