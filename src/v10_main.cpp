// v10: articulated-body firmware (the "zenmori" physics overhaul).
//
// The c20 body as 12 rigid parts (torso, head, arms x4, legs x6) in a
// Chipmunk2D world, joints driven by damped rotary springs toward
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
#include <chipmunk/chipmunk.h>
#include "ota_net.h"

static const float WW = 270.0f, WH = 480.0f;   // world (sim scale)
static const float RS = 0.5f;                  // render scale
static const float GRAV = 1500.0f;
static const float DT = 1.0f / 480.0f;         // stiff springs need 480 Hz

static M5Canvas canvas(&M5.Display);
static cpSpace* gSpace = nullptr;

struct Part {
  cpBody* b;
  float w, h, r;      // box w/h or circle r
  bool circle;
  uint16_t color;
};
struct Joint {
  cpBody *a, *b;
  cpConstraint* spring;
  float target;
};

static Part gParts[12];
static Joint gJoints[11];
enum { P_TORSO, P_HEAD, P_UARML, P_UARMR, P_FARML, P_FARMR,
       P_THIGHL, P_THIGHR, P_SHINL, P_SHINR, P_FOOTL, P_FOOTR };
enum { J_NECK, J_SHL, J_SHR, J_ELL, J_ELR, J_HIPL, J_HIPR,
       J_KNEEL, J_KNEER, J_ANKL, J_ANKR };

static float wrapA(float a) {
  while (a > (float)M_PI) a -= 2 * (float)M_PI;
  while (a < -(float)M_PI) a += 2 * (float)M_PI;
  return a;
}
static float rel(const Joint& j) { return wrapA((float)(cpBodyGetAngle(j.b) - cpBodyGetAngle(j.a))); }

static cpBody* mkBody(cpFloat mass, cpFloat moment, float x, float y) {
  cpBody* b = cpBodyNew(mass, moment);
  cpBodySetPosition(b, cpv(x, y));
  cpSpaceAddBody(gSpace, b);
  return b;
}
static void mkShape(cpBody* b, cpShape* s) {
  cpShapeSetFriction(s, 0.9);
  cpShapeSetFilter(s, cpShapeFilterNew(7, CP_ALL_CATEGORIES, CP_ALL_CATEGORIES));
  cpSpaceAddShape(gSpace, s);
}
static void mkJoint(int idx, cpBody* a, cpBody* b, float ax, float ay,
                    float stiff, float damp, float lo, float hi) {
  cpSpaceAddConstraint(gSpace, cpPivotJointNew(a, b, cpv(ax, ay)));
  cpSpaceAddConstraint(gSpace, cpRotaryLimitJointNew(a, b, lo, hi));
  // Chipmunk's rotary spring measures (a - b): rest = -(base + target),
  // base = 0 for the upright spawn (unit-tested on the host).
  cpConstraint* spr = cpDampedRotarySpringNew(a, b, 0.0, stiff, damp);
  cpSpaceAddConstraint(gSpace, spr);
  gJoints[idx] = {a, b, spr, 0.0f};
}

static void buildWorld() {
  if (gSpace) cpSpaceFree(gSpace);
  gSpace = cpSpaceNew();
  cpSpaceSetIterations(gSpace, 20);
  cpSpaceSetGravity(gSpace, cpv(0, GRAV));
  cpBody* stat = cpSpaceGetStaticBody(gSpace);
  const float seg[4][4] = {{4, 4, 4, WH - 4}, {4, WH - 4, WW - 4, WH - 4},
                           {WW - 4, WH - 4, WW - 4, 4}, {4, 4, WW - 4, 4}};
  for (auto& s : seg) {
    cpShape* sh = cpSegmentShapeNew(stat, cpv(s[0], s[1]), cpv(s[2], s[3]), 4);
    cpShapeSetFriction(sh, 0.95);
    cpSpaceAddShape(gSpace, sh);
  }
  const float hx = WW / 2, hy = WH - 68;  // hip spawn (sim: H-68)
  auto P = [&](float dx, float dy) { return cpv(hx + dx, hy + dy); };
  auto box = [&](int idx, float mass, float w, float h, float dx, float dy, uint16_t col) {
    cpBody* b = mkBody(mass, cpMomentForBox(mass, w, h), hx + dx, hy + dy);
    mkShape(b, cpBoxShapeNew(b, w, h, 1.5));
    gParts[idx] = {b, w, h, 0, false, col};
    return b;
  };
  const uint16_t SKIN = canvas.color565(243, 230, 218);
  const uint16_t SLEEVE = canvas.color565(232, 226, 218);
  const uint16_t VEST = canvas.color565(125, 90, 60);
  const uint16_t PANTS = canvas.color565(58, 70, 100);
  const uint16_t SHOE = canvas.color565(44, 44, 52);
  cpBody* torso = box(P_TORSO, 5.0, 30, 54, 0, -27, VEST);
  cpBody* headB = mkBody(1.2, cpMomentForCircle(1.2, 0, 17, cpvzero), hx, hy - 70);
  mkShape(headB, cpCircleShapeNew(headB, 17, cpvzero));
  gParts[P_HEAD] = {headB, 0, 0, 17, true, SKIN};
  cpBody* uarmL = box(P_UARML, 0.4, 9, 26, -19, -35, SLEEVE);
  cpBody* uarmR = box(P_UARMR, 0.4, 9, 26, 19, -35, SLEEVE);
  cpBody* farmL = box(P_FARML, 0.3, 8, 24, -19, -9, SKIN);
  cpBody* farmR = box(P_FARMR, 0.3, 8, 24, 19, -9, SKIN);
  cpBody* thighL = box(P_THIGHL, 0.8, 11, 27, -8, 14, PANTS);
  cpBody* thighR = box(P_THIGHR, 0.8, 11, 27, 8, 14, PANTS);
  cpBody* shinL = box(P_SHINL, 0.6, 10, 26, -8, 41, PANTS);
  cpBody* shinR = box(P_SHINR, 0.6, 10, 26, 8, 41, PANTS);
  cpBody* footL = box(P_FOOTL, 0.3, 30, 7, -8, 56, SHOE);
  cpBody* footR = box(P_FOOTR, 0.3, 30, 7, 8, 56, SHOE);
  auto J = [&](int idx, cpBody* a, cpBody* b, float dx, float dy,
               float stiff, float damp, float lo, float hi) {
    cpVect w = P(dx, dy);
    mkJoint(idx, a, b, (float)w.x, (float)w.y, stiff, damp, lo, hi);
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

// Balance controller, ported from body_sim.py stand_targets().
static void standControl() {
  float th = wrapA((float)cpBodyGetAngle(gParts[P_TORSO].b));
  float m = 0, cx = 0;
  for (auto& p : gParts) {
    float pm = (float)cpBodyGetMass(p.b);
    m += pm;
    cx += (float)cpBodyGetPosition(p.b).x * pm;
  }
  cx /= m;
  float sup = (float)(cpBodyGetPosition(gParts[P_FOOTL].b).x +
                      cpBodyGetPosition(gParts[P_FOOTR].b).x) / 2;
  float e = cx - sup;
  float lean = fmaxf(-0.22f, fminf(0.22f, -0.005f * e));
  float hip = fmaxf(-0.35f, fminf(0.35f, (lean - th) * 0.6f));
  gJoints[J_HIPL].target = hip;
  gJoints[J_HIPR].target = hip;
  gJoints[J_KNEEL].target = 0.02f;
  gJoints[J_KNEER].target = 0.02f;
  gJoints[J_NECK].target = -th * 0.5f;
  gJoints[J_ELL].target = 0.15f;
  gJoints[J_ELR].target = 0.15f;
  gJoints[J_ANKL].target = -(th + rel(gJoints[J_HIPL]) + rel(gJoints[J_KNEEL]));
  gJoints[J_ANKR].target = -(th + rel(gJoints[J_HIPR]) + rel(gJoints[J_KNEER]));
}

static cpVect gGrav = cpv(0, GRAV);
static void updateGravity() {
  float ax, ay, az;
  if (M5.Imu.getAccel(&ax, &ay, &az)) {
    float gx = -ax, gy = ay;  // screen frame (measured, v6): gx right, gy down
    float mag = sqrtf(gx * gx + gy * gy);
    if (mag > 0.25f) gGrav = cpv(gx / mag * GRAV, gy / mag * GRAV);
  }
  cpSpaceSetGravity(gSpace, gGrav);
}

static void drawPart(const Part& p) {
  cpVect pos = cpBodyGetPosition(p.b);
  float a = (float)cpBodyGetAngle(p.b);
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

static void render() {
  canvas.fillScreen(canvas.color565(28, 36, 64));
  static const int order[12] = {P_FOOTL, P_FOOTR, P_SHINL, P_SHINR, P_THIGHL, P_THIGHR,
                                P_FARML, P_FARMR, P_UARML, P_UARMR, P_TORSO, P_HEAD};
  for (int i : order) drawPart(gParts[i]);
  canvas.setTextSize(1);
  canvas.setTextColor(TFT_WHITE);
  canvas.setCursor(2, 2);
  canvas.print(otaStatusText());
  canvas.setCursor(2, 12);
  canvas.printf("v10 tilt %.2f", wrapA((float)cpBodyGetAngle(gParts[P_TORSO].b)));
  canvas.pushSprite(0, 0);
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  M5.Display.setRotation(0);
  canvas.createSprite(135, 240);
  Serial.begin(115200);
  otaSetup();
  buildWorld();
  otaLoop();
  Serial.println("[v10] articulated body up");
}

void loop() {
  static uint32_t lastMs = 0, logMs = 0, fallMs = 0;
  uint32_t now = millis();
  float frame = (now - lastMs) / 1000.0f;
  lastMs = now;
  if (frame > 0.1f) frame = 0.1f;
  if (frame <= 0) frame = 0.001f;

  otaLoop();
  updateGravity();
  standControl();
  for (auto& j : gJoints)
    cpDampedRotarySpringSetRestAngle(j.spring, -(j.target));
  int steps = (int)(frame / DT);
  if (steps > 48) steps = 48;
  for (int i = 0; i < steps; i++) cpSpaceStep(gSpace, DT);
  {
    cpVect tp = cpBodyGetPosition(gParts[P_TORSO].b);
    if (!isfinite(tp.x) || !isfinite(tp.y)) {
      Serial.println("[v10] physics NaN, rebuilding");
      buildWorld();
      return;
    }
  }

  // temporary safety net while the get-up is unported: respawn if the
  // body stays fallen (BtnA also respawns).
  float tilt = fabsf(wrapA((float)cpBodyGetAngle(gParts[P_TORSO].b)));
  if (tilt > 1.25f) {
    if (!fallMs) fallMs = now;
    if (now - fallMs > 1200) { buildWorld(); fallMs = 0; Serial.println("[v10] respawn"); }
  } else fallMs = 0;
  M5.update();
  if (M5.BtnA.wasPressed()) { buildWorld(); Serial.println("[v10] respawn (BtnA)"); }

  render();
  if (now - logMs > 1000) {
    logMs = now;
    Serial.printf("[v10] tilt %.3f grav %.0f,%.0f\n", wrapA((float)cpBodyGetAngle(gParts[P_TORSO].b)),
                  gGrav.x, gGrav.y);
  }
  delay(16);
}
