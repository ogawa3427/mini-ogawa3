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
#include <string.h>
#include <stdlib.h>
#include <esp_heap_caps.h>
#include <chipmunk/chipmunk.h>
#include "ota_net.h"
#include "model_c20_mdl6.h"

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


// ---------------- MDL6 mesh skinning (paper-doll) ----------------
// Each vertex follows its segment's Chipmunk part rigidly. Anchors
// and per-region scales were calibrated in tools/skin_check.py
// (hip line splits the scale: 144 px/unit above, 208.8 below).
static const int RW = 135, RH = 240;
static int16_t* zbuf = nullptr;
static uint32_t gNv = 0, gNt = 0;
static const int16_t* gVerts = nullptr;
static const uint8_t* gTris = nullptr;
static const uint8_t* gSeg = nullptr;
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
  const uint8_t* p = kModelC20Mdl6;
  if (memcmp(p, "MDL6", 4) != 0) return false;
  memcpy(&gNv, p + 4, 4);
  memcpy(&gNt, p + 8, 4);
  memcpy(&gInvScale, p + 24, 4);
  gVerts = (const int16_t*)(p + 28);
  gTris = p + 28 + gNv * 6;
  gSeg = gTris + gNt * 14 + gNv * 3;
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
    cpVect pos = cpBodyGetPosition(gParts[i].b);
    float a = (float)cpBodyGetAngle(gParts[i].b);
    pcos[i] = cosf(a); psin[i] = sinf(a);
    ppx[i] = (float)pos.x; ppy[i] = (float)pos.y;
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
  if (gMeshOk) {
    renderMesh();
    canvas.setTextSize(1);
    canvas.setTextColor(TFT_WHITE);
    canvas.setCursor(2, 2);
    canvas.print(otaStatusText());
    canvas.setCursor(2, 12);
    canvas.printf("v10 tilt %.2f", wrapA((float)cpBodyGetAngle(gParts[P_TORSO].b)));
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
  canvas.printf("v10 tilt %.2f", wrapA((float)cpBodyGetAngle(gParts[P_TORSO].b)));
  canvas.pushSprite(0, 0);
}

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
