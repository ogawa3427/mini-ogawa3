// V6: integration firmware — the StickS3 as Muse's body.
// Scratch 3D engine (from v5.4: MDL2 alpha, IMU tilt control) +
// MakoTalk Zundamon speech. Serial commands over the bridge:
//   say:<kana text>   -> speak it (with a speaking head-bob)
//   neutral           -> recapture the IMU neutral pose
// BtnA: preset phrases. BtnB: recapture IMU neutral.
#include <M5Unified.h>
#include <MakoTalk.h>
#include <MakoTalkVoiceDefault.h>
#include <esp_heap_caps.h>
#include <math.h>
#include <string.h>
#include "model_c20_data.h"
#ifdef WIFI_OTA
#include "ota_net.h"
#endif

// ---- speech (recipe from v3/v4) ----
static constexpr uint8_t kPmicAddr = 0x6E;   // M5PM1
static constexpr uint8_t kCodecAddr = 0x18;  // ES8311

static void codecAndAmpOn() {
  static constexpr uint8_t kRegs[][2] = {
    {0x00, 0x80}, {0x01, 0xB5}, {0x02, 0x18}, {0x0D, 0x01},
    {0x12, 0x00}, {0x13, 0x10}, {0x32, 0xA7}, {0x37, 0x08},
  };
  for (auto& r : kRegs) {
    M5.In_I2C.writeRegister8(kCodecAddr, r[0], r[1], 100000);
  }
  M5.In_I2C.bitOn(kPmicAddr, 0x11, 0b00001000, 100000);
}

struct SayItem { char text[96]; };
static QueueHandle_t sayQueue = nullptr;
static volatile bool speaking = false;

static void speakTask(void*) {
  SayItem item;
  while (true) {
    if (xQueueReceive(sayQueue, &item, portMAX_DELAY) == pdTRUE) {
      speaking = true;
      Serial.printf("[v6] speak: %s\n", item.text);
      mspeak(item.text);
      speaking = false;
    }
  }
}

#ifdef VOICE_DEFAULT_OFF
static bool gVoiceOn = false;   // silent build: voice off until "voice:on"
#else
static bool gVoiceOn = true;
#endif

static void queueSpeak(const char* text) {
  if (!gVoiceOn) return;
  if (!sayQueue) return;
  SayItem item;
  strncpy(item.text, text, sizeof(item.text) - 1);
  item.text[sizeof(item.text) - 1] = '\0';
  xQueueSend(sayQueue, &item, 0);
}

static const char* kPhrases[] = {
  "こんにちは、ずんだもんなのだ",
  "かなざわにいくのだ",
  "おなかがすいたのだ",
};
static const int kPhraseCount = sizeof(kPhrases) / sizeof(kPhrases[0]);
static int phraseIndex = 0;
static volatile bool neutralRequested = true;

static constexpr int W = 135;
static constexpr int H = 240;

struct Model {
  uint32_t nv, nt;
  float center[3];
  float invScale;
  const int16_t* verts;
  const uint8_t* tris;  // 14B: u16 i0,i1,i2, u16 color, i8 n[3], u8 flags(bit0=doubleSided), u8 alpha, u8 pad
};
static Model gModel;
static uint8_t* gHeadW = nullptr;  // per-vertex head weight 0..255 (defined again below with the other head globals)
static int16_t* gArmW = nullptr;   // per-vertex arm weight: sign = side (L-/R+), magnitude 0..255
static int16_t* gLegW = nullptr;   // per-vertex leg weight (same encoding, MDL4)
static int16_t* gKneeW = nullptr;  // per-vertex knee weight (same encoding, MDL5)

static bool loadModel() {
  const uint8_t* p = kModelC20;
  bool mdl5 = memcmp(p, "MDL5", 4) == 0;
  bool mdl4 = mdl5 || memcmp(p, "MDL4", 4) == 0;
  bool mdl3 = mdl4 || memcmp(p, "MDL3", 4) == 0;
  if (!mdl3 && memcmp(p, "MDL2", 4) != 0) return false;
  memcpy(&gModel.nv, p + 4, 4);
  memcpy(&gModel.nt, p + 8, 4);
  memcpy(gModel.center, p + 12, 12);
  memcpy(&gModel.invScale, p + 24, 4);
  gModel.verts = (const int16_t*)(p + 28);
  gModel.tris = p + 28 + gModel.nv * 6;
  gHeadW = (uint8_t*)malloc(gModel.nv);
  if (gHeadW) {
    for (uint32_t i = 0; i < gModel.nv; i++) {
      float ly = gModel.verts[i * 3 + 1] * gModel.invScale;  // local y (center cancels)
      float w = (ly - 0.08f) / 0.10f;
      if (w < 0) w = 0; if (w > 1) w = 1;
      gHeadW[i] = (uint8_t)(w * 255);
    }
  }
  gArmW = (int16_t*)malloc(gModel.nv * 2);
  if (gArmW && mdl3) {
    // MDL3: per-vertex arm weights baked by the converter (whole-mesh
    // labeling; position-based weights split sleeve/skin -> ghost arm)
    const int8_t* aw3 = (const int8_t*)(gModel.tris + gModel.nt * 14);
    for (uint32_t i = 0; i < gModel.nv; i++) gArmW[i] = (int16_t)aw3[i] * 2;
  } else if (gArmW) {
    for (uint32_t i = 0; i < gModel.nv; i++) {
      float lx = gModel.verts[i * 3 + 0] * gModel.invScale;
      float ly = gModel.verts[i * 3 + 1] * gModel.invScale;
      float wx = (fabsf(lx) - 0.095f) / 0.04f;   // 0 at the torso, 1 at the arm
      float wyT = (0.18f - ly) / 0.05f;          // fade out into the head zone
      float wyB = (ly + 0.24f) / 0.04f;          // fade out below the hands
      if (wx < 0) wx = 0; if (wx > 1) wx = 1;
      if (wyT < 0) wyT = 0; if (wyT > 1) wyT = 1;
      if (wyB < 0) wyB = 0; if (wyB > 1) wyB = 1;
      float w = wx * wyT * wyB;
      gArmW[i] = (int16_t)((lx < 0 ? -w : w) * 255);
    }
  }
  gLegW = (int16_t*)malloc(gModel.nv * 2);
  if (gLegW) {
    if (mdl4) {
      const int8_t* lw4 = (const int8_t*)(gModel.tris + gModel.nt * 14 + gModel.nv);
      for (uint32_t i = 0; i < gModel.nv; i++) gLegW[i] = (int16_t)lw4[i] * 2;
    } else {
      for (uint32_t i = 0; i < gModel.nv; i++) gLegW[i] = 0;
    }
  }
  gKneeW = (int16_t*)malloc(gModel.nv * 2);
  if (gKneeW) {
    if (mdl5) {
      const int8_t* kw5 = (const int8_t*)(gModel.tris + gModel.nt * 14 + gModel.nv * 2);
      for (uint32_t i = 0; i < gModel.nv; i++) gKneeW[i] = (int16_t)kw5[i] * 2;
    } else {
      for (uint32_t i = 0; i < gModel.nv; i++) gKneeW[i] = 0;
    }
  }
  return true;
  // tri stride is 14 bytes (see struct comment)
}

static M5Canvas canvas(&M5.Display);
static int16_t* zbuf = nullptr;
static float* proj = nullptr;  // sx, sy, zv per vertex

// head articulation (v9): verts above the neck get a weight and are
// rotated around the neck pivot by the head angles; squash is a
// whole-body scale driven by landings and the behavior brain.
static float gHeadRoll = 0, gHeadYaw = 0, gHeadPitch = 0, gSquash = 0;
static float gArmSwingL = 0, gArmSwingR = 0;  // forward/back swing around the shoulder (rad)
static float gArmRaiseL = 0, gArmRaiseR = 0;  // sideways raise amount (rad, positive = up)
static float gLegSwingL = 0, gLegSwingR = 0;  // forward/back swing around the hip (rad)
static float gKneeL = 0, gKneeR = 0;           // knee flexion (rad, v9.18: shin bends back)
static float gBhvFX = 0, gBhvFY = 0;  // behavior brain force (walking)
static bool gWalkActive = false;      // brain is in the walk state (set at brain end, read next frame)

// --- BtnA emotes (v9.12): scripted expressions on the render layer ---
static int emoteId = -1;              // -1 none, 0..3 positive, 10..13 negative
static uint32_t emoteAt = 0;
static float emoteSide = 1;
static int lastEmotePos = -1, lastEmoteNeg = -1;
static bool hopPending = false;
static float ez01(float x) { if (x < 0) x = 0; if (x > 1) x = 1; return x * x * (3 - 2 * x); }
static void startEmote(bool positive, uint32_t t0) {
  int pick;
  if (positive) {
    do { pick = rand() % 4; } while (pick == lastEmotePos);
    lastEmotePos = pick; emoteId = pick;
    if (pick == 2) hopPending = true;   // the hop emote jumps on start
  } else {
    do { pick = rand() % 4; } while (pick == lastEmoteNeg);
    lastEmoteNeg = pick; emoteId = 10 + pick;
  }
  emoteSide = (rand() % 2) ? 1.0f : -1.0f;
  emoteAt = t0;
  Serial.printf("[emote] %s %d\n", positive ? "pos" : "neg", emoteId);
}
#define NECK_Y 0.13f
static float gDbgX = 0, gDbgY = 1500, gDbgLen = 1500;  // gravity of the physics space, for the debug gauge

static inline uint16_t swap565(uint16_t c) { return (uint16_t)((c >> 8) | (c << 8)); }

static uint16_t shadeColor(uint16_t c, float s) {
  int r = (int)((c >> 11 & 31) * s);
  int g = (int)((c >> 5 & 63) * s);
  int b = (int)((c & 31) * s);
  if (r > 31) r = 31;
  if (g > 63) g = 63;
  if (b > 31) b = 31;
  return (uint16_t)((r << 11) | (g << 5) | b);
}

struct Pt { float x, y, z; };

// Sutherland-Hodgman clip against one axis plane (z interpolated linearly).
// Without this, off-screen vertices overflow the int32 edge functions
// and corrupt the image (v5.1 bug: black slabs / missing regions).
static int clipPlane(const Pt* in, int n, Pt* out, int axis, float bound, bool keepAbove) {
  int m = 0;
  for (int i = 0; i < n; i++) {
    Pt cur = in[i];
    Pt prv = in[(i + n - 1) % n];
    float cc = axis == 0 ? cur.x : cur.y;
    float pc = axis == 0 ? prv.x : prv.y;
    bool curIn = keepAbove ? (cc >= bound) : (cc <= bound);
    bool prvIn = keepAbove ? (pc >= bound) : (pc <= bound);
    if (curIn != prvIn) {
      float t = (bound - pc) / (cc - pc);
      out[m++] = {prv.x + (cur.x - prv.x) * t, prv.y + (cur.y - prv.y) * t, prv.z + (cur.z - prv.z) * t};
    }
    if (curIn) out[m++] = cur;
  }
  return m;
}

// Fixed-point rasterizer. Screen coords scaled by 16 (1/16 px).
// Front faces have negative signed area in this projection (y-down).
static void rasterize(int32_t x0, int32_t y0, float z0,
                      int32_t x1, int32_t y1, float z1,
                      int32_t x2, int32_t y2, float z2, uint16_t color, int alpha) {
  int minx = (int)((std::min(std::min(x0, x1), x2)) >> 4);
  int maxx = (int)((std::max(std::max(x0, x1), x2)) >> 4);
  int miny = (int)((std::min(std::min(y0, y1), y2)) >> 4);
  int maxy = (int)((std::max(std::max(y0, y1), y2)) >> 4);
  if (minx < 0) minx = 0;
  if (miny < 0) miny = 0;
  if (maxx > W - 1) maxx = W - 1;
  if (maxy > H - 1) maxy = H - 1;
  if (minx > maxx || miny > maxy) return;

  // edge function for edge a->b at point p: E = (p.x-a.x)*(b.y-a.y) - (p.y-a.y)*(b.x-a.x)
  // start at pixel center of (minx, miny): coords in 1/16 units = minx*16+8
  int32_t px = minx * 16 + 8, py = miny * 16 + 8;
  int32_t e0 = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1);  // opposite v0
  int32_t e1 = (px - x2) * (y0 - y2) - (py - y2) * (x0 - x2);  // opposite v1
  int32_t e2 = (px - x0) * (y1 - y0) - (py - y0) * (x1 - x0);  // opposite v2
  int32_t e0dx = (y2 - y1) * 16, e0dy = -(x2 - x1) * 16;
  int32_t e1dx = (y0 - y2) * 16, e1dy = -(x0 - x2) * 16;
  int32_t e2dx = (y1 - y0) * 16, e2dy = -(x1 - x0) * 16;

  // depth plane in screen space (float px coords)
  float fx0 = x0 / 16.0f, fy0 = y0 / 16.0f, fx1 = x1 / 16.0f, fy1 = y1 / 16.0f;
  float fx2 = x2 / 16.0f, fy2 = y2 / 16.0f;
  float a2 = (fx1 - fx0) * (fy2 - fy0) - (fy1 - fy0) * (fx2 - fx0);
  if (a2 == 0) return;
  float dzdx = ((z1 - z0) * (fy2 - fy0) - (z2 - z0) * (fy1 - fy0)) / a2;
  float dzdy = ((z2 - z0) * (fx1 - fx0) - (z1 - z0) * (fx2 - fx0)) / a2;
  // z accumulator: value = zv * 8000, with 8 fractional bits, stepped per pixel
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
    int idx = y * W + minx;
    for (int x = minx; x <= maxx; x++, idx++) {
      // interior test: edge functions are >= 0 inside for this edge
      // definition (verified by off-device simulation: <= 0 covers 0 px)
      if (ee0 >= 0 && ee1 >= 0 && ee2 >= 0) {
        int16_t z = (int16_t)(zz >> 8);
        if (z < zbuf[idx]) {
          if (!blend) {
            zbuf[idx] = z;
            fb[idx] = pix;
          } else {
            // transparent: blend over what's already drawn, no z-write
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

static void render(float angle, float tilt, float bob, float offX, float offY, float roll, uint32_t t0) {
  uint32_t us0 = micros(), usV = 0, usT = 0;
  uint16_t* fb = (uint16_t*)canvas.getBuffer();
  // background: vertical gradient (dark blue)
  for (int y = 0; y < H; y++) {
    int t = y * 255 / (H - 1);
    int r = (0x1C + (0x30 - 0x1C) * t / 255) >> 3;
    int g = (0x26 + (0x3A - 0x26) * t / 255) >> 2;
    int b = (0x47 + (0x63 - 0x47) * t / 255) >> 3;
    uint16_t bg = swap565((uint16_t)((r << 11) | (g << 5) | b));
    uint16_t* row = fb + y * W;
    if (((uintptr_t)fb & 3) == 0) {  // two pixels per store
      uint32_t bg32 = (uint32_t)bg | ((uint32_t)bg << 16);
      uint32_t* row32 = (uint32_t*)row;
      for (int x = 0; x < W / 2; x++) row32[x] = bg32;
      row[W - 1] = bg;
    } else {
      for (int x = 0; x < W; x++) row[x] = bg;
    }
  }
  memset(zbuf, 0x7F, W * H * 2);

  float cy = cosf(angle), sy = sinf(angle);
  float ct = cosf(tilt), st = sinf(tilt);
  const float tx = gModel.center[0], ty = gModel.center[1], tz = gModel.center[2];
  const float dist = 3.57f;  // character height ~112 px (1.4x, user: motion was hard to see)
  const float f = 447.9f;
  const float inv = gModel.invScale;

  for (uint32_t i = 0; i < gModel.nv; i++) {
    float x = gModel.verts[i * 3 + 0] * inv + gModel.center[0] - tx;
    float y = gModel.verts[i * 3 + 1] * inv + gModel.center[1] - ty + bob;
    float z = gModel.verts[i * 3 + 2] * inv + gModel.center[2] - tz;
    if (gSquash != 0) {  // squash & stretch, anchored at the feet
      y = -0.445f + (y + 0.445f) * (1.0f - gSquash);
      float sxz = 1.0f + gSquash * 0.45f;
      x *= sxz; z *= sxz;
    }
    int16_t lw = gLegW ? gLegW[i] : 0;
    if (lw) {  // rotate the leg around the hip pivot
      bool left = lw < 0;
      float wf = (left ? -lw : lw) * (1.0f / 255.0f);
      float pivX = left ? -0.053f : 0.037f;
      float px = x - pivX, py = y + 0.16f, pz = z;
      float sa = (left ? gLegSwingL : gLegSwingR) * wf, cs = cosf(sa), sn = sinf(sa);
      x = px + pivX;
      y = py * cs - pz * sn - 0.16f;
      z = py * sn + pz * cs;
      int16_t kw = gKneeW ? gKneeW[i] : 0;
      if (kw) {  // shin bends around the knee pivot (flexion: foot goes back)
        float kwf = (kw < 0 ? -kw : kw) * (1.0f / 255.0f);
        float ka = (left ? gKneeL : gKneeR) * kwf, kc = cosf(ka), ks = sinf(ka);
        float ky = y + 0.30f, kz = z;
        y = ky * kc - kz * ks - 0.30f;
        z = ky * ks + kz * kc;
      }
    }
    int16_t aw = gArmW ? gArmW[i] : 0;
    if (aw) {  // rotate the arm around the shoulder pivot
      bool left = aw < 0;
      float wf = (left ? -aw : aw) * (1.0f / 255.0f);
      float pivX = left ? -0.115f : 0.115f;
      float px = x - pivX, py = y - 0.10f, pz = z;
      float sa = (left ? gArmSwingL : gArmSwingR) * wf, cs = cosf(sa), sn = sinf(sa);
      float y1 = py * cs - pz * sn, z1 = py * sn + pz * cs;   // swing (around X)
      float ra = (left ? -gArmRaiseL : gArmRaiseR) * wf, cr = cosf(ra), sr = sinf(ra);
      x = px * cr - y1 * sr + pivX;                            // raise (around Z)
      y = px * sr + y1 * cr + 0.10f;
      z = z1;
    }
    uint8_t hw = gHeadW ? gHeadW[i] : 0;
    if (hw) {  // rotate the head around the neck pivot
      float wf = hw * (1.0f / 255.0f);
      float px = x, py = y - NECK_Y, pz = z;
      float a1 = gHeadYaw * wf, c1 = cosf(a1), s1 = sinf(a1);
      float x1 = px * c1 + pz * s1, z1 = -px * s1 + pz * c1;
      float a2 = gHeadPitch * wf, c2 = cosf(a2), s2 = sinf(a2);
      float y2 = py * c2 - z1 * s2, z2 = py * s2 + z1 * c2;
      float a3 = gHeadRoll * wf, c3 = cosf(a3), s3 = sinf(a3);
      x = x1 * c3 - y2 * s3;
      y = x1 * s3 + y2 * c3 + NECK_Y;
      z = z2;
    }
    float xr = x * cy + z * sy;
    float zr = -x * sy + z * cy;
    float yr = y * ct - zr * st;
    float zf = zr * ct + y * st;
    float zv = dist - zf;
    if (zv < 0.05f) zv = 0.05f;
    float sx = W * 0.5f + offX + xr * f / zv;
    float sy = H * 0.5f + offY - yr * f / zv;
    if (roll != 0) {  // screen-plane roll around the character's center
      float dx = sx - (W * 0.5f + offX), dy = sy - (H * 0.5f + offY);
      float cr = cosf(roll), sr = sinf(roll);
      sx = W * 0.5f + offX + dx * cr - dy * sr;
      sy = H * 0.5f + offY + dx * sr + dy * cr;
    }
    proj[i * 3 + 0] = sx;
    proj[i * 3 + 1] = sy;
    proj[i * 3 + 2] = zv;
  }

  usV = micros();
  const float lx = 0.35f, ly = 0.75f, lz = 0.55f;
  uint32_t drawn = 0, culled = 0;
  static uint32_t tlist[2048];
  int tn = 0;
  for (int pass = 0; pass < 2; pass++) {  // pass 0: opaque, pass 1: transparent (blend, no z-write)
  uint32_t lim = pass == 0 ? gModel.nt : (uint32_t)tn;
  for (uint32_t li = 0; li < lim; li++) {
    uint32_t i = pass == 0 ? li : tlist[li];
    const uint8_t* t = gModel.tris + i * 14;
    int alpha = t[12];
    if (pass == 0 && alpha < 250) { if (tn < 2048) tlist[tn++] = i; continue; }
    uint16_t i0, i1, i2, col;
    memcpy(&i0, t + 0, 2);
    memcpy(&i1, t + 2, 2);
    memcpy(&i2, t + 4, 2);
    memcpy(&col, t + 6, 2);
    bool dbl = (t[11] & 1) != 0;
    float ax = proj[i0 * 3], ay = proj[i0 * 3 + 1], az = proj[i0 * 3 + 2];
    float bx = proj[i1 * 3], by = proj[i1 * 3 + 1], bz = proj[i1 * 3 + 2];
    float cx = proj[i2 * 3], cyy = proj[i2 * 3 + 1], cz = proj[i2 * 3 + 2];
    float area = (bx - ax) * (cyy - ay) - (by - ay) * (cx - ax);
    if (area > 0) {  // back face in this projection
      if (!dbl) { culled++; continue; }
      // flip winding for double-sided back faces
      float tmpx = bx, tmpy = by, tmpz = bz;
      bx = cx; by = cyy; bz = cz; cx = tmpx; cyy = tmpy; cz = tmpz;
    }
    if (area == 0) continue;
    float nx = (int8_t)t[8] / 127.0f, ny = (int8_t)t[9] / 127.0f, nz = (int8_t)t[10] / 127.0f;
    float nxr = nx * cy + nz * sy;
    float nzr = -nx * sy + nz * cy;
    float nyr = ny * ct - nzr * st;
    float nzf = nzr * ct + ny * st;
    float diff = nxr * lx + nyr * ly + nzf * lz;
    if (diff < 0) diff = 0;
    // bright, flat-leaning bands (reference look is pale flat color)
    float s = diff < 0.25f ? 0.78f : (diff < 0.6f ? 0.9f : 1.0f);
    if (nzf < 0.2f) s *= 0.92f;  // silhouette darkening
    uint16_t shaded = shadeColor(col, s);
    bool inside = ax >= 0 && ax < W && bx >= 0 && bx < W && cx >= 0 && cx < W &&
                  ay >= 0 && ay < H && by >= 0 && by < H && cyy >= 0 && cyy < H;
    if (inside) {  // fast path: no clipping needed (the common case)
      rasterize((int32_t)lrintf(ax * 16), (int32_t)lrintf(ay * 16), az,
                (int32_t)lrintf(bx * 16), (int32_t)lrintf(by * 16), bz,
                (int32_t)lrintf(cx * 16), (int32_t)lrintf(cyy * 16), cz,
                shaded, alpha);
    } else {
      // clip to screen, then fan-triangulate
      Pt b1[10] = {{ax, ay, az}, {bx, by, bz}, {cx, cyy, cz}};
      Pt b2[10];
      int n = 3;
      n = clipPlane(b1, n, b2, 0, 0.0f, true);
      n = clipPlane(b2, n, b1, 0, (float)(W - 1), false);
      n = clipPlane(b1, n, b2, 1, 0.0f, true);
      n = clipPlane(b2, n, b1, 1, (float)(H - 1), false);
      for (int k = 1; k + 1 < n; k++) {
        rasterize((int32_t)lrintf(b1[0].x * 16), (int32_t)lrintf(b1[0].y * 16), b1[0].z,
                  (int32_t)lrintf(b1[k].x * 16), (int32_t)lrintf(b1[k].y * 16), b1[k].z,
                  (int32_t)lrintf(b1[k + 1].x * 16), (int32_t)lrintf(b1[k + 1].y * 16), b1[k + 1].z,
                  shaded, alpha);
      }
    }
    drawn++;
  }
  }
  usT = micros();
#ifdef WIFI_OTA
  canvas.setTextSize(1);
  canvas.setTextColor(0xFFFF, 0x0000);
  canvas.drawString(otaStatusText(), 2, 2);
#endif
  canvas.pushSprite(0, 0);
  static uint32_t frames = 0;
  if (++frames % 30 == 0) {
    Serial.printf("[v6] frame %lu ms, drawn %lu, culled %lu | prep+vert %lu, tris %lu, push %lu (us)\n",
                  (unsigned long)(millis() - t0), (unsigned long)drawn, (unsigned long)culled,
                  (unsigned long)(usV - us0), (unsigned long)(usT - usV),
                  (unsigned long)(micros() - usT));
  }
}

void setup() {
  Serial.begin(115200);
  auto cfg = M5.config();
  cfg.fallback_board = m5gfx::board_t::board_M5StickS3;
  M5.begin(cfg);
  M5.Display.setRotation(0);
  if (!loadModel()) {
    Serial.println("[v6] model load FAILED");
    return;
  }
  Serial.printf("[v6] model ok: %lu verts, %lu tris\n",
                (unsigned long)gModel.nv, (unsigned long)gModel.nt);
  canvas.setPsram(false);  // internal SRAM framebuffer (fast fill)
  canvas.setColorDepth(16);
  if (!canvas.createSprite(W, H)) {
    Serial.println("[v6] sprite alloc failed, falling back to PSRAM");
    canvas.setPsram(true);
    canvas.createSprite(W, H);
  }
  zbuf = (int16_t*)heap_caps_malloc(W * H * 2, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!zbuf) zbuf = (int16_t*)ps_malloc(W * H * 2);
  proj = (float*)ps_malloc(gModel.nv * 3 * 4);
  Serial.printf("[v6] buffers ready (zbuf: %s)\n", zbuf ? "ok" : "FAILED");

  if (!mbegin(MAKOTALK_VOICE_DEFAULT, 17, 15, 14, I2S_NUM_1)) {
    Serial.printf("[v6] mbegin failed: %s\n", mlastError());
  } else {
    codecAndAmpOn();
    Serial.println("[v6] audio ready");
    sayQueue = xQueueCreate(4, sizeof(SayItem));
    xTaskCreatePinnedToCore(speakTask, "speak", 8192, nullptr, 1, nullptr, 0);
    queueSpeak("こんにちは、ずんだもんなのだ");
  }
#ifdef WIFI_OTA
  otaSetup();
#endif
}

// IMU control: lean the device left/right -> model yaws, tilt it
// fore/aft -> model pitches (neutral pose captured at boot / on
// request). The same gravity vector drives the in-screen box
// physics: the character falls/slides inside the screen and lands
// on the floor or walls. Signs may need flipping after a hands-on
// check.
static constexpr float PITCH_SIGN = 1.0f;
// MEASURED on this device/M5Unified build (2026-11-27, user holding
// known poses): upright (USB down) reads (0.02, 1.00, -0.01);
// sideways with USB pointing world-left reads (-1.01, 0.04, -0.01).
// So the frame M5.Imu.getAccel returns is screen-aligned:
// +X = screen right, +Y = screen up, +Z = out of the screen.
// (Raw BMI270 axes in the docs differ; M5Unified remaps.) The accel
// vector points "up", so screen gravity (right, down) = (-ax, +ay).
static float imuYaw = 0, imuPitch = 0;
static float neutralV[3] = {0, 0, 0};
static bool haveNeutral = false;
static float neuAcc[3] = {0, 0, 0};
static int neuCnt = 0;

// box physics state (px, relative to screen center)
static float physX = 0, physY = 76, physVX = 0, physVY = 0;

static char cmdBuf[128];
static int cmdLen = 0;

static void handleCommand(char* line) {
  if (strncmp(line, "say:", 4) == 0) {
    queueSpeak(line + 4);
  } else if (strncmp(line, "voice:on", 8) == 0) {
    gVoiceOn = true;
    Serial.println("[v6] voice on");
  } else if (strncmp(line, "voice:off", 9) == 0) {
    gVoiceOn = false;
    Serial.println("[v6] voice off");
  } else if (strncmp(line, "neutral", 7) == 0) {
    neutralRequested = true;
    Serial.println("[v6] neutral recapture requested");
  }
#ifdef WIFI_OTA
  else if (strncmp(line, "wifireset", 9) == 0) {
    otaClearWifi();
  }
#endif
}

void loop() {
#ifdef WIFI_OTA
  otaLoop();
#endif
  uint32_t t0 = millis();
  static uint32_t lastT = 0;
  float dt = lastT ? (t0 - lastT) / 1000.0f : 0.016f;
  lastT = t0;
  if (dt > 0.11f) dt = 0.11f;
  if (dt <= 0) dt = 0.001f;

  M5.update();
  if (M5.BtnA.wasPressed()) {
    static uint32_t lastBtnA = 0;
    // single press: random positive emote. A second press within
    // 450 ms (double-click) switches to a random negative emote.
    if (t0 - lastBtnA < 450 && emoteId >= 0) startEmote(false, t0);
    else startEmote(true, t0);
    lastBtnA = t0;
  }
  if (M5.BtnB.wasPressed()) {
    neutralRequested = true;
    Serial.println("[v6] neutral recapture (BtnB)");
  }
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (cmdLen > 0) {
        cmdBuf[cmdLen] = '\0';
        handleCommand(cmdBuf);
        cmdLen = 0;
      }
    } else if (cmdLen < (int)sizeof(cmdBuf) - 1) {
      cmdBuf[cmdLen++] = c;
    }
  }

  if (neutralRequested) {
    haveNeutral = false;
    neuCnt = 0;
    neuAcc[0] = neuAcc[1] = neuAcc[2] = 0;
    neutralRequested = false;
  }

  float ax = 0, ay = 0, az = 0;
  float targetYaw = 0, targetPitch = 0;
  float gravX = 0, gravY = 1200;  // fallback: straight down
  bool imuOk = M5.Imu.getAccel(&ax, &ay, &az);
  if (imuOk) {
    float len = sqrtf(ax * ax + ay * ay + az * az);
    if (len > 0.5f) {
      float nx = ax / len, ny = ay / len, nz = az / len;
      gravX = -nx * 1500.0f;  // measured frame: gravity = (-ax, +ay) on screen
      gravY = ny * 1500.0f;
      if (!haveNeutral) {
        neuAcc[0] += nx; neuAcc[1] += ny; neuAcc[2] += nz;
        if (++neuCnt >= 15) {
          float l2 = sqrtf(neuAcc[0] * neuAcc[0] + neuAcc[1] * neuAcc[1] + neuAcc[2] * neuAcc[2]);
          neutralV[0] = neuAcc[0] / l2; neutralV[1] = neuAcc[1] / l2; neutralV[2] = neuAcc[2] / l2;
          haveNeutral = true;
          Serial.printf("[imu] neutral=(%.2f, %.2f, %.2f)\n", neutralV[0], neutralV[1], neutralV[2]);
        }
      } else {
        // Facing: fore/aft tilt (rotation about the screen-right axis)
        // pitches the model. In-plane orientation is handled by the
        // gravity-standing roll, so yaw stays at idle.
        targetYaw = 0;
        targetPitch = PITCH_SIGN * (atan2f(nz, ny) - atan2f(neutralV[2], neutralV[1]));
        if (targetPitch > 0.6f) targetPitch = 0.6f;
        if (targetPitch < -0.6f) targetPitch = -0.6f;
      }
    }
  }
  imuYaw += (targetYaw - imuYaw) * 0.22f;
  imuPitch += (targetPitch - imuPitch) * 0.22f;

  // ================= rigid-body physics (v7) =================
  // A little human in a box (user's model). The body is a capsule:
  // two circles on the body axis, with position, velocity, angle
  // and angular velocity. Gravity comes from the IMU. Wall contacts
  // apply impulses AT the contact point, so hits create torque:
  // the body tips, spins and tumbles like a body, not a point.
  // Balance is a limited torque applied only while touching a
  // surface; lying flat for a while triggers a push-off get-up.
  auto wrapPi = [](float a) {
    while (a > PI) a -= 2 * PI;
    while (a < -PI) a += 2 * PI;
    return a;
  };
  static float bAng = 0, bAngVel = 0;
  static bool bInit = false, grounded = false;
  static float restTime = 0, frameImpact = 0;
  static uint32_t landBoostUntil = 0, stunUntil = 0, getupStart = 0;
  static bool getupActive = false;
  static float getupBoost = 1.0f;  // grows after each failed get-up attempt
  float ctrlTorque = 0, ctrlFX = 0, ctrlFY = 0, impX = 0, impY = 0, impAng = 0;
  float gLen = sqrtf(gravX * gravX + gravY * gravY);
  float standRoll = bAng;
  // Only trust the in-plane gravity direction when it is strong.
  if (gLen > 800) {
    float ghx = gravX / gLen, ghy = gravY / gLen;  // unit gravity dir (screen, y-down)
    standRoll = atan2f(-ghx, ghy);                 // character up = -gravity
    if (!bInit) { bAng = standRoll; bInit = true; }
  } else {
    standRoll = 0;  // nearly flat: balance toward screen-upright
  }
  gDbgX = gravX; gDbgY = gravY; gDbgLen = gLen;
  {
    const float R = 24.0f, L = 31.0f;              // capsule: circle radius / axis half-length (1.4x body)
    const float INERTIA = 600.0f;                  // mass = 1
    const float MX = W * 0.5f - 3, MY = H * 0.5f - 3;
    float frameDt = dt; if (frameDt > 0.11f) frameDt = 0.11f;
    const float h = 1.0f / 120.0f;
    int steps = (int)(frameDt / h + 0.5f); if (steps < 1) steps = 1; if (steps > 14) steps = 14;
    bool contactNow = false;
    float err = wrapPi(standRoll - bAng);
    // ---- body controller (v8): reacts to the body's situation and
    // events with movements. The physics below knows nothing of
    // standing or getting up; it only applies gravity, this torque
    // and impulse, and collisions.
    float speed = sqrtf(physVX * physVX + physVY * physVY);
    if ((int32_t)(stunUntil - t0) > 0) {
      ctrlTorque = 0;  // knocked silly by a hard landing
    } else if (getupActive) {
      // get-up MOTION in 3 phases (user request, v8.1): push up on
      // the arms and roll partway, heave up while the body rises,
      // then settle into balance with a wobble.
      float gt = (t0 - getupStart) * 0.001f;
      float gb = getupBoost;
      float sgn = err > 0 ? 1.0f : -1.0f;
      if (gt < 0.25f) {
        float tq = 22000.0f * gb * (err * 0.35f) - 3400.0f * bAngVel;
        float cap = 26000.0f * gb;
        if (tq > cap) tq = cap; if (tq < -cap) tq = -cap;
        ctrlTorque = tq;
      } else if (gt < 0.85f) {
        // heave: proportional + constant effort (a P-only push stalls
        // against the contact geometry halfway up)
        float tq = 30000.0f * gb * err + sgn * 4000.0f * gb - 4200.0f * bAngVel;
        float cap = 46000.0f * gb;
        if (tq > cap) tq = cap; if (tq < -cap) tq = -cap;
        ctrlTorque = tq;
        if (gLen > 100 && grounded) { ctrlFX = -gravX / gLen * 650; ctrlFY = -gravY / gLen * 650; }  // body rises as it stands
      } else {
        // settle: pure PD, no constant push — a constant term keeps
        // driving through the target and overshoots (user report).
        // zeta ~0.75 at these gains, so it arrives instead of flying past.
        float tq = 20000.0f * gb * err - 5200.0f * bAngVel;
        float cap = 26000.0f * gb;
        if (tq > cap) tq = cap; if (tq < -cap) tq = -cap;
        ctrlTorque = tq;
        if (gLen > 100 && grounded && gt < 1.6f) { ctrlFX = -gravX / gLen * 500; ctrlFY = -gravY / gLen * 500; }
      }
      if (gt > 0.7f && fabsf(err) < 0.3f && fabsf(bAngVel) < 1.2f) { getupActive = false; getupBoost = 1.0f; }
      else if (gt > 2.2f) { getupActive = false; if (fabsf(err) > 0.9f && getupBoost < 2.2f) getupBoost *= 1.35f; }
    } else if (grounded && fabsf(err) <= 1.05f) {
      float boost = (int32_t)(landBoostUntil - t0) > 0 ? 1.8f : 1.0f;
      // inverted-pendulum balance. v9.11 (host-sim tuned): the old
      // soft gains (43/9.4, cap 16000, range 0.55) sat BELOW the
      // gravity-fed pendulum torque at moderate leans, and the
      // 0.55..0.9 band was a dead zone with no controller at all —
      // walks leaned into it and fell. Stiffer PD, higher cap, and
      // authority out to 1.05 rad: in simulation 0 falls and 98%
      // walk arrivals across all four gravity walls.
      float tq = INERTIA * (75.0f * err - 11.0f * bAngVel) * boost;
      float cap = 26000.0f * boost;
      if (tq > cap) tq = cap; if (tq < -cap) tq = -cap;
      ctrlTorque = tq;
      // shift the COM back over the feet (the pendulum's "step").
      // OFF while walking: the walk leans forward on purpose and the
      // shift force pushes straight against the drive (sim: it ate
      // half the walk force).
      if (gLen > 100 && !gWalkActive) {
        float ghx = gravX / gLen, ghy = gravY / gLen;
        float s = 420.0f * sinf(err) * boost;
        ctrlFX = ghy * s; ctrlFY = -ghx * s;
      }
    }
    // lying flat and resting -> start the get-up action
    if (!grounded || fabsf(err) <= 0.9f) restTime = 0;
    if (!getupActive && (int32_t)(stunUntil - t0) <= 0 && grounded && fabsf(err) > 0.9f && fabsf(bAngVel) < 0.5f && speed < 30) {
      restTime += frameDt;
      if (restTime > 0.4f) {
        getupActive = true; getupStart = t0; restTime = 0;
        impX = sinf(bAng) * 60; impY = -cosf(bAng) * 60;      // push off the surface (softened: was overshooting)
        impAng = (err > 0 ? 1 : -1) * 1.2f;
        Serial.println("[v8] get up!");
      }
    }
    if (hopPending) {  // emote hop: a small jump against gravity
      hopPending = false;
      if (grounded && gLen > 100) { physVX -= gravX / gLen * 150; physVY -= gravY / gLen * 150; }
    }
    frameImpact = 0;
    for (int s = 0; s < steps; s++) {
      physVX += gravX * h; physVY += gravY * h;
      physVX += (ctrlFX + gBhvFX) * h; physVY += (ctrlFY + gBhvFY) * h;   // controller + behavior forces
      bAngVel += ctrlTorque * (grounded ? 1.0f : 0.0f) / INERTIA * h;  // no air torque: it pumped spin and diverged (v8.2)
      if (s == 0 && (impX != 0 || impY != 0 || impAng != 0)) {
        physVX += impX; physVY += impY; bAngVel += impAng;
      }
      // hard clamps: the motion must never diverge
      if (bAngVel > 7) bAngVel = 7; if (bAngVel < -7) bAngVel = -7;
      float spd = sqrtf(physVX * physVX + physVY * physVY);
      if (spd > 700) { physVX *= 700 / spd; physVY *= 700 / spd; }
      physX += physVX * h; physY += physVY * h;
      bAng += bAngVel * h;
      float upx = sinf(bAng), upy = -cosf(bAng);
      for (int c = 0; c < 2; c++) {                // both capsule circles
        float sgn = c == 0 ? 1.0f : -1.0f;
        float ox = upx * L * sgn, oy = upy * L * sgn;   // COM -> circle center
        float px = physX + ox, py = physY + oy;
        for (int w = 0; w < 4; w++) {              // 4 walls
          float nx = 0, ny = 0, pen = 0;
          if (w == 0) { nx = -1; pen = (px + R) - MX; }
          if (w == 1) { nx = 1;  pen = (-MX) - (px - R); }
          if (w == 2) { ny = -1; pen = (py + R) - MY; }
          if (w == 3) { ny = 1;  pen = (-MY) - (py - R); }
          if (pen <= 0) continue;
          contactNow = true;
          physX += nx * pen; physY += ny * pen;   // positional correction
          px += nx * pen; py += ny * pen;
          float vpx = physVX - bAngVel * oy, vpy = physVY + bAngVel * ox;  // point velocity
          float vn = vpx * nx + vpy * ny;
          float j = 0;
          if (vn < 0) {
            if (-vn > frameImpact) frameImpact = -vn;
            float rn = ox * ny - oy * nx;
            float eff = 1.0f + rn * rn / INERTIA;
            float e = (vn < -60) ? 0.22f : 0.0f;   // restitution on hard hits
            j = -(1 + e) * vn / eff;
            physVX += j * nx; physVY += j * ny;
            bAngVel += (ox * (j * ny) - oy * (j * nx)) / INERTIA;
          }
          {  // friction: ANY penetrating contact grips (used to run only
             // on impact substeps, with a clamp tied to that substep's
             // tiny normal impulse -> the feet skated and it toppled).
             // While walking the grip eases to 35%: full grip is a
             // viscous lock on the contact point (~42/s) that capped
             // the walk at ~4 px/s no matter the drive force (v9.11).
            float fscale = gWalkActive ? 0.35f : 1.0f;
            float tx = -ny, ty = nx;
            float vpx2 = physVX - bAngVel * oy, vpy2 = physVY + bAngVel * ox;
            float vt = vpx2 * tx + vpy2 * ty;
            float rt = ox * ty - oy * tx;
            float effT = 1.0f + rt * rt / INERTIA;
            float jt = -vt * 0.9f * fscale / effT;
            float jmax = 1.6f * (j > 10.0f ? j : 10.0f) * fscale;
            if (jt > jmax) jt = jmax; if (jt < -jmax) jt = -jmax;
            physVX += jt * tx; physVY += jt * ty;
            bAngVel += (ox * (jt * ty) - oy * (jt * tx)) / INERTIA;
          }
        }
      }
      float drag = grounded ? 0.6f : 0.15f;
      physVX *= (1 - drag * h); physVY *= (1 - drag * h);
      bAngVel *= (1 - (grounded ? 2.0f : 0.25f) * h);
      // at rest: sleep — ONLY at true rest. The old condition also
      // fired mid-walk (the friction-locked creep sits under the
      // thresholds), and x0.8 per substep strangled the walk drive
      // to ~2.5 px/s (v9.11, found by host simulation).
      if (grounded && fabsf(physVX) < 6 && fabsf(physVY) < 6 && fabsf(bAngVel) < 0.12f &&
          fabsf(gBhvFX) + fabsf(gBhvFY) < 1 && fabsf(ctrlFX) + fabsf(ctrlFY) < 1 && !getupActive) {
        physVX *= 0.8f; physVY *= 0.8f; bAngVel *= 0.8f;
      }
      err = wrapPi(standRoll - bAng);
    }
    grounded = contactNow;
    bAng = wrapPi(bAng);
  }

  // --- head springs + autonomous behavior brain (v9) ---
  static float headRollS = 0, headYawS = 0, headPitchS = 0;
  static float headRollV = 0, headYawV = 0, headPitchV = 0;
  static float squashS = 0, squashV = 0;
  static float armSwLS = 0, armSwLV = 0, armSwRS = 0, armSwRV = 0;
  static float armRaLS = 0, armRaLV = 0, armRaRS = 0, armRaRV = 0;
  static float legSwLS = 0, legSwLV = 0, legSwRS = 0, legSwRV = 0;
  static float kneeLS = 0, kneeLV = 0, kneeRS = 0, kneeRV = 0;
  static float walkYawS = 0, walkYawV = 0, walkFaceT = 0;  // face the walk direction
  static int bhvState = 0;  // 0 idle, 1 walk, 2 exercise
  static uint32_t bhvStateAt = 0, calmSince = 0, nextActionAt = 0, lookAt = 0;
  static float walkTX = 0, walkTY = 0, stepPhase = 0, lookYaw = 0;
  static float bhvHeadYaw = 0, bhvHeadRoll = 0, bhvHeadPitch = 0;
  static float exBob = 0, exRoll = 0, exSquash = 0, walkBob = 0;
  {
    float errNow = wrapPi(standRoll - bAng);
    bool stunned = (int32_t)(stunUntil - t0) > 0;
    bool standing = grounded && fabsf(errNow) < 0.3f &&
                    (fabsf(physVX) + fabsf(physVY)) < 60 && !stunned && !getupActive;
    if (standing) { if (!calmSince) calmSince = t0; } else calmSince = 0;
    bool calm = calmSince && (t0 - calmSince > 500);
    bhvHeadYaw = 0; bhvHeadRoll = 0; bhvHeadPitch = 0;
    exBob = 0; exRoll = 0; exSquash = 0; walkBob = 0;
    gBhvFX = 0; gBhvFY = 0;
    walkFaceT = 0;
    // start walking toward the longer free stretch of the gravity
    // floor (user idea); false when there is no room either way.
    auto startWalk = [&]() -> bool {
      float gl = gLen > 1 ? gLen : 1;
      float ghx = gravX / gl, ghy = gravY / gl;
      float txv = -ghy, tyv = ghx;
      auto freeLen = [&](float dx, float dy) {
        float t = 1e9f;
        if (dx > 1e-6f) t = fminf(t, (40.0f - physX) / dx);
        else if (dx < -1e-6f) t = fminf(t, (-40.0f - physX) / dx);
        if (dy > 1e-6f) t = fminf(t, (62.0f - physY) / dy);
        else if (dy < -1e-6f) t = fminf(t, (-62.0f - physY) / dy);
        return t;
      };
      float fp = freeLen(txv, tyv), fm = freeLen(-txv, -tyv);
      float dir = fp >= fm ? 1.0f : -1.0f;
      float free = fp >= fm ? fp : fm;
      if (free < 30) return false;
      float distW = 45 + (rand() % 55);
      if (distW > free - 12) distW = free - 12;
      walkTX = physX + txv * dir * distW; walkTY = physY + tyv * dir * distW;
      if (walkTX > 36) walkTX = 36; if (walkTX < -36) walkTX = -36;
      if (walkTY > 100) walkTY = 100; if (walkTY < -100) walkTY = -100;
      bhvState = 1; bhvStateAt = t0;
      Serial.printf("[bhv] walk free=%.0f dist=%.0f\n", free, distW);
      return true;
    };
    if (bhvState != 0) {  // abort check with state-aware thresholds (walking is fast by design)
      float spd = fabsf(physVX) + fabsf(physVY);
      bool ok = grounded && !stunned && !getupActive &&
                fabsf(errNow) < (bhvState == 1 ? 0.65f : 0.3f) &&
                spd < (bhvState == 1 ? 120 : 60);
      if (!ok) { bhvState = 0; nextActionAt = 0; Serial.println("[bhv] abort -> idle"); }
    }
    if (bhvState == 0) {
      if (t0 > lookAt) { lookAt = t0 + 1800 + (rand() % 2200); lookYaw = ((rand() % 44) - 22) * 0.01f; }
      bhvHeadYaw = lookYaw;
      if (!nextActionAt && calmSince) nextActionAt = t0 + 5000 + (rand() % 4000);
      if (calm && nextActionAt && t0 > nextActionAt) {
        nextActionAt = 0;
        int roll = rand() % 100;
        if (roll < 15) { bhvState = 3; bhvStateAt = t0; Serial.println("[bhv] wave"); }
        else if (roll < 55) { bhvState = 2; bhvStateAt = t0; Serial.println("[bhv] exercise"); }
        else if (!startWalk()) { bhvState = 2; bhvStateAt = t0; Serial.println("[bhv] exercise (no room)"); }
      }
    } else if (bhvState == 1) {
      float dx = walkTX - physX, dy = walkTY - physY;
      float d = sqrtf(dx * dx + dy * dy);
      if (d < 14 || t0 - bhvStateAt > 6000) {
        if (d < 14 && (rand() % 100) < 35 && startWalk()) {
          Serial.println("[bhv] arrived -> walk again");
        } else {
          bhvState = 0; nextActionAt = t0 + 4000 + (rand() % 4000);
          Serial.println("[bhv] arrived -> idle");
        }
      } else {
        float ux = dx / d, uy = dy / d;
        float des = d * 1.4f; if (des > 40) des = 40;
        if (d > 17 && des < 26) des = 26;  // v9.12: minimum cruise, no creep-in
        float cv = physVX * ux + physVY * uy;
        float wf = (des - cv) * 6.0f;  // v9.11: stronger drive, capped
        if (wf > 700) wf = 700; if (wf < -700) wf = -700;
        gBhvFX = ux * wf; gBhvFY = uy * wf;
        // face the walk direction: side of the target along the body's right axis
        float side = ux * cosf(bAng) + uy * sinf(bAng);
        walkFaceT = side >= 0 ? 1.45f : -1.45f;
        static uint32_t walkLogAt = 0;
        if (t0 - walkLogAt > 400) { walkLogAt = t0; Serial.printf("[bhv] walking yaw=%.2f tgt=%.2f side=%.2f pos=(%.0f,%.0f)\n", walkYawS, walkFaceT, side, physX, physY); }
        stepPhase += fabsf(cv) * dt * 0.125f;  // matched to the stride (see leg shaping)
        walkBob = -fabsf(sinf(stepPhase)) * 0.02f;  // body dips at each foot plant
        exRoll = sinf(stepPhase * 2.0f) * 0.025f;    // weight shifts side to side per step
        bhvHeadYaw = lookYaw * 0.4f;
      }
    } else if (bhvState == 2) {
      float et = (t0 - bhvStateAt) * 0.001f;
      if (et < 1.2f) { bhvHeadPitch = -0.10f; exSquash = -0.045f; }  // stretch up
      else if (et < 3.6f) { float p = (et - 1.2f) / 0.8f; exBob = -0.030f * (0.5f - 0.5f * cosf(p * 6.28318f)); bhvHeadPitch = 0.07f; }  // squats x3
      else if (et < 5.6f) { float p = (et - 3.6f) * 3.14159f; bhvHeadYaw = sinf(p) * 0.28f; bhvHeadRoll = sinf(p - 1.5708f) * 0.10f; }  // neck rolls
      else if (et < 7.6f) { float p = (et - 5.6f) / 0.36f; exBob = fabsf(sinf(p * 3.14159f)) * 0.010f; exRoll = sinf(p * 3.14159f) * 0.045f; }  // marching
      else if (et < 9.0f) { bhvHeadPitch = -0.05f; exSquash = -0.025f * (1.0f - (et - 7.6f) / 1.4f); }  // deep breath
      else if ((rand() % 100) < 50 && startWalk()) { Serial.println("[bhv] exercise -> walk"); }
      else { bhvState = 0; nextActionAt = t0 + 5000 + (rand() % 5000); Serial.println("[bhv] done -> idle"); }
    } else if (bhvState == 3) {  // wave a hand at nobody in particular
      float et = (t0 - bhvStateAt) * 0.001f;
      bhvHeadRoll = 0.08f;
      if (et >= 1.8f) { bhvState = 0; nextActionAt = t0 + 4000 + (rand() % 4000); Serial.println("[bhv] wave done"); }
    }
    gWalkActive = (bhvState == 1);  // read by next frame's controller/physics
  }

  // --- landing / free-fall bookkeeping (flail while airborne) ---
  static float airTime = 0, flailAmt = 0;
  if (grounded) {
    if (airTime > 0.25f) {  // LANDED event
      landBoostUntil = t0 + 450;
      squashV += frameImpact * 0.0011f;    // body squash on impact
      headPitchV += frameImpact * 0.0016f; // head nod on impact
      if (frameImpact > 260) { stunUntil = t0 + 500; Serial.println("[v8] stunned!"); }  // hard landing: brief stun
    }
    airTime = 0;
  } else airTime += dt;
  {
    float flailTarget = (airTime > 0.12f && (fabsf(physVX) + fabsf(physVY)) > 60) ? 1.0f : 0.0f;
    float fl = dt * (flailTarget > flailAmt ? 10 : 22); if (fl > 1) fl = 1;  // stop flailing fast on landing
    flailAmt += (flailTarget - flailAmt) * fl;
  }

  {  // head + squash springs (secondary motion). Substepped with a
     // clamped dt and NaN-guarded: at ~10fps a raw-dt spring diverged
     // on frame hitches and NaN'd every vertex (v9.1 bug: character
     // vanished while physics stayed fine).
    // --- emote layer (BtnA): while an emote runs it overrides the
    // head / squash / arm targets with its scripted curves ---
    float emPitch = 0, emYaw = 0, emRoll = 0, emSquash = 0, emRa = 0, emSw = 0;
    bool emOn = false, emArms = false;
    if (emoteId >= 0) {
      float et = (t0 - emoteAt) * 0.001f;
      float dur = 1.3f;
      emOn = true;
      switch (emoteId) {
        case 0: { float b = sinf(3.14159f * ez01(et / 1.3f)); emRa = 2.3f * b; emSquash = -0.05f * b; emPitch = -0.08f * b; emArms = true; } break;  // banzai
        case 1: dur = 1.1f; emPitch = 0.20f * fabsf(sinf(3.14159f * et / 0.5f)) * (et < 1.0f ? 1.0f : 0.0f); break;  // nod nod
        case 2: dur = 1.2f; { float b = sinf(3.14159f * ez01(et / 1.2f)); emRa = 1.9f * b; emPitch = -0.06f * b; emArms = true; } break;  // hop (impulse fired at start)
        case 3: dur = 1.4f; { float w = sinf(6.28318f * et * 1.3f) * (1.0f - et / 1.4f * 0.4f); emRoll = 0.10f * w; emSw = 0.3f * w; emArms = true; } break;  // happy sway
        case 10: dur = 1.5f; { float e = ez01(et / 0.5f); emPitch = 0.36f * e; emSquash = 0.055f * e; } break;  // droop
        case 11: dur = 1.1f; emYaw = 0.30f * sinf(6.28318f * et * 2.2f) * (1.0f - et / 1.1f * 0.5f); break;  // no-no shake
        case 12: dur = 0.9f; emRoll = 0.045f * sinf(6.28318f * et * 11.0f); emPitch = 0.10f; break;  // shiver
        case 13: dur = 1.4f; { float e = ez01(et / 0.35f); emYaw = emoteSide * 0.42f * e; emRoll = emoteSide * 0.10f * e; } break;  // sulky look-away
        default: emOn = false; break;
      }
      if (et > dur) { emoteId = -1; emOn = false; }
    }
    float hRollT = emOn ? emRoll : bhvHeadRoll - bAngVel * 0.08f;  // head lags body rotation (gentle)
    float hYawT = emOn ? emYaw : bhvHeadYaw + sinf(t0 * 0.037f + 1.3f) * 0.35f * flailAmt;
    float hPitchT = emOn ? emPitch : bhvHeadPitch;
    float sqT = emOn ? emSquash : exSquash;
    // arm targets: what the body is doing must read from the arms
    float swTL = -bAngVel * 0.03f, swTR = -bAngVel * 0.03f, raTL = 0, raTR = 0;
    if (flailAmt > 0.03f) {  // panic: arms up, waving
      raTL = raTR = 2.2f * flailAmt;
      float w = sinf(t0 * 0.055f) * 0.5f * flailAmt;
      swTL = w; swTR = -w;
    } else if (getupActive) {  // pushing off the ground
      swTL = swTR = -0.7f;
    } else if (bhvState == 1) {  // walking: arms swing against the steps
      float s = sinf(stepPhase) * 0.45f;
      swTL = s; swTR = -s;
    } else if (bhvState == 2) {  // exercise routine
      float et = (t0 - bhvStateAt) * 0.001f;
      if (et < 1.2f) { raTL = raTR = 2.3f; }                        // stretch: arms overhead
      else if (et < 3.6f) { swTL = swTR = -1.05f; }                 // squats: arms forward
      else if (et < 7.6f && et >= 5.6f) { float s = sinf((et - 5.6f) / 0.36f * 3.14159f) * 0.5f; swTL = s; swTR = -s; }  // marching
      else if (et >= 7.6f && et < 9.0f) { float k = sinf((et - 7.6f) / 1.4f * 3.14159f); raTL = raTR = 1.15f * k; }      // deep breath
    } else if (bhvState == 3) {  // waving: right arm up, swinging
      float et = (t0 - bhvStateAt) * 0.001f;
      float env = et < 0.25f ? et / 0.25f : (et > 1.5f ? (1.8f - et) / 0.3f : 1.0f);
      if (env < 0) env = 0;
      raTR = 2.25f * env;
      swTR = sinf(et * 15.708f) * 0.38f * env;
    }
    if (emOn && emArms) {  // emote arm override
      raTL = raTR = emRa;
      if (emoteId == 3) { swTL = emSw; swTR = -emSw; }
    }
    // leg targets: contralateral gait when walking, alternating march
    float lgTL = 0, lgTR = 0;
    if (bhvState == 1) {
      // near-triangle swing (v9.13): a sine sweep moves the stance
      // foot fast in the middle and drags it at the ends — measured
      // ~48% foot skate, reads as sliding on ice. The triangle keeps
      // the stance sweep at ~constant speed matched to the body
      // (rate 0.125 below), so the planted foot looks planted.
      float tr = (2.0f / 3.14159f) * asinf(0.95f * sinf(stepPhase)) * 0.38f;
      lgTL = -tr; lgTR = tr;
    } else if (bhvState == 2) {
      float et = (t0 - bhvStateAt) * 0.001f;
      if (et >= 5.6f && et < 7.6f) {
        float s = sinf((et - 5.6f) / 0.36f * 3.14159f) * 0.5f;
        lgTL = s; lgTR = -s;
      }
    }
    // knee targets (v9.18): the swing leg bends while it comes
    // forward; squats bend both knees with the dip.
    float knTL = 0, knTR = 0;
    if (bhvState == 1) {
      // shaped (pow 1.4) and smaller than v9.18's 0.75: the bend must
      // be gone by foot plant or the step reads as a stumble.
      float cs = cosf(stepPhase);
      knTL = cs < 0 ? powf(-cs, 1.4f) * 0.6f : 0;
      knTR = cs > 0 ? powf(cs, 1.4f) * 0.6f : 0;
    } else if (bhvState == 2) {
      float et = (t0 - bhvStateAt) * 0.001f;
      if (et >= 1.2f && et < 3.6f) {  // squats
        float p = (et - 1.2f) / 0.8f;
        float c = 0.5f - 0.5f * cosf(p * 6.28318f);
        knTL = knTR = c * 1.0f;
      } else if (et >= 5.6f && et < 7.6f) {  // marching
        float th = (et - 5.6f) / 0.36f * 3.14159f;
        float cs = cosf(th);
        knTL = cs > 0 ? cs * 0.85f : 0;
        knTR = cs < 0 ? -cs * 0.85f : 0;
      }
    }
    float sdt = dt > 0.06f ? 0.06f : dt;
    for (int s = 0; s < 3; s++) {
      float h = sdt / 3;
      headRollV += (80 * (hRollT - headRollS) - 13 * headRollV) * h;
      headYawV += (70 * (hYawT - headYawS) - 11 * headYawV) * h;
      headPitchV += (80 * (hPitchT - headPitchS) - 13 * headPitchV) * h;
      headRollS += headRollV * h; headYawS += headYawV * h; headPitchS += headPitchV * h;
      squashV += (180 * (sqT - squashS) - 20 * squashV) * h;
      squashS += squashV * h;
      armSwLV += (90 * (swTL - armSwLS) - 13 * armSwLV) * h;
      armSwRV += (90 * (swTR - armSwRS) - 13 * armSwRV) * h;
      armRaLV += (70 * (raTL - armRaLS) - 12 * armRaLV) * h;
      armRaRV += (70 * (raTR - armRaRS) - 12 * armRaRV) * h;
      armSwLS += armSwLV * h; armSwRS += armSwRV * h;
      armRaLS += armRaLV * h; armRaRS += armRaRV * h;
      legSwLV += (90 * (lgTL - legSwLS) - 13 * legSwLV) * h;
      legSwRV += (90 * (lgTR - legSwRS) - 13 * legSwRV) * h;
      legSwLS += legSwLV * h; legSwRS += legSwRV * h;
      kneeLV += (170 * (knTL - kneeLS) - 18 * kneeLV) * h;
      kneeRV += (170 * (knTR - kneeRS) - 18 * kneeRV) * h;
      kneeLS += kneeLV * h; kneeRS += kneeRV * h;
      walkYawV += (60 * (walkFaceT - walkYawS) - 11 * walkYawV) * h;
      walkYawS += walkYawV * h;
    }
    if (!isfinite(walkYawS) || !isfinite(walkYawV)) { walkYawS = 0; walkYawV = 0; }
    if (!isfinite(armSwLS) || !isfinite(armSwLV)) { armSwLS = 0; armSwLV = 0; }
    if (!isfinite(armSwRS) || !isfinite(armSwRV)) { armSwRS = 0; armSwRV = 0; }
    if (!isfinite(armRaLS) || !isfinite(armRaLV)) { armRaLS = 0; armRaLV = 0; }
    if (!isfinite(armRaRS) || !isfinite(armRaRV)) { armRaRS = 0; armRaRV = 0; }
    if (!isfinite(legSwLS) || !isfinite(legSwLV)) { legSwLS = 0; legSwLV = 0; }
    if (!isfinite(legSwRS) || !isfinite(legSwRV)) { legSwRS = 0; legSwRV = 0; }
    if (!isfinite(kneeLS) || !isfinite(kneeLV)) { kneeLS = 0; kneeLV = 0; }
    if (!isfinite(kneeRS) || !isfinite(kneeRV)) { kneeRS = 0; kneeRV = 0; }
    gArmSwingL = armSwLS; gArmSwingR = armSwRS;
    gArmRaiseL = armRaLS; gArmRaiseR = armRaRS;
    gLegSwingL = legSwLS; gLegSwingR = legSwRS;
    gKneeL = kneeLS; gKneeR = kneeRS;
    if (!isfinite(headRollS) || !isfinite(headRollV)) { headRollS = 0; headRollV = 0; }
    if (!isfinite(headYawS) || !isfinite(headYawV)) { headYawS = 0; headYawV = 0; }
    if (!isfinite(headPitchS) || !isfinite(headPitchV)) { headPitchS = 0; headPitchV = 0; }
    if (!isfinite(squashS) || !isfinite(squashV)) { squashS = 0; squashV = 0; }
    if (squashS < -0.1f) squashS = -0.1f;
    if (squashS > 0.3f) squashS = 0.3f;
    // hard clamp: the head never bends more than ~20 degrees
    gHeadRoll = headRollS < -0.35f ? -0.35f : (headRollS > 0.35f ? 0.35f : headRollS);
    gHeadYaw = headYawS < -0.38f ? -0.38f : (headYawS > 0.38f ? 0.38f : headYawS);
    gHeadPitch = headPitchS < -0.30f ? -0.30f : (headPitchS > 0.35f ? 0.35f : headPitchS);
    gSquash = squashS < -0.08f ? -0.08f : (squashS > 0.22f ? 0.22f : squashS);
  }

  float angle = imuYaw * 0.6f + sinf(t0 * 0.00035f) * 0.05f + walkYawS;
  float tilt = 0.08f + imuPitch + (speaking ? sinf(t0 * 0.013f) * 0.03f : 0);
  float bob = sinf(t0 * 0.0011f) * 0.006f + (speaking ? sinf(t0 * 0.02f) * 0.004f : 0) + walkBob + exBob;
  float flailRoll = sinf(t0 * 0.050f) * 0.32f * flailAmt;        // panic wobble
  float flailYaw = sinf(t0 * 0.037f + 1.3f) * 0.5f * flailAmt;   // looking around frantically
  render(angle + flailYaw, tilt, bob, physX, physY, bAng + flailRoll + exRoll, t0);
  static uint32_t logCnt = 0;
  if (imuOk && ++logCnt % 45 == 0) {
    Serial.printf("[imu] a=(%.2f, %.2f, %.2f) pitch=%.2f pos=(%.0f, %.0f) roll=%.2f stand=%.2f gr=%d\n",
                  ax, ay, az, imuPitch, physX, physY, bAng, standRoll, grounded ? 1 : 0);
  }
}
