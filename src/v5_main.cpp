// V5: full-scratch tiny 3D engine on M5StickS3 (no MakoTalk in this env).
// Renders model_c20 (MDL1) with a z-buffered flat-shaded rasterizer.
// Screen: 135x240. No backface culling in v5.0 (z-buffer decides).
#include <M5Unified.h>
#include <math.h>
#include <string.h>
#include "model_c20_data.h"

static constexpr int W = 135;
static constexpr int H = 240;

// ---- MDL1 model ----
struct Model {
  uint32_t nv, nt;
  float center[3];
  float invScale;
  const int16_t* verts;   // nv * 3
  const uint8_t* tris;    // nt * 12 bytes: u16 i0,i1,i2, u16 color, i8 n[3], u8 pad
};
static Model gModel;

static bool loadModel() {
  const uint8_t* p = kModelC20;
  if (memcmp(p, "MDL1", 4) != 0) return false;
  memcpy(&gModel.nv, p + 4, 4);
  memcpy(&gModel.nt, p + 8, 4);
  memcpy(gModel.center, p + 12, 12);
  memcpy(&gModel.invScale, p + 24, 4);
  gModel.verts = (const int16_t*)(p + 28);
  gModel.tris = p + 28 + gModel.nv * 6;
  return true;
}

// ---- frame buffers ----
static M5Canvas canvas(&M5.Display);
static int16_t* zbuf = nullptr;      // W*H, smaller = nearer
static float* proj = nullptr;        // per-vertex: sx, sy, zview  (nv * 3)

static inline uint16_t swap565(uint16_t c) { return (uint16_t)((c >> 8) | (c << 8)); }

static uint16_t shadeColor(uint16_t c, float s) {
  int r = (c >> 11) & 31, g = (c >> 5) & 63, b = c & 31;
  r = (int)(r * s); g = (int)(g * s); b = (int)(b * s);
  if (r > 31) r = 31; if (g > 63) g = 63; if (b > 31) b = 31;
  return (uint16_t)((r << 11) | (g << 5) | b);
}

struct Tri {
  float x0, y0, x1, y1, x2, y2;
  float z0, dzdx, dzdy;
  uint16_t color;
};

static void rasterize(const Tri& t) {
  int minx = (int)floorf(fminf(t.x0, fminf(t.x1, t.x2)));
  int maxx = (int)ceilf(fmaxf(t.x0, fmaxf(t.x1, t.x2)));
  int miny = (int)floorf(fminf(t.y0, fminf(t.y1, t.y2)));
  int maxy = (int)ceilf(fmaxf(t.y0, fmaxf(t.y1, t.y2)));
  if (minx < 0) minx = 0; if (miny < 0) miny = 0;
  if (maxx > W - 1) maxx = W - 1; if (maxy > H - 1) maxy = H - 1;
  if (minx > maxx || miny > maxy) return;
  float area = (t.x1 - t.x0) * (t.y2 - t.y0) - (t.y1 - t.y0) * (t.x2 - t.x0);
  if (area == 0) return;
  float inv = 1.0f / area;
  uint16_t* fb = (uint16_t*)canvas.getBuffer();
  for (int y = miny; y <= maxy; y++) {
    float py = y + 0.5f;
    float zrow = t.z0 + t.dzdy * (py - t.y0);
    for (int x = minx; x <= maxx; x++) {
      float px = x + 0.5f;
      float w0 = ((t.x1 - px) * (t.y2 - py) - (t.y1 - py) * (t.x2 - px)) * inv;
      float w1 = ((t.x2 - px) * (t.y0 - py) - (t.y2 - py) * (t.x0 - px)) * inv;
      float w2 = 1.0f - w0 - w1;
      if (w0 < 0 || w1 < 0 || w2 < 0) continue;
      float zf = zrow + t.dzdx * (px - t.x0);
      int16_t z = (int16_t)(zf * 8000.0f);
      int idx = y * W + x;
      if (z < zbuf[idx]) {
        zbuf[idx] = z;
        fb[idx] = swap565(t.color);
      }
    }
  }
}

static void render(float angle, float bob, uint32_t t0) {
  // background
  uint16_t* fb = (uint16_t*)canvas.getBuffer();
  uint16_t bg = swap565((uint16_t)(((0x2A >> 3) << 11) | ((0x35 >> 2) << 5) | (0x60 >> 3)));
  for (int i = 0; i < W * H; i++) { fb[i] = bg; zbuf[i] = 32767; }

  float cy = cosf(angle), sy = sinf(angle);
  float tilt = 0.08f, ct = cosf(tilt), st = sinf(tilt);
  // target: bust-up framing (matches the baked face composition)
  const float tx = gModel.center[0], ty = gModel.center[1] + 0.163f, tz = gModel.center[2];
  const float dist = 1.082f;
  const float f = 447.9f;  // (H/2)/tan(15deg)
  const float inv = gModel.invScale;

  for (uint32_t i = 0; i < gModel.nv; i++) {
    float x = gModel.verts[i * 3 + 0] * inv + gModel.center[0] - tx;
    float y = gModel.verts[i * 3 + 1] * inv + gModel.center[1] - ty + bob;
    float z = gModel.verts[i * 3 + 2] * inv + gModel.center[2] - tz;
    float xr = x * cy + z * sy;
    float zr = -x * sy + z * cy;
    float yr = y * ct - zr * st;
    float zf = zr * ct + y * st;   // note: tilt applied around X
    float zv = dist - zf;
    if (zv < 0.05f) zv = 0.05f;
    proj[i * 3 + 0] = W * 0.5f + xr * f / zv;
    proj[i * 3 + 1] = H * 0.5f - yr * f / zv;
    proj[i * 3 + 2] = zv;
  }

  // light (world space, pointing from upper-left-front)
  const float lx = 0.35f, ly = 0.75f, lz = 0.55f;
  uint32_t drawn = 0;
  for (uint32_t i = 0; i < gModel.nt; i++) {
    const uint8_t* t = gModel.tris + i * 12;
    uint16_t i0, i1, i2, col;
    memcpy(&i0, t + 0, 2); memcpy(&i1, t + 2, 2); memcpy(&i2, t + 4, 2);
    memcpy(&col, t + 6, 2);
    float ax = proj[i0 * 3], ay = proj[i0 * 3 + 1], az = proj[i0 * 3 + 2];
    float bx = proj[i1 * 3], by = proj[i1 * 3 + 1], bz = proj[i1 * 3 + 2];
    float cx = proj[i2 * 3], cyy = proj[i2 * 3 + 1], cz = proj[i2 * 3 + 2];
    float area = (bx - ax) * (cyy - ay) - (by - ay) * (cx - ax);
    if (area == 0) continue;
    // depth plane coefficients (affine in screen space)
    float dzdx = ((bz - az) * (cyy - ay) - (cz - az) * (by - ay)) / area;
    float dzdy = ((cz - az) * (bx - ax) - (bz - az) * (cx - ax)) / area;
    // rotate face normal
    float nx = (int8_t)t[8] / 127.0f, ny = (int8_t)t[9] / 127.0f, nz = (int8_t)t[10] / 127.0f;
    float nxr = nx * cy + nz * sy;
    float nzr = -nx * sy + nz * cy;
    float diff = nxr * lx + ny * ly + nzr * lz;
    if (diff < 0) diff = 0;
    float s = 0.45f + 0.55f * diff;
    Tri tri{ax, ay, bx, by, cx, cyy, az, dzdx, dzdy, shadeColor(col, s)};
    rasterize(tri);
    drawn++;
  }
  canvas.pushSprite(0, 0);
  static uint32_t frames = 0;
  if (++frames % 30 == 0) {
    uint32_t now = millis();
    Serial.printf("[v5] frame %lu ms, tris drawn %lu/%lu\n",
                  (unsigned long)(now - t0), (unsigned long)drawn, (unsigned long)gModel.nt);
  }
}

void setup() {
  Serial.begin(115200);
  auto cfg = M5.config();
  cfg.fallback_board = m5gfx::board_t::board_M5StickS3;
  M5.begin(cfg);
  M5.Display.setRotation(0);
  if (!loadModel()) { Serial.println("[v5] model load FAILED"); return; }
  Serial.printf("[v5] model ok: %lu verts, %lu tris\n",
                (unsigned long)gModel.nv, (unsigned long)gModel.nt);
  canvas.setColorDepth(16);
  canvas.createSprite(W, H);
  zbuf = (int16_t*)ps_malloc(W * H * 2);
  proj = (float*)ps_malloc(gModel.nv * 3 * 4);
  Serial.println("[v5] buffers ready");
}

void loop() {
  uint32_t t0 = millis();
  float angle = sinf(t0 * 0.00035f) * 0.45f;          // slow sway, +-26 deg
  float bob = sinf(t0 * 0.0011f) * 0.006f;            // breathing
  render(angle, bob, t0);
}
