// V5.1: full-scratch tiny 3D engine on M5StickS3.
// MDL1 model, z-buffer, flat toon-ish shading.
// Speed: backface culling (per-face doubleSided flag exempt), integer
// edge-function rasterizer with incremental stepping, frame/z buffers
// in internal SRAM (PSRAM fill was the v5.0 bottleneck).
#include <M5Unified.h>
#include <esp_heap_caps.h>
#include <math.h>
#include <string.h>
#include "model_c20_data.h"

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

static bool loadModel() {
  const uint8_t* p = kModelC20;
  if (memcmp(p, "MDL2", 4) != 0) return false;
  memcpy(&gModel.nv, p + 4, 4);
  memcpy(&gModel.nt, p + 8, 4);
  memcpy(gModel.center, p + 12, 12);
  memcpy(&gModel.invScale, p + 24, 4);
  gModel.verts = (const int16_t*)(p + 28);
  gModel.tris = p + 28 + gModel.nv * 6;
  return true;
  // tri stride is 14 bytes (see struct comment)
}

static M5Canvas canvas(&M5.Display);
static int16_t* zbuf = nullptr;
static float* proj = nullptr;  // sx, sy, zv per vertex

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

static void render(float angle, float tilt, float bob, uint32_t t0) {
  uint16_t* fb = (uint16_t*)canvas.getBuffer();
  // background: vertical gradient (dark blue)
  for (int y = 0; y < H; y++) {
    int t = y * 255 / (H - 1);
    int r = (0x1C + (0x30 - 0x1C) * t / 255) >> 3;
    int g = (0x26 + (0x3A - 0x26) * t / 255) >> 2;
    int b = (0x47 + (0x63 - 0x47) * t / 255) >> 3;
    uint16_t bg = swap565((uint16_t)((r << 11) | (g << 5) | b));
    uint16_t* row = fb + y * W;
    for (int x = 0; x < W; x++) row[x] = bg;
  }
  memset(zbuf, 0x7F, W * H * 2);

  float cy = cosf(angle), sy = sinf(angle);
  float ct = cosf(tilt), st = sinf(tilt);
  const float tx = gModel.center[0], ty = gModel.center[1], tz = gModel.center[2];
  const float dist = 1.78f;  // full-body framing (matches denno-office reference)
  const float f = 447.9f;
  const float inv = gModel.invScale;

  for (uint32_t i = 0; i < gModel.nv; i++) {
    float x = gModel.verts[i * 3 + 0] * inv + gModel.center[0] - tx;
    float y = gModel.verts[i * 3 + 1] * inv + gModel.center[1] - ty + bob;
    float z = gModel.verts[i * 3 + 2] * inv + gModel.center[2] - tz;
    float xr = x * cy + z * sy;
    float zr = -x * sy + z * cy;
    float yr = y * ct - zr * st;
    float zf = zr * ct + y * st;
    float zv = dist - zf;
    if (zv < 0.05f) zv = 0.05f;
    proj[i * 3 + 0] = W * 0.5f + xr * f / zv;
    proj[i * 3 + 1] = H * 0.5f - yr * f / zv;
    proj[i * 3 + 2] = zv;
  }

  const float lx = 0.35f, ly = 0.75f, lz = 0.55f;
  uint32_t drawn = 0, culled = 0;
  for (int pass = 0; pass < 2; pass++) {  // pass 0: opaque, pass 1: transparent (blend, no z-write)
  for (uint32_t i = 0; i < gModel.nt; i++) {
    const uint8_t* t = gModel.tris + i * 14;
    int alpha = t[12];
    if ((pass == 0) != (alpha >= 250)) continue;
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
    drawn++;
  }
  }
  canvas.pushSprite(0, 0);
  static uint32_t frames = 0;
  if (++frames % 30 == 0) {
    Serial.printf("[v5] frame %lu ms, drawn %lu, culled %lu\n",
                  (unsigned long)(millis() - t0), (unsigned long)drawn, (unsigned long)culled);
  }
}

void setup() {
  Serial.begin(115200);
  auto cfg = M5.config();
  cfg.fallback_board = m5gfx::board_t::board_M5StickS3;
  M5.begin(cfg);
  M5.Display.setRotation(0);
  if (!loadModel()) {
    Serial.println("[v5] model load FAILED");
    return;
  }
  Serial.printf("[v5] model ok: %lu verts, %lu tris\n",
                (unsigned long)gModel.nv, (unsigned long)gModel.nt);
  canvas.setPsram(false);  // internal SRAM framebuffer (fast fill)
  canvas.setColorDepth(16);
  if (!canvas.createSprite(W, H)) {
    Serial.println("[v5] sprite alloc failed, falling back to PSRAM");
    canvas.setPsram(true);
    canvas.createSprite(W, H);
  }
  zbuf = (int16_t*)heap_caps_malloc(W * H * 2, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!zbuf) zbuf = (int16_t*)ps_malloc(W * H * 2);
  proj = (float*)ps_malloc(gModel.nv * 3 * 4);
  Serial.printf("[v5] buffers ready (zbuf: %s)\n", zbuf ? "ok" : "FAILED");
}

// IMU tilt control: lean the device left/right -> model yaws,
// tilt it fore/aft -> model pitches. Neutral pose is captured at
// boot (average of the first reads). Signs may need flipping after
// a hands-on check.
static constexpr float YAW_SIGN = 1.0f;
static constexpr float PITCH_SIGN = 1.0f;
static float imuYaw = 0, imuPitch = 0;
static float neutralV[3] = {0, 0, 0};
static bool haveNeutral = false;

void loop() {
  uint32_t t0 = millis();
  float ax, ay, az;
  float targetYaw = 0, targetPitch = 0;
  bool imuOk = M5.Imu.getAccel(&ax, &ay, &az);
  if (imuOk) {
    float len = sqrtf(ax * ax + ay * ay + az * az);
    if (len > 0.5f) {
      float nx = ax / len, ny = ay / len, nz = az / len;
      if (!haveNeutral) {
        static float acc[3] = {0, 0, 0};
        static int cnt = 0;
        acc[0] += nx; acc[1] += ny; acc[2] += nz;
        if (++cnt >= 15) {
          float l2 = sqrtf(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
          neutralV[0] = acc[0] / l2; neutralV[1] = acc[1] / l2; neutralV[2] = acc[2] / l2;
          haveNeutral = true;
          Serial.printf("[imu] neutral=(%.2f, %.2f, %.2f)\n", neutralV[0], neutralV[1], neutralV[2]);
        }
      } else {
        targetYaw = YAW_SIGN * (atan2f(nx, sqrtf(ny * ny + nz * nz)) -
                                atan2f(neutralV[0], sqrtf(neutralV[1] * neutralV[1] + neutralV[2] * neutralV[2])));
        targetPitch = PITCH_SIGN * (atan2f(nz, sqrtf(nx * nx + ny * ny)) -
                                    atan2f(neutralV[2], sqrtf(neutralV[0] * neutralV[0] + neutralV[1] * neutralV[1])));
        if (targetYaw > 1.0f) targetYaw = 1.0f;
        if (targetYaw < -1.0f) targetYaw = -1.0f;
        if (targetPitch > 0.6f) targetPitch = 0.6f;
        if (targetPitch < -0.6f) targetPitch = -0.6f;
      }
    }
  }
  imuYaw += (targetYaw - imuYaw) * 0.22f;
  imuPitch += (targetPitch - imuPitch) * 0.22f;
  float angle = imuYaw + sinf(t0 * 0.00035f) * 0.05f;
  float tilt = 0.08f + imuPitch;
  float bob = sinf(t0 * 0.0011f) * 0.006f;
  render(angle, tilt, bob, t0);
  static uint32_t logCnt = 0;
  if (imuOk && ++logCnt % 45 == 0) {
    Serial.printf("[imu] a=(%.2f, %.2f, %.2f) yaw=%.2f pitch=%.2f\n", ax, ay, az, imuYaw, imuPitch);
  }
}
