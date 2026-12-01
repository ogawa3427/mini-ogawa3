#include <math.h>
#include "M5Unified.h"
FakeSerial Serial;
M5Class M5;
static uint32_t fakeNow = 30000;
uint32_t millis() { return fakeNow; }
void delay(uint32_t ms) {
  // FAKE_JITTER=1: emulate the real device loop period instead of
  // the idealised 16 ms. On hardware one loop() costs the mesh
  // render + pushSprite + physics (~60-115 ms), and the OTA HTTPS
  // poll (~every 30 s) / log POST (~every 15 s) stalls the loop
  // for hundreds of ms. delay() is the only fake-clock advancer
  // and loop() calls it once per iteration, so the advance here
  // models the whole loop period: base 60-115 ms, ~3% TLS spikes
  // of +300-900 ms. Deterministic LCG so runs are reproducible.
  if (getenv("FAKE_JITTER")) {
    // Level 2 (FAKE_JITTER=2): sustained slow render, base period
    // 110-170 ms -- the frame time then ALWAYS clamps at 0.1 s in
    // loop(), so physics runs at ~65% of clock speed and control
    // at ~7 Hz, the pessimistic end of the device envelope.
    static const uint32_t baseLo = (getenv("FAKE_JITTER")[0] == '2') ? 110u : 60u;
    static const uint32_t baseHi = (getenv("FAKE_JITTER")[0] == '2') ? 60u : 55u;
    static uint32_t rng = 0x2545F491u;
    rng = rng * 1664525u + 1013904223u;
    float u = (float)(rng >> 8) / 16777216.0f;
    uint32_t adv = baseLo + (uint32_t)(u * baseHi);
    rng = rng * 1664525u + 1013904223u;
    if ((rng >> 16) % 33u == 0u) {
      float u2 = (float)(rng >> 8) / 16777216.0f;
      adv += 300u + (uint32_t)(u2 * 600.0f);
    }
    fakeNow += adv;
    return;
  }
  fakeNow += ms;
}
// ---- FAKE_HAND: hand-held gravity profiles (FW 100105 work) ----
// The device is used in a hand, not on a desk: the gravity
// direction in the screen frame wanders, tilts and trembles. Each
// profile returns phi(t), the angle of the gravity-down direction
// away from screen-down (radians, + = toward screen +x). Profile
// time starts at the harness's fake-clock origin (30000 ms).
//   FAKE_HAND=p1:<deg>  static tilt, held the whole run
//   FAKE_HAND=p2        slow swing 30deg * sin(2 pi t / 6 s)
//   FAKE_HAND=p3        composite: wander (14deg @ 7.3 s + 11deg
//                       @ 5.1 s, sum <= ~25deg) + smooth tremor
//                       (~8 Hz sines, <= ~3deg) + step tilts to
//                       +35deg at t=20 s (hold 8 s) and -30deg at
//                       t=40 s (hold 8 s), 0.4 s smooth ramps.
static float handPhi(float t) {
  const char* h = getenv("FAKE_HAND");
  const float D2R = 3.14159265f / 180.0f;
  if (h[0] == 'p' && h[1] == '1') {
    return (float)atof(h + 3) * D2R;
  }
  if (h[0] == 'p' && h[1] == '2') {
    return 30.0f * D2R * sinf(2 * (float)M_PI * t / 6.0f);
  }
  // p3
  float phi = 14.0f * D2R * sinf(2 * (float)M_PI * t / 7.3f)
            + 11.0f * D2R * sinf(2 * (float)M_PI * t / 5.1f + 1.7f)
            + 1.8f * D2R * sinf(2 * (float)M_PI * 7.7f * t + 0.9f)
            + 1.2f * D2R * sinf(2 * (float)M_PI * 9.3f * t + 2.1f);
  auto step = [&](float t0, float deg) {
    // smoothstep ramp up at t0 (0.4 s), hold 8 s, ramp down.
    auto ss = [](float u) { u = u < 0 ? 0 : (u > 1 ? 1 : u); return u * u * (3 - 2 * u); };
    return deg * D2R * (ss((t - t0) / 0.4f) - ss((t - t0 - 8.0f) / 0.4f));
  };
  phi += step(20.0f, 35.0f);
  phi += step(40.0f, -30.0f);
  return phi;
}

bool FakeImu::getAccel(float* x, float* y, float* z) {
  float gx = 0, gy = 1, gz = 0;
  if (getenv("FAKE_HAND")) {
    // Feed through the same path as the device: updateGravity()
    // computes gx=-ax, gy=ay, so ax=-sin(phi), ay=cos(phi) puts
    // the gravity-down direction at angle phi from screen-down.
    float t = (millis() - 30000) / 1000.0f;
    float phi = handPhi(t);
    *x = -sinf(phi); *y = cosf(phi); *z = 0;
    return true;
  }
  if (getenv("FAKE_TIP") && millis() < 36000) { *x = 1; *y = 0; *z = 0; return true; }
  if (const char* r = getenv("FAKE_ROT")) {
    float target = atof(r) * 3.14159265f / 180.0f;
    uint32_t n = millis();
    float k = n < 32000 ? 0.0f : (n > 34000 ? 1.0f : (n - 32000) / 2000.0f);
    float al = target * k;
    *x = sinf(al); *y = cosf(al); *z = 0;
    return true;
  }
  const char* g = getenv("FAKE_GRAV");
  if (g) sscanf(g, "%f,%f,%f", &gx, &gy, &gz);
  // FAKE_SHAKE_AT=<sec>: one hard shake -- the gravity
  // direction steps 2.2 rad in 0.25 s, holds ~0.7 s, steps
  // back. This is the wake-by-shake trigger for sleep tests
  // (plain DOWN / FAKE_GRAV paths; FAKE_HAND returns earlier).
  if (const char* sk = getenv("FAKE_SHAKE_AT")) {
    float lt = (millis() - 30000) / 1000.0f - (float)atof(sk);
    if (lt > 0) {
      auto ss = [](float u) { u = u < 0 ? 0 : (u > 1 ? 1 : u); return u * u * (3 - 2 * u); };
      float phi = 2.2f * (ss(lt / 0.25f) - ss((lt - 0.95f) / 0.25f));
      if (phi != 0) {
        float c = cosf(phi), s = sinf(phi);
        float nx = gx * c - gy * s, ny = gx * s + gy * c;
        gx = nx; gy = ny;
      }
    }
  }
  *x = gx; *y = gy; *z = gz;
  return true;
}
void otaSetup() {}
void otaLoop() {}
void otaLog(const char*) {}
void otaClearWifi() {}
const char* otaStatusText() { return "native"; }

uint16_t* gFbPtr = nullptr;
void* M5Canvas::getBuffer() {
  if (!gFbPtr) gFbPtr = (uint16_t*)calloc(135 * 240, 2);
  return gFbPtr;
}

bool FakeBtn::wasPressed() {
  if (id != 0) return false;  // BtnA only: the two scripted pokes
  static int fired = 0;
  uint32_t n = millis();
  if ((fired == 0 && n > 33000) || (fired == 1 && n > 49000)) { fired++; return true; }
  return false;
}

// ---- FAKE_SLEEP: BtnB hold simulation (FW 100109) ----
// With FAKE_SLEEP set, BtnB reads as held for 1.6 s starting
// at FAKE_SLEEP_AT (profile seconds since the fake-clock
// origin, default 34) and again at FAKE_WAKE_AT (default 0 =
// never). The firmware's 0.8 s held check turns each window
// into one sleep toggle: sleep on at the first, off (wake) at
// the second. BtnA isPressed is unused by the firmware.
bool FakeBtn::isPressed() {
  if (id != 1) return false;
  if (!getenv("FAKE_SLEEP")) return false;
  float t = (millis() - 30000) / 1000.0f;
  auto held = [&](const char* name, float def) {
    const char* e = getenv(name);
    float at = e ? (float)atof(e) : def;
    return at > 0 && t >= at && t <= at + 1.6f;
  };
  return held("FAKE_SLEEP_AT", 34.0f) || held("FAKE_WAKE_AT", 0.0f);
}

void FakeDisplay::setBrightness(int v) {
  static int last = -100;
  if (abs(v - last) >= 16 || (v != last && (v <= 25 || v >= 255))) {
    printf("[stub] brightness %d\n", v);
    last = v;
  }
}
