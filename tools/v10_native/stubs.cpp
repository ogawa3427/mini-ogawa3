#include "M5Unified.h"
FakeSerial Serial;
M5Class M5;
static uint32_t fakeNow = 30000;
uint32_t millis() { return fakeNow; }
void delay(uint32_t ms) { fakeNow += ms; }
bool FakeImu::getAccel(float* x, float* y, float* z) {
  float gx = 0, gy = 1, gz = 0;
  const char* g = getenv("FAKE_GRAV");
  if (g) sscanf(g, "%f,%f,%f", &gx, &gy, &gz);
  *x = gx; *y = gy; *z = gz;
  return true;
}
void otaSetup() {}
void otaLoop() {}
void otaClearWifi() {}
const char* otaStatusText() { return "native"; }

uint16_t* gFbPtr = nullptr;
void* M5Canvas::getBuffer() {
  if (!gFbPtr) gFbPtr = (uint16_t*)calloc(135 * 240, 2);
  return gFbPtr;
}

bool FakeBtn::wasPressed() {
  static int fired = 0;
  uint32_t n = millis();
  if ((fired == 0 && n > 33000) || (fired == 1 && n > 49000)) { fired++; return true; }
  return false;
}
