#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <sys/stat.h>
void setup();
void loop();
extern uint16_t* gFbPtr;
uint32_t millis();
int main() {
  setup();
  int from = getenv("CAP_FROM_MS") ? atoi(getenv("CAP_FROM_MS")) : -1;
  int to = getenv("CAP_TO_MS") ? atoi(getenv("CAP_TO_MS")) : -1;
  int every = getenv("CAP_EVERY") ? atoi(getenv("CAP_EVERY")) : 3;
  if (from >= 0) mkdir("frames", 0755);
  int fi = 0;
  // FAKE_LOOPS: extend the run length (default 3600 = 57.6 fake-s,
  // the historical window). Long hand-held profiles need >= 120 s:
  // the stand-drift wedge bug hid inside the 57.6 s window for a
  // whole release cycle.
  int loops = getenv("FAKE_LOOPS") ? atoi(getenv("FAKE_LOOPS")) : 3600;
  for (int i = 0; i < loops; i++) {
    loop();
    if (from >= 0 && gFbPtr) {
      uint32_t n = millis();
      if ((int)n >= from && (int)n <= to && i % every == 0) {
        char path[64];
        snprintf(path, sizeof(path), "frames/f_%05d.raw", fi++);
        FILE* f = fopen(path, "wb");
        if (f) { fwrite(gFbPtr, 2, 135 * 240, f); fclose(f); }
      }
    }
  }
  printf("[native] %d loops done, %d frames captured\n", loops, fi);
  return 0;
}
