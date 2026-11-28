#include <cstdio>
#include <cstdint>
void setup();
void loop();
extern uint16_t* gFbPtr;
int main() {
  setup();
  for (int i = 0; i < 2400; i++) loop();
  printf("[native] 2400 loops done\n");
  if (gFbPtr) {
    FILE* f = fopen("v10_fb.raw", "wb");
    fwrite(gFbPtr, 2, 135 * 240, f);
    fclose(f);
    printf("[native] framebuffer dumped\n");
  }
  return 0;
}
