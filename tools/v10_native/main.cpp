#include <cstdio>
void setup();
void loop();
int main() {
  setup();
  for (int i = 0; i < 1200; i++) loop();
  printf("[native] 1200 loops done\n");
  return 0;
}
