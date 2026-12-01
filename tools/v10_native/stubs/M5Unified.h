#pragma once
// Native stubs so the real src/v10_main.cpp runs on the host.
#include <cstdint>
#include <cstdio>
#include <cstdarg>
#include <cstdlib>
#include <algorithm>
struct FakeSerial {
  void begin(int) {}
  void println(const char* s) { printf("%s\n", s); fflush(stdout); }
  void print(const char* s) { fputs(s, stdout); fflush(stdout); }
  void printf(const char* fmt, ...) { va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap); fflush(stdout); }
};
extern FakeSerial Serial;
struct FakeBtn { int id = 0; bool wasPressed(); bool isPressed(); };
struct FakeImu { bool getAccel(float* x, float* y, float* z); };
struct FakeDisplay { void setRotation(int) {} void setBrightness(int v); };
struct M5Class {
  FakeImu Imu; FakeBtn BtnA{0}; FakeBtn BtnB{1}; FakeDisplay Display;
  struct Cfg {};
  Cfg config() { return Cfg(); }
  void begin(Cfg) {}
  void update() {}
};
extern M5Class M5;
extern uint16_t* gFbPtr;
class M5Canvas {
public:
  M5Canvas(void*) {}
  bool createSprite(int, int) { return true; }
  uint16_t color565(int r, int g, int b) { return (uint16_t)(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)); }
  void fillScreen(uint16_t) {}
  void fillCircle(int, int, int, uint16_t) {}
  void fillTriangle(int, int, int, int, int, int, uint16_t) {}
  void setTextSize(int) {}
  void setTextColor(uint16_t) {}
  void setCursor(int, int) {}
  void print(const char*) {}
  void printf(const char*, ...) {}
  void pushSprite(int, int) {}
  void setPsram(bool) {}
  void* getBuffer();
};
#define TFT_WHITE 0xFFFF
uint32_t millis();
void delay(uint32_t ms);
