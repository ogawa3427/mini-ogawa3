// MakoTalk x M5StickS3 (v4): Zundamon speech + c20 face animation.
// - Speech: MakoTalk (i2s_std patched) on I2S_NUM_1, ES8311 clocked from BCLK,
//   codec/amp initialized over I2C (M5Unified's own register sequence).
// - Face: baked frames from denno-office c20.html (open / blink / mouth),
//   drawn via an LGFX sprite. Blink every 2.2-4.5 s; while speaking,
//   alternate open/mouth frames for lip sync.
// - Speech runs in its own task so the face loop stays responsive.
#include <M5Unified.h>
#include <MakoTalk.h>
#include <MakoTalkVoiceDefault.h>
#include "face_frames.h"

static const char* kPhrases[] = {
  "こんにちは、ずんだもんなのだ",
  "かなざわにいくのだ",
  "おなかがすいたのだ",
};
static const int kPhraseCount = sizeof(kPhrases) / sizeof(kPhrases[0]);
static int phraseIndex = 0;

static constexpr uint8_t kPmicAddr = 0x6E;   // M5PM1
static constexpr uint8_t kCodecAddr = 0x18;  // ES8311

static M5Canvas faceCanvas(&M5.Display);
static QueueHandle_t speakQueue = nullptr;
static volatile bool speaking = false;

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

static void speakTask(void*) {
  const char* phrase = nullptr;
  while (true) {
    if (xQueueReceive(speakQueue, &phrase, portMAX_DELAY) == pdTRUE) {
      speaking = true;
      Serial.printf("[v4] speak: %s\n", phrase);
      mspeak(phrase);
      speaking = false;
    }
  }
}

static void queueSpeak(const char* phrase) {
  if (speakQueue) xQueueSend(speakQueue, &phrase, 0);
}

static void drawFace(const uint16_t* frame) {
  memcpy(faceCanvas.getBuffer(), frame, 135 * 240 * 2);
  faceCanvas.pushSprite(0, 0);
}

void setup() {
  Serial.begin(115200);
  auto cfg = M5.config();
  cfg.fallback_board = m5gfx::board_t::board_M5StickS3;
  M5.begin(cfg);
  Serial.println("[v4] boot");

  faceCanvas.setColorDepth(16);
  faceCanvas.createSprite(135, 240);
  drawFace(kFaceOpen);

  if (!mbegin(MAKOTALK_VOICE_DEFAULT, 17, 15, 14, I2S_NUM_1)) {
    Serial.printf("[v4] mbegin failed: %s\n", mlastError());
    M5.Display.setTextSize(2);
    M5.Display.println(mlastError());
    return;
  }
  codecAndAmpOn();
  Serial.println("[v4] audio ready");

  speakQueue = xQueueCreate(4, sizeof(const char*));
  xTaskCreatePinnedToCore(speakTask, "speak", 8192, nullptr, 1, nullptr, 1);
  queueSpeak("こんにちは、ずんだもんなのだ");
}

void loop() {
  M5.update();
  if (M5.BtnA.wasPressed()) {
    queueSpeak(kPhrases[phraseIndex]);
    phraseIndex = (phraseIndex + 1) % kPhraseCount;
  }

  static const uint16_t* current = nullptr;
  static uint32_t nextBlink = 2500;
  static uint32_t mouthFlip = 0;
  static bool mouthOpen = false;
  uint32_t now = millis();
  const uint16_t* want = kFaceOpen;
  if (speaking) {
    if (now >= mouthFlip) {
      mouthOpen = !mouthOpen;
      mouthFlip = now + 130;
    }
    want = mouthOpen ? kFaceMouth : kFaceOpen;
  } else if (now >= nextBlink && now < nextBlink + 130) {
    want = kFaceBlink;
  } else if (now >= nextBlink + 130) {
    nextBlink = now + 2200 + (esp_random() % 2300);
  }
  if (want != current) {
    current = want;
    drawFace(want);
  }
  delay(10);
}
