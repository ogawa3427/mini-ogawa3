// MakoTalk x M5StickS3 - button-triggered Zundamon speech (v2)
//
// v2 の要点 (v1 は legacy/new I2S ドライバ競合で abort した):
//   - M5.Speaker は使わない (new I2S driver を入れると MakoTalk の
//     legacy driver と共存できず "i2s(legacy): CONFLICT!" で落ちる)。
//   - ES8311 は M5Unified の有効化コールバックと同じレジスタ列を
//     I2C で直接書いて初期化する。StickS3 の ES8311 は MCLK ではなく
//     BCLK からクロックを作る設定 (reg 0x01 = 0xB5) なので、
//     MakoTalk の BCLK だけでよい。MCLK ポートも不要。
//   - アンプ (AW8737) は M5PM1 (I2C 0x6E) の GPIO3 を High にする。
//     GPIO3 の output 化は M5.begin() のボード初期化で済んでいる。
#include <M5Unified.h>
#include <MakoTalk.h>
#include <MakoTalkVoiceDefault.h>

static const char* kPhrases[] = {
  "こんにちは、ずんだもんなのだ",
  "かなざわにいくのだ",
  "おなかがすいたのだ",
};
static const int kPhraseCount = sizeof(kPhrases) / sizeof(kPhrases[0]);
static int phraseIndex = 0;

static constexpr uint8_t kPmicAddr = 0x6E;   // M5PM1
static constexpr uint8_t kCodecAddr = 0x18;  // ES8311

// M5Unified _speaker_enabled_cb_sticks3 と同じ初期化列。
// 0x32 (DAC音量) だけ 0xBF(0dB) → 0xA7(約-12dB) に下げてある。
static void codecAndAmpOn() {
  static constexpr uint8_t kRegs[][2] = {
    {0x00, 0x80},  // RESET / CSM POWER ON
    {0x01, 0xB5},  // CLOCK_MANAGER / MCLK source = BCLK
    {0x02, 0x18},  // CLOCK_MANAGER / MULT_PRE=3
    {0x0D, 0x01},  // SYSTEM / power up analog circuitry
    {0x12, 0x00},  // SYSTEM / power-up DAC
    {0x13, 0x10},  // SYSTEM / enable output to HP drive
    {0x32, 0xA7},  // DAC volume (約 -12 dB)
    {0x37, 0x08},  // DAC / bypass equalizer
  };
  for (auto& r : kRegs) {
    M5.In_I2C.writeRegister8(kCodecAddr, r[0], r[1], 100000);
  }
  // アンプ ON: PMIC GPIO3 output high
  M5.In_I2C.bitOn(kPmicAddr, 0x11, 0b00001000, 100000);
}

void setup() {
  Serial.begin(115200);
  auto cfg = M5.config();
  cfg.fallback_board = m5gfx::board_t::board_M5StickS3;
  M5.begin(cfg);

  M5.Display.setTextSize(2);
  M5.Display.println("Zundamon");
  M5.Display.println("BtnA: speak");
  Serial.println("[sticks3] boot v2");

  // 先に MakoTalk の I2S (BCLK) を動かしてからコーデックを起こす
  if (!mbegin(MAKOTALK_VOICE_DEFAULT, 17, 15, 14, I2S_NUM_1)) {
    M5.Display.println(mlastError());
    Serial.printf("[sticks3] mbegin failed: %s\n", mlastError());
    return;
  }
  Serial.println("[sticks3] mbegin ok");
  codecAndAmpOn();
  Serial.println("[sticks3] codec+amp on");
  mspeak("こんにちは、ずんだもんなのだ");
  Serial.println("[sticks3] spoke greeting");
}

void loop() {
  M5.update();
  if (M5.BtnA.wasPressed()) {
    Serial.printf("[sticks3] BtnA -> %d\n", phraseIndex);
    mspeak(kPhrases[phraseIndex]);
    phraseIndex = (phraseIndex + 1) % kPhraseCount;
  }
}
