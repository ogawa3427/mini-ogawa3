# M5StickS3 ミニキャラ「飼育」ファームウェア（上司の物理ボディ）

M5StickS3 の画面の中で小さなキャラ（c20）を「飼う」ファームウェア。
フルスクラッチの物理エンジン＋演技レイヤー（IK／キーフレーム）で、どの向きでも
重力の床に立ち上がり、歩き回り、エモートし、寝る。ずんだもん音声（MakoTalk）で喋る。
個人プロジェクトとして自宅・私物・業務外で開発（2026-11-27〜）。

## 権利・ライセンス

- **本リポジトリのコード**：MIT License（`LICENSE` ファイル参照）。商用・改変・再配布可、著作権表示の保持が条件。
- **キャラ c20 とそのモデルデータ**（`src/model_c20*` の各ファイル：.mdl / .h のモデルデータ一式）：MIT の対象外。© ogawa、全権利留保。無断利用・再配布不可。
- **MakoTalk（ずんだもん音声）**：再配布しない。各自で公式から取得し `lib/MakoTalk` に置くこと。
  - MakoTalk／原著作者：まこと — https://github.com/airuyoshii-ai/makotalk-arduino
  - 音声は VOICEVOX「ずんだもん」を使用。利用時は MakoTalk および VOICEVOX の規約に従うこと。
- **Chipmunk2D**（`lib/Chipmunk`、旧バージョンの実験で使用）：MIT License。
- キャラのモデル形式は maple 氏の「電脳オフィス」（MIT License）の系譜。クレジットをここに記す。

## 公開にあたっての加工

- 掲示板（OTA）キーは全履歴から `YOURKEY` に置換済み。使う場合は自分のキーに書き換えること。
- Wi-Fi 認証情報は端末側でプロビジョニングされ、本リポジトリには含まれない。

---

## （以下は開発初期の README・記録として保持）

# MakoTalk × M5StickS3 — PlatformIO プロジェクト

ボタンAを押すと、ずんだもん音声（MakoTalk）でセリフを順に喋るファームウェア。
**ビルド成功済み（2026-11-27）／実機未検証**。

## 成果物

- アプリ単体: `.pio/build/m5stack-sticks3/firmware.bin`（1,879,216 bytes）
- 一括書き込み用（bootloader+partition込み）: `.pio/build/m5stack-sticks3/firmware.factory.bin`

## 構成

| 項目 | 内容 |
|---|---|
| Platform | pioarduino/platform-espressif32 55.03.312-1（ESP-IDF 5.5 系） |
| Arduino core | **3.3.12**（MakoTalk README 指定どおり） |
| Board | カスタム定義 `boards/m5stack-sticks3.json`（ESP32-S3-PICO-1-N8R8、Flash 8MB QIO、PSRAM 8MB OPI = `qio_opi`、USB CDC on boot） |
| Partition | `partitions.csv`（app0 = 3.5MB。実使用 1,853,163 bytes / 50.5%） |
| Libs | M5Unified 0.2.29（+ M5GFX 0.3.0）、MakoTalk 2.1.3（GitHub #v2.1.3） |

pioarduino / Arduino core には M5StickS3 のボード定義・variant が無いため、
`src/main.cpp` で `M5.config().fallback_board = m5gfx::board_t::board_M5StickS3`
を指定して M5Unified/M5GFX に StickS3 として認識させている。

## 音声まわり（main.cpp の方針）

1. `M5.Speaker` を sample_rate=16000 で begin → ES8311 初期化＋アンプON
2. `M5.Speaker.end()` で I2S_NUM_0 を解放
3. I2S_NUM_0 で MCLK（G18、4.096MHz）だけを出し続ける（MakoTalk は MCLK を出さないため）
4. MakoTalk は `mbegin(MAKOTALK_VOICE_DEFAULT, BCLK=17, LRCK=15, DATA=14, I2S_NUM_1)`

## ビルド方法（このVM内）

```bash
cd ~/workspace/makotalk-sticks3-pio
PLATFORMIO_CORE_DIR=~/workspace/.platformio ~/workspace/pio-venv/bin/pio run
```

PlatformIO 本体は `~/workspace/pio-venv/`（venv）、コア一式は `~/workspace/.platformio/`。

### 環境メモ（SSL で詰まった件）

このVMの egress プロキシは TLS を MITM しており、pioarduino のツール
マネージャは penv 側 certifi バンドルで検証するため、そのままだと
GitHub からのダウンロードが `CERTIFICATE_VERIFY_FAILED` になる。
対処として `/run/hatch/egress-tls/ca-bundle.pem` を以下の両ファイルに追記済み
（`.bak` が追記前のバックアップ）:

- `~/workspace/.platformio/penv/lib/python3.12/site-packages/certifi/cacert.pem`
- `~/workspace/pio-venv/lib/python3.12/site-packages/certifi/cacert.pem`

penv や venv を作り直したら同じ追記が必要。

## 実機で確認すべき点（未検証）

- `M5.Speaker.end()` でスピーカーアンプの電源まで落ちないか（落ちる場合は
  end() の順序・再有効化を調整）
- MCLK 専用ポート（I2S_NUM_0）と MakoTalk（I2S_NUM_1）の同時駆動で
  ES8311 が正しく 16kHz 再生するか、音量・音質
- バッテリー駆動時はスピーカー音量 75% 以下推奨（公式注意書き）。現在は
  `M5.Speaker.setVolume(64)` ≒ 25%
- 入力はかなのみ（漢字・英数字は MakoTalk がエラーにする）
- MakoTalk のライセンス条件としてクレジット表記が必要
