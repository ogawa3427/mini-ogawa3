// Wi-Fi + OTA self-update module. See ota_net.h for the design.
// Compiled only into the v6ota env (-DWIFI_OTA).
#include "ota_net.h"
#ifdef WIFI_OTA

#include <WiFi.h>
#include <WebServer.h>
#include <Preferences.h>
#include <PubSubClient.h>
#include <HTTPClient.h>
#include <Update.h>

// Rendezvous: a public MQTT broker with an unguessable topic token,
// plus a payload key so random publishers cannot trigger an update.
// (Device-channel identifiers generated for this project, not user
// credentials; see tools/OTA_NOTES.md.)
static const char* kBroker = "broker.hivemq.com";
static const char* kTopicOta = "musebody/mb-8f42c91d7a05/ota";
static const char* kTopicHello = "musebody/mb-8f42c91d7a05/hello";
static const char* kTopicLog = "musebody/mb-8f42c91d7a05/log";
static const char* kPayloadKey = "YOURKEY";

static String gSsid, gPass;
static WebServer gServer(80);
static WiFiClient gWifiClient;
static PubSubClient gMqtt(gWifiClient);
static bool gApMode = false;
static bool gOnline = false;
static uint32_t gStaStart = 0, gLastReconnect = 0, gLastMqttTry = 0;
static char gClientId[32];

static void logLine(const char* s) {
  Serial.printf("[ota] %s\n", s);
  if (gMqtt.connected()) gMqtt.publish(kTopicLog, s);
}

static void startAP() {
  WiFi.mode(WIFI_AP);
  WiFi.softAP("MUSE-BODY-SETUP");
  gServer.on("/", []() {
    gServer.send(200, "text/html",
      "<html><body><h3>MUSE body Wi-Fi setup</h3>"
      "<form method='POST' action='/save'>"
      "SSID: <input name='ssid'><br>"
      "Password: <input name='pass' type='password'><br>"
      "<input type='submit' value='Save and connect'>"
      "</form></body></html>");
  });
  gServer.on("/save", []() {
    gSsid = gServer.arg("ssid");
    gPass = gServer.arg("pass");
    Preferences p;
    p.begin("wificfg", false);
    p.putString("ssid", gSsid);
    p.putString("pass", gPass);
    p.end();
    gServer.send(200, "text/plain", "saved, restarting...");
    Serial.println("[ota] wifi creds saved, restarting");
    delay(600);
    ESP.restart();
  });
  gServer.begin();
  gApMode = true;
  Serial.printf("[ota] setup AP up: MUSE-BODY-SETUP, open http://%s\n",
                WiFi.softAPIP().toString().c_str());
}

static void doOTA(const String& url) {
  logLine("ota: download start");
  HTTPClient http;
  http.setFollowRedirects(HTTPC_STRICT_FOLLOW_REDIRECTS);
  http.setTimeout(30000);
  if (!http.begin(url)) { logLine("ota: bad url"); return; }
  int code = http.GET();
  if (code != 200) {
    Serial.printf("[ota] http %d\n", code);
    logLine("ota: http error");
    http.end();
    return;
  }
  int len = http.getSize();
  if (!Update.begin(len > 0 ? len : UPDATE_SIZE_UNKNOWN)) {
    logLine("ota: no space");
    http.end();
    return;
  }
  size_t written = Update.writeStream(*http.getStreamPtr());
  Serial.printf("[ota] wrote %u bytes\n", (unsigned)written);
  if (Update.end() && Update.isFinished()) {
    logLine("ota: done, rebooting");
    http.end();
    delay(400);
    ESP.restart();
  }
  logLine("ota: write failed");
  Update.abort();
  http.end();
}

static String jsonStr(const char* buf, const char* key) {
  String pat = String("\"") + key + "\"";
  int i = String(buf).indexOf(pat);
  if (i < 0) return "";
  int colon = String(buf).indexOf(':', i);
  if (colon < 0) return "";
  int q1 = String(buf).indexOf('"', colon);
  if (q1 < 0) return "";
  int q2 = String(buf).indexOf('"', q1 + 1);
  if (q2 < 0) return "";
  return String(buf).substring(q1 + 1, q2);
}

static long jsonNum(const char* buf, const char* key) {
  String pat = String("\"") + key + "\"";
  int i = String(buf).indexOf(pat);
  if (i < 0) return -1;
  int colon = String(buf).indexOf(':', i);
  if (colon < 0) return -1;
  return atol(buf + colon + 1);
}

static void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  static char buf[768];
  if (length >= sizeof(buf)) return;
  memcpy(buf, payload, length);
  buf[length] = '\0';
  Serial.printf("[ota] mqtt msg: %s\n", buf);
  long v = jsonNum(buf, "v");
  String url = jsonStr(buf, "url");
  String key = jsonStr(buf, "k");
  if (v > FW_VERSION && url.length() > 10 && key == kPayloadKey) {
    Serial.printf("[ota] update %ld -> downloading\n", v);
    doOTA(url);
  } else {
    Serial.printf("[ota] ignored (v=%ld, mine=%d)\n", v, FW_VERSION);
  }
}

void otaSetup() {
  Preferences p;
  p.begin("wificfg", true);
  gSsid = p.getString("ssid", "");
  gPass = p.getString("pass", "");
  p.end();
  WiFi.persistent(false);
  uint64_t mac = ESP.getEfuseMac();
  snprintf(gClientId, sizeof(gClientId), "musebody-%08lx", (unsigned long)(mac & 0xFFFFFFFF));
  if (gSsid.length() > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(gSsid.c_str(), gPass.c_str());
    gStaStart = millis();
    Serial.printf("[ota] joining wifi '%s' (fw %d)\n", gSsid.c_str(), FW_VERSION);
  } else {
    logLine("no wifi creds -> setup AP");
    startAP();
  }
}

void otaLoop() {
  if (gApMode) {
    gServer.handleClient();
    return;
  }
  if (WiFi.status() != WL_CONNECTED) {
    gOnline = false;
    uint32_t now = millis();
    if (gStaStart && now - gStaStart > 25000) {
      // cannot join (wrong password / hotspot off): offer the setup
      // AP so the user can fix it from their phone, but keep trying
      // STA in the background is complex; simplest robust path is AP.
      logLine("sta join timeout -> setup AP");
      gStaStart = 0;
      startAP();
      return;
    }
    if (now - gLastReconnect > 15000) {
      gLastReconnect = now;
      WiFi.disconnect();
      WiFi.begin(gSsid.c_str(), gPass.c_str());
    }
    return;
  }
  if (!gOnline) {
    gOnline = true;
    Serial.printf("[ota] wifi connected, ip %s\n", WiFi.localIP().toString().c_str());
    gMqtt.setServer(kBroker, 1883);
    gMqtt.setBufferSize(768);
    gMqtt.setCallback(onMqttMessage);
  }
  if (!gMqtt.connected()) {
    uint32_t now = millis();
    if (now - gLastMqttTry > 10000) {
      gLastMqttTry = now;
      if (gMqtt.connect(gClientId)) {
        gMqtt.subscribe(kTopicOta);
        char hello[128];
        snprintf(hello, sizeof(hello), "{\"v\":%d,\"ip\":\"%s\"}",
                 FW_VERSION, WiFi.localIP().toString().c_str());
        gMqtt.publish(kTopicHello, hello);
        Serial.println("[ota] mqtt connected, hello sent");
      } else {
        Serial.printf("[ota] mqtt connect failed rc=%d\n", gMqtt.state());
      }
    }
    return;
  }
  gMqtt.loop();
}

void otaClearWifi() {
  Preferences p;
  p.begin("wificfg", false);
  p.clear();
  p.end();
  Serial.println("[ota] wifi creds cleared");
}

#endif  // WIFI_OTA
