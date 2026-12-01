// Wi-Fi + OTA self-update module. See ota_net.h for the design.
// Compiled only into the v6ota env (-DWIFI_OTA).
#include "ota_net.h"
#ifdef WIFI_OTA

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <WebServer.h>
#include <Preferences.h>
#include <HTTPClient.h>
#include <Update.h>
#include <stdarg.h>
#include <esp_system.h>
#include <vector>

// The board: a Cloudflare Worker on the user's account (see
// tools/OTA_NOTES.md). The payload key gates announcements; the
// board URL itself is not a user credential.
static const char* kBoardBase = "https://muse-body.rst34shimizuku.workers.dev";
static const char* kPayloadKey = "YOURKEY";

static String gSsid, gPass;
static WebServer gServer(80);
static bool gApMode = false;
static bool gOnline = false;
static uint32_t gStaStart = 0, gLastReconnect = 0, gLastPoll = 0;
static char gStatus[40] = "wifi...";
static int gDiscReason = 0;
static bool gApFound = false;

static void logEvt(const char* fmt, ...);

static void onWifiEvent(WiFiEvent_t event, WiFiEventInfo_t info) {
  if (event == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) {
    gDiscReason = info.wifi_sta_disconnected.reason;
    Serial.printf("[ota] wifi disconnected, reason %d\n", gDiscReason);
    logEvt("wifi disc reason %d", gDiscReason);
  }
}

static void setStatus(const char* s) {
  snprintf(gStatus, sizeof(gStatus), "v%d %s", FW_VERSION, s);
}

const char* otaStatusText() { return gStatus; }

// --- remote log: ring buffer of event lines, POSTed to the board
// (/log -> KV) every ~15 s while online, so failures are visible
// without a serial cable. ---
static char gLogBuf[4096];
static size_t gLogLen = 0;
static bool gLogDirty = false;
static uint32_t gLogPostAt = 0;

static void logEvt(const char* fmt, ...) {
  char line[192];
  va_list ap; va_start(ap, fmt);
  vsnprintf(line, sizeof(line), fmt, ap);
  va_end(ap);
  char stamped[224];
  int m = snprintf(stamped, sizeof(stamped), "[%lu] %s\n",
                   (unsigned long)millis(), line);
  if (m <= 0 || (size_t)m >= sizeof(gLogBuf)) return;
  if (gLogLen + (size_t)m >= sizeof(gLogBuf)) {
    size_t keep = gLogLen / 2;
    memmove(gLogBuf, gLogBuf + (gLogLen - keep), keep);
    gLogLen = keep;
  }
  memcpy(gLogBuf + gLogLen, stamped, m);
  gLogLen += m;
  gLogDirty = true;
}

void otaLog(const char* line) { logEvt("%s", line); }

static void postLog() {
  if (!gLogDirty || gLogLen == 0) return;
  WiFiClientSecure client;
  client.setInsecure();
  HTTPClient http;
  http.setTimeout(15000);
  String url = String(kBoardBase) + "/log";
  if (http.begin(client, url)) {
    http.addHeader("Content-Type", "text/plain");
    int code = http.POST((uint8_t*)gLogBuf, gLogLen);
    Serial.printf("[ota] log post -> http %d (%u bytes)\n", code, (unsigned)gLogLen);
    http.end();
    if (code == 200) { gLogLen = 0; gLogDirty = false; }
  }
}

static void postHello(const char* note) {
  WiFiClientSecure client;
  client.setInsecure();
  HTTPClient http;
  http.setTimeout(15000);
  String url = String(kBoardBase) + "/hello";
  if (http.begin(client, url)) {
    char body[160];
    snprintf(body, sizeof(body), "{\"v\":%d,\"ip\":\"%s\",\"note\":\"%s\"}",
             FW_VERSION, WiFi.localIP().toString().c_str(), note);
    http.addHeader("Content-Type", "application/json");
    int code = http.POST(body);
    Serial.printf("[ota] hello(%s) -> http %d\n", note, code);
    if (strcmp(note, "online") != 0) logEvt("hello %s -> %d", note, code);
    http.end();
  }
}

static std::vector<String> gScanList;

static String htmlEscape(const String& in) {
  String out;
  for (size_t i = 0; i < in.length(); i++) {
    char c = in[i];
    if (c == '&') out += "&amp;";
    else if (c == '<') out += "&lt;";
    else if (c == '>') out += "&gt;";
    else if (c == '"') out += "&quot;";
    else out += c;
  }
  return out;
}

static void startAP() {
  // Scan first (AP_STA so the AP can stay up): the setup page offers
  // the found SSIDs as a pick-list, so the SSID bytes come from the
  // scan itself and never pass through the phone keyboard / form
  // encoding. That is what makes non-ASCII (e.g. Chinese) SSIDs work:
  // typed submission from a phone browser can arrive in a legacy
  // encoding and silently mismatch the broadcast bytes.
  WiFi.disconnect();
  WiFi.mode(WIFI_AP_STA);
  gScanList.clear();
  int n = WiFi.scanNetworks();
  for (int i = 0; i < n && (int)gScanList.size() < 24; i++) {
    String ssid = WiFi.SSID(i);
    if (ssid.length() == 0) continue;
    bool dup = false;
    for (auto& x : gScanList) if (x == ssid) dup = true;
    if (!dup) gScanList.push_back(ssid);
  }
  WiFi.softAP("MUSE-BODY-SETUP");
  gServer.on("/", []() {
    String html =
      "<html><head><meta charset='utf-8'></head><body>"
      "<h3>MUSE body Wi-Fi setup</h3>"
      "<form method='POST' action='/save' accept-charset='UTF-8'>"
      "Network: <select name='pick'>";
    for (size_t i = 0; i < gScanList.size(); i++) {
      html += "<option value='" + String((int)i) + "'>" +
              htmlEscape(gScanList[i]) + "</option>";
    }
    html += "</select><br>or type SSID: <input name='ssid'><br>"
            "Password: <input name='pass' type='password'><br>"
            "<input type='submit' value='Save and connect'>"
            "</form></body></html>";
    gServer.send(200, "text/html", html);
  });
  gServer.on("/save", []() {
    String typed = gServer.arg("ssid");
    String pick = gServer.arg("pick");
    if (typed.length() > 0) {
      gSsid = typed;
    } else if (pick.length() > 0) {
      int idx = pick.toInt();
      if (idx >= 0 && idx < (int)gScanList.size()) gSsid = gScanList[idx];
    }
    gPass = gServer.arg("pass");
    Preferences p;
    p.begin("wificfg", false);
    p.putString("ssid", gSsid);
    p.putString("pass", gPass);
    p.end();
    gServer.send(200, "text/plain", "saved, restarting...");
    Serial.printf("[ota] wifi creds saved for '%s', restarting\n", gSsid.c_str());
    delay(600);
    ESP.restart();
  });
  gServer.begin();
  gApMode = true;
  Serial.printf("[ota] setup AP up: MUSE-BODY-SETUP, open http://%s\n",
                WiFi.softAPIP().toString().c_str());
}

static String jsonStr(const String& buf, const char* key) {
  String pat = String("\"") + key + "\"";
  int i = buf.indexOf(pat);
  if (i < 0) return "";
  int colon = buf.indexOf(':', i);
  if (colon < 0) return "";
  int q1 = buf.indexOf('"', colon);
  if (q1 < 0) return "";
  int q2 = buf.indexOf('"', q1 + 1);
  if (q2 < 0) return "";
  return buf.substring(q1 + 1, q2);
}

static long jsonNum(const String& buf, const char* key) {
  String pat = String("\"") + key + "\"";
  int i = buf.indexOf(pat);
  if (i < 0) return -1;
  int colon = buf.indexOf(':', i);
  if (colon < 0) return -1;
  return atol(buf.c_str() + colon + 1);
}

// NOTE (v9.19 root cause): only ONE WiFiClientSecure may be alive at
// a time. The device logs showed every HTTPS request made while
// another TLS client object was still in scope failing with -1
// (connection failed): pollBoard's client was still alive when doOTA
// ran, and doOTA's client was alive when the result postHello ran.
// All network calls below are therefore scoped so the client is
// destroyed before the next call starts.
static void doOTA(const String& url) {
  setStatus("OTA...");
  logEvt("ota start %s", url.c_str());
  postHello("updating");
  int outcome = 0;  // 1 ok, -1 http err, -2 begin ng, -3 write/end ng
  int httpCode = 0;
  size_t written = 0;
  {  // download scope: this TLS client dies at the closing brace
    WiFiClientSecure client;
    client.setInsecure();
    HTTPClient http;
    http.begin(client, url);
    http.setFollowRedirects(HTTPC_STRICT_FOLLOW_REDIRECTS);
    http.setTimeout(30000);
    httpCode = http.GET();
    if (httpCode != 200) {
      Serial.printf("[ota] download http %d\n", httpCode);
      char b[24]; snprintf(b, sizeof(b), "dl http %d", httpCode); setStatus(b);
      logEvt("dl http %d", httpCode);
      outcome = -1;
    } else {
      int len = http.getSize();
      if (!Update.begin(len > 0 ? len : UPDATE_SIZE_UNKNOWN)) {
        setStatus("dl begin ng");
        logEvt("begin ng err=%d len=%d", Update.getError(), len);
        outcome = -2;
      } else {
        written = Update.writeStream(*http.getStreamPtr());
        Serial.printf("[ota] wrote %u bytes\n", (unsigned)written);
        logEvt("wr %u err=%d", (unsigned)written, Update.getError());
        if (Update.end() && Update.isFinished()) {
          outcome = 1;
        } else {
          char b[32];
          snprintf(b, sizeof(b), "wr ng e%d w%u", Update.getError(), (unsigned)written);
          setStatus(b);
          logEvt("end ng err=%d w=%u", Update.getError(), (unsigned)written);
          Update.abort();
          outcome = -3;
        }
      }
    }
    http.end();
  }  // download client destroyed here
  if (outcome == 1) {
    Serial.println("[ota] update done, rebooting");
    logEvt("ota done, rebooting");
    postLog();
    delay(400);
    ESP.restart();
  } else if (outcome == -1) {
    postHello("ota-http-error");
  } else if (outcome == -2) {
    postHello("ota-nospace");
  } else if (outcome == -3) {
    postHello("ota-write-failed");
  }
}

static void pollBoard() {
  long v = -1;
  String fwUrl, key;
  {  // poll scope: this TLS client dies before doOTA() is called
    WiFiClientSecure client;
    client.setInsecure();
    HTTPClient http;
    http.setTimeout(15000);
    String url = String(kBoardBase) + "/ota";
    if (!http.begin(client, url)) return;
    int code = http.GET();
    if (code != 200) {
      Serial.printf("[ota] poll http %d\n", code);
      logEvt("poll http %d", code);
      char b[24]; snprintf(b, sizeof(b), "poll http %d", code); setStatus(b);
      http.end();
      return;
    }
    String body = http.getString();
    http.end();
    v = jsonNum(body, "v");
    if (v < 0) setStatus("poll parse ng");
    fwUrl = jsonStr(body, "url");
    key = jsonStr(body, "k");
  }  // poll client destroyed here
  if (v != FW_VERSION) logEvt("poll v=%ld key_ok=%d urllen=%d", v, key == kPayloadKey ? 1 : 0, fwUrl.length());
  if (v > FW_VERSION && fwUrl.length() > 10 && key == kPayloadKey) {
    Serial.printf("[ota] announcement v=%ld -> updating\n", v);
    doOTA(fwUrl);
  }
}

// --- board speech queue (FW 100112): GET /say returns the oldest
// pending item as {id, text} and marks it done server-side, or 204
// when the queue is empty. See ota_net.h. ---
static void (*gSayCb)(const char* text) = nullptr;
void otaSetSayCallback(void (*cb)(const char* text)) { gSayCb = cb; }

static void pollSay() {
  if (!gSayCb) return;
  long id = -1;
  String text;
  {  // scoped TLS client, destroyed before the callback runs
     // (v9.19 rule: only one WiFiClientSecure alive at a time)
    WiFiClientSecure client;
    client.setInsecure();
    HTTPClient http;
    http.setTimeout(15000);
    String url = String(kBoardBase) + "/say?k=" + kPayloadKey;
    if (!http.begin(client, url)) return;
    int code = http.GET();
    if (code == 204) { http.end(); return; }
    if (code != 200) {
      Serial.printf("[ota] say poll http %d\n", code);
      logEvt("say poll http %d", code);
      http.end();
      return;
    }
    String body = http.getString();
    http.end();
    id = jsonNum(body, "id");
    text = jsonStr(body, "text");
  }
  if (id >= 0 && text.length() > 0) {
    Serial.printf("[ota] say fetch id=%ld len=%d\n", id, (int)text.length());
    logEvt("say fetch id=%ld", id);
    gSayCb(text.c_str());
  }
}

void otaSetup() {
  setStatus("wifi...");
  logEvt("boot fw=%d reset=%d", FW_VERSION, (int)esp_reset_reason());
  Preferences p;
  p.begin("wificfg", true);
  gSsid = p.getString("ssid", "");
  gPass = p.getString("pass", "");
  p.end();
  WiFi.persistent(false);
  if (gSsid.length() > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.onEvent(onWifiEvent);
    int n = WiFi.scanNetworks();
    for (int i = 0; i < n; i++) {
      Serial.printf("[ota] scan: '%s' ch%d rssi%d\n", WiFi.SSID(i).c_str(),
                    WiFi.channel(i), (int)WiFi.RSSI(i));
      if (WiFi.SSID(i) == gSsid) gApFound = true;
    }
    Serial.printf("[ota] target ssid %s\n", gApFound ? "FOUND" : "NOT FOUND");
    WiFi.begin(gSsid.c_str(), gPass.c_str());
    gStaStart = millis();
    Serial.printf("[ota] joining wifi '%s' (fw %d)\n", gSsid.c_str(), FW_VERSION);
  } else {
    Serial.println("[ota] no wifi creds -> setup AP");
    startAP();
    setStatus("AP setup");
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
      // cannot join: show the diagnosis on screen, then offer the
      // setup AP so the user can fix it from their phone.
      Serial.println("[ota] sta join timeout -> setup AP");
      gStaStart = 0;
      startAP();
      if (!gApFound) {
        setStatus("noAP");
      } else {
        char diag[24];
        snprintf(diag, sizeof(diag), "ng:%d", gDiscReason);
        setStatus(diag);
      }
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
    logEvt("wifi ok ip=%s", WiFi.localIP().toString().c_str());
    setStatus("wifi ok");
    Serial.printf("[ota] wifi connected, ip %s\n", WiFi.localIP().toString().c_str());
    postHello("online");
    gLastPoll = millis() - 25000;  // first poll ~5 s later
  }
  if (millis() - gLastPoll > 30000) {
    gLastPoll = millis();
    pollBoard();
    pollSay();
  }
  if (gLogDirty && millis() - gLogPostAt > 15000) {
    gLogPostAt = millis();
    postLog();
  }
}

void otaClearWifi() {
  Preferences p;
  p.begin("wificfg", false);
  p.clear();
  p.end();
  Serial.println("[ota] wifi creds cleared");
}

#endif  // WIFI_OTA
