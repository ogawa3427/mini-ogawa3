#pragma once
// Wi-Fi + OTA self-update (env m5stack-sticks3-v6ota only).
//
// The device joins the user's phone hotspot (provisioned once via its
// own setup AP page, so the password never passes through Muse or
// the Mac). It polls a tiny Cloudflare Worker "board" over HTTPS:
// Muse posts an announcement {v, url, k} there; the device downloads
// the firmware from the URL when v is newer than its own, reboots
// into it, and posts its status back to the board's /hello. After
// this build is on the device, firmware updates need neither the Mac
// nor USB — just the phone's tethering.
//
// FW_VERSION: bump for every OTA-published build.
// 91400 = v9.14 (MQTT, superseded), 92100 = v9.21 (knee gait tuning + occasional hand wave), 92000 = v9.20.
#ifndef FW_VERSION
#define FW_VERSION 92100
#endif

void otaSetup();
void otaLoop();
void otaClearWifi();
// Append one line to the remote log ring buffer (posted to the
// board's /log every ~15 s while online). Used by the v10 1-s
// physics status line so device behaviour is visible without a
// serial cable.
void otaLog(const char* line);
// Short status for the on-screen corner label ("v91500 wifi" etc.).
const char* otaStatusText();
