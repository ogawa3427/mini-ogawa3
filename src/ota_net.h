#pragma once
// Wi-Fi + OTA self-update (v9.14, env m5stack-sticks3-v6ota only).
//
// The device joins the user's phone hotspot (provisioned once via its
// own setup AP page, so the password never passes through Muse or
// the Mac), subscribes to an MQTT rendezvous topic, and when Muse
// publishes a newer firmware {version, url, key} there, downloads it
// over HTTPS and reboots into it. After this build is on the device,
// firmware updates no longer need the Mac/USB bridge.
//
// FW_VERSION: bump for every OTA-published build. 91400 = v9.14.
#define FW_VERSION 91400

void otaSetup();
void otaLoop();
void otaClearWifi();
