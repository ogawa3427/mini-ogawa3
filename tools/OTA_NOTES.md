# OTA update channel (v9.14+, env m5stack-sticks3-v6ota)

Design: the StickS3 joins the user's phone hotspot (provisioned once
through the device's own setup AP page "MUSE-BODY-SETUP" at
http://192.168.4.1 — the Wi-Fi password is typed on the phone directly
to the device and stored in its NVS; it never passes through Muse or
the Mac). The device subscribes to an MQTT rendezvous; Muse
publishes {v, url, k}; the device downloads the app image (firmware.bin,
NOT the factory image) from the URL over HTTPS and reboots into it.

- Broker: broker.hivemq.com:1883 (public, no account)
- Topics: musebody/mb-8f42c91d7a05/ota (Muse -> device),
  .../hello (device announces {v, ip} on connect),
  .../log (device progress lines)
- Payload key k: "YOURKEY" (must match kPayloadKey in src/ota_net.cpp)
- FW_VERSION lives in src/ota_net.h; bump for every OTA build
  (91400 = v9.14). The device only accepts v > its own.
- First install is via the Mac bridge with the FACTORY image of env
  m5stack-sticks3-v6ota (switches the partition table to
  partitions_ota.csv: app0/app1 0x3D0000 each). Later updates publish
  the plain firmware.bin of the same env.
- Serial command `wifireset` clears the stored Wi-Fi credentials
  (device falls back to the setup AP on next boot / join timeout).
- Publish/subscribe from the VM: tools/ota_publish.py /
  tools/ota_listen.py (paho-mqtt in ~/workspace/pio-venv or a venv).
- Firmware hosting: Muse built-in storage upload of firmware.bin;
  the returned URL goes into the MQTT payload.
