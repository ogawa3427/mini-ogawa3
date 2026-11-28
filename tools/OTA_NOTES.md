# OTA update channel (env m5stack-sticks3-v6ota)

Design (v9.15+): the StickS3 joins the user's phone hotspot
(provisioned once through the device's own setup AP page
"MUSE-BODY-SETUP" at http://192.168.4.1 — the Wi-Fi password is
typed on the phone directly to the device and stored in its NVS; it
never passes through Muse or the Mac). The device polls a tiny
Cloudflare Worker "board" over HTTPS every 30 s:

- GET  https://muse-body.rst34shimizuku.workers.dev/ota
  -> announcement JSON {"v":91500,"url":"https://.../firmware.bin","k":"YOURKEY"}
  The device updates only if v > its FW_VERSION and k matches.
- POST /hello {v, ip, note} — device status (online / updating /
  ota-http-error / ota-write-failed). Read it back with
  GET /hello?k=YOURKEY (tools/ota_listen.py).
- POST /ota with the announcement JSON sets it (tools/ota_publish.py).

The Worker + KV live on the user's Cloudflare account (API access via
the custom.cloudflare connector; helper and source in
~/workspace/custom-connectors/custom.cloudflare/bin/, worker name
"muse-body", KV namespace "muse-body"). The workers.dev subdomain
(rst34shimizuku) can only be changed in the Cloudflare dashboard, not
the API; the user accepted it as-is on 2026-11-28.

History: v9.14 used MQTT (broker.hivemq.com) — abandoned because
Muse's VM egress cannot hold an MQTT session (and ntfy.sh is
proxy-blocked). HTTPS/Cloudflare works from every side.

- FW_VERSION lives in src/ota_net.h; bump for every OTA build
  (91500 = v9.15). The on-screen corner label shows "v<FW> <status>".
- First install was via the phone app ESPFlash with the FACTORY image
  at 0x0 (switches the partition table to partitions_ota.csv:
  app0/app1 0x3D0000 each). Later installs: flash the app image
  (firmware.bin) at 0x10000 — NVS (Wi-Fi creds) survives — or let the
  device OTA itself.
- Serial command `wifireset` clears stored Wi-Fi credentials (device
  falls back to the setup AP on next boot / join timeout).
- Firmware hosting for OTA payloads: Muse built-in storage upload
  of firmware.bin; the returned URL goes into the announcement.

## Resolution (2026-11-28 evening)
- v9.17 era OTA always failed with a bare "OTA err". Remote log
  (device POSTs event lines to board /log -> KV, added after D1
  turned out to be outside the API token's scope) showed the cause:
  poll and boot-time posts succeeded, but every HTTPS request made
  while another WiFiClientSecure object was still in scope failed
  with HTTP -1. pollBoard's client was alive when doOTA() ran, and
  doOTA's client was alive when the result postHello() ran.
- v9.19 fix: scope every TLS client so it is destroyed before the
  next network call (poll scope, then download scope, then posts).
- Firmware binaries are served by the board itself (KV key "fw",
  GET /fw) because muse.ai file URLs return 403 to the device.
  Publish = cf.py kv-put-bin <acct> <kv-ns> fw <firmware.bin>,
  then announce {"v":N,"url":"https://muse-body.rst34shimizuku.workers.dev/fw","k":...}.
- Proof: 2026-11-28 18:54 JST the device (v9.19, manually flashed)
  downloaded v9.20 from /fw, wrote 2,753,904 bytes err=0, rebooted
  (reset=3) and posted hello v92000 online. OTA is fully working.
- Diagnostics on the board: GET /diag?k= (last poll / last fw hit),
  GET /logs?k= (recent device log batches), GET /hello?k=.
