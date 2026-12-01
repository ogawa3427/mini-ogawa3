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

## Storage layout change (2026-12-01)
- Per the user ("KVはファームだけ置きなよ"), KV namespace "muse-body"
  now holds ONLY the "fw" firmware binary. The KV free write quota
  (1,000/day) had been exhausted on 2026-11-30 by /log + lastpoll
  writes, blocking the FW 100109 ship for ~9 hours (429s).
- Everything else moved to D1 (db "muse-body", binding DB): device
  logs + meta (lastpoll/lastfw/hello) as before, plus a new table
  kv2 (k TEXT PK, enc TEXT, v TEXT) holding announce, ga:status,
  rl:status, game:html as raw text (enc='text') and rl:gif /
  ga:gif:<gen> as base64 (enc='b64'; largest, ga:gif:5, is
  1,059,568 B raw). Worker reads/writes D1 for all of these; the
  only remaining KV access is GET "fw" (plus a read-only fallback
  for "announce" if D1 has none). All public endpoints unchanged;
  server-side publishers (ga_server_publish.py, rl_anim.py) work
  as-is. Migration verified by sha256 on every value and live
  endpoint checks before/after deleting the 92 non-fw KV keys.

## FW 100112: voice integrated + board speech queue (2026-12-01)
- The v10 build now carries MakoTalk (ずんだもん TTS, -DVOICE):
  the v6 line's proven recipe (mbegin first, then the ES8311
  register set + M5PM1 amp bit), synthesis on its own FreeRTOS
  task/queue so mspeak never blocks the render loop, volume 70
  (battery rule < 75%), voice default ON. Serial commands via the
  Mac bridge: say:<kana> / voice:on / voice:off / wifireset.
- Size: 2,810,944 B in the 0x3D0000 slot (+1,266,160 over 100111;
  the voice image is 1,237,660 B). ~1.19 MB of slot headroom left.
- Board speech (Mac-free): D1 table say_queue(id, text, created,
  done). POST /say {text, k} enqueues; the device polls
  GET /say?k= on its 30 s /ota cadence, and the Worker marks the
  item done ON FETCH (a crash mid-speak cannot loop forever; the
  fetch is logged on both sides). While ACT_SLEEP the device
  drops items with a log line. While TTS plays, the acting layer
  adds a subtle ~2.2 Hz head nod (gSpeaking flag).
- Host regression: default-DOWN harness logs byte-identical to
  FW 100111 (acting + staged cores); hand_bench P3/P4 95.3%.
