#!/usr/bin/env python3
"""Muse 橋頭堡ブリッジ (M5StickS3 用)

ローカルPCで常駐し、USB接続の M5StickS3 とクラウド側の Muse をつなぐ。

機能:
  - シリアルを常時読み取り、リングバッファに保持 (Muse が後から読める)
  - Muse から .bin を受け取り、esptool で 0x0 に書き込む
  - Muse からシリアルへ文字列を送る

使い方:
    python bridge.py --token <合言葉> [--port 8765] [--host 0.0.0.0]

    Tailscale の IP が分かる場合は --host <100.x.x.x> を推奨 (tailnet 内だけに公開)。
    トークンは必須。全リクエストに `X-Bridge-Token: <合言葉>` ヘッダが要る。

API:
    GET  /status            -> {ok, serial_connected, port, buffered_bytes, uptime}
    GET  /serial?since=N    -> {ok, next, text}  (Nバイト目以降のシリアルログ)
    POST /serial/send       -> body=送信文字列 (改行は自動付加しない)
    POST /flash             -> body=firmware(factory)バイナリ全体。0x0 に書き込む
    POST /reset             -> DTR/RTS でリセットを試みる

依存: pyserial (無ければ自動 pip install)。esptool は /flash 時に自動 pip install。
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BUFFER_MAX = 512 * 1024
ESPRESSIF_VID = 0x303A

state = {
    "token": None,
    "serial_port": None,       # 現在開いているポート名
    "ser": None,               # pyserial オブジェクト
    "buf": bytearray(),
    "buf_total": 0,            # 累計受信バイト数 (since の基準)
    "lock": threading.Lock(),
    "flash_lock": threading.Lock(),
    "started": time.time(),
    "last_error": "",
}


def ensure_serial_lib():
    try:
        import serial  # noqa
        import serial.tools.list_ports  # noqa
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyserial"])


def find_esp_port():
    from serial.tools import list_ports
    for p in list_ports.comports():
        if p.vid == ESPRESSIF_VID:
            return p.device
    return None


def serial_worker():
    import serial
    while True:
        try:
            port = find_esp_port()
            if not port:
                time.sleep(2)
                continue
            ser = serial.Serial(port, 115200, timeout=1)
            with state["lock"]:
                state["ser"] = ser
                state["serial_port"] = port
            try:
                while True:
                    data = ser.read(4096)
                    if data:
                        with state["lock"]:
                            state["buf"] += data
                            state["buf_total"] += len(data)
                            if len(state["buf"]) > BUFFER_MAX:
                                del state["buf"][: len(state["buf"]) - BUFFER_MAX]
            except Exception as e:
                with state["lock"]:
                    state["last_error"] = f"serial read: {e}"
            finally:
                with state["lock"]:
                    state["ser"] = None
                    state["serial_port"] = None
                try:
                    ser.close()
                except Exception:
                    pass
        except Exception as e:
            with state["lock"]:
                state["last_error"] = f"serial open: {e}"
            time.sleep(2)


def do_flash(bin_bytes):
    """シリアルを離して esptool で書き込み、終わったらワーカーが自動で掴み直す。"""
    if not state["flash_lock"].acquire(blocking=False):
        return {"ok": False, "error": "flash already in progress"}
    try:
        port = state["serial_port"] or find_esp_port()
        with state["lock"]:
            ser = state["ser"]
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
            time.sleep(0.5)
        if not port:
            return {"ok": False, "error": "ESP32-S3 port not found"}
        try:
            import esptool  # noqa
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "esptool"])
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(bin_bytes)
            path = f.name
        try:
            cmd = [sys.executable, "-m", "esptool", "--chip", "esp32s3",
                   "--port", port, "--baud", "460800",
                   "write_flash", "0x0", path]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            return {
                "ok": proc.returncode == 0,
                "exit": proc.returncode,
                "stdout_tail": proc.stdout[-2000:],
                "stderr_tail": proc.stderr[-2000:],
            }
        finally:
            os.unlink(path)
    finally:
        state["flash_lock"].release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[bridge] " + fmt % args + "\n")

    def _auth(self):
        return self.headers.get("X-Bridge-Token") == state["token"]

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._auth():
            return self._json(401, {"ok": False, "error": "bad token"})
        if self.path.startswith("/status"):
            with state["lock"]:
                return self._json(200, {
                    "ok": True,
                    "serial_connected": state["ser"] is not None,
                    "port": state["serial_port"],
                    "buffered_bytes": state["buf_total"],
                    "uptime_sec": int(time.time() - state["started"]),
                    "last_error": state["last_error"],
                })
        if self.path.startswith("/serial"):
            since = 0
            if "since=" in self.path:
                try:
                    since = int(self.path.split("since=")[1].split("&")[0])
                except ValueError:
                    since = 0
            with state["lock"]:
                total = state["buf_total"]
                buf = bytes(state["buf"])
            start_total = total - len(buf)
            if since < start_total:
                since = start_total
            data = buf[since - start_total:]
            return self._json(200, {
                "ok": True,
                "next": total,
                "text": data.decode("utf-8", errors="replace"),
            })
        return self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if not self._auth():
            return self._json(401, {"ok": False, "error": "bad token"})
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.path.startswith("/flash"):
            return self._json(200, do_flash(body))
        if self.path.startswith("/serial/send"):
            with state["lock"]:
                ser = state["ser"]
            if ser is None:
                return self._json(200, {"ok": False, "error": "serial not connected"})
            ser.write(body)
            return self._json(200, {"ok": True, "sent": len(body)})
        if self.path.startswith("/reset"):
            with state["lock"]:
                ser = state["ser"]
            if ser is None:
                return self._json(200, {"ok": False, "error": "serial not connected"})
            ser.dtr = False
            ser.rts = True
            time.sleep(0.1)
            ser.rts = False
            return self._json(200, {"ok": True})
        return self._json(404, {"ok": False, "error": "not found"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    state["token"] = args.token
    ensure_serial_lib()
    threading.Thread(target=serial_worker, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[bridge] listening on {args.host}:{args.port} (token auth on)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
