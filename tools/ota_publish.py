#!/usr/bin/env python3
"""Publish an OTA announcement to the Cloudflare board.

Usage: ota_publish.py <version:int> <firmware_url>
The device updates only if version > its FW_VERSION and the key
matches.
"""
import json
import sys
import urllib.request

BOARD = "https://muse-body.rst34shimizuku.workers.dev/ota"
KEY = "YOURKEY"


def main() -> None:
    payload = json.dumps({"v": int(sys.argv[1]), "url": sys.argv[2], "k": KEY})
    req = urllib.request.Request(BOARD, data=payload.encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        print(resp.status, resp.read().decode())


if __name__ == "__main__":
    main()
