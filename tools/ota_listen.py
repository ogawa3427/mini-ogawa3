#!/usr/bin/env python3
"""Read the StickS3 body's last status report from the board."""
import urllib.request

URL = "https://muse-body.rst34shimizuku.workers.dev/hello?k=YOURKEY"

with urllib.request.urlopen(URL, timeout=30) as resp:
    print(resp.read().decode())
