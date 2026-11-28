#!/usr/bin/env python3
"""Publish an OTA announcement for the StickS3 body.

Usage: ota_publish.py <version:int> <firmware_url>
The device updates only if version > its FW_VERSION and the key
matches. Retained, so a device that connects later still sees it.
"""
import json
import sys

import paho.mqtt.publish as publish

BROKER = "broker.hivemq.com"
TOPIC = "musebody/mb-8f42c91d7a05/ota"
KEY = "YOURKEY"


def main() -> None:
    version = int(sys.argv[1])
    url = sys.argv[2]
    payload = json.dumps({"v": version, "url": url, "k": KEY})
    publish.single(TOPIC, payload, retain=True, hostname=BROKER)
    print(f"published v{version} -> {url}")


if __name__ == "__main__":
    main()
