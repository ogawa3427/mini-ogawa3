#!/usr/bin/env python3
"""Listen for the StickS3 body's hello/log messages.

Usage: ota_listen.py [seconds]  (default 30)
"""
import sys
import time

import paho.mqtt.client as mqtt

BASE = "musebody/mb-8f42c91d7a05"


def main() -> None:
    seconds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    def on_message(_c, _u, msg):
        print(f"{msg.topic}: {msg.payload.decode(errors='replace')}", flush=True)

    client.on_message = on_message
    client.connect("broker.hivemq.com", 1883)
    client.subscribe(f"{BASE}/hello")
    client.subscribe(f"{BASE}/log")
    client.subscribe(f"{BASE}/ota")
    client.loop_start()
    time.sleep(seconds)
    client.loop_stop()


if __name__ == "__main__":
    main()
