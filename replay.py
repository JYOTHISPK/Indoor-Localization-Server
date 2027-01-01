import socket
import json
import time
import sys

if len(sys.argv) < 2:
    print("Usage: python replay.py logs/walk_<timestamp>.jsonl")
    sys.exit(1)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
target = ("127.0.0.1", 8080)

with open(sys.argv[1], "r") as f:
    prev_t = None
    for line in f:
        entry = json.loads(line)
        if prev_t is not None:
            dt = entry["t"] - prev_t
            if 0 < dt < 2.0:
                time.sleep(dt)
        prev_t = entry["t"]
        sock.sendto(entry["raw"].encode("utf-8"), target)

print("Replay complete.")