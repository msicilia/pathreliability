"""
health.py
=========
Health check of a running container: healthy while the heartbeat file that a
running command touches every 30 seconds is less than five minutes old.

    python -m pathreliability.health
"""
import os
import sys
import time

MAX_AGE = 300           # seconds


def main() -> int:
    path = os.environ.get("PATHRELIABILITY_HEARTBEAT", "/tmp/pathreliability.heartbeat")
    try:
        return 0 if time.time() - os.path.getmtime(path) < MAX_AGE else 1
    except OSError:
        return 1


if __name__ == "__main__":
    sys.exit(main())
