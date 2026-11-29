#!/usr/bin/env python3
"""Connect virtual sample playback to live Voiced PipeWire capture ports."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ARTIFACTS = Path(os.environ.get("VOICED_ARTIFACT_DIR", "/tmp/voiced-vm-artifacts"))


def ports(option):
    result = subprocess.run(["pw-link", option], check=True, text=True, capture_output=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def main():
    deadline = time.monotonic() + 15
    last = {"outputs": [], "inputs": []}
    while time.monotonic() < deadline:
        last = {"outputs": ports("-o"), "inputs": ports("-i")}
        (ARTIFACTS / "pipewire-ports.json").write_text(json.dumps(last, indent=2))
        playback = [p for p in last["outputs"] if "voiced-vm" in p.lower()]
        # The Voiced InputStream is created only after start-recording. Link the
        # virtual sample source directly to that live node, not ALSA hardware.
        capture = [p for p in last["inputs"] if any(token in p.lower() for token in ("voiced", "input", "capture"))]
        pairs = [(src, dst) for src in playback for dst in capture]
        for src, dst in pairs:
            subprocess.run(["pw-link", src, dst], text=True, capture_output=True)
        links = subprocess.run(["pw-link", "-l"], check=True, text=True, capture_output=True).stdout
        active = [(src, dst) for src, dst in pairs if src in links and dst in links]
        if active:
            (ARTIFACTS / "audio-routing.txt").write_text("\n".join(f"{src} -> {dst}" for src, dst in active))
            return
        time.sleep(0.25)
    (ARTIFACTS / "pipewire-ports.json").write_text(json.dumps(last, indent=2))
    print("No live PipeWire capture route was linked; last port list saved to pipewire-ports.json", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
