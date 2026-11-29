#!/usr/bin/env python3
"""Route virtual microphone capture and fixture playback through PipeWire."""
import re
import subprocess
import sys
from pathlib import Path

artifacts = Path(sys.argv[1])


def run(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True)


status = run("wpctl", "status", "-n")
(artifacts / "wpctl-before.txt").write_text(status.stdout + status.stderr)
node_id = next(
    (
        match.group(1)
        for match in re.finditer(r"\b(\d+)\.\s+([^\n]+)", status.stdout)
        if "voiced-vm-mic" in match.group(2).lower()
        and "[Audio/Source]" in match.group(2)
    ),
    None,
)
if node_id is None:
    raise SystemExit("Voiced virtual source not listed by wpctl; inspect wpctl-before.txt")

# PortAudio's ALSA/PulseAudio default is PipeWire's default source.
run("pactl", "set-default-source", "voiced-vm-mic")
run("wpctl", "set-default", node_id)
print(node_id)
