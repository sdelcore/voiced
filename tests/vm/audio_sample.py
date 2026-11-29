#!/usr/bin/env python3
"""Generate a deterministic speech-like PCM fixture without external assets."""
import math
import os
import struct
import wave
from pathlib import Path

RATE = 16000
DURATION = 3
OUT = Path(os.environ.get("VOICED_ARTIFACT_DIR", "/tmp/voiced-vm-artifacts")) / "virtual-microphone.wav"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    # A voiced harmonic signal with syllabic amplitude modulation: suitable for
    # a virtual microphone and visibly reproducible without a physical device.
    for index in range(RATE * DURATION):
        t = index / RATE
        envelope = 0.18 + 0.82 * abs(math.sin(math.pi * 2.2 * t))
        sample = envelope * (
            0.55 * math.sin(2 * math.pi * 180 * t)
            + 0.28 * math.sin(2 * math.pi * 360 * t)
            + 0.12 * math.sin(2 * math.pi * 720 * t)
        )
        frames.extend(struct.pack("<h", int(max(-1, min(1, sample)) * 18000)))
    with wave.open(str(OUT), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(frames)


if __name__ == "__main__":
    main()
