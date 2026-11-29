#!/usr/bin/env python3
"""Deterministic HTTP transcription gateway for the disposable desktop scenario."""
import json
import os
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ARTIFACTS = Path(os.environ.get("VOICED_ARTIFACT_DIR", "/tmp/voiced-vm-artifacts"))
STATE = ARTIFACTS / "gateway.json"
LOCK = threading.Lock()


class Gateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address):
        super().__init__(address, Handler)
        self.calls = 0
        self.requests = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(length)
        is_wave = False
        nonzero_samples = 0
        try:
            part = payload.split(b'filename="audio.wav"', 1)[1]
            start = part.index(b"\r\n\r\n") + 4
            end = part.index(b"\r\n--", start)
            payload_audio = part[start:end]
            import io
            with wave.open(io.BytesIO(payload_audio), "rb") as audio:
                raw = audio.readframes(audio.getnframes())
                is_wave = audio.getframerate() == 16000 and audio.getnchannels() == 1
                nonzero_samples = sum(1 for i in range(0, len(raw) - 1, 2) if raw[i] or raw[i + 1])
        except (ValueError, wave.Error):
            pass
        with LOCK:
            self.server.calls += 1
            call = self.server.calls
            self.server.requests.append({
                "path": self.path,
                "bytes": len(payload),
                "valid_wave": is_wave,
                "nonzero_samples": nonzero_samples,
            })
            STATE.write_text(json.dumps({"calls": self.server.calls, "requests": self.server.requests}, indent=2))
        if self.path != "/v1/audio/transcriptions":
            self.send_error(404)
            return
        status, body = (
            (200, {"text": "The virtual microphone is working."}) if call == 1 else
            (503, {"error": {"message": "Synthetic gateway outage; retry now."}}) if call == 2 else
            (200, {"text": "The retry recovered successfully."})
        )
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, _format, *_args):
        pass


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"calls": 0, "requests": []}, indent=2))
    Gateway(("127.0.0.1", 18765)).serve_forever()


if __name__ == "__main__":
    main()
