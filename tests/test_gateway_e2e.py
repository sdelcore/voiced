"""End-to-end gateway dictation against an isolated OpenAI-compatible server."""

import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from voiced.config import Config
from voiced.remote_daemon import ClientState, RemoteDaemon


SAMPLES = np.array([0.0, 0.25, -0.5, 1.0, -1.0], dtype=np.float32)


class PrerecordedRecorder:
    def __init__(self, config=None):
        self.input_level = 0.0

    def start(self):
        self.input_level = 0.25

    def stop(self):
        return SAMPLES.copy()


@pytest.fixture
def gateway_server(monkeypatch):
    requests = []
    responses = [{"status": 200, "body": {"text": "synthetic words"}}, {"status": 500, "body": {"error": "backend unavailable"}}, {"status": 200, "body": {"text": "recovered words"}}]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            body = self.rfile.read(length)
            requests.append((self.path, self.headers, body))
            response = responses.pop(0)
            encoded = json.dumps(response["body"]).encode()
            self.send_response(response["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def test_gateway_real_http_transcription_error_and_recovery(monkeypatch, gateway_server):
    base_url, requests = gateway_server
    monkeypatch.setenv("TEST_GATEWAY_API_KEY", "local-test-key")
    monkeypatch.setattr("voiced.remote_daemon.Recorder", PrerecordedRecorder)
    injected = []
    monkeypatch.setattr("voiced.remote_daemon.inject_to_clipboard", lambda text: injected.append(text) or True)

    config = Config()
    config.client.audio_base_url = base_url
    config.client.stt_model = "test-stt"
    config.client.tts_model = "test-tts"
    config.client.api_key_env = "TEST_GATEWAY_API_KEY"
    config.client.timeout = 2.0
    config.audio.sample_rate = 16000
    config.audio.beep_enabled = False
    daemon = RemoteDaemon("http://127.0.0.1", config=config)

    expected = ["synthetic words", "recovered words"]
    outcomes = []
    for response_text in expected:
        assert daemon._handle_dictation_start({})["status"] == "ok"
        assert daemon.state == ClientState.RECORDING
        assert daemon._handle_dictation_stop({})["status"] == "ok"
        worker = daemon._worker
        assert worker is not None
        worker.join(timeout=3)
        assert not worker.is_alive()
        outcomes.append(daemon._handle_status({}))
        if response_text == expected[0]:
            assert outcomes[-1]["last_transcript"] == response_text
            assert outcomes[-1]["error"] is None
            assert injected == [response_text]
            assert daemon._handle_dictation_start({})["status"] == "ok"
            assert daemon._handle_dictation_stop({})["status"] == "ok"
            worker = daemon._worker
            assert worker is not None
            worker.join(timeout=3)
            assert not worker.is_alive()
            failure = daemon._handle_status({})
            assert failure["state"] == "idle"
            assert failure["last_transcript"] == response_text
            assert "500 Server Error" in failure["error"]
            assert injected == [response_text]

    assert daemon.state == ClientState.IDLE
    assert outcomes[-1]["state"] == "idle"
    assert outcomes[-1]["last_transcript"] == "recovered words"
    assert outcomes[-1]["error"] is None
    assert injected == expected
    assert len(requests) == 3

    for (path, headers, body), _ in zip(requests, range(3)):
        assert path == "/v1/audio/transcriptions"
        assert headers["Authorization"] == "Bearer local-test-key"
        assert "multipart/form-data" in headers["Content-Type"]
        boundary = headers["Content-Type"].split("boundary=", 1)[1].encode()
        assert b'name="model"' in body and b"test-stt" in body
        assert b'name="response_format"' in body and b"json" in body
        assert b'filename="audio.wav"' in body and b"Content-Type: audio/wav" in body
        file_part = body.split(b'filename="audio.wav"', 1)[1].split(b"\r\n--" + boundary, 1)[0]
        file_payload = file_part.split(b"\r\n\r\n", 1)[1].removesuffix(b"\r\n")
        with wave.open(io.BytesIO(file_payload), "rb") as audio_file:
            assert (audio_file.getnchannels(), audio_file.getsampwidth(), audio_file.getframerate()) == (1, 2, 16000)
            pcm = np.frombuffer(audio_file.readframes(audio_file.getnframes()), dtype="<i2")
        np.testing.assert_array_equal(pcm, np.array([0, 8191, -16383, 32767, -32767], dtype="<i2"))
