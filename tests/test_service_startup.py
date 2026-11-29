"""Process-level startup checks for the packaged client and HTTP server."""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _environment(tmp_path):
    config = tmp_path / "config" / "voiced" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "[audio]\ndevice = 'null'\n[transcription]\ndevice = 'cpu'\n"
        "[client]\naudio_base_url = 'http://127.0.0.1:9'\n"
        "stt_model = 'test/stub'\ntts_model = 'test/stub'\n"
    )
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    (stub_dir / "sitecustomize.py").write_text(
        """\
import sys
import types

tray = types.ModuleType('voiced.tray')
class TrayIcon:
    def __init__(self, *a, **kw): pass
    def start(self): pass
    def stop(self): pass
    def set_state(self, *a, **kw): pass
class TrayState:
    IDLE = 'idle'
    RECORDING = 'recording'
    TRANSCRIBING = 'transcribing'
    ERROR = 'error'
tray.TrayIcon, tray.TrayState = TrayIcon, TrayState
sys.modules['voiced.tray'] = tray

recorder = types.ModuleType('voiced.recorder')
class Recorder:
    def __init__(self, *a, **kw): pass
    def start(self): raise RuntimeError('test recorder cannot capture hardware')
    def stop(self): return None
recorder.Recorder = Recorder
sys.modules['voiced.recorder'] = recorder

worker = types.ModuleType('voiced.worker_host')
class WorkerTimeoutError(RuntimeError): pass
class WorkerHost:
    def __init__(self, *a, **kw): pass
    def close(self): pass
class WorkerTranscriber:
    device = 'cpu'
    def __init__(self, *a, **kw): pass
    def warmup(self): pass
    def transcribe(self, audio, **kw): return 'stub transcript'
    def unload(self): pass
class WorkerSpeakerEmbedder:
    def __init__(self, *a, **kw): pass
class WorkerSynthesizer:
    def __init__(self, *a, **kw): pass
class WorkerDiarizer:
    def __init__(self, *a, **kw): pass
worker.WorkerHost, worker.WorkerTranscriber = WorkerHost, WorkerTranscriber
worker.WorkerSpeakerEmbedder = WorkerSpeakerEmbedder
worker.WorkerSynthesizer, worker.WorkerDiarizer = WorkerSynthesizer, WorkerDiarizer
worker.WorkerTimeoutError = WorkerTimeoutError
sys.modules['voiced.worker_host'] = worker

transcriber = types.ModuleType('voiced.transcriber')
transcriber.STT_MODEL = 'test/stub'
class Transcriber: pass
transcriber.Transcriber = Transcriber
sys.modules['voiced.transcriber'] = transcriber
"""
    )
    env = os.environ.copy()
    env.update(
        XDG_CONFIG_HOME=str(tmp_path / "config"),
        OPENAI_API_KEY="test-key",
        XDG_CACHE_HOME=str(tmp_path / "cache"),
        XDG_DATA_HOME=str(tmp_path / "data"),
        XDG_RUNTIME_DIR=str(tmp_path / "runtime"),
        PYTHONPATH=os.pathsep.join((str(stub_dir), str(ROOT / "src"))),
    )
    return env, config


def _start(args, env):
    return subprocess.Popen(
        [sys.executable, "-m", "voiced", *args],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _wait_for(predicate, process, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AssertionError(f"service exited ({process.returncode}): {process.communicate()[0]}")
        if predicate():
            return
        time.sleep(0.05)
    process.terminate()
    output = process.communicate(timeout=5)[0]
    raise AssertionError(f"service readiness timeout: {output}")


def _stop(process):
    if process.poll() is None:
        process.terminate()
    try:
        output = process.communicate(timeout=5)[0]
    except subprocess.TimeoutExpired:
        process.kill()
        output = process.communicate()[0]
        pytest.fail(f"service failed to stop after SIGTERM: {output}")
    assert process.returncode == 0, output
    return output


def test_packaged_client_control_socket_startup_and_shutdown(tmp_path):
    env, _ = _environment(tmp_path)
    process = _start(["start"], env)
    socket_path = tmp_path / "cache" / "voiced" / "control.sock"
    try:
        def control_socket_responds():
            try:
                from voiced.client import ClientError, get_status

                return get_status(socket_path=socket_path).get("status") == "ok"
            except (OSError, ClientError):
                return False

        _wait_for(control_socket_responds, process)
        from voiced.client import get_status, send_command

        assert get_status(socket_path=socket_path)["status"] == "ok"
        assert send_command("stop", socket_path=socket_path)["status"] == "ok"
        _stop(process)
        assert not socket_path.exists()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_packaged_backend_http_health_and_shutdown(tmp_path):
    env, _ = _environment(tmp_path)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    process = _start(["server", "--host", "127.0.0.1", "--port", str(port)], env)
    url = f"http://127.0.0.1:{port}/health"
    result = {}
    try:
        def healthy():
            try:
                with urllib.request.urlopen(url, timeout=0.2) as response:
                    result["status"] = response.status
                    result["body"] = json.loads(response.read())
                return True
            except (OSError, urllib.error.URLError):
                return False

        _wait_for(healthy, process)
        assert result["status"] == 200
        assert result["body"]["status"] == "healthy"
        assert result["body"]["device"] == "cpu"
        assert "Shutting down server" in _stop(process)
        with pytest.raises((OSError, urllib.error.URLError)):
            urllib.request.urlopen(url, timeout=0.2)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_packaged_backend_reports_bind_error(tmp_path):
    env, _ = _environment(tmp_path)
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        process = _start(["server", "--host", "127.0.0.1", "--port", str(port)], env)
        output = process.communicate(timeout=10)[0]
    assert process.returncode != 0
    assert "Error:" in output
