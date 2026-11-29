#!/usr/bin/env bash
set -Eeuo pipefail
ARTIFACTS=${VOICED_ARTIFACT_DIR:-/tmp/voiced-vm-artifacts}
ROOT=${VOICED_SOURCE:-/home/sdelcore/src/voiced}
mkdir -p "$ARTIFACTS" "$ARTIFACTS/config/voiced" "$ARTIFACTS/cache/voiced"
exec > >(tee -a "$ARTIFACTS/scenario.log") 2>&1
fail() { printf '{"result":"FAIL","reason":%q}\n' "$*" > "$ARTIFACTS/result.json"; echo "FAIL: $*"; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || fail "Required command missing: $1"; }
for cmd in voiced python3 wf-recorder wtype pactl paplay pw-link wpctl wl-paste timeout; do need "$cmd"; done
export XDG_CONFIG_HOME="$ARTIFACTS/config" XDG_CACHE_HOME="$ARTIFACTS/cache"
export VM_TEST_KEY=${VM_TEST_KEY:-test-key} PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
printf '[audio]\nsample_rate = 16000\nchannels = 1\ndevice = "default"\nbeep_enabled = false\n\n[client]\naudio_base_url = "http://127.0.0.1:18765/v1"\nstt_model = "vm-fixture"\ntts_model = "vm-fixture"\ntimeout = 8.0\napi_key_env = "VM_TEST_KEY"\n' > "$XDG_CONFIG_HOME/voiced/config.toml"
python3 "$ROOT/tests/vm/audio_sample.py"
pactl load-module module-null-sink sink_name=voiced-vm sink_properties=device.description=VoicedVM >/dev/null || fail "Cannot create virtual microphone sink"
pactl load-module module-remap-source master=voiced-vm.monitor source_name=voiced-vm-mic source_properties=device.description=VoicedVMMicrophone >/dev/null || fail "Cannot create virtual microphone source"
python3 "$ROOT/tests/vm/select-source.py" "$ARTIFACTS" > "$ARTIFACTS/selected-source.txt" 2> "$ARTIFACTS/source-selection-error.txt" || fail "Cannot select virtual PipeWire source; see $ARTIFACTS/wpctl-before.txt"
python3 "$ROOT/tests/vm/gateway.py" & GATEWAY_PID=$!
voiced start & CLIENT_PID=$!
voiced desktop & DESKTOP_PID=$!
REC_PID=
cleanup() {
  if [[ -n "$REC_PID" ]]; then kill "$REC_PID" 2>/dev/null || true; fi
  voiced stop >/dev/null 2>&1 || true
  kill "$DESKTOP_PID" "$CLIENT_PID" "$GATEWAY_PID" 2>/dev/null || true
  touch "$ARTIFACTS/finished"
}
trap cleanup EXIT
for _ in $(seq 1 80); do
  [[ -S "$XDG_CACHE_HOME/voiced/control.sock" ]] && break
  kill -0 "$CLIENT_PID" 2>/dev/null || fail "Voiced client exited during startup"
  sleep .25
done
[[ -S "$XDG_CACHE_HOME/voiced/control.sock" ]] || fail "Voiced IPC socket did not appear"
wf-recorder -f "$ARTIFACTS/workflow.mp4" -c libx264 -r 15 & REC_PID=$!
sleep 2
press_key() { rm -f "$ARTIFACTS/key-done" "$ARTIFACTS/key-release"; touch "$ARTIFACTS/key-request"; }
release_key() { touch "$ARTIFACTS/key-release"; for _ in $(seq 1 250); do [[ -f "$ARTIFACTS/key-done" ]] && return 0; sleep .1; done; return 1; }
source "$ROOT/tests/vm/wait-state.sh"
wait_for_transcript() {
  local expected=$1 status
  for _ in $(seq 1 80); do
    status=$(wl-paste --no-newline 2>/dev/null || true)
    [[ "$status" == *"$expected"* ]] && { echo "$status"; return 0; }
    sleep .25
  done
  fail "Transcript did not appear: $expected"
}
start_capture() {
  press_key || fail "Could not press Super+R to start capture"
  wait_state recording || fail "Client did not enter recording on key press"
  paplay --device=voiced-vm "$ARTIFACTS/virtual-microphone.wav" & AUDIO_PID=$!
  ( sleep 8; kill "$AUDIO_PID" 2>/dev/null || true ) & AUDIO_TIMEOUT_PID=$!
}
stop_capture() {
  if ! timeout 10s tail --pid="$AUDIO_PID" -f /dev/null; then
    kill "$AUDIO_PID" 2>/dev/null || true
    fail "Fixture playback did not finish within 10 seconds"
  fi
  wait "$AUDIO_PID" || fail "Fixture playback failed"
  kill "$AUDIO_TIMEOUT_PID" 2>/dev/null || true
  release_key || fail "Could not release Super+R to stop capture"
}
start_capture
stop_capture
wait_state idle || fail "Successful transcription did not return to idle"
status=$(wait_for_transcript "The virtual microphone is working.")
echo "$status" > "$ARTIFACTS/success-status.txt"
start_capture
stop_capture
for _ in $(seq 1 80); do
  status=$(voiced status 2>&1 || true)
  [[ "$status" == *"503 Server Error"* ]] && break
  sleep .25
done
[[ "$status" == *"503 Server Error"* ]] || fail "Synthetic gateway failure was not surfaced: $status"
echo "$status" > "$ARTIFACTS/failure-status.txt"
sleep 6
start_capture
stop_capture
wait_state idle || fail "Client did not recover to idle"
status=$(wait_for_transcript "The retry recovered successfully.")
echo "$status" > "$ARTIFACTS/recovery-status.txt"
python3 - "$ARTIFACTS/gateway.json" "$ARTIFACTS" <<'PY'
import json, pathlib, sys
state = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert state['calls'] == 3, f"expected 3 gateway calls, saw {state['calls']}"
assert all(r['path'] == '/v1/audio/transcriptions' and r['bytes'] > 44 for r in state['requests'])
assert all(r['valid_wave'] and r['nonzero_samples'] > 0 for r in state['requests']), state['requests']
artifacts = pathlib.Path(sys.argv[2])
assert 'The virtual microphone is working.' in (artifacts/'success-status.txt').read_text()
assert 'The retry recovered successfully.' in (artifacts/'recovery-status.txt').read_text()
PY
kill "$REC_PID" 2>/dev/null || true
wait "$REC_PID" || true
REC_PID=
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,duration -of json "$ARTIFACTS/workflow.mp4" > "$ARTIFACTS/video-metadata.json" || fail "Recorded video is invalid"
test -s "$ARTIFACTS/workflow.mp4" || fail "Video artifact is empty"
printf '{"result":"PASS","gateway_calls":3,"video":"%s","audio":"%s"}\n' "$ARTIFACTS/workflow.mp4" "$ARTIFACTS/virtual-microphone.wav" > "$ARTIFACTS/result.json"
echo "PASS: workflow, error lifecycle, IPC and video artifacts verified"
