#!/usr/bin/env bash
# Source from the scenario to avoid hiding IPC transitions in CLI text.
wait_state() {
  local expected=$1 status
  for _ in $(seq 1 100); do
    status=$(voiced status 2>&1 || true)
    if [[ "$expected" == recording && "$status" == *"State: recording"* ]]; then return 0; fi
    if [[ "$expected" == idle && "$status" == *"State: idle"* ]]; then return 0; fi
    sleep .2
  done
  echo "Expected state $expected, got: $(voiced status 2>&1 || true)"
  return 1
}
