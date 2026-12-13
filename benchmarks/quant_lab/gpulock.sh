#!/usr/bin/env bash
# Cross-thread GPU lock: mkdir is atomic. Usage: ./gpulock.sh <command...>  (waits until free; stale locks > 3h are broken)
L="D:/Projects/PP/final/.gpu_lock"
while ! mkdir "$L" 2>/dev/null; do
  if [ -n "$(find "$L" -maxdepth 0 -mmin +180 2>/dev/null)" ]; then rm -rf "$L"; continue; fi
  echo "GPU busy ($(cat $L/owner 2>/dev/null)); waiting..."; sleep 20; done
echo "quant-thread $(date +%H:%M) $*" > "$L/owner"
trap 'rm -rf "$L"' EXIT
"$@"
