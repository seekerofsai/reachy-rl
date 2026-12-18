#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if docker container inspect creoadapter-conversation >/dev/null 2>&1; then
  docker update --restart unless-stopped creoadapter-conversation >/dev/null
  docker start creoadapter-conversation
  exit 0
fi
docker run -d --name creoadapter-conversation --network host --init \
  --restart unless-stopped --stop-timeout 15 \
  --log-opt max-size=20m --log-opt max-file=3 \
  --user "$(id -u):$(id -g)" \
  -v "$project_dir:$project_dir" -w "$project_dir" \
  -e HF_HOME="$project_dir/.cache/huggingface" \
  -e XDG_CACHE_HOME="$project_dir/.cache" \
  -e HF_REALTIME_CONNECTION_MODE=local \
  -e HF_REALTIME_WS_URL=ws://127.0.0.1:8765/v1/realtime \
  -e REACHY_HOST="${REACHY_HOST:-192.168.1.12}" \
  -e REACHY_HARDWARE_ID="${REACHY_HARDWARE_ID:-fa3f69863a775c2b}" \
  -e REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY="$project_dir/profiles" \
  -e REACHY_MINI_CUSTOM_PROFILE=local-spark \
  -e REACHY_MINI_MEMORY_ENABLED=false \
  -e REACHY_MINI_CAMERA_ENABLED=true \
  -e GESTURES_ENABLED=false \
  -e REALTIME_TRANSCRIPTION_LANGUAGE=auto \
  -e REACHY_MINI_APP_TIMEOUT_MINUTES=0 \
  creoadapter-runtime:local \
  "$project_dir/.venv-reachy/bin/python" "$project_dir/supervise_conversation.py"
