#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if docker container inspect creoadapter-speech >/dev/null 2>&1; then
  docker update --restart unless-stopped creoadapter-speech >/dev/null
  docker start creoadapter-speech
  exit 0
fi
mkdir -p "$project_dir/.cache" "$project_dir/nltk_data"
chmod go-w "$project_dir/nltk_data"
docker run -d --name creoadapter-speech --gpus all --network host \
  --restart unless-stopped --log-opt max-size=20m --log-opt max-file=3 \
  --user "$(id -u):$(id -g)" \
  -v "$project_dir:$project_dir" \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro \
  -w "$project_dir" \
  -e HF_HOME="$project_dir/.cache/huggingface" \
  -e XDG_CACHE_HOME="$project_dir/.cache" \
  -e NLTK_DATA="$project_dir/nltk_data" \
  -e LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64 \
  creoadapter-runtime:local \
  "$project_dir/.venv-speech/bin/speech-to-speech" serve \
  --host 127.0.0.1 --port 8765 --device cuda \
  --model_name Qwen/Qwen3.5-4B --llm_is_vlm true \
  --llm_torch_dtype bfloat16 --llm_gen_max_new_tokens 256
