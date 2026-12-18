#!/usr/bin/env bash
# Reconstruct the two Python environments on a Linux ARM64 Spark.
# Does not start robot control or alter existing containers.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != aarch64 ]]; then
  echo "Run this on DGX Spark (Linux aarch64), not on the Mac." >&2
  exit 1
fi
for path in .venv-speech .venv-reachy conversation-app; do
  if [[ -e "$project_dir/$path" ]]; then
    echo "Refusing to overwrite existing $path. Use a fresh deployment directory." >&2
    exit 1
  fi
done
if [[ ! -d /usr/local/cuda-13.0 ]]; then
  echo "Expected the tested CUDA installation at /usr/local/cuda-13.0." >&2
  exit 1
fi
docker image inspect creoadapter-runtime:local >/dev/null
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$project_dir:$project_dir" \
  -v /usr/local/cuda-13.0:/usr/local/cuda-13.0:ro \
  -w "$project_dir" \
  -e HF_HOME="$project_dir/.cache/huggingface" \
  -e XDG_CACHE_HOME="$project_dir/.cache" \
  -e PIP_CACHE_DIR="$project_dir/pip-cache" \
  -e NLTK_DATA="$project_dir/nltk_data" \
  -e LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64 \
  -i creoadapter-runtime:local bash -s <<'INSTALL'
set -euo pipefail
umask 022
mkdir -p .cache nltk_data
chmod go-w nltk_data
python3 -m venv .venv-speech
python3 -m venv .venv-reachy
.venv-speech/bin/python -m pip install 'pip==26.2.2'
.venv-reachy/bin/python -m pip install 'pip==26.2.2'

# Install the CUDA build first, including its platform-specific dependencies.
.venv-speech/bin/python -m pip install \
  --index-url https://download.pytorch.org/whl/cu130 \
  'torch==2.11.0+cu130' 'torchaudio==2.11.0+cu130' 'torchvision==0.26.0+cu130'
.venv-speech/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r requirements-speech.lock

git clone https://github.com/pollen-robotics/reachy_mini_conversation_app.git conversation-app
git -C conversation-app checkout --detach 2679150eefca398121e6d8685977dd139aee73b0
git -C conversation-app apply ../patches/idle-greetings.patch
# The captured freeze contains the original installation's absolute file URL.
sed '/^reachy_mini_conversation_app @ /d' requirements-reachy.lock \
  > .cache/requirements-reachy-restore.txt
.venv-reachy/bin/python -m pip install -r .cache/requirements-reachy-restore.txt
.venv-reachy/bin/python -m pip install --no-deps ./conversation-app

patch --forward -p1 -d .venv-speech/lib/python3.12/site-packages \
  < patches/qwen35-tool-calls.patch
.venv-speech/bin/python - <<'PY'
import nltk
import os
for resource in ("punkt_tab", "averaged_perceptron_tagger_eng"):
    nltk.download(resource, download_dir=os.environ["NLTK_DATA"], raise_on_error=True)
PY
chmod -R go-w nltk_data
.venv-speech/bin/python experiments/test_tool_parser.py
.venv-reachy/bin/python experiments/test_recovery.py
.venv-reachy/bin/python experiments/test_greetings.py
INSTALL
echo "Environments prepared. Review README.md before starting the services."
