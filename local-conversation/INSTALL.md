# Rebuilding the saved Spark setup

This directory is a source/configuration archive of the working Wireless robot
experiment, saved December 17, 2026 and updated December 18 with automatic person greetings. The live deployment is still at
`/home/saiseeker/projects/creoadapter` on Spark. Saving this archive did not move
its environments, models, mounts, or running containers.

## What is included

- Runtime Dockerfile and startup scripts.
- Conversation wrapper, startup wake-up, and automatic recovery supervisor.
- Local face detection, approach/arrival greeting policy and idle-only speech patch.
- Local voice/vision profile and the Qwen 3.5 tool-parser compatibility patch.
- Fresh package snapshots from both running containers.
- Regression/experiment scripts and synthetic before/after evaluation reports.

Models, Python environments, raw audio, camera images, credentials, and live
conversation history are not included. Models are downloaded on first startup;
the scripts use local inference after assets have been downloaded.

## Fresh installation on Spark

Prerequisites: Linux ARM64, Docker with NVIDIA GPU support, and the tested CUDA
installation at `/usr/local/cuda-13.0`. The saved runtime is Ubuntu 24.04. Package
snapshots describe this platform, not macOS or other CUDA versions.

Copy this directory to a fresh location on Spark. Choose its permanent path
before creating the virtual environments; their executable paths are absolute.
Then, from that directory:

```bash
docker build -f Dockerfile.runtime -t creoadapter-runtime:local .
bash bootstrap-spark.sh
```

The bootstrap refuses to overwrite either existing virtual environment or the
conversation source checkout. If installation fails midway, inspect the failure
before continuing; it intentionally does not delete partially created files.
The script recreates the recorded installation sequence, including the special
ARM64 TTS wheel URL/hash in `requirements-speech.lock`, CUDA wheels, pinned source
commits, NLTK assets, the local parser patch, and the idle-only speech patch. It has been syntax-checked, but a
second clean download/build was not run while archiving the working setup.

The base-image tag and OS package repositories are not immutable snapshots.
External package availability can affect a future rebuild. Reinstalling the
speech package requires reapplying the parser patch.

## Starting or restoring a deployment

The launch scripts retain the existing `creoadapter-*` container names. If those
containers exist, the scripts start them with their existing mounts and settings.
Running these scripts from the archive does **not** migrate an existing container
to this directory. Use the live project's scripts for the current installation.

For a genuinely fresh deployment, after dependencies are prepared and those
names are free:

```bash
bash start-speech.sh
REACHY_HOST=192.168.1.12 \
REACHY_HARDWARE_ID=fa3f69863a775c2b \
  bash start-conversation.sh
```

The supervisor waits for the model backend and the identified Wireless robot.
It enables the motors and performs the standard wake-up movement before the
conversation starts. See `README.md` for restart/stop behavior and validation.

To intentionally migrate the live deployment later: stop its two containers,
retain them under backup names with restart disabled, then create replacements
from the new deployment directory. Do not run both copies against the same robot
or ports. No migration was performed when saving this archive.

## Reachy Mini Lite later

The saved launch scripts currently target the Wireless robot. Lite support has
not been configured or tested here. For the later USB setup:

1. Power Lite with its supplied adapter and connect its USB data cable to Spark.
2. Identify its motor controller, camera, microphone and speaker on Linux.
3. Configure USB permissions and run a Lite daemon on Spark. If containerized,
   pass through only the required USB/video/audio devices and permissions.
4. Create a separate Lite configuration with its identity, local daemon address,
   and appropriate media backend; do not reuse the Wireless hardware ID.
5. Reuse the local models and parser patch. The current backend has one session
   slot: switch conversation clients for one robot at a time, or separately
   provision capacity and ports for simultaneous robots.
6. Test wake-up, fresh camera calls, spoken replies, USB reconnect, and reboot
   startup before enabling unattended recovery for Lite.

Sources: [Lite setup](https://huggingface.co/docs/reachy_mini/en/platforms/reachy_mini_lite/get_started),
[SDK installation and Linux USB permissions](https://huggingface.co/docs/reachy_mini/en/SDK/installation),
[Lite media](https://huggingface.co/docs/reachy_mini/en/platforms/reachy_mini_lite/media_advanced_controls).
