# Reachy Mini Wireless through DGX Spark

Saved in `reachy-rl/local-conversation/`. See [INSTALL.md](INSTALL.md) for the
rebuild procedure, archive contents, and future Reachy Mini Lite USB setup.
The live deployment remains at `/home/saiseeker/projects/creoadapter` on Spark.

Live voice conversation was verified on December 17, 2026. The user confirmed
hearing Reachy's greeting and receiving spoken answers.

## Working connection

- Spark: `user@spark` (saved Mac SSH alias: `sync-spark-c64c_local`).
- Robot: `192.168.1.12`, HTTP API on port 8000, Reachy software 1.15.1.
- Spark project: `/home/saiseeker/projects/creoadapter`.
- Conversation UI: <http://spark-c64c.local:7860>.
- Speech endpoint: `ws://127.0.0.1:8765/v1/realtime`, reachable only on Spark.

Reachy's microphone and speaker connect to the Spark over WebRTC. Parakeet TDT
0.6B v3 performs speech recognition, Qwen3.5-4B interprets images and generates replies, and Qwen3-TTS
1.7B CustomVoice synthesizes speech on the Spark. Model downloads require the
internet; voice and image inference are local. The `local-spark` profile has
the camera tool enabled, no external tools, and long-term memory disabled.

Ask "What can you see?" or "What am I holding?" to request a fresh camera
snapshot. The model sees snapshots when it calls the camera tool; it does not
continuously analyze video. Vision is enabled through `--llm_is_vlm true` with
bfloat16 weights, `REACHY_MINI_CAMERA_ENABLED=true`, and the profile's `camera`
tool. No robot firmware update was needed.

## Start again

The containers, Python environments, models, and runtime image are installed on
the Spark. These scripts reuse existing containers.

```bash
ssh user@spark
cd /home/saiseeker/projects/creoadapter
bash start-speech.sh
docker logs -f --tail 15 creoadapter-speech
# Once the server reports it is listening on port 8765, Ctrl+C exits log viewing.
bash start-conversation.sh
```

Keep Reachy powered on and connected to the same LAN. Starting the conversation
performs the robot's normal wake-up movement. Say hello after its greeting.
The wrapper explicitly enables the motors and calls the SDK's `wake_up()` before
each new conversation session. This covers cold boots where the motors are
disabled and the head position falls outside the app's sleep-pose detector.
The conversation stays available without an inactivity timeout. Both containers
use Docker's `unless-stopped` restart policy, and Docker is enabled at Spark boot.
On a normal Spark reboot they start automatically; the conversation supervisor
waits for the models and Reachy before connecting. The Reachy Control app is not
required. Reachy and Spark must remain on the same LAN.

`supervise_conversation.py` rebuilds the conversation after a process crash or
three failed health checks (five seconds apart, plus request timeouts). It checks
robot readiness, camera frames, and the conversation's backend connection. A
45-second startup grace period allows media to initialize. Retry delays back off
from five seconds to one minute. The model container stays loaded during robot
outages. A returning robot normally reconnects within about one minute after its
daemon is ready; a Spark cold start also needs time to load the models.

Discovery checks the configured `REACHY_HARDWARE_ID` before connecting, so an IP
change can be recovered through mDNS without selecting a different robot. The
configured initial address is only a starting point. Recovery status is saved
in `conversation-state/recovery-status.json` on Spark; logs are available with
`docker logs --tail 40 creoadapter-conversation`.

Stop the experiment containers:

```bash
docker stop creoadapter-conversation creoadapter-speech
```

This stops the conversation and releases the models; it does not power off the
robot. An explicit `docker stop` keeps the services stopped across Spark reboots
until you run the start scripts again. Use Reachy's normal sleep/power controls
when finished.

To change environment settings or the target robot, stop and remove only the
`creoadapter-conversation` container, then rerun its launch script. For example:

```bash
docker stop creoadapter-conversation
docker rm creoadapter-conversation
REACHY_HOST=192.168.1.12 bash start-conversation.sh
```

The previous conversation container is retained, stopped with restart disabled,
as `creoadapter-conversation-before-recovery`. Recovery behavior tests are in
`experiments/test_recovery.py` (run with the Reachy environment inside the runtime
container).

Recovery validation: eight automated tests passed. On the live setup, killing
the conversation child caused a replacement session to connect automatically.
Stopping Reachy's daemon for 25 seconds and starting it again caused the
supervisor to wait and rebuild a healthy camera/voice session without manual
intervention. The speech model container remained running throughout. The user
then switched Reachy off and back on: the supervisor detected the outage,
rediscovered the robot, and started a new session. The user confirmed that it
reconnected and responded without restarting anything on Spark. Spark boot
startup is configured and Docker boot enablement was checked, but Spark was not
rebooted because it hosts other workloads.
The physical test also exposed disabled motors after boot despite working audio.
The explicit wake-up fix was then tested from that disabled-motor state: motors
became enabled, measured head pitch/roll returned close to zero, and a live camera
frame showed a forward view. This startup sequence is used on future recoveries.

## Experiments and evidence

- `experiments/connectivity.py`: ten read-only HTTP status requests. All passed;
  median 69.43 ms, with a 1,056.99 ms outlier. Results in `connectivity-result.json`.
- Live microphone transport: 333 chunks received at 16 kHz over an eight-second
  sampling window, without saving microphone recordings.
- `experiments/speech_roundtrip.py`: generates a sentence, streams the resulting
  audio back with microphone pacing, and verifies transcription plus a spoken
  response. Results in `speech-roundtrip-result.json`. Its timing includes audio
  streaming and the silence used to end a turn; it is not a pure inference benchmark.
- Live robot conversation: greeting and spoken answers confirmed by the user.
- Conversation UI returned HTTP 200 after the final launch.
- `experiments/vision_check.py`: a live 89,629-byte camera JPEG was processed
  locally and returned a short description plus synthesized speech in 3.07 seconds.
  Results in `vision-check-result.json`; the image was not saved and this test
  did not play its reply on the robot. The live conversation was then restarted
  with the camera tool enabled.
- Live camera-tool check after the Spark SDK 1.16 update: the conversation app
  captured and attached a 96,102-byte JPEG, then generated a spoken response
  to the object-identification request. It reported that the held object was
  not clear enough to identify. No connection errors appeared in that check.

Follow-up object-recognition check: restarting the onboard daemon restored the
client connection. The first video frame was distorted; a later frame clearly
showed a held phone. The local profile now gives an explicit camera-call example
and requires a capture before answering visual questions. A live spoken request
then triggered a fresh 60,525-byte JPEG and the reply "You're holding a
smartphone." This verifies that turn, not long-term connection stability.
The wrapper exposes a diagnostic snapshot only on Spark's loopback interface at
`http://127.0.0.1:7861/snapshot.jpg`, reusing the existing camera stream.

Repeated-question debugging found that the first successful picture was not
enough: later turns could reuse the old object description, or emit Qwen 3.5's
native `<function=...><parameter=...>` call format, which the backend's JSON
tool parser rejected. The profile now explicitly requires another capture on
each new visual question, including short follow-ups. The reversible backend
patch is `patches/qwen35-tool-calls.patch`; it adds native Qwen call parsing and
stream-boundary handling without changing the Reachy SDK. Apply it to the pinned
speech environment after installing dependencies:

```bash
patch --forward -p1 -d .venv-speech/lib/python3.12/site-packages \
  < patches/qwen35-tool-calls.patch
```

`experiments/test_tool_parser.py` checks camera requests, JSON/Python compatibility,
malformed inputs, schema enforcement, and stream boundaries. Run it with
`.venv-speech/bin/python experiments/test_tool_parser.py` inside the runtime
container. Reinstalling the speech package overwrites this patch.

Validation on the pinned upstream version versus the patch used the same
tool-conversation suite, one repetition, seed 42, and a single pipeline:
correct tool calls improved from 6/22 to 21/22; all 21 calls in the patched run
had schema-valid arguments, with no server errors. Eight parser regression
tests pass; four checks fail/error on the original parser. Full reports are
saved on Spark in `results/tool-eval-before.json` and `results/tool-eval-after.json`.
This is a small comparison run, not a guarantee of perfect tool selection.
After restarting the live app, three consecutive questions (including "What
about now?") each triggered a separate camera capture: 100,719, 98,325, and
94,821 bytes. With nobody holding an object in view, all three answers correctly
reported no held object instead of repeating "smartphone". A current frame was
visually checked against the answers. Microphone input was restored after the
automated check; both containers were left running.

The Wireless robot runs its daemon onboard; the Reachy Mini Control app can be
closed while the robot remains powered, connected to the same network, and the
Spark containers remain running.

The synthetic test requires the backend's single session slot. Stop the
conversation container before running it, then start the conversation again:

```bash
docker stop creoadapter-conversation
docker exec -w /home/saiseeker/projects/creoadapter creoadapter-speech \
  .venv-speech/bin/python experiments/speech_roundtrip.py
docker start creoadapter-conversation
```

The synthetic input and reply WAVs are stored under `results/` on Spark.

## Installation details

`Dockerfile.runtime` provides Ubuntu 24.04 media libraries and the GStreamer
WebRTC Rust plugin 0.14.5. The host's system packages were not changed.
The two environments live in `.venv-speech` and `.venv-reachy` on Spark and are
mounted at the same absolute path inside the containers.

Key versions:

- Speech backend: official `speech-to-speech` source revision
  `8e6fb8fe92672a1f7c6ea99d24733280990fc844` (package version 1.1.0).
  This contains the vision prompt fix that passes the configured thinking mode
  to the vision processor. The original PyPI 1.1.0 release omitted it.
- `torch==2.11.0+cu130`, `torchaudio==2.11.0+cu130` from the PyTorch CUDA 13 index.
  PyTorch 2.16 failed because this speech detector requires `torch.jit.load`.
- `torchvision==0.26.0+cu130` from the same index, required by Qwen's image processor.
- `qwentts-cpp-python==0.5.0+cu130`, using the documented ARM64 CUDA 13 wheel.
- Spark client: `reachy-mini==1.16.0`, upgraded for automatic WebSocket
  reconnection after the 1.15.1 client remained disconnected following network
  drops. Robot software remains 1.15.1.
- Official conversation app 1.3.1, revision
  `2679150eefca398121e6d8685977dd139aee73b0`.

Exact package snapshots are saved as `requirements-speech.lock` and
`requirements-reachy.lock` on Spark. These are environment records, not portable
installation commands: CUDA packages need their original indexes/wheel URLs.

Parakeet requires automatic language detection in the realtime session. The
profile asks for English replies. Remote operation can log missing local USB
audio-device warnings even when WebRTC audio works. A package consistency check
also reports NVIDIA cuSPARSELt's nonstandard `manylinux2014_sbsa` wheel tag;
actual CUDA execution and the complete speech test passed.

The updated NLTK version requires its data directory to be non-writable by other
accounts. `start-speech.sh` sets this permission on the experiment's `nltk_data`
directory; its tokenizer data was refreshed after the backend update.

Sources: [Reachy local conversation guide](https://huggingface.co/blog/local-reachy-mini-conversation),
[speech-to-speech](https://github.com/huggingface/speech-to-speech),
[Reachy GStreamer installation](https://huggingface.co/docs/reachy_mini/en/SDK/gstreamer-installation).

## Automatic person greetings

The Spark wrapper runs the SDK's local YuNet face detector on the existing
camera stream at two frames per second. It requests a short spoken welcome when
a face enters view and remains visible for 1.5 seconds, or grows substantially
in view after being farther away. This is a visual approach heuristic, not a
physical distance measurement. Faces must be visible; a back-facing person may
not trigger it. No identity recognition, face database, or camera recording is
added. Photos or faces displayed on a screen can also trigger a face detector.

`greetings.json` controls the behavior. Defaults:

- 30 seconds of quiet after the conversation connects; the normal startup
  greeting already welcomes people who are present.
- At most one automatic greeting per 60 seconds across all people.
- Eight seconds out of view before a returning person counts as a new arrival.
- Speech is requested only when the microphone is enabled, the app is ready,
  playback has finished, and conversation activity has been quiet for 8 seconds.
  A pending greeting expires after 12 seconds or when the person leaves.
- Disabling vision in the app pauses greetings. Set `enabled` to `false` in
  `greetings.json` and restart `creoadapter-conversation` to disable the feature.

The detector and speech model run on Spark. The SDK downloads its small detector
model on first use and then uses the local cache. Greeting state resets when the
conversation process restarts; automatic recovery also restarts the worker.

`patches/idle-greetings.patch` adds `only_if_idle` to the app's
`conversation.say` RPC and advertises `supports_idle_say` in its status. This
prevents the normal RPC behavior from interrupting a conversation to greet.
Apply it to the pinned source before installing the app:

```bash
git -C conversation-app apply ../patches/idle-greetings.patch
.venv-reachy/bin/python -m pip install --no-deps ./conversation-app
```

Reinstalling the unpatched app removes this capability; the greeting worker then
pauses. The saved bootstrap applies both the conversation and speech patches.
Inspect `http://127.0.0.1:7861/greetings` on Spark for detector state, visible face
count, and accepted greeting requests. Accepted requests do not prove audible
playback; check Reachy's speaker for the live test.

```bash
.venv-reachy/bin/python experiments/test_greetings.py
# After startup settles, step out of camera view for 8+ seconds, then approach
# facing Reachy. Remain silent for the idle greeting; allow 60 seconds between tests.
```
