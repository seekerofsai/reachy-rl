"""Send one live Reachy camera snapshot to the local vision and speech backend."""

import asyncio
import base64
import json
import os
import time
from pathlib import Path

from reachy_mini import ReachyMini
from websockets.asyncio.client import connect


async def main():
    with ReachyMini(host=os.environ.get("REACHY_HOST", "192.168.1.12"),
                   connection_mode="network", media_backend="webrtc", timeout=20) as robot:
        deadline = time.monotonic() + 20
        jpeg = None
        while jpeg is None and time.monotonic() < deadline:
            jpeg = robot.media.get_frame_jpeg()
            await asyncio.sleep(0.1)
        if not jpeg:
            raise RuntimeError("No camera image received from Reachy")
        print(f"Camera snapshot received: {len(jpeg)} JPEG bytes", flush=True)

    started = time.monotonic()
    async with asyncio.timeout(180):
        async with connect("ws://127.0.0.1:8765/v1/realtime", max_size=16 * 1024 * 1024) as ws:
            await ws.send(json.dumps({"type": "session.update", "session": {
                "type": "realtime",
                "instructions": "Describe only visible objects in the supplied picture, in one short English sentence. Do not guess identities or hidden details.",
                "audio": {"output": {"voice": "Aiden"}},
            }}))
            while True:
                event = json.loads(await ws.recv())
                if event["type"] == "error":
                    raise RuntimeError(event)
                if event["type"] == "session.updated":
                    break
            await ws.send(json.dumps({"type": "conversation.item.create", "item": {
                "type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "What objects can you see in this camera image?"},
                    {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()},
                ],
            }}))
            await ws.send(json.dumps({"type": "response.create"}))
            transcript = None
            audio_bytes = 0
            while True:
                event = json.loads(await ws.recv())
                kind = event["type"]
                if kind == "error":
                    raise RuntimeError(event)
                if kind == "response.output_audio.delta":
                    audio_bytes += len(base64.b64decode(event["delta"]))
                elif kind == "response.output_audio_transcript.done":
                    transcript = event["transcript"]
                elif kind == "response.done":
                    if event["response"].get("status") != "completed":
                        raise RuntimeError(event)
                    break
    if not transcript or not audio_bytes:
        raise RuntimeError("Vision backend did not return text and synthesized speech")
    result = {"test": "live_camera_local_vision", "jpeg_bytes": len(jpeg),
              "reply": transcript, "synthesized_audio_bytes": audio_bytes,
              "total_seconds": round(time.monotonic() - started, 2),
              "image_saved": False, "reply_played_on_robot": False}
    Path("results").mkdir(exist_ok=True)
    Path("results/vision-check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
