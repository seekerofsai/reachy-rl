"""Exercise local text-to-speech, then speech recognition and a spoken reply."""

import asyncio
import base64
import json
import time
import wave
from pathlib import Path

from websockets.asyncio.client import connect


async def turn(ws, text=None, pcm=None):
    started = time.perf_counter()
    audio = bytearray()
    transcript = None
    reply = None
    first_audio = None
    if text is not None:
        await ws.send(json.dumps({"type": "conversation.item.create", "item": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}],
        }}))
        await ws.send(json.dumps({"type": "response.create"}))
    else:
        # Match live microphone pacing and let server VAD close the spoken turn.
        microphone = pcm + bytes(3 * 48000)
        for offset in range(0, len(microphone), 1536):
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(microphone[offset:offset + 1536]).decode()}))
            await asyncio.sleep(0.032)
    while True:
        event = json.loads(await ws.recv())
        kind = event["type"]
        if kind == "error":
            raise RuntimeError(event)
        if kind == "response.output_audio.delta":
            if first_audio is None:
                first_audio = round(time.perf_counter() - started, 2)
            audio.extend(base64.b64decode(event["delta"]))
        elif kind == "conversation.item.input_audio_transcription.completed":
            transcript = event["transcript"]
        elif kind == "response.output_audio_transcript.done":
            reply = event["transcript"]
        elif kind == "response.done":
            if event["response"].get("status") != "completed":
                raise RuntimeError(event)
            break
    if not audio:
        raise RuntimeError("Backend returned no synthesized audio")
    return bytes(audio), {"input_transcript": transcript, "reply": reply,
                          "first_audio_seconds": first_audio,
                          "total_seconds": round(time.perf_counter() - started, 2),
                          "audio_seconds": round(len(audio) / 48000, 2)}


async def main():
    async with asyncio.timeout(300):
        async with connect("ws://127.0.0.1:8765/v1/realtime", max_size=16 * 1024 * 1024) as ws:
            await ws.send(json.dumps({"type": "session.update", "session": {
                "type": "realtime",
                "instructions": "You are Reachy, a friendly robot. Answer briefly in one sentence, in English.",
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": 24000},
                              "turn_detection": {"type": "server_vad", "interrupt_response": True}},
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "Aiden"},
                },
            }}))
            while True:
                event = json.loads(await ws.recv())
                if event["type"] == "error":
                    raise RuntimeError(event)
                if event["type"] == "session.updated":
                    break
            seed, first = await turn(ws, text="Say exactly: Hello, I am Reachy, running locally on your DGX Spark.")
            response, second = await turn(ws, pcm=seed)
    if not second["input_transcript"]:
        raise RuntimeError("No speech-recognition transcript received")
    directory = Path("results")
    directory.mkdir(exist_ok=True)
    for name, pcm in [("synthetic-input.wav", seed), ("synthetic-reply.wav", response)]:
        with wave.open(str(directory / name), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(24000)
            output.writeframes(pcm)
    result = {"test": "synthetic_local_speech_roundtrip", "text_to_speech": first,
              "speech_to_speech": second, "physical_robot_audio_tested": False}
    (directory / "speech-roundtrip.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
