"""Observe Reachy's existing camera stream and request idle-only greetings."""

import json
import logging
from pathlib import Path
import threading
import time

from reachy_mini.vision.face_detector import FaceDetector
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from greeting_policy import GreetingConfig, GreetingPolicy


logger = logging.getLogger("person_greetings")


class PersonGreetings:
    def __init__(self, robot, config_path: Path):
        self.robot = robot
        self.config = GreetingConfig(**json.loads(config_path.read_text()))
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name="person-greetings", daemon=True)
        self.status = {"enabled": self.config.enabled, "state": "starting", "faces": 0, "greetings": 0}

    def start(self):
        if self.config.enabled:
            self.thread.start()
        else:
            self.status["state"] = "disabled"

    def stop(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=3)

    @staticmethod
    def rpc(ws, method, params, request_id):
        ws.send(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            message = json.loads(ws.recv(timeout=max(0.01, deadline - time.monotonic())))
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(f"Greeting RPC failed: {message['error'].get('message', 'unknown error')}")
                return message.get("result", {})
        raise TimeoutError("Greeting RPC timed out")

    def run(self):
        try:
            detector = FaceDetector(score_threshold=self.config.confidence)
        except Exception:
            logger.exception("Face detector could not start; voice conversation remains available")
            self.status["state"] = "detector_error"
            return
        policy = GreetingPolicy(self.config, time.monotonic())
        next_attempt = next_status = 0.0
        available = False
        logger.info("Local approach greetings enabled; cooldown %.0fs", self.config.cooldown_seconds)
        try:
            while not self.stop_event.wait(self.config.sample_seconds):
                now = time.monotonic()
                if now >= next_status:
                    try:
                        with connect("ws://127.0.0.1:7860/rpc", open_timeout=2, close_timeout=1) as ws:
                            state = self.rpc(ws, "conversation.status", {}, 1)
                            available = bool(state.get("backend_connected") and state.get("vision_enabled")
                                             and state.get("supports_idle_say"))
                        self.status["state"] = "watching" if available else "paused"
                    except (OSError, TimeoutError, ValueError, RuntimeError, WebSocketException) as exc:
                        if available:
                            logger.warning("Pausing greetings: %s", exc)
                        available = False
                        self.status["state"] = "waiting_for_conversation"
                    next_status = now + 5
                if not available:
                    # Do not queue arrivals while vision is disabled or reconnecting.
                    policy = GreetingPolicy(self.config, now)
                    continue
                frame = self.robot.media.get_frame()
                if frame is None:
                    continue
                stride = max(1, (frame.shape[1] + 639) // 640)
                small = frame[::stride, ::stride]
                height, width = small.shape[:2]
                faces = detector.detect(small)
                boxes = [(x / width, y / height, w / width, h / height)
                         for face in faces for x, y, w, h in [face.bbox]
                         if 0 <= x + w / 2 <= width and 0 <= y + h / 2 <= height and h > 0 and w > 0]
                self.status["faces"] = len(boxes)
                event = policy.update(boxes, now)
                if event is None or now < next_attempt:
                    continue
                next_attempt = now + 2
                prompt = ("A person has just come into view or moved closer. Give them a brief, friendly "
                          "hello in one sentence. Do not describe their appearance, identify them, "
                          "or use any tools. Say something like: Hello there! How can I help you?")
                try:
                    with connect("ws://127.0.0.1:7860/rpc", open_timeout=2, close_timeout=1) as ws:
                        result = self.rpc(ws, "conversation.say", {"text": prompt, "only_if_idle": True}, 2)
                    if result.get("ok"):
                        policy.sent(time.monotonic())
                        self.status["greetings"] += 1
                        self.status["last_reason"] = event.reason
                        logger.info("Sent idle greeting for %s", event.reason)
                except (OSError, TimeoutError, ValueError, RuntimeError, WebSocketException) as exc:
                    logger.warning("Greeting deferred: %s", exc)
        except Exception:
            logger.exception("Approach greeting worker stopped; voice conversation remains available")
            self.status["state"] = "detector_error"
