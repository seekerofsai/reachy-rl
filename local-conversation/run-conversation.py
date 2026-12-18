"""Run the official conversation app against an explicit wireless robot."""

import os
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from reachy_mini import ReachyMini
from reachy_mini_conversation_app.main import run
from reachy_mini_conversation_app.utils import parse_args
from person_greetings import PersonGreetings


if __name__ == "__main__":
    args, _ = parse_args()
    instance = Path(__file__).resolve().parent / "conversation-state"
    instance.mkdir(exist_ok=True)
    with ReachyMini(
        host=os.environ.get("REACHY_HOST", "192.168.1.12"),
        connection_mode="network",
        media_backend="webrtc",
        timeout=20,
    ) as robot:
        # After a cold boot, disabled motors can leave a pose that the app's
        # sleep-pose check misses. Restore the SDK's normal ready posture first.
        robot.enable_motors()
        robot.wake_up()

        greetings = PersonGreetings(robot, Path(__file__).with_name("greetings.json"))

        class CameraPreview(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/greetings":
                    payload = json.dumps(greetings.status).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == "/health":
                    payload = json.dumps({"camera_ready": robot.media.get_frame() is not None}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path != "/snapshot.jpg":
                    self.send_error(404)
                    return
                jpeg = robot.media.get_frame_jpeg()
                if jpeg is None:
                    self.send_error(503, "Camera frame not available")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)

            def log_message(self, format, *args):
                if self.path != "/health":
                    super().log_message(format, *args)

        # Reuse the live stream so diagnostics do not create a second robot session.
        preview = ThreadingHTTPServer(("127.0.0.1", 7861), CameraPreview)
        threading.Thread(target=preview.serve_forever, daemon=True).start()
        greetings.start()
        try:
            run(args, robot=robot, instance_path=str(instance))
        finally:
            greetings.stop()
            preview.shutdown()
            preview.server_close()
