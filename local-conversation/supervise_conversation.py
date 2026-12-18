"""Reconnect the conversation when the robot, media, or model service returns."""

import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from reachy_mini.utils.discovery import find_robots
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

logger = logging.getLogger("recovery")
ROOT = Path(__file__).resolve().parent
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read_json(url):
    with HTTP.open(url, timeout=2) as response:
        return json.load(response)


def robot_ready(host, hardware_id):
    try:
        status = read_json(f"http://{host}:8000/api/daemon/status")
        return (status.get("hardware_id") == hardware_id
                and status.get("state") == "running"
                and status.get("backend_status", {}).get("ready") is True)
    except (OSError, ValueError, urllib.error.URLError):
        return False


def resolve_robot(previous_host, hardware_id):
    if robot_ready(previous_host, hardware_id):
        return previous_host
    for robot in find_robots(timeout=3):
        for address in robot.addresses:
            if robot.port == 8000 and robot_ready(address, hardware_id):
                return address
    return None


def backend_ready():
    try:
        read_json("http://127.0.0.1:8765/v1/pool")
        return True
    except (OSError, ValueError, urllib.error.URLError):
        return False


def session_problem():
    try:
        if not read_json("http://127.0.0.1:7861/health").get("camera_ready"):
            return "camera stopped delivering frames"
        with connect("ws://127.0.0.1:7860/rpc", open_timeout=2, close_timeout=1) as ws:
            ws.send(json.dumps({"jsonrpc": "2.0", "id": 1,
                                "method": "conversation.status", "params": {}}))
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                event = json.loads(ws.recv(timeout=max(0.01, deadline - time.monotonic())))
                if event.get("id") == 1:
                    return None if event.get("result", {}).get("backend_connected") else "voice backend disconnected"
        return "conversation status unavailable"
    except (OSError, ValueError, TimeoutError, urllib.error.URLError, WebSocketException) as exc:
        return f"session health check failed ({type(exc).__name__})"


def stop_child(child):
    # App media/motion threads can outlive its main function; stop the whole group.
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=4)
    except subprocess.TimeoutExpired:
        logger.warning("Conversation did not stop; killing its process group")
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


class Supervisor:
    def __init__(self, host, hardware_id):
        self.host = host
        self.hardware_id = hardware_id
        self.stop = threading.Event()
        self.child = None
        self.started = 0.0
        self.failures = 0
        self.retry_delay = 5
        self.next_start = 0.0
        self.last_state = None
        self.status_path = ROOT / "conversation-state" / "recovery-status.json"
        self.status_path.parent.mkdir(exist_ok=True)

    def status(self, state, detail):
        if (state, detail) != self.last_state:
            logger.info("%s: %s", state, detail)
            self.last_state = (state, detail)
        temporary = self.status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"state": state, "detail": detail,
                                         "host": self.host, "updated_at": time.time(),
                                         "child_pid": self.child.pid if self.child else None}))
        temporary.replace(self.status_path)

    def restart(self, reason):
        logger.warning("Rebuilding conversation session: %s", reason)
        stop_child(self.child)
        self.child = None
        self.failures = 0
        self.next_start = time.monotonic() + self.retry_delay
        self.retry_delay = min(self.retry_delay * 2, 60)
        self.status("recovering", reason)

    def tick(self):
        if self.child is None:
            if time.monotonic() < self.next_start:
                return
            if not backend_ready():
                self.status("waiting", "waiting for Spark models")
                return
            try:
                host = resolve_robot(self.host, self.hardware_id)
            except OSError as exc:
                logger.warning("Robot discovery failed: %s", exc)
                host = None
            if host is None:
                self.status("waiting", "waiting for Reachy on Wi-Fi")
                return
            self.host = host
            if self.stop.is_set():
                return
            self.child = subprocess.Popen(
                [sys.executable, str(ROOT / "run-conversation.py"), "--ui"],
                env={**os.environ, "REACHY_HOST": host}, start_new_session=True,
            )
            self.started = time.monotonic()
            self.status("starting", "connecting camera and voice")
            return
        if self.child.poll() is not None:
            self.restart(f"conversation exited with status {self.child.returncode}")
            return
        if time.monotonic() - self.started < 45:
            return
        problem = None
        if not robot_ready(self.host, self.hardware_id):
            problem = "Reachy unavailable"
        elif not backend_ready():
            problem = "Spark models unavailable"
        else:
            problem = session_problem()
        if problem:
            self.failures += 1
            self.status("checking", problem)
            if self.failures >= 3:
                self.restart(problem)
        else:
            self.failures = 0
            self.retry_delay = 5
            self.status("connected", "camera and voice ready")

    def run(self):
        try:
            while not self.stop.is_set():
                self.tick()
                self.stop.wait(5)
        finally:
            if self.child is not None:
                stop_child(self.child)
                self.child = None
            self.status("stopped", "supervisor stopped")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hardware_id = os.environ["REACHY_HARDWARE_ID"]
    if not hardware_id.strip():
        raise SystemExit("REACHY_HARDWARE_ID must identify the intended robot")
    supervisor = Supervisor(os.environ.get("REACHY_HOST", "192.168.1.12"), hardware_id)
    signal.signal(signal.SIGTERM, lambda *_: supervisor.stop.set())
    signal.signal(signal.SIGINT, lambda *_: supervisor.stop.set())
    supervisor.run()
