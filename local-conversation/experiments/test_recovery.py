"""Behavior checks for robot outages, startup ordering, and recovery."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import supervise_conversation as recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.mocks = {}
        for name, value in {
            "ROOT": Path(self.directory.name), "backend_ready": Mock(return_value=True),
            "robot_ready": Mock(return_value=True), "resolve_robot": Mock(return_value="192.168.1.12"),
            "session_problem": Mock(return_value=None), "stop_child": Mock(),
        }.items():
            self.mocks[name] = value
            self.enterContext(patch.object(recovery, name, value))
        self.child = Mock(pid=123, returncode=1)
        self.child.poll.return_value = None
        self.spawn = self.enterContext(patch.object(recovery.subprocess, "Popen", return_value=self.child))
        self.clock = self.enterContext(patch.object(recovery.time, "monotonic", return_value=100.0))
        self.supervisor = recovery.Supervisor("192.168.1.12", "expected-id")

    def start_healthy(self):
        self.supervisor.tick()
        self.clock.return_value = 150.0
        self.supervisor.tick()

    def test_waits_for_models_and_robot_before_starting(self):
        self.mocks["backend_ready"].return_value = False
        self.supervisor.tick()
        self.spawn.assert_not_called()
        self.mocks["backend_ready"].return_value = True
        self.mocks["resolve_robot"].return_value = None
        self.supervisor.tick()
        self.spawn.assert_not_called()
        self.mocks["resolve_robot"].return_value = "192.168.1.99"
        self.supervisor.tick()
        self.assertEqual(self.spawn.call_args.kwargs["env"]["REACHY_HOST"], "192.168.1.99")

    def test_tolerates_brief_failure(self):
        self.start_healthy()
        self.mocks["robot_ready"].return_value = False
        self.supervisor.tick()
        self.supervisor.tick()
        self.mocks["robot_ready"].return_value = True
        self.supervisor.tick()
        self.mocks["stop_child"].assert_not_called()
        self.assertEqual(self.supervisor.failures, 0)

    def test_power_loss_waits_then_reconnects(self):
        self.start_healthy()
        self.mocks["robot_ready"].return_value = False
        for _ in range(3):
            self.supervisor.tick()
        self.mocks["stop_child"].assert_called_once_with(self.child)
        self.assertIsNone(self.supervisor.child)
        self.clock.return_value = 160
        self.mocks["resolve_robot"].return_value = None
        self.supervisor.tick()
        self.assertEqual(self.spawn.call_count, 1)
        self.mocks["resolve_robot"].return_value = "192.168.1.99"
        self.supervisor.tick()
        self.assertEqual(self.spawn.call_count, 2)

    def test_stalled_camera_rebuilds_session(self):
        self.start_healthy()
        self.mocks["session_problem"].return_value = "camera unavailable"
        for _ in range(3):
            self.supervisor.tick()
        self.mocks["stop_child"].assert_called_once()

    def test_child_crash_retries_after_delay(self):
        self.start_healthy()
        self.child.poll.return_value = 1
        self.supervisor.tick()
        self.supervisor.tick()
        self.assertEqual(self.spawn.call_count, 1)
        self.clock.return_value = 160
        self.supervisor.tick()
        self.assertEqual(self.spawn.call_count, 2)

    def test_shutdown_does_not_respawn(self):
        self.start_healthy()
        self.supervisor.stop.set()
        self.supervisor.run()
        self.mocks["stop_child"].assert_called_once_with(self.child)
        self.assertEqual(self.spawn.call_count, 1)


class DiscoveryTests(unittest.TestCase):
    def test_wrong_hardware_is_not_ready(self):
        with patch.object(recovery, "read_json", return_value={
            "hardware_id": "other-robot", "state": "running", "backend_status": {"ready": True}
        }):
            self.assertFalse(recovery.robot_ready("192.168.1.12", "expected-id"))

    def test_address_change_uses_verified_discovery(self):
        with patch.object(recovery, "robot_ready", side_effect=[False, False, True]), patch.object(
            recovery, "find_robots", return_value=[SimpleNamespace(port=8000, addresses=["old", "new"])]
        ):
            self.assertEqual(recovery.resolve_robot("original", "expected-id"), "new")


if __name__ == "__main__":
    unittest.main()
