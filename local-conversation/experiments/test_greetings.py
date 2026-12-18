"""Arrival/approach behavior without camera hardware or identity data."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from greeting_policy import GreetingConfig, GreetingPolicy


def face(height=0.14, center=0.5):
    return center - height / 3, 0.4 - height / 2, height * 2 / 3, height


class GreetingTests(unittest.TestCase):
    def setUp(self):
        self.policy = GreetingPolicy(GreetingConfig(), started=0)

    def stable(self, boxes, start):
        event = None
        for i in range(4):
            event = self.policy.update(boxes, start + i * 0.5)
        return event

    def test_arrival_requires_stable_detection(self):
        self.assertIsNone(self.policy.update([face()], 40))
        self.assertIsNone(self.policy.update([face()], 40.5))
        self.assertIsNone(self.policy.update([face()], 41))
        self.assertEqual(self.policy.update([face()], 41.5).reason, "arrival")

    def test_startup_occupant_not_greeted_twice(self):
        for i in range(100):
            self.assertIsNone(self.policy.update([face()], i * 0.5))

    def test_stationary_person_is_not_repeatedly_greeted(self):
        self.assertIsNotNone(self.stable([face()], 40))
        self.policy.sent(42)
        for i in range(43, 160):
            self.assertIsNone(self.policy.update([face()], i))

    def test_brief_look_away_does_not_create_new_arrival(self):
        self.stable([face()], 40)
        self.policy.sent(42)
        self.policy.update([], 43)
        self.assertIsNone(self.stable([face()], 47))

    def test_return_after_absence_can_greet_again(self):
        self.stable([face()], 40)
        self.policy.sent(42)
        self.policy.update([], 55)
        self.assertEqual(self.stable([face()], 105).reason, "arrival")

    def test_second_person_can_arrive_while_first_stays(self):
        for t in range(40):
            self.policy.update([face(center=0.2)], t)
        event = self.stable([face(center=0.2), face(center=0.8)], 40)
        self.assertEqual(event.reason, "arrival")

    def test_approach_after_distant_presence(self):
        for t in range(40):
            self.policy.update([face(0.07)], t)
        self.policy.update([face(0.10)], 40)
        self.policy.update([face(0.14)], 40.5)
        self.policy.update([face(0.20)], 41)
        self.assertIsNone(self.policy.update([face(0.21)], 41.5))
        self.assertEqual(self.policy.update([face(0.21)], 42).reason, "approach")

    def test_cooldown_suppresses_another_person(self):
        self.stable([face(center=0.2)], 40)
        self.policy.sent(42)
        self.assertIsNone(self.stable([face(center=0.2), face(center=0.8)], 50))

    def test_pending_greeting_expires_if_busy(self):
        self.stable([face()], 40)
        for t in range(42, 60):
            self.policy.update([face()], t)
        self.assertIsNone(self.policy.pending)

    def test_departed_person_is_not_greeted(self):
        self.stable([face()], 40)
        self.assertIsNone(self.policy.update([], 44))

    def test_single_frame_false_detection_does_not_greet(self):
        self.policy.update([face()], 40)
        self.assertIsNone(self.policy.update([], 41))
        self.assertIsNone(self.policy.update([face()], 44))

    def test_tiny_distant_face_does_not_trigger_arrival(self):
        self.assertIsNone(self.stable([face(0.03)], 40))

    def test_invalid_configuration_rejected(self):
        for values in ({"cooldown_seconds": 0}, {"confidence": 2},
                       {"minimum_face_height": 0.5}, {"enabled": "true"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                GreetingConfig(**values)


if __name__ == "__main__":
    unittest.main()
