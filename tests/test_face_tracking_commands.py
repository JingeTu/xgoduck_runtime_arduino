import importlib.util
from pathlib import Path
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
import wire

spec = importlib.util.spec_from_file_location('web_fixture', ROOT / 'tools/test-web-control.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class FaceTrackingCommandsTest(unittest.TestCase):
    def setUp(self):
        setup = fixture.WebControlTest()
        setup.setUp()
        self.c = setup.c
        self.c.face_tracker = SimpleNamespace(enabled=True)
        self.c.mode = 'policy'
        self.c.twist = [0, 0, 0]
        self.c.feedback.mask = wire.ALL_MASK

    def test_head_command_rejected_while_tracking(self):
        with self.assertRaises(ValueError) as ctx:
            self.c.command(head=[0, 0, 0, 0])
        self.assertIn('face tracking owns the head', str(ctx.exception))

    def test_head_command_allowed_when_tracking_disabled(self):
        self.c.face_tracker.enabled = False
        self.assertEqual(self.c.command(head=[0, 0, 0, 0]), {'ok': True})

    def test_enable_requires_stationary_policy(self):
        from motion_access import MotionAccess
        tracker = Mock()
        tracker.status.return_value = {'enabled': True}
        access = MotionAccess(self.c, clock=lambda: 10.0)
        access.face_tracker = tracker
        self.c.status = Mock(return_value={'mode': 'policy', 'full_robot_ready': True,
                                           'fault_hold': False, 'bridge_recovery': None,
                                           'feedback_age_ms': 1})
        self.c.twist = [0.1, 0, 0]
        with self.assertRaises(ValueError):
            access.set_face_tracking(True)
        self.c.twist = [0, 0, 0]
        self.assertEqual(access.set_face_tracking(True), {'enabled': True})
        tracker.enable.assert_called_once()

    def test_disable_does_not_hold_controller_lock(self):
        from motion_access import MotionAccess
        tracker = Mock()
        tracker.status.return_value = {'enabled': False}
        tracker.disable.side_effect = lambda: time.sleep(0.2)
        access = MotionAccess(self.c, clock=lambda: 10.0)
        access.face_tracker = tracker
        worker = threading.Thread(target=lambda: access.set_face_tracking(False))
        worker.start()
        try:
            time.sleep(0.05)
            acquired = self.c.lock.acquire(timeout=0.05)
            try:
                self.assertTrue(acquired)
            finally:
                if acquired:
                    self.c.lock.release()
        finally:
            worker.join(1)


if __name__ == '__main__':
    unittest.main()
