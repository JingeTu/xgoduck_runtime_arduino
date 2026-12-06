import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from head_tracking import HeadTracking
import controller as controller_module
import wire

spec = importlib.util.spec_from_file_location('web_fixture', ROOT / 'tools/test-web-control.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class FaceTrackingControllerTest(unittest.TestCase):
    def setUp(self):
        setup = fixture.WebControlTest()
        setup.setUp()
        self.c = setup.c
        self.c.mode = 'policy'
        self.c.model_message = 'test'
        self.c.twist = [0, 0, 0]
        self.c.recovery.phase = 'walk'
        self.c.feedback.mask = wire.ALL_MASK
        self.c.face_tracker = SimpleNamespace(
            enabled=True, bearing=lambda now=None: (0.1, 0.05),
            status=lambda: {'worker_alive': True, 'last_error': ''})
        self.c.head_tracking = HeadTracking({'hfov_deg': 90, 'vfov_deg': 90, 'yaw_min_deg': -60,
            'yaw_max_deg': 60, 'neck_min_deg': 0, 'neck_max_deg': 45,
            'head_pitch_min_deg': 0, 'head_pitch_max_deg': 45, 'max_slew_dps': 90,
            'deadband_deg': 1.5, 'lost_hold_s': .3, 'lost_return_s': .8,
            'return_time_s': 1.5, 'sign_yaw': 1, 'sign_pitch': 1, 'pitch_split': .5}, 0.02)

    def test_suspend_reason_walking(self):
        self.c.twist = [0.1, 0, 0]
        reason = self.c._face_tracking_suspend_reason(
            self.c.feedback, wire.ALL_MASK, 10.0, 'policy', 'walk',
            False, False, False, False, False)
        self.assertEqual(reason, 'walking')

    def test_apply_tracking_changes_only_head(self):
        target = [0.0] * 15
        self.c.feedback.angles = [0.0] * 15
        self.c.feedback.angles[10:14] = [20.0, 20.0, 0.0, 0.0]
        self.c._apply_face_tracking(target, self.c.feedback, 10.0, True, None)
        self.assertEqual(target[:10], [0.0] * 10)
        self.assertEqual(target[14], 0.0)
        self.assertNotEqual(target[10:14], [20.0, 20.0, 0.0, 0.0])

    def test_helpers_work_without_attached_tracker(self):
        import threading
        import time
        c = controller_module.Controller.__new__(controller_module.Controller)
        c.lock = threading.RLock()
        c.mode = 'policy'
        c.twist = [0, 0, 0]
        c.rx_time = time.monotonic()
        c.battery_phase = 'normal'
        fb = SimpleNamespace(imu_ok=True, angles=[0.0] * 15)
        reason = c._face_tracking_suspend_reason(
            fb, wire.ALL_MASK, time.monotonic(), 'policy', 'walk',
            False, False, False, False, False)
        self.assertEqual(reason, 'disabled')
        target = [0.0] * 15
        c._apply_face_tracking(target, fb, time.monotonic(), False, 'disabled')
        self.assertEqual(target, [0.0] * 15)

    def test_step_applies_tracking_with_fake_tracker(self):
        from rl_core import DEFAULT_DEG
        c = controller_module.Controller(Mock())
        c.mode = 'policy'
        c.twist = [0, 0, 0]
        c.face_tracker = SimpleNamespace(
            enabled=True, bearing=lambda now=None: (0.1, 0.05),
            status=lambda: {'worker_alive': True, 'last_error': ''})
        c.head_tracking = self.c.head_tracking
        seq = 1
        raw = wire.STATE.pack(b'DQS1', 1, 3, wire.ALL_MASK, seq, seq * 10000, seq * 10000,
                              c.seq, 0, 10000, 500, 0, 0, 0, 0, 0, -16384, 0, 0, 0,
                              *DEFAULT_DEG, *([0.] * 15), *DEFAULT_DEG)
        c.receive(raw)
        c.recovery.phase = 'walk'
        c.step()
        self.assertTrue(c.head_tracking.status()['override'])
        self.assertNotEqual(c.last_action[10:14], list(DEFAULT_DEG[10:14]))

    def test_status_includes_face_tracking(self):
        c = controller_module.Controller(Mock())
        c.face_tracker = SimpleNamespace(status=lambda: {'enabled': True, 'face_found': True})
        c.head_tracking = self.c.head_tracking
        status = c.status()
        self.assertTrue(status['face_tracking']['enabled'])


if __name__ == '__main__':
    unittest.main()
