import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from head_tracking import HeadTracking, bearing_deg, HEAD_HOME_DEG

CONFIG = {
    'hfov_deg': 90.0, 'vfov_deg': 90.0,
    'yaw_min_deg': -60.0, 'yaw_max_deg': 60.0,
    'neck_min_deg': 0.0, 'neck_max_deg': 45.0,
    'head_pitch_min_deg': 0.0, 'head_pitch_max_deg': 45.0,
    'max_slew_dps': 90.0, 'deadband_deg': 1.5,
    'lost_hold_s': 0.3, 'lost_return_s': 0.8, 'return_time_s': 1.5,
    'sign_yaw': 1.0, 'sign_pitch': 1.0, 'pitch_split': 0.5,
}

def error_for(yaw_deg, pitch_deg):
    t = math.tan(math.radians(45.0))
    return math.tan(math.radians(yaw_deg)) / t, math.tan(math.radians(pitch_deg)) / t


class HeadTrackingTest(unittest.TestCase):
    def test_bearing_from_normalized_error(self):
        ex, ey = error_for(10.0, 5.0)
        yaw, pitch = bearing_deg(ex, ey, 90.0, 90.0)
        self.assertAlmostEqual(yaw, 10.0, places=4)
        self.assertAlmostEqual(pitch, 5.0, places=4)

    def test_first_tick_starts_from_measured_and_slews(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        out = t.compute([20.0]*4, measured, error_for(10.0, 5.0), 1.0,
                        enabled=True, suspended_reason=None)
        self.assertAlmostEqual(out[2], 1.8, places=3)   # yaw: 1.8 deg/tick
        self.assertAlmostEqual(out[0], 21.8, places=3)  # neck: half of 5 deg, slewed
        self.assertAlmostEqual(out[1], 21.8, places=3)
        self.assertEqual(out[3], 0.0)

    def test_deadband_holds(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        first = t.compute([20.0]*4, measured, error_for(10.0, 5.0), 1.0,
                          enabled=True, suspended_reason=None)
        out = t.compute([20.0]*4, first, error_for(0.1, 0.0), 1.02,
                        enabled=True, suspended_reason=None)
        self.assertEqual(out, first)

    def test_lost_face_holds_then_returns_home(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        t.compute([20.0]*4, measured, error_for(10.0, 0.0), 1.0,
                  enabled=True, suspended_reason=None)
        held = t.compute([20.0]*4, measured, None, 1.5,
                         enabled=True, suspended_reason=None)
        self.assertEqual(held, t.status()['target'])
        for i in range(200):
            out = t.compute([20.0]*4, measured, None, 1.5 + i * 0.02,
                            enabled=True, suspended_reason=None)
            if out is None:
                break
        self.assertIsNone(out)

    def test_disable_handback_is_slewed_not_a_jump(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        t.compute([20.0]*4, measured, error_for(30.0, 20.0), 1.0,
                  enabled=True, suspended_reason=None)
        out = t.compute([10.0, 12.0, -20.0, 0.0], measured, None, 1.02,
                        enabled=False, suspended_reason='disabled')
        self.assertLess(abs(out[2] - (-20.0)), 60.0)  # ramping, not snapped
        self.assertGreater(out[2], -20.0)

    def test_pitch_can_slew_faster_than_yaw(self):
        cfg = dict(CONFIG, max_slew_dps=45.0, pitch_slew_dps=90.0)
        t = HeadTracking(cfg, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        out = t.compute([20.0]*4, measured, error_for(10.0, 10.0), 1.0,
                        enabled=True, suspended_reason=None)
        self.assertAlmostEqual(out[0], 21.8, places=3)  # 90 deg/s pitch
        self.assertAlmostEqual(out[2], 0.9, places=3)   # 45 deg/s yaw

    def test_suspended_reason_hands_back(self):
        t = HeadTracking(CONFIG, 0.02)
        measured = [20.0, 20.0, 0.0, 0.0]
        t.compute([20.0]*4, measured, error_for(10.0, 0.0), 1.0,
                  enabled=True, suspended_reason=None)
        out = t.compute([20.0]*4, measured, error_for(10.0, 0.0), 1.02,
                        enabled=True, suspended_reason='walking')
        self.assertIsNotNone(out)
        self.assertEqual(t.status()['state'], 'handoff')


if __name__ == '__main__':
    unittest.main()
