"""A stand may run with a bounded servo dropout, but not with a dead bus/IMU."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from motion_access import MotionAccess
from motion_feedback import LEG_IDS, SERVO_IDS, feedback_ready


class _Self:
    MAX_DEGRADED_MISSING_SERVOS = MotionAccess.MAX_DEGRADED_MISSING_SERVOS
    MIN_DEGRADED_LEG_SERVOS = MotionAccess.MIN_DEGRADED_LEG_SERVOS
    _CRITICAL_BY_LEG = MotionAccess._CRITICAL_BY_LEG


class DegradedStandTest(unittest.TestCase):
    def status(self, missing=(), *, imu=True, command_age_us=5000,
               watchdog=False, bridge=None, feedback_age_ms=5.0):
        missing = set(missing)
        present = [i for i in SERVO_IDS if i not in missing]
        return dict(
            imu_ok=imu,
            feedback_age_ms=feedback_age_ms,
            motion_servo_ids=present,
            servo_ids=present,
            missing_joint_ids=sorted(missing),
            mcu_command_age_us=command_age_us,
            mcu_watchdog=watchdog,
            bridge_recovery=bridge,
        )

    def ok(self, status):
        return MotionAccess._degraded_stand_ok(_Self(), status)

    def test_healthy_robot_is_allowed(self):
        self.assertTrue(self.ok(self.status()))

    def test_observed_failures_are_allowed(self):
        # 12 chronic; 20/21 grouped; 30/32 head; and the real four-servo set.
        for missing in ((12,), (12, 20), (12, 30, 32),
                        (20, 21, 30), (20, 21, 30, 32)):
            with self.subTest(missing=missing):
                self.assertTrue(self.ok(self.status(missing)))

    def test_both_legs_critical_or_over_cap_is_blocked(self):
        for missing in ((12, 20, 21, 30),    # 12+21: both legs critical
                        (10, 11, 12, 13),    # left leg only, 3 critical
                        (10, 11, 12, 30)):   # left leg 2 critical
            with self.subTest(missing=missing):
                self.assertFalse(self.ok(self.status(missing)))
        # Five missing exceeds the cap even with a benign per-leg split.
        self.assertFalse(self.ok(self.status((10, 20, 30, 32, 33))))

    def test_per_leg_critical_budget(self):
        # hip_yaw + one critical on the same leg is fine; two critical is not.
        self.assertTrue(self.ok(self.status((10, 11, 30))))
        self.assertFalse(self.ok(self.status((10, 11, 12))))
        # The observed right-leg pair is hip_yaw + hip_roll (one critical).
        self.assertTrue(self.ok(self.status((20, 21, 30, 32))))

    def test_imu_and_command_link_still_veto(self):
        self.assertFalse(self.ok(self.status(imu=False)))
        self.assertFalse(self.ok(self.status(watchdog=True)))
        self.assertFalse(self.ok(self.status(command_age_us=200_000)))
        self.assertFalse(self.ok(self.status(bridge='feedback')))
        self.assertFalse(self.ok(self.status(command_age_us=float('nan'))))
        self.assertFalse(self.ok(self.status(feedback_age_ms=200.0)))

    def test_stand_scope_empty_scope_ignores_missing_servos(self):
        # This is what _begin_action now uses for a degraded stand: an empty
        # required-joint scope plus the explicit bounded-dropout check.
        status = self.status((12, 30, 32))
        self.assertTrue(feedback_ready(status, ()))
        self.assertTrue(self.ok(status))
        # The old strict gate still fails, proving the behaviour changed.
        self.assertFalse(feedback_ready(status, LEG_IDS))


if __name__ == '__main__':
    unittest.main()
