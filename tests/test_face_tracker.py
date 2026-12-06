import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from face_tracker import FaceTracker
from face_track_config import DEFAULT_CONFIG


class FaceTrackerTest(unittest.TestCase):
    def test_line_updates_status_and_bearing(self):
        t = FaceTracker(DEFAULT_CONFIG)
        t._handle_line(json.dumps({'found': True, 'box': [10, 20, 100, 80],
                                   'score': 0.9, 'error_x': 0.1, 'error_y': -0.2,
                                   'fps': 15.0, 'detect_ms': 40.0}))
        self.assertTrue(t.status()['face_found'])
        self.assertEqual(t.bearing(now=time.monotonic()), (0.1, -0.2))

    def test_stale_bearing_is_none(self):
        t = FaceTracker(DEFAULT_CONFIG)
        t._handle_line(json.dumps({'found': True, 'box': [0, 0, 10, 10],
                                   'score': .9, 'error_x': .1, 'error_y': .2,
                                   'fps': 15, 'detect_ms': 40}))
        self.assertIsNone(t.bearing(now=time.monotonic() + 1.0))

    def test_error_line_is_reported(self):
        t = FaceTracker(DEFAULT_CONFIG)
        t._handle_line(json.dumps({'found': False, 'error': 'camera stopped'}))
        self.assertEqual(t.status()['last_error'], 'camera stopped')

    def test_worker_exit_disables_tracker(self):
        cmd = [sys.executable, '-u', '-c',
               "import json; print(json.dumps({'found':True,'box':[0,0,20,20],"
               "'score':.9,'error_x':.0,'error_y':.0,'fps':15,'detect_ms':1}),flush=True);"
               "raise SystemExit(1)"]
        t = FaceTracker(DEFAULT_CONFIG, worker_cmd=cmd)
        t.enable()
        try:
            for _ in range(100):
                if not t.enabled and t.status()['last_error']:
                    break
                time.sleep(.02)
            self.assertFalse(t.enabled)
            self.assertTrue(t.status()['last_error'])
        finally:
            t.disable()

    def test_enable_disable_with_a_fake_worker(self):
        cmd = [sys.executable, '-u', '-c',
               "import json,time; print(json.dumps({'found':True,'box':[0,0,20,20],"
               "'score':.9,'error_x':.0,'error_y':.0,'fps':15,'detect_ms':1}),flush=True);"
               "time.sleep(5)"]
        t = FaceTracker(DEFAULT_CONFIG, worker_cmd=cmd)
        t.enable()
        try:
            for _ in range(100):
                if t.status()['face_found']:
                    break
                time.sleep(.02)
            self.assertTrue(t.status()['face_found'])
        finally:
            t.disable()
        self.assertFalse(t.enabled)


if __name__ == '__main__':
    unittest.main()
