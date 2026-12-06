import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from face_track_worker import (CameraUnavailable, FaceDetector, MediaFrameSource,
                               run_worker, select_face, error_from_box, scale_face_rows)


class FakeSource:
    def __init__(self, jpeg=b'jpeg'):
        self.jpeg = jpeg
    def read_jpeg(self):
        return self.jpeg


class FakeDetector:
    def __init__(self, faces):
        self.faces = faces
    def detect(self, jpeg):
        return self.faces


class WorkerTest(unittest.TestCase):
    def test_error_from_box_normalizes_centre(self):
        self.assertEqual(error_from_box([10, 20, 100, 80], 640, 480),
                         ((10 + 50 - 320) / 320, (20 + 40 - 240) / 240))

    def test_select_face_prefers_largest(self):
        faces = [[0, 0, 20, 20, .9], [100, 100, 100, 80, .8]]
        self.assertEqual(select_face(faces)[2:4], [100, 80])

    def test_select_face_ignores_small(self):
        self.assertIsNone(select_face([[0, 0, 10, 10, .9]], min_face_px=24))

    def test_run_worker_emits_one_json_line(self):
        out = io.StringIO()
        run_worker(FakeSource(), FakeDetector([[10, 20, 100, 80, .9]]), out, max_frames=1)
        row = json.loads(out.getvalue())
        self.assertTrue(row['found'])
        self.assertEqual(row['box'], [10, 20, 100, 80])
        self.assertAlmostEqual(row['error_x'], (10 + 50 - 320) / 320)

    def test_camera_unavailable_is_fatal(self):
        class DeadSource:
            def read_jpeg(self):
                raise CameraUnavailable('camera stopped')
        out = io.StringIO()
        with self.assertRaises(CameraUnavailable):
            run_worker(DeadSource(), FakeDetector([]), out, max_frames=1, max_failures=1)

    def test_transient_camera_failure_retries(self):
        class FlakySource:
            def __init__(self):
                self.calls = 0
            def read_jpeg(self):
                self.calls += 1
                if self.calls < 3:
                    raise CameraUnavailable('temporary')
                return b'jpeg'
        out = io.StringIO()
        run_worker(FlakySource(), FakeDetector([[10, 20, 100, 80, .9]]), out,
                   max_frames=1, max_failures=5, retry_delay=0)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(rows[-1]['found'], True)

    def test_scale_face_rows_maps_detector_to_frame(self):
        rows = [[128, 128, 64, 48] + [0.0] * 10 + [0.9]]
        scaled = scale_face_rows(rows, 256)
        self.assertEqual(scaled[0][:4], [320.0, 240.0, 160.0, 90.0])
        self.assertEqual(scaled[0][-1], 0.9)

    def test_run_worker_uses_last_column_as_score_and_frame_error(self):
        out = io.StringIO()
        row = [270, 200, 100, 80] + [0.0] * 10 + [0.9]
        run_worker(FakeSource(), FakeDetector([row]), out, max_frames=1)
        parsed = json.loads(out.getvalue())
        self.assertEqual(parsed['score'], 0.9)
        self.assertAlmostEqual(parsed['error_x'], 0.0)
        self.assertAlmostEqual(parsed['error_y'], 0.0)

    def test_source_restarts_camera_once_on_503(self):
        frame_503 = Mock(status_code=503)
        status_ok = Mock(status_code=200)
        status_ok.json.return_value = {'camera': {'running': False}}
        frame_ok = Mock(status_code=200, content=b'jpeg')
        session = Mock()
        session.get.side_effect = [frame_503, status_ok, frame_ok]
        session.post.return_value = Mock(status_code=200, content=b'{}')
        source = MediaFrameSource('http://127.0.0.1:9528', session=session)
        self.assertEqual(source.read_jpeg(), b'jpeg')
        self.assertEqual(session.post.call_count, 1)


MODEL = ROOT / 'python/models/face_detection_yunet_2023mar.onnx'


class ModelAssetTest(unittest.TestCase):
    def test_model_hash(self):
        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                         '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4')

    def test_requirement_pins_headless_opencv(self):
        text = (ROOT / 'python/requirements.txt').read_text()
        self.assertIn('opencv-python-headless==4.13.0.92', text)

    def test_detector_loads_and_runs_on_blank_frame(self):
        try:
            import cv2
        except ImportError:
            self.skipTest('cv2 not installed in this test environment')
        if not hasattr(cv2, 'FaceDetectorYN'):
            self.skipTest('cv2 has no dnn/FaceDetectorYN in this test environment')
        det = FaceDetector(MODEL, 256, 0.6, 0.3)
        ok, buf = cv2.imencode('.jpg', np.zeros((480, 640, 3), np.uint8))
        self.assertTrue(ok)
        self.assertEqual(det.detect(buf.tobytes()), [])


if __name__ == '__main__':
    unittest.main()
