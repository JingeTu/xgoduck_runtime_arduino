import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
import face_track_config as cfg


class FaceTrackConfigTest(unittest.TestCase):
    def test_missing_file_returns_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(cfg.load_face_track_config(Path(d) / 'missing.json'), cfg.DEFAULT_CONFIG)

    def test_partial_file_merges_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'face-track.json'
            path.write_text(json.dumps({'detect_size': 320, 'sign_yaw': -1}))
            out = cfg.load_face_track_config(path)
            self.assertEqual(out['detect_size'], 320)
            self.assertEqual(out['sign_yaw'], -1)
            self.assertEqual(out['score_threshold'], cfg.DEFAULT_CONFIG['score_threshold'])

    def test_invalid_file_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'face-track.json'
            path.write_text('{bad')
            self.assertEqual(cfg.load_face_track_config_or_defaults(path), cfg.DEFAULT_CONFIG)

    def test_rejects_invalid_values(self):
        for raw in ({'detect_size': 0}, {'score_threshold': 1.1},
                    {'yaw_min_deg': 20, 'yaw_max_deg': -20},
                    {'pitch_split': 1.5}, {'sign_pitch': 0},
                    {'max_slew_dps': float('nan')}, {'score_threshold': True}):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                cfg.validate_face_track_config(raw)


if __name__ == '__main__':
    unittest.main()
