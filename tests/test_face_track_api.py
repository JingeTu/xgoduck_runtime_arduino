from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from face_track_api import set_face_tracking


class FaceTrackApiTest(unittest.TestCase):
    def test_valid_body_calls_access(self):
        access = Mock()
        access.set_face_tracking.return_value = {'enabled': True}
        self.assertEqual(set_face_tracking(access, {'enabled': True}), {'enabled': True})
        access.set_face_tracking.assert_called_once_with(True)

    def test_invalid_body_is_rejected(self):
        for body in ({}, {'enabled': 1}, {'enabled': 'yes'}, None):
            with self.subTest(body=body), self.assertRaises(ValueError):
                set_face_tracking(Mock(), body)


if __name__ == '__main__':
    unittest.main()
