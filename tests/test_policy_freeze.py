from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
import policy


class PolicyFreezeTest(unittest.TestCase):
    def make_policy(self):
        p = policy.Policy()
        p.session = Mock()
        p.session.run.return_value = [np.ones((1, 14), dtype=np.float32)]
        p.in_name, p._outputs = 'obs', ['act']
        p._feed = {'obs': p._obs.reshape(1, policy.OBS_DIM)}
        p.prev_action = np.ones(14, dtype=np.float32)
        return p

    def test_freeze_head_zeroes_head_state(self):
        p = self.make_policy()
        out = p.infer([0,0,-1], [0,0,0], [0]*14, [0]*14,
                      np.zeros(3), np.zeros(4), freeze_head=True)
        np.testing.assert_array_equal(out[5:9], np.zeros(4))
        np.testing.assert_array_equal(p.prev_action[5:9], np.zeros(4))

    def test_default_keeps_head_action(self):
        p = self.make_policy()
        out = p.infer([0,0,-1], [0,0,0], [0]*14, [0]*14,
                      np.zeros(3), np.zeros(4))
        self.assertTrue(np.all(out[5:9] > 0))


if __name__ == '__main__':
    unittest.main()
