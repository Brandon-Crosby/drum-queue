import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'eval'))
import launch_bar  # noqa: E402


def beat(name, kick, snare, right=9, total=10):
    return {'beat': name, 'sdr': {'kick': 1, 'snare': 1},
            'leakage': {'kick': {'kick': kick}, 'snare': {'snare': snare}},
            'hits': {'kick': {'right': right, 'both': 0, 'total': total, 'stacked_skipped': 0},
                     'snare': {'right': right, 'both': 0, 'total': total, 'stacked_skipped': 0}}}


class LaunchBar(unittest.TestCase):
    def test_pass_and_fail(self):
        rows = {r['piece']: r for r in launch_bar.check([beat('a', 99, 95), beat('b', 97, 60), beat('c', 98, 92)])}
        self.assertTrue(rows['kick']['passed'])
        self.assertFalse(rows['snare']['passed'])          # median 92 is fine, but beat b is under 75
        self.assertEqual(rows['snare']['worst_beat'], 'b')
        self.assertNotIn('hh', rows)                        # no hats in these beats: not judged

    def test_hits(self):
        rows = {r['piece']: r for r in launch_bar.check([beat('a', 99, 99, right=5)])}
        self.assertFalse(rows['kick']['passed'])            # 50% of hits in the right stem
        self.assertIn('hits', rows['kick']['misses'][0])


if __name__ == '__main__':
    unittest.main()
