"""A song with two grooves gets a loop of each; a shaker's one-shot is a real hit, not an average."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'kitmatch')]
import clean  # noqa: E402
import groove  # noqa: E402

BPM = 115
STEP = 60 / BPM / 4
ROLL = [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15]     # 4th quarter's shaker from 0:16
TWO = [2, 3, 6, 7, 10, 11, 14, 15]                  # ... and its 2-hits-a-beat groove after that


def part(bars):
    t = [(b * 16 + i) * STEP for b, pat in bars for i in pat]
    return [dict(label='Hat 1', times=np.array(t), velocities=np.full(len(t), 100))]


class Grooves(unittest.TestCase):
    def test_two_grooves_two_loops(self):
        bars = [(b, ROLL if 8 <= b < 16 else TWO if (20 <= b < 24 or b >= 32) else []) for b in range(40)]
        got = groove.loops(part(bars), BPM, 4)
        self.assertEqual(len(got), 2)
        firsts = sorted(f for f, _ in got)
        self.assertTrue(any(f in (9, 13) for f in firsts), got)        # the roll
        self.assertTrue(any(f in (21, 33, 37) for f in firsts), got)   # the 2-hit groove

    def test_one_groove_one_loop(self):
        got = groove.loops(part([(b, TWO) for b in range(32)]), BPM, 4)
        self.assertEqual(len(got), 1)

    def test_a_fill_is_not_a_groove(self):
        bars = [(b, TWO) for b in range(32)]
        bars[15] = (15, list(range(16)))                 # one busy bar: a fill, it doesn't repeat
        self.assertEqual(len(groove.loops(part(bars), BPM, 4)), 1)


class NoisyHats(unittest.TestCase):
    SR = clean.SR

    def track(self, same_sample):
        rng = np.random.default_rng(1)
        n, hop = int(0.06 * self.SR), int(STEP * self.SR)
        on = np.arange(40) * hop + 100
        x = np.zeros(on[-1] + hop, np.float32)
        hat = rng.standard_normal(n) * np.exp(-np.arange(n) / 600)
        for o in on:
            h = hat if same_sample else rng.standard_normal(n) * np.exp(-np.arange(n) / 600)
            x[o:o + n] += h
        return x, on, n

    def test_shaker_is_noisy_sampled_hat_is_not(self):
        x, on, n = self.track(same_sample=False)
        self.assertLess(clean.averaged_keeps(x, on, n), clean.NOISY_HAT)
        x, on, n = self.track(same_sample=True)
        self.assertGreater(clean.averaged_keeps(x, on, n), 0.9)


if __name__ == '__main__':
    unittest.main()
