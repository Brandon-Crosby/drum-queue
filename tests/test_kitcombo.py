import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import kitcombo  # noqa: E402


def stems(names, val, n=8):
    return {k: np.full((2, n), val, dtype=np.float32) for k in names}


class KitCombo(unittest.TestCase):
    def test_best_of_both(self):
        a = stems(['kick', 'snare', 'toms', 'hh', 'cymbals'], 1.0)                   # test-app
        b = stems(['kick', 'snare', 'toms', 'hh', 'cymbals', 'perc', 'other'], 2.0)  # satyr-5
        res = kitcombo.combine(a, b, kitcombo.parse_take('kick=b,perc=b'))
        self.assertEqual(res['kick'][0, 0], 2.0)        # from b
        self.assertEqual(res['snare'][0, 0], 1.0)       # from a
        self.assertEqual(res['perc'][0, 0], 2.0)        # only b has it
        self.assertEqual(res['other'][0, 0], 2.0)
        site = kitcombo.fold_perc(res)
        self.assertEqual(sorted(site), ['hh', 'kick', 'other', 'perc', 'snare'])
        self.assertEqual(site['perc'][0, 0], 4.0)       # perc b (2) + toms a (1) + cymbals a (1)

    def test_bad_take(self):
        with self.assertRaises(ValueError):
            kitcombo.parse_take('kick=c')
        with self.assertRaises(ValueError):
            kitcombo.combine(stems(['kick'], 1), stems(['kick'], 2), {'perc': 'b'})

    def test_helyx_unchanged(self):
        h = stems(['kick', 'snare', 'perc', 'hh', 'other'], 3.0)    # Helyx: nothing to fold
        out = kitcombo.fold_perc(h)
        self.assertEqual(sorted(out), sorted(h))
        self.assertEqual(out['perc'][0, 0], 3.0)


if __name__ == '__main__':
    unittest.main()
