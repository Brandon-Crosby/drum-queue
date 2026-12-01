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
        res = [beat('a', 99, 95), beat('b', 97, 60), beat('c', 98, 92)]
        rows = {r['piece']: r for r in launch_bar.check(res) + launch_bar.check(res, info=True)}
        self.assertTrue(rows['kick']['passed'])
        self.assertFalse(rows['snare']['passed'])          # median 92 is fine, but beat b is under 75
        self.assertEqual(rows['snare']['worst_beat'], 'b')
        self.assertNotIn('hh', rows)                        # no hats in these beats: not judged

    def test_hits(self):
        rows = {r['piece']: r for r in launch_bar.check([beat('a', 99, 99, right=5)])}
        self.assertFalse(rows['kick']['passed'])            # 50% of hits in the right stem
        self.assertIn('hits', rows['kick']['misses'][0])

    def test_snare_judged_as_kit_pool(self):
        # The snare stem is 70% snare + 25% claps/rims (other drums) and some snare went to perc: the kit's
        # Snare-Perc pool is 95% right, so the bar passes; the snare stem alone is shown outside the bar.
        def b(name):
            r = beat(name, 99, 70)
            r['leakage']['snare'].update({'other_drums': 25, 'kick': 2, 'artifacts': 3, '_level_db': -10})
            r['leakage']['toms'] = {'snare': 60, 'other_drums': 35, 'hh': 1, 'artifacts': 4, '_level_db': -16}
            r['routing'] = {'snare': {'alone': {'snare': 0.8, 'toms': 0.15, 'kick': 0.05}, 'hits': {'alone': 20}}}
            return r
        res = [b('a'), b('b'), b('c')]
        rows = {r['piece']: r for r in launch_bar.check(res)}
        self.assertNotIn('snare', rows)
        self.assertTrue(rows['sp']['passed'], rows['sp'])
        self.assertAlmostEqual(rows['sp']['hits'], 95.0)
        info = {r['piece']: r for r in launch_bar.check(res, info=True)}
        self.assertEqual(info['snare']['clean_median'], 70)
        self.assertIn('stem download', launch_bar.report(res))

    def test_beat_without_snare_left_out(self):
        r = beat('no snare', 99, 3, right=0, total=0)
        rows = {x['piece']: x for x in launch_bar.check([beat('a', 99, 95), r], info=True)}
        self.assertEqual(rows['snare']['worst_beat'], 'a')


if __name__ == '__main__':
    unittest.main()
