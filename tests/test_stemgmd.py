"""train/stemgmd.py: which files feed which stem, which performances/kits get fetched, and the folder made."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
import stemgmd  # noqa: E402

KIT = ['kick.wav', 'snare.wav', 'hihat.wav', 'tom_low.wav', 'tom_mid.wav', 'tom_high.wav', 'crash.wav',
       'ride.wav', 'mix.wav']


def listing():
    paths = []
    for perf in ('1_rock_80_beat_4-4', '2_jazz_120_beat_4-4', '3_funk_95_fill_4-4'):
        for k in range(10):
            paths += [f'StemGMD/drummer1/session1/{perf}/kit_{k:02d}/{f}' for f in KIT]
        paths.append(f'StemGMD/drummer1/session1/{perf}/midi/file.mid')
    paths += [f'StemGMD/eval_session/1_rock_100_beat_4-4/kit_00/{f}' for f in KIT]
    return paths


class StemGMD(unittest.TestCase):
    def test_roles(self):
        got = {f: stemgmd.stem_role(f) for f in KIT}
        self.assertEqual(got['kick.wav'], 'kick')
        self.assertEqual(got['hihat.wav'], 'hh')
        self.assertEqual({got[f] for f in ('tom_low.wav', 'tom_mid.wav', 'tom_high.wav')}, {'toms'})
        self.assertEqual({got['crash.wav'], got['ride.wav']}, {'cymbals'})
        self.assertIsNone(got['mix.wav'])
        self.assertEqual(stemgmd.style_of('1_rock_80_beat_4-4'), 'rock')

    def test_plan_picks_styles_and_kits_skips_eval(self):
        todo = stemgmd.plan(listing(), styles=('rock', 'funk'), kits=3)
        self.assertEqual(len(todo), 6)                                   # 2 performances x 3 kits
        self.assertTrue(all('jazz' not in n and 'eval' not in n for n, _ in todo))
        self.assertEqual(todo, stemgmd.plan(listing(), styles=('rock', 'funk'), kits=3))   # same every run
        name, files = todo[0]
        self.assertEqual(len(files['toms']), 3)
        self.assertEqual(len(files['cymbals']), 2)
        _, size = stemgmd.plan(listing(), styles=('rock',), kits=1, sizes={p: 10 for p in listing()})
        self.assertEqual(size, 80)                                       # 8 stems (no mix) x 10 bytes

    def test_convert_writes_training_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            files = {}
            for i, (role, name) in enumerate([('kick', 'kick'), ('snare', 'snare'), ('hh', 'hihat'),
                                              ('toms', 'tom_low'), ('toms', 'tom_high'), ('cymbals', 'ride')]):
                p = t / f'{name}.wav'
                x = np.zeros((44100 * 6, 2), np.float32)
                x[44100 * i:44100 * i + 100] = 0.5
                sf.write(str(p), x, 44100)
                files.setdefault(role, []).append(str(p))
            secs = stemgmd.convert(files, t / 'out')
            self.assertAlmostEqual(secs, 6, places=2)
            for k in ('kick', 'snare', 'hh', 'toms', 'cymbals', 'other_drums', 'perc_only'):
                self.assertTrue((t / 'out' / f'{k}.flac').exists(), k)
            toms, _ = sf.read(str(t / 'out' / 'toms.flac'))
            self.assertGreater(np.abs(toms[44100 * 3:44100 * 3 + 100]).max(), 0.1)   # both toms summed
            self.assertGreater(np.abs(toms[44100 * 4:44100 * 4 + 100]).max(), 0.1)
            od, _ = sf.read(str(t / 'out' / 'other_drums.flac'))
            self.assertGreater(np.abs(od[44100 * 5:44100 * 5 + 100]).max(), 0.1)     # cymbals in other_drums


if __name__ == '__main__':
    unittest.main()
