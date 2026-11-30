import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'datagen'))
import render  # noqa: E402


class BankLists(unittest.TestCase):
    def test_exclude_and_dark_boost(self):
        skip = sorted(render._name_list('bank_exclude.txt'))[0]           # a real entry, e.g. clap/...
        dark = sorted(n for n in render._name_list('bank_dark_snares.txt') if n.startswith('snare/'))[0]
        with tempfile.TemporaryDirectory() as td:
            for rel in (skip, dark, 'snare/plain snare.wav'):
                p = Path(td) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(p), np.zeros(1000, dtype='float32'), 44100)
            os.environ.pop('DRUMSPLIT_DARK_SNARE_BOOST', None)
            render.load_bank(td)
            names = [f'{d}/{f.name}' for d, f in render.BANK['snare']]
            self.assertNotIn(skip, names)                                    # kick-like 'snare' left out
            self.assertEqual(sorted(names), sorted([dark, 'snare/plain snare.wav']))
            os.environ['DRUMSPLIT_DARK_SNARE_BOOST'] = '3'
            try:
                render.load_bank(td)
            finally:
                os.environ.pop('DRUMSPLIT_DARK_SNARE_BOOST', None)
            names = [f'{d}/{f.name}' for d, f in render.BANK['snare']]
            self.assertEqual(names.count(dark), 3)
            self.assertEqual(names.count('snare/plain snare.wav'), 1)


if __name__ == '__main__':
    unittest.main()
