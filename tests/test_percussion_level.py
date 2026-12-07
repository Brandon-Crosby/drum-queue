"""Level-guard and real WAV-export checks; no model or cloud calls."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import soundfile as sf

import engine
import kitcombo


class PercussionLevelTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(8192)/44100
        self.mixture = np.stack([.2*np.sin(2*np.pi*120*t), .1*np.sin(2*np.pi*180*t)]).astype(np.float32)

    def test_ordinary_output_is_identical_and_other_stems_are_untouched(self):
        res = {'perc': self.mixture*.5, 'kick': self.mixture*.2}
        bounded = kitcombo.bound_percussion_level(res, self.mixture)
        self.assertIs(bounded, res)
        self.assertIs(bounded['kick'], res['kick'])

    def test_one_gain_preserves_waveform_and_does_not_mutate_inputs(self):
        res = {'perc': self.mixture*2, 'kick': self.mixture*.2}
        original = res['perc'].copy()
        bounded = kitcombo.bound_percussion_level(res, self.mixture)
        np.testing.assert_array_equal(bounded['perc'], self.mixture)
        np.testing.assert_array_equal(res['perc'], original)
        self.assertIs(bounded['kick'], res['kick'])

    def test_silent_input_and_absent_percussion_are_unchanged(self):
        res = {'perc': self.mixture}
        self.assertIs(kitcombo.bound_percussion_level(res, self.mixture*0), res)
        kick_only = {'kick': self.mixture}
        self.assertIs(kitcombo.bound_percussion_level(kick_only, self.mixture), kick_only)

    def test_bad_geometry_or_nonfinite_audio_fails_explicitly(self):
        for mixture in (self.mixture[:, :-1], self.mixture*np.nan):
            with self.assertRaises(ValueError):
                kitcombo.bound_percussion_level({'perc': self.mixture}, mixture)

    def test_actual_wav_export_is_identical_when_guard_is_inactive(self):
        res = {'perc': self.mixture*.25, 'kick': self.mixture*.5,
               'snare': self.mixture*.1, 'hh': self.mixture*.1}
        with tempfile.TemporaryDirectory() as directory:
            base, candidate = Path(directory)/'base', Path(directory)/'candidate'
            base.mkdir()
            candidate.mkdir()
            a = engine.write_kit_stems(res, 44100, base)
            b = engine.write_kit_stems(res, 44100, candidate, mixture=self.mixture)
            self.assertEqual(set(a), set(b))
            for role in a:
                self.assertEqual(a[role].read_bytes(), b[role].read_bytes())

    def test_combo_path_folds_before_guard_and_writes_24_bit_wavs(self):
        # Each model contributes a percussion component; folding doubles it.
        a = Mock()
        b = Mock()
        a.demix.return_value = ({'toms': self.mixture, 'kick': self.mixture*.1,
                                'snare': self.mixture*.1, 'hh': self.mixture*.1}, 44100)
        b.demix.return_value = ({'perc': self.mixture, 'kick': self.mixture*.1}, 44100)
        kit = engine.ComboKit(a, b, 'kick=b,perc=b')
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder/'mixture.wav'
            sf.write(path, self.mixture.T, 44100, subtype='FLOAT')
            result = kit.split(path, folder)
            delivered, rate = sf.read(result['perc'], dtype='float32', always_2d=True)
            self.assertEqual(rate, 44100)
            self.assertEqual(sf.info(result['perc']).subtype, 'PCM_24')
            np.testing.assert_allclose(delivered.T, self.mixture, atol=1.2e-7, rtol=0)
            a.demix.assert_called_once_with(path)
            b.demix.assert_called_once_with(path)

    def test_mono_combo_input_and_model_rate_mismatch(self):
        a, b = Mock(), Mock()
        mono = self.mixture[:1]
        a.demix.return_value = ({'toms': np.repeat(mono, 2, axis=0)}, 44100)
        b.demix.return_value = ({'perc': np.repeat(mono, 2, axis=0)}, 44100)
        kit = engine.ComboKit(a, b, '')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'mono.wav'
            sf.write(path, mono.T, 44100, subtype='FLOAT')
            result = kit.split(path, directory)
            self.assertEqual(sf.info(result['perc']).channels, 2)
            b.demix.return_value = ({'perc': self.mixture}, 48000)
            with self.assertRaisesRegex(ValueError, 'sample rate'):
                kit.split(path, directory)


if __name__ == '__main__':
    unittest.main()
