"""BSR -> Satyr start: config shape matches BSR's, head mapping is right (no torch needed)."""
import sys
import unittest
from pathlib import Path

try:
    import yaml
except ImportError:                     # CI's regression job has no PyYAML
    yaml = None

T = Path(__file__).resolve().parents[1] / 'train'


class SatyrInitTest(unittest.TestCase):
    @unittest.skipUnless(yaml, 'needs PyYAML')
    def test_bsr_config_shape(self):
        c = yaml.load(open(T / 'config_satyr_bsr.yaml'), Loader=yaml.FullLoader)
        s = yaml.load(open(T / 'config_satyr.yaml'), Loader=yaml.FullLoader)
        m = c['model']
        self.assertEqual((m['dim'], m['depth'], m['mlp_expansion_factor'], m['stft_hop_length'], m['num_stems']),
                         (384, 8, 2, 441, 7))
        self.assertEqual((sum(m['freqs_per_bands']), len(m['freqs_per_bands'])), (1025, 62))
        self.assertEqual(c['training']['instruments'], s['training']['instruments'])
        self.assertEqual(c['audio']['chunk_size'] % 441, 0)
        self.assertEqual(c['training']['batch_size'] * c['training']['gradient_accumulation_steps'], 8)

    def test_head_map(self):
        sys.path.insert(0, str(T))
        import satyr_init
        self.assertEqual((satyr_init.BSR_HEAD['drums'], satyr_init.BSR_HEAD['other']), (0, 2))
        self.assertTrue(satyr_init.BSR_FILES[0].endswith('.ckpt'))


if __name__ == '__main__':
    unittest.main()
