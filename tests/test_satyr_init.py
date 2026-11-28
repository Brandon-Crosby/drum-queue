"""BSR -> Satyr start: config shape matches BSR's, head mapping is right (no torch needed)."""
from pathlib import Path
import yaml

T = Path(__file__).resolve().parents[1] / 'train'


def test_bsr_config_shape():
    c = yaml.load(open(T / 'config_satyr_bsr.yaml'), Loader=yaml.FullLoader)
    s = yaml.load(open(T / 'config_satyr.yaml'), Loader=yaml.FullLoader)
    m = c['model']
    assert (m['dim'], m['depth'], m['mlp_expansion_factor'], m['stft_hop_length'], m['num_stems']) == (384, 8, 2, 441, 7)
    assert sum(m['freqs_per_bands']) == 1025 and len(m['freqs_per_bands']) == 62
    assert c['training']['instruments'] == s['training']['instruments']
    assert c['audio']['chunk_size'] % 441 == 0 and c['audio']['hop_length'] == 441
    assert c['training']['batch_size'] * c['training']['gradient_accumulation_steps'] == 8


def test_head_map():
    import sys
    sys.path.insert(0, str(T))
    import satyr_init
    assert satyr_init.BSR_HEAD['drums'] == 0 and satyr_init.BSR_HEAD['other'] == 2
    assert satyr_init.BSR_FILES[0].endswith('.ckpt')
