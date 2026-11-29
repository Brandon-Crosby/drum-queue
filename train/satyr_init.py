"""satyr_init.py - a starting checkpoint for Satyr from ZFTurbo's MIT 4-stem BS-RoFormer ("BSR", MSST release
v1.0.12), so Satyr doesn't learn what drums sound like from zero (satyr-2, from zero, 4 h: kick 12.5 / snare 0.5 /
hats 0.4 dB SDR on the 18 test beats, vs helyx-10 16.3 / 2.0 / 5.0).

config_satyr_bsr.yaml has BSR's exact shape (dim 384, depth 8, 62 bands, hop 441), so every layer loads as is.
Only the output heads differ: BSR has 4 (drums, bass, other, vocals), Satyr 7 (kick snare toms hh cymbals perc
other). Each drum head starts as a copy of BSR's drums head; Satyr's 'other' (music left in the drum bus) starts
from BSR's other head.
  python3 train/satyr_init.py BSR.ckpt BSR_config.yaml train/config_satyr_bsr.yaml OUT.ckpt [MSST_DIR]
"""
import sys
from pathlib import Path

BSR_URL = 'https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/'
BSR_FILES = ('model_bs_roformer_ep_17_sdr_9.6568.ckpt', 'config_bs_roformer_384_8_2_485100.yaml')
BSR_HEAD = {'drums': 0, 'bass': 1, 'other': 2, 'vocals': 3}


def convert(bsr_ckpt, bsr_cfg, satyr_cfg, out, msst_dir='/msst'):
    import torch
    import yaml
    sys.path.insert(0, str(msst_dir))
    from utils.settings import get_model_from_config
    inst = yaml.load(open(satyr_cfg), Loader=yaml.FullLoader)['training']['instruments']
    src = torch.load(str(bsr_ckpt), map_location='cpu', weights_only=False)
    src = src.get('state_dict', src)
    src = {k.replace('_orig_mod.', ''): v for k, v in src.items()}
    model, _ = get_model_from_config('bs_roformer', str(satyr_cfg))
    dst = model.state_dict()
    copied = heads = 0
    for k in dst:
        if k.startswith('mask_estimators.'):
            i = int(k.split('.')[1])
            j = BSR_HEAD['other'] if inst[i] == 'other' else BSR_HEAD['drums']
            sk = 'mask_estimators.%d.%s' % (j, k.split('.', 2)[2])
            if sk in src and src[sk].shape == dst[k].shape:
                dst[k] = src[sk].clone()
                heads += 1
        elif k in src and src[k].shape == dst[k].shape:
            dst[k] = src[k]
            copied += 1
    missing = [k for k in dst if not k.startswith('mask_estimators.') and (k not in src or src[k].shape != dst[k].shape)]
    if missing:
        raise SystemExit(f'{len(missing)} layers did not match BSR, e.g. {missing[:3]}')
    model.load_state_dict(dst)
    torch.save(model.state_dict(), str(out))
    return copied, heads


TESTAPP_HEAD = {'kick': 0, 'snare': 1, 'toms': 2, 'hh': 3, 'cymbals': 4, 'perc': 2}   # 'other': starts fresh


def convert_testapp(src_ckpt, satyr_cfg, out, msst_dir='/msst'):
    """Satyr (7 stems) from the test-app 5-stem drum model, already in MSST's layout (runs/test-app/*.ckpt):
    every backbone layer as is; each Satyr head from the test-app head for the same drum (stem order checked
    against hyperbole's real stems, Nov 28 2026); perc from the toms head, which picks up the perc there."""
    import torch
    import yaml
    sys.path.insert(0, str(msst_dir))
    from utils.settings import get_model_from_config
    inst = yaml.load(open(satyr_cfg), Loader=yaml.FullLoader)['training']['instruments']
    src = torch.load(str(src_ckpt), map_location='cpu', weights_only=False)
    src = src.get('state_dict', src)
    model, _ = get_model_from_config('bs_roformer', str(satyr_cfg))
    dst = model.state_dict()
    copied = heads = 0
    for k in dst:
        if k.startswith('mask_estimators.'):
            i = int(k.split('.')[1])
            j = TESTAPP_HEAD.get(inst[i])
            if j is None:
                continue
            sk = 'mask_estimators.%d.%s' % (j, k.split('.', 2)[2])
            if sk in src and src[sk].shape == dst[k].shape:
                dst[k] = src[sk].float().clone()
                heads += 1
        elif k in src and src[k].shape == dst[k].shape:
            dst[k] = src[k].float()
            copied += 1
    missing = [k for k in dst if not k.startswith('mask_estimators.') and (k not in src or src[k].shape != dst[k].shape)]
    if missing:
        raise SystemExit(f'{len(missing)} layers did not match test-app, e.g. {missing[:3]}')
    model.load_state_dict(dst)
    torch.save(model.state_dict(), str(out))
    return copied, heads


if __name__ == '__main__':
    a = sys.argv[1:]
    c, h = convert(a[0], a[1], a[2], a[3], a[4] if len(a) > 4 else '/msst')
    print(f'{c} layers from BSR, {h} head tensors from its drums/other heads -> {a[3]}')
