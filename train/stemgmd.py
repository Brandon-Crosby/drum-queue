"""stemgmd.py - bring StemGMD's live-played acoustic drums into the training set (for rock and live drums).

StemGMD (Mezza et al., Politecnico di Milano, CC BY 4.0): Google Magenta's Groove MIDI Dataset - 13.6 h of
real drummers playing - rendered on 10 acoustic kits, every kit piece its own 44.1 kHz stereo WAV. Our own
training data is mostly programmed drums; this is the live-drum side (ghost notes, fills, toms, ringing
cymbals) that rock songs need. Credit it on the site if a model trained on it goes live. Train on it only:
its sounds come from Logic Pro's kits, which may not be shipped as samples, so none of it goes in a kit.

Only the styles and kits you ask for are downloaded, file by file (Hugging Face mirror of the Zenodo
release; the Zenodo copy is one 1.1 TB split zip). Each performance + kit becomes one training "song":

  /vol/trainset-stemgmd/<drummer>_<session>_<performance>__<kit>/
      kick.flac snare.flac hh.flac toms.flac cymbals.flac other_drums.flac perc_only.flac

other_drums = toms + cymbals (for the 5-stem models), perc_only is silence (no hand percussion), and there's
no rest.flac (no music: prep.py treats it as silence). Any /vol/trainset* folder is read by the next
`modal run train/modal_train.py::prep`, so this is opt-in: until you fetch, nothing changes.

  modal run train/stemgmd.py                                  # scan: what's there, per style, and the size
  modal run train/stemgmd.py --action fetch --kits 3          # rock-ish styles, 3 kits each (~100 GB raw)
  modal run train/stemgmd.py --action fetch --styles rock,punk --kits 2 --limit 20   # a small trial

The eval_session folder (StemGMD's test drummers) is never fetched for training.
"""
import hashlib
import re
from pathlib import PurePosixPath

REPO = 'schismaudio/stemgmd'
DEST = 'trainset-stemgmd'
# Live-drum styles in Groove MIDI whose playing sits closest to rock records (it also has jazz, latin,
# afrobeat, hiphop...: our own data covers the programmed side of those already).
ROCKISH = ('rock', 'punk', 'pop', 'funk', 'soul', 'blues', 'indie', 'country', 'gospel', 'neworleans')
ROLE_ORDER = ('kick', 'snare', 'hh', 'toms', 'cymbals')
SR = 44100


def stem_role(filename):
    """Which training stem a StemGMD file feeds: kick, snare, hh, toms, cymbals, or None (mix, MIDI, ...)."""
    n = PurePosixPath(filename).stem.lower()
    if n.startswith('mix') or not filename.lower().endswith('.wav'):
        return None
    if 'kick' in n or n in ('bd', 'bass_drum'):
        return 'kick'
    if 'snare' in n:
        return 'snare'
    if 'hihat' in n or 'hi_hat' in n or n.startswith('hh'):
        return 'hh'
    if 'tom' in n:
        return 'toms'
    if 'crash' in n or 'ride' in n or 'cymbal' in n or 'china' in n or 'splash' in n:
        return 'cymbals'
    return None


def style_of(perf):
    """'1_rock_80_beat_4-4' -> 'rock'; 'rock-indie' style names keep their first part."""
    m = re.match(r'\d+_([a-z]+)', perf.lower())
    return m.group(1) if m else ''


def plan(paths, styles=ROCKISH, kits=3, limit=0, sizes=None):
    """From the repo's file list, the (song name, {role: [files]}) pairs to fetch: performances of the given
    styles, `kits` kits each (picked per performance, the same every run), never eval_session."""
    perfs = {}
    for p in paths:
        parts = PurePosixPath(p).parts
        try:
            i = next(k for k, s in enumerate(parts) if re.fullmatch(r'kit_\d+', s))
        except StopIteration:
            continue
        if i < 3 or any(s.startswith('eval') for s in parts[:i]):
            continue
        perf = parts[i - 1]
        if styles and style_of(perf) not in styles:
            continue
        role = stem_role(parts[-1])
        if not role:
            continue
        key = (parts[i - 3], parts[i - 2], perf)
        perfs.setdefault(key, {}).setdefault(parts[i], {}).setdefault(role, []).append(p)
    out = []
    for key in sorted(perfs):
        have = sorted(perfs[key])
        seed = int(hashlib.sha1('/'.join(key).encode()).hexdigest()[:8], 16)
        order = sorted(have, key=lambda k: hashlib.sha1(f'{seed}{k}'.encode()).hexdigest())
        for kit in sorted(order[:kits]):
            files = perfs[key][kit]
            if 'kick' in files and 'snare' in files:
                out.append(('_'.join(key) + '__' + kit, files))
    if limit:
        out = out[:limit]
    if sizes is not None:
        return out, sum(sizes.get(f, 0) for _, files in out for fs in files.values() for f in fs)
    return out


def convert(files, out_dir):
    """files: {role: [local wav paths]} -> the training folder (see top). Returns seconds of audio."""
    import numpy as np
    import soundfile as sf
    from pathlib import Path
    stems, n = {}, 0
    for role in ROLE_ORDER:
        acc = None
        for f in files.get(role, []):
            x, sr = sf.read(str(f), dtype='float32', always_2d=True)
            if sr != SR:
                raise ValueError(f'{f}: {sr} Hz, expected {SR}')
            x = x.T if x.shape[1] <= 2 else x[:, :2].T
            if x.shape[0] == 1:
                x = np.repeat(x, 2, 0)
            if acc is None:
                acc = x
            else:
                m = max(acc.shape[1], x.shape[1])
                acc = np.pad(acc, ((0, 0), (0, m - acc.shape[1]))) + np.pad(x, ((0, 0), (0, m - x.shape[1])))
        stems[role] = acc
        n = max(n, acc.shape[1] if acc is not None else 0)
    fit = lambda x: np.zeros((2, n), np.float32) if x is None else np.pad(x, ((0, 0), (0, n - x.shape[1])))  # noqa: E731
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stems = {k: fit(v) for k, v in stems.items()}
    stems['other_drums'] = stems['toms'] + stems['cymbals']
    stems['perc_only'] = np.zeros((2, n), np.float32)
    peak = max(float(np.abs(sum(stems[k] for k in ROLE_ORDER)).max()), 1e-9)
    g = min(1.0, 0.9 / peak)                          # the drums together never clip
    for k, v in stems.items():
        sf.write(str(out / f'{k}.flac'), (v * g).T, SR, subtype='PCM_24')
    return n / SR


# ---------------------------------------------------------------- Modal
try:
    import modal
except ImportError:                                   # tests import the helpers above without Modal
    modal = None

if modal:
    app = modal.App('drumsplit-stemgmd')
    vol = modal.Volume.from_name('drumsplit-train', create_if_missing=True)
    image = (modal.Image.debian_slim(python_version='3.11').apt_install('libsndfile1')
             .uv_pip_install('huggingface_hub>=0.24', 'soundfile', 'numpy'))

    @app.function(image=image, timeout=1800)
    def listing(repo: str = REPO):
        from huggingface_hub import HfApi
        files = [f for f in HfApi().list_repo_tree(repo, repo_type='dataset', recursive=True)
                 if getattr(f, 'size', None) is not None]
        return [(f.path, f.size) for f in files]

    @app.function(image=image, volumes={'/vol': vol}, cpu=2, memory=4096, timeout=1800, max_containers=24)
    def fetch_one(name: str, files: dict, repo: str = REPO):
        import tempfile
        from pathlib import Path
        from huggingface_hub import hf_hub_download
        out = Path('/vol') / DEST / name
        if all((out / f'{k}.flac').exists() for k in ROLE_ORDER + ('other_drums', 'perc_only')):
            return f'have {name}'
        with tempfile.TemporaryDirectory() as tmp:
            local = {r: [hf_hub_download(repo, f, repo_type='dataset', local_dir=tmp) for f in fs]
                     for r, fs in files.items()}
            secs = convert(local, out)
        vol.commit()
        return f'{name}: {secs:.0f} s'

    @app.local_entrypoint()
    def main(action: str = 'scan', styles: str = ','.join(ROCKISH), kits: int = 3, limit: int = 0,
             repo: str = REPO):
        from collections import Counter
        listed = listing.remote(repo)
        sizes = dict(listed)
        paths = [p for p, _ in listed]
        names = Counter(PurePosixPath(p).name for p in paths if p.lower().endswith('.wav'))
        print('file names (top):', dict(names.most_common(12)))
        print('unmapped wav names:', sorted({n for n in names if stem_role(n) is None and not n.startswith('mix')}))
        every = plan(paths, styles=None, kits=99)
        print('performances x kits by style:', dict(Counter(style_of(n.split('__')[0].split('_', 2)[-1])
                                                            for n, _ in every).most_common()))
        want = tuple(s.strip() for s in styles.split(',') if s.strip())
        todo, size = plan(paths, styles=want, kits=kits, limit=limit, sizes=sizes)
        print(f'{action}: {len(todo)} songs ({", ".join(want)}; {kits} kits each), {size / 1e9:.1f} GB to download')
        if action != 'fetch':
            print('nothing downloaded (scan). To fetch: --action fetch')
            return
        for line in fetch_one.starmap([(n, f, repo) for n, f in todo]):
            print(line, flush=True)
        print(f'done: /{DEST} on the drumsplit-train volume. The next train/modal_train.py::prep reads it.')
