"""stemgmd.py - bring StemGMD's live-played acoustic drums into the training set (for rock and live drums).

StemGMD (Mezza et al., Politecnico di Milano, CC BY 4.0): Google Magenta's Groove MIDI Dataset - 13.6 h of
real drummers playing - rendered on 10 Logic Pro kits (Bluebird, Brooklyn, Detroit Garage, East Bay, Heavy,
Motown Revisited, Portland, Retro Rock, Roots, SoCal), every kit piece its own 44.1 kHz stereo WAV. Our own
training data is mostly programmed drums; this is the live-drum side (ghost notes, fills, toms, ringing
cymbals) that rock songs need. Credit it on the site if a model trained on it goes live. Train on it only:
its sounds are Logic Pro's, which may not be shipped as samples, so none of it goes in a kit.

Nothing is downloaded whole. The only copy is on Zenodo as one zip split in 7 pieces (~211 GB; 1.1 TB
unzipped). Zenodo serves byte ranges, so this reads the zip's 16 MB table of contents, then pulls just the
chosen files out of the middle of the pieces. Everything runs on Modal; nothing touches your computer.

Each performance + kit becomes one training "song" on the drumsplit-train volume:

  /vol/trainset-stemgmd/<drummer>_<session>_<performance>__<kit>/
      kick.flac snare.flac hh.flac toms.flac cymbals.flac other_drums.flac perc_only.flac

other_drums = toms + cymbals (for the 5-stem models), perc_only is silence (no hand percussion), and there's
no rest.flac (no music: prep.py treats it as silence). Any /vol/trainset* folder is read by the next
`modal run train/modal_train.py::prep`, so this is opt-in: until you fetch, nothing changes.

  modal run train/stemgmd.py                                    # scan: kits, styles, the download size
  modal run train/stemgmd.py --action preview                   # a few grooves to listen to (~100 MB), then:
      modal volume get drumsplit-train /stemgmd-preview ~/DrumSplits/StemGMD-preview
  modal run train/stemgmd.py --action fetch                     # rock-ish styles on the rock-ish kits
  modal run train/stemgmd.py --action fetch --kits heavy,retro_rock --limit 20    # a small trial
  modal run train/stemgmd.py --action livetest                  # live-drum TEST beats (StemGMD's held-out
      takes over the rock test beats' guitars), straight onto the eval volume; then score them with
      modal run eval/batch_eval.py ... --only live

StemGMD's eval_session folders (its test takes) are never fetched for training.
"""
import hashlib
import json
import re
import struct
import time
import urllib.request
import zlib
from pathlib import PurePosixPath

RECORDS = ('7860223', '7882857')            # Zenodo: part 1 (StemGMD.z01-z06), part 2 (StemGMD.zip + extras)
EVAL_ZIP = 'StemGMD_eval_session.zip'      # the held-out takes live in their own zip (part 2), not in DISKS
DISKS = ('StemGMD.z01', 'StemGMD.z02', 'StemGMD.z03', 'StemGMD.z04', 'StemGMD.z05', 'StemGMD.z06', 'StemGMD.zip')
DEST = 'trainset-stemgmd'
PREVIEW = 'stemgmd-preview'
# Live-drum styles in Groove MIDI whose playing sits closest to rock records (it also has jazz, latin,
# afrobeat, hiphop...: our own data covers the programmed side of those already).
ROCKISH = ('rock', 'punk', 'pop', 'funk', 'soul', 'blues', 'indie', 'country', 'gospel', 'neworleans')
KITS = ('heavy', 'retro', 'garage', 'brooklyn')   # kit folder names containing these (Heavy, Retro Rock, ...)
ROLE_ORDER = ('kick', 'snare', 'hh', 'toms', 'cymbals')
SR = 44100


# ---------------------------------------------------------------- what to take
def stem_role(name):
    """Which training stem a StemGMD instrument folder (or file name) feeds; None for anything else."""
    n = PurePosixPath(name).stem.lower()
    if n.startswith('mix'):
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
    """'51_rock-shuffle_125_beat_4-4' -> 'rock'; '91_neworleans-funk_93_beat_4-4' -> 'neworleans'."""
    m = re.match(r'\d+_([a-z]+)', perf.lower())
    return m.group(1) if m else ''


def parse_path(path):
    """'StemGMD/audio/drummer7/session3/portland/hi_tom/74_x_93_fill_4-4.wav' ->
    (drummer, session, kit, instrument, performance) or None."""
    p = PurePosixPath(path)
    parts = p.parts
    if len(parts) != 7 or parts[1] != 'audio' or p.suffix.lower() != '.wav':
        return None
    return parts[2], parts[3], parts[4], parts[5], p.stem


def plan(entries, styles=ROCKISH, kits=KITS, limit=0, eval_only=False):
    """From the zip's entries ({name, csize, ...}), the songs to make: [(song name, {role: [entries]})],
    each a performance on one kit. kits: kit-name fragments ('heavy', 'retro'), or an int = that many kits per
    performance, picked the same way every run. Never StemGMD's eval_session takes (unless eval_only)."""
    perfs = {}
    for e in entries:
        got = parse_path(e['name'])
        if not got:
            continue
        drummer, session, kit, inst, perf = got
        if (session.startswith('eval')) != eval_only:
            continue
        if styles and style_of(perf) not in styles:
            continue
        role = stem_role(inst)
        if not role:
            continue
        perfs.setdefault((drummer, session, perf), {}).setdefault(kit, {}).setdefault(role, []).append(e)
    out = []
    for key in sorted(perfs):
        have = sorted(perfs[key])
        if isinstance(kits, int):
            seed = hashlib.sha1('/'.join(key).encode()).hexdigest()
            pick = sorted(sorted(have, key=lambda k: hashlib.sha1(f'{seed}{k}'.encode()).hexdigest())[:kits])
        else:
            pick = [k for k in have if any(f in k.lower() for f in kits)]
        for kit in pick:
            files = perfs[key][kit]
            if 'kick' in files and 'snare' in files:
                out.append(('_'.join(key) + '__' + kit, files))
    return out[:limit] if limit else out


def download_size(todo):
    return sum(e['csize'] for _, files in todo for es in files.values() for e in es)


# ---------------------------------------------------------------- the split zip, read in place on Zenodo
class RemoteZip:
    """A split zip (z01..z06 + .zip) read with HTTP byte ranges. disks: [(url, size)] in order."""

    def __init__(self, disks, fetch=None):
        self.disks = disks
        self.fetch = fetch or _http_range

    def read(self, disk, off, n):
        """n bytes from offset `off` of piece `disk`, running on into the next pieces when needed."""
        out = bytearray()
        while n > 0:
            url, size = self.disks[disk]
            if off >= size:
                disk, off = disk + 1, off - size
                continue
            k = min(n, size - off)
            out += self.fetch(url, off, k)
            n -= k
            disk, off = disk + 1, 0
        return bytes(out)

    def entries(self):
        """Every file in the zip: [{name, method, csize, usize, crc, disk, offset}] (zip64 aware)."""
        last = len(self.disks) - 1
        size = self.disks[last][1]
        tail_n = min(size, 70000)
        tail = self.read(last, size - tail_n, tail_n)
        e = tail.rfind(b'PK\x05\x06')
        if e < 0:
            raise ValueError('no end of central directory')
        cd_disk = struct.unpack('<H', tail[e + 6:e + 8])[0]
        cd_size, cd_off = struct.unpack('<II', tail[e + 12:e + 20])
        loc = e - 20
        if loc >= 0 and tail[loc:loc + 4] == b'PK\x06\x07':          # zip64
            z_disk, z_off = struct.unpack('<IQ', tail[loc + 4:loc + 16])
            rec = self.read(z_disk, z_off, 56)
            if rec[:4] != b'PK\x06\x06':
                raise ValueError('bad zip64 end record')
            cd_disk = struct.unpack('<I', rec[20:24])[0]
            cd_size, cd_off = struct.unpack('<QQ', rec[40:56])
        cd = self.read(cd_disk, cd_off, cd_size)
        out, p = [], 0
        while p + 46 <= len(cd) and cd[p:p + 4] == b'PK\x01\x02':
            (method, crc, csize, usize, fl, xl, cl, disk, off) = (
                struct.unpack('<H', cd[p + 10:p + 12])[0], *struct.unpack('<III', cd[p + 16:p + 28]),
                *struct.unpack('<HHHH', cd[p + 28:p + 36]), struct.unpack('<I', cd[p + 42:p + 46])[0])
            name = cd[p + 46:p + 46 + fl].decode('utf-8', 'replace')
            x = cd[p + 46 + fl:p + 46 + fl + xl]
            q = 0
            while q + 4 <= len(x):                                    # zip64 extra: only the maxed fields
                tag, ln = struct.unpack('<HH', x[q:q + 4])
                if tag == 1:
                    v, r = x[q + 4:q + 4 + ln], 0
                    if usize == 0xFFFFFFFF:
                        usize, r = struct.unpack('<Q', v[r:r + 8])[0], r + 8
                    if csize == 0xFFFFFFFF:
                        csize, r = struct.unpack('<Q', v[r:r + 8])[0], r + 8
                    if off == 0xFFFFFFFF:
                        off, r = struct.unpack('<Q', v[r:r + 8])[0], r + 8
                    if disk == 0xFFFF:
                        disk = struct.unpack('<I', v[r:r + 4])[0]
                q += 4 + ln
            out.append(dict(name=name, method=method, csize=csize, usize=usize, crc=crc, disk=disk, offset=off))
            p += 46 + fl + xl + cl
        return out

    def get(self, e):
        """One file's bytes, checked against its CRC."""
        head = self.read(e['disk'], e['offset'], 30)
        if head[:4] != b'PK\x03\x04':
            raise ValueError(f"{e['name']}: no local header")
        fl, xl = struct.unpack('<HH', head[26:30])
        # the data starts after the local header, maybe in the next piece
        disk, off = e['disk'], e['offset'] + 30 + fl + xl
        while off >= self.disks[disk][1]:
            off -= self.disks[disk][1]
            disk += 1
        raw = self.read(disk, off, e['csize'])
        data = zlib.decompressobj(-15).decompress(raw) if e['method'] == 8 else raw
        if e['method'] not in (0, 8):
            raise ValueError(f"{e['name']}: compression {e['method']}")
        if zlib.crc32(data) & 0xFFFFFFFF != e['crc']:
            raise ValueError(f"{e['name']}: CRC mismatch")
        return data


def _http_range(url, off, n, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={off}-{off + n - 1}',
                                                       'User-Agent': 'drumsplit-stemgmd'})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == n:
                return data
            raise IOError(f'short read {len(data)}/{n}')
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def zenodo_files():
    files = {}
    for rec in RECORDS:
        with urllib.request.urlopen(f'https://zenodo.org/api/records/{rec}', timeout=60) as r:
            for f in json.load(r)['files']:
                files[f['key']] = (f['links']['self'], f['size'])
    return files


def zenodo_disks():
    files = zenodo_files()
    return [files[k] for k in DISKS]


# ---------------------------------------------------------------- turn one performance into a training song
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


def pick_live(entries, n=8):
    """Live-drum test takes: StemGMD's held-out eval_session grooves (never fetched for training), rock-ish,
    at least 25 s, one take per performance, spread over the kits."""
    todo = plan(entries, styles=('rock', 'punk', 'funk', 'pop', 'soul'), kits=10, eval_only=True)
    secs = lambda files: max(e['usize'] for e in files['kick']) / (SR * 4)  # noqa: E731  16-bit stereo
    todo = [t for t in todo if '_beat_' in t[0] and secs(t[1]) >= 20]
    out, kits_used, perfs = [], {}, set()
    for name, files in sorted(todo, key=lambda t: -secs(t[1])):
        perf, kit = name.split('__')
        if perf in perfs or kits_used.get(kit, 0) >= max(1, n // 8):
            continue
        out.append((name, files))
        perfs.add(perf)
        kits_used[kit] = kits_used.get(kit, 0) + 1
        if len(out) == n:
            break
    return out


def live_beat(stem_dir, music, out_dir, seconds=60):
    """A test beat like eval/make_testset.py's: drums from a converted StemGMD take (stem_dir), music from a
    rock test beat's rest.flac at the drums' loudness, the first `seconds`, the mix peaking at 0.9."""
    import numpy as np
    import soundfile as sf
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st = {k: sf.read(str(Path(stem_dir) / f'{k}.flac'), dtype='float32', always_2d=True)[0]
          for k in ROLE_ORDER}
    n = min(len(st['kick']), SR * seconds)
    st = {k: v[:n] for k, v in st.items()}
    m, _ = sf.read(str(music), dtype='float32', always_2d=True)
    m = np.tile(m, (n // len(m) + 1, 1))[:n]
    drums = sum(st.values())
    rms = lambda x: float(np.sqrt((x ** 2).mean()) + 1e-9)  # noqa: E731
    st['rest'] = m * (rms(drums) / rms(m))
    st['other_drums'] = st['toms'] + st['cymbals']
    st['perc_only'] = np.zeros_like(drums)
    mix = drums + st['rest']
    g = 0.9 / max(float(np.abs(mix).max()), 1e-9)
    for k, v in st.items():
        sf.write(str(out / f'{k}.flac'), v * g, SR, subtype='PCM_24')
    sf.write(str(out / 'mix.flac'), mix * g, SR, subtype='PCM_24')
    meta = dict(beat=out.name, start_s=0.0, seconds=round(n / SR, 1), sample_rate=SR, gain=round(g, 4),
                roles=dict(kick=['kick'], snare=['snare'], hh=['hh'], other_drums=['toms', 'cymbals'],
                           rest=['rest']))
    (out / 'testcase.json').write_text(json.dumps(meta, indent=1))
    (out / 'roles.json').write_text(json.dumps(dict(
        roles=meta['roles'], test_only=True, genre='live', reviewed=True,
        review_note=f"StemGMD eval_session take (held out, never trained on) over {Path(music).parent.name}'s "
                    'music; CC BY 4.0, test only'), indent=1))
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
             .uv_pip_install('soundfile', 'numpy'))
    INDEX = '/vol/stemgmd-index.json'
    eval_vol = modal.Volume.from_name('drumsplit-eval', create_if_missing=True)

    @app.function(image=image, volumes={'/vol': vol}, timeout=1800)
    def index():
        """The zip's file list (read once from Zenodo, then kept on the volume) and the pieces' addresses."""
        import os
        if os.path.exists(INDEX):
            with open(INDEX) as f:
                return json.load(f)
        disks = zenodo_disks()
        ents = [e for e in RemoteZip(disks).entries() if e['name'].startswith('StemGMD/audio/')]
        idx = dict(disks=disks, entries=ents)
        with open(INDEX, 'w') as f:
            json.dump(idx, f)
        vol.commit()
        return idx

    def _fetch(rz, files, tmp):
        from pathlib import Path
        local = {}
        for role, es in files.items():
            for e in es:
                p = Path(tmp) / e['name'].replace('/', '__')
                p.write_bytes(rz.get(e))
                local.setdefault(role, []).append(str(p))
        return local

    @app.function(image=image, volumes={'/vol': vol}, cpu=2, memory=4096, timeout=3600, max_containers=24)
    def fetch_one(name: str, files: dict, disks: list, dest: str = DEST, with_mix: bool = False):
        import tempfile
        from pathlib import Path
        out = Path('/vol') / dest / name
        if (out / 'other_drums.flac').exists():
            return f'have {name}'
        rz = RemoteZip([tuple(d) for d in disks])
        with tempfile.TemporaryDirectory() as tmp:
            secs = convert(_fetch(rz, files, tmp), out)
        if with_mix:                                  # previews: the whole kit too, to listen to
            import soundfile as sf
            mix = sum(sf.read(str(out / f'{k}.flac'), dtype='float32')[0] for k in ROLE_ORDER)
            sf.write(str(out / 'mix (all drums).flac'), mix, SR, subtype='PCM_24')
            for k in ('other_drums', 'perc_only'):
                (out / f'{k}.flac').unlink()
        vol.commit()
        return f'{name}: {secs:.0f} s'

    @app.function(image=image, volumes={'/vol': vol}, timeout=1800)
    def index_eval():
        """The held-out takes' zip (StemGMD_eval_session.zip, 5 GB, 4,010 files): its file list, kept like index()."""
        import os
        path = '/vol/stemgmd-eval-index.json'
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        disks = [zenodo_files()[EVAL_ZIP]]
        ents = [e for e in RemoteZip(disks).entries() if e['name'].startswith('StemGMD/audio/')]
        idx = dict(disks=disks, entries=ents)
        with open(path, 'w') as f:
            json.dump(idx, f)
        vol.commit()
        return idx

    @app.function(image=image, volumes={'/vol': vol, '/eval': eval_vol}, cpu=2, memory=4096, timeout=3600,
                  max_containers=8)
    def make_live(name: str, files: dict, disks: list, music_beat: str):
        import tempfile
        from pathlib import Path
        dest = Path('/eval/testset') / f'{name} (live)'
        if (dest / 'mix.flac').exists():
            return f'have {dest.name}'
        eval_vol.reload()
        rz = RemoteZip([tuple(d) for d in disks])
        with tempfile.TemporaryDirectory() as tmp:
            convert(_fetch(rz, files, tmp), Path(tmp) / 'stems')
            secs = live_beat(Path(tmp) / 'stems', Path('/eval/testset') / music_beat / 'rest.flac', dest)
        eval_vol.commit()
        return f'{dest.name}: {secs:.0f} s, music from {music_beat}'

    @app.local_entrypoint()
    def main(action: str = 'scan', styles: str = ','.join(ROCKISH), kits: str = ','.join(KITS),
             limit: int = 0):
        from collections import Counter
        idx = index.remote()
        ents, disks = idx['entries'], idx['disks']
        parsed = [parse_path(e['name']) for e in ents]
        print(f"{len(ents)} audio files in the zip")
        print('kits:', sorted({p[2] for p in parsed if p}))
        print('instruments:', sorted({p[3] for p in parsed if p}))
        print('performances by style:', dict(Counter(style_of(p[4]) for p in {(q[0], q[1], q[4]): q for q in parsed if q}.values()).most_common()))
        want = tuple(s.strip() for s in styles.split(',') if s.strip())
        kit_arg = int(kits) if kits.isdigit() else tuple(k.strip().lower() for k in kits.split(',') if k.strip())
        if action == 'livetest':
            rock = sorted(e.path.split('/')[-1] for e in eval_vol.listdir('/testset') if e.path.endswith('(rock)'))
            if not rock:
                raise SystemExit('No rock test beats on the eval volume yet: run batch_eval --only rock first')
            ev = index_eval.remote()
            todo = pick_live(ev['entries'], n=limit or 8)
            print(f'live test: {len(todo)} held-out takes, {download_size(todo) / 1e6:.0f} MB to read from Zenodo')
            if not todo:
                raise SystemExit('No held-out takes matched (rock/punk/funk/pop/soul beats of 20 s or more)')
            jobs = [(n, f, ev['disks'], rock[i % len(rock)]) for i, (n, f) in enumerate(todo)]
            for line in make_live.starmap(jobs):
                print(line, flush=True)
            print('done. Score them:  modal run eval/batch_eval.py --ckpt /runs/test-app/model_bs_roformer_test_app.ckpt '
                  '--ckpt2 /runs/satyr-5/model_bs_roformer_ep_18_sdr_5.5479.ckpt --take kick=b,perc=b '
                  '--only live --label best-of-both-live')
            return
        if action == 'preview':
            todo = [t for t in plan(ents, styles=('rock', 'funk', 'soul', 'pop'), kits=('heavy', 'retro'))
                    if '_beat_' in t[0]][:limit or 6]
            print(f'preview: {len(todo)} grooves, {download_size(todo) / 1e6:.0f} MB to read from Zenodo')
            for line in fetch_one.starmap([(n, f, disks, PREVIEW, True) for n, f in todo]):
                print(line, flush=True)
            print(f'done. To listen:  modal volume get drumsplit-train /{PREVIEW} ~/DrumSplits/StemGMD-preview')
            return
        todo = plan(ents, styles=want, kits=kit_arg, limit=limit)
        print(f'{action}: {len(todo)} songs ({", ".join(want)}; kits {kits}), '
              f'{download_size(todo) / 1e9:.1f} GB to read from Zenodo')
        if action != 'fetch':
            print('nothing downloaded (scan). To fetch: --action fetch   (or listen first: --action preview)')
            return
        for line in fetch_one.starmap([(n, f, disks) for n, f in todo]):
            print(line, flush=True)
        print(f'done: /{DEST} on the drumsplit-train volume. The next train/modal_train.py::prep reads it.')
