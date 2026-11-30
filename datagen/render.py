#!/usr/bin/env python3
"""render.py - render training clips: realistic drum loops where every class is its own track.

  python3 datagen/render.py OUT_DIR --n 100 [--seed 1] [--genre dembow]

Each clip is a folder: kick, snare, toms, hh, perc, ride, crash (+ rest = low leftover music, the
kind Demucs leaves in its drum stem) as FLAC, and mix.flac = their exact sum. A model learns to go
from mix -> the class tracks. Every clip differs: genre, tempo, swing, which sounds, how they're
played (velocity, timing), and how they're processed (EQ, saturation, compression, room).

Sounds come from synth.py, and - when a one-shot bank is loaded (load_bank: a folder with kick/,
snare/, clap/, hat/, openhat/, shaker/, perc/, cymbal/) - REAL_P of the time from real one-shots:
real kicks with their knock and clipping, layered claps, real shakers, which synth sounds don't have.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    from . import synth, patterns, drumroles
except ImportError:                              # run as a script
    import synth
    import patterns
    import drumroles

SR = synth.SR
STEMS = ['kick', 'snare', 'toms', 'hh', 'perc', 'ride', 'crash', 'log']
LEVEL_DB = {'kick': 0, 'snare': -3, 'toms': -6, 'hh': -11, 'perc': -8, 'ride': -14, 'crash': -13, 'log': -2}
# Some clips layer a snare/clap exactly on top of kick hits (same sample, no timing gap), often much
# quieter than the kick - the 'kick + clap' layer that real beats use and the model used to merge.
STACK_P = 0.35


# ---------------------------------------------------------------- processing
def _shelf(x, rng):
    """Random tilt EQ: a gentle low or high boost/cut, like a producer's quick EQ move."""
    from scipy.signal import butter, sosfilt
    fc = rng.uniform(200, 6000)
    g = 10 ** (rng.uniform(-6, 6) / 20)
    band = sosfilt(butter(1, fc, 'highpass' if rng.random() < 0.5 else 'lowpass', fs=SR, output='sos'), x, axis=-1)
    return x + (g - 1) * band


def _saturate(x, rng):
    d = rng.uniform(1, 5)
    return np.tanh(x * d) / np.tanh(d)


def _compress(x, rng):
    """Simple feed-forward compressor (peak follower), for punch/glue variety."""
    thr = 10 ** (rng.uniform(-24, -6) / 20)
    ratio = rng.uniform(2, 8)
    rel = np.exp(-1 / (SR * rng.uniform(0.03, 0.2)))
    env = np.abs(x).max(axis=0)
    e = np.empty_like(env)
    lvl = 0.0
    for i, v in enumerate(env):                 # loop is fine: clips are short
        lvl = v if v > lvl else lvl * rel
        e[i] = lvl
    gain = np.where(e > thr, (thr * (e / thr) ** (1 / ratio)) / np.maximum(e, 1e-9), 1.0)
    return x * gain


def _room(x, rng):
    """Short room/plate: convolve with decaying noise, mixed in low."""
    from scipy.signal import fftconvolve
    sec = rng.uniform(0.2, 1.2)
    t = np.arange(int(sec * SR)) / SR
    ir = rng.standard_normal((2, len(t))) * np.exp(-t / (sec / 5))
    wet = np.stack([fftconvolve(x[c], ir[c])[:x.shape[1]] for c in range(2)])
    wet *= np.abs(x).max() / (np.abs(wet).max() + 1e-9)
    return x + rng.uniform(0.05, 0.3) * wet


def process(x, rng):
    if rng.random() < 0.7:
        x = _shelf(x, rng)
    if rng.random() < 0.4:
        x = _saturate(x / (np.abs(x).max() + 1e-9), rng) * np.abs(x).max()
    if rng.random() < 0.5:
        x = _compress(x, rng)
    if rng.random() < 0.5:
        x = _room(x, rng)
    return x


# ---------------------------------------------------------------- clip
BANK = {}                                        # class -> list of (name, path)
REAL_P = 0.6
BANK_DIRS = {'kick': ('kick',), 'snare': ('snare', 'clap'), 'hh': ('hat', 'openhat', 'shaker'),
             'perc': ('perc',), 'crash': ('cymbal',),
             'toms': ('tom',)}            # tom: toms split out of perc by name (Satyr); Helyx still hears them as perc


def _name_list(name):
    """Lines of a list beside this file ('folder/file name'; # comments), as a set. Missing file: empty."""
    p = Path(__file__).resolve().parent / name
    if not p.exists():
        return set()
    return {ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith('#')}


def load_bank(roots):
    """Index one-shot bank folder(s) (see module doc); a list of roots is merged. Returns {class: count}."""
    roots = [Path(r) for r in (roots if isinstance(roots, (list, tuple)) else [roots])]
    BANK.clear()
    skip = _name_list('bank_exclude.txt')      # 'snares' that are really kicks / 808s (measured, ear-checked)
    for cls, dirs in BANK_DIRS.items():
        fs = [(d, f) for root in roots for d in dirs if (root / d).is_dir() for f in sorted((root / d).iterdir())
              if f.suffix.lower() in ('.wav', '.aif', '.aiff', '.flac') and not f.name.startswith('._')
              and f'{d}/{f.name}' not in skip]
        if fs:
            BANK[cls] = fs
    # dark snares are ~5% of the bank, so the models learned 'lots of low end = kick' and file deep snares as
    # kick (peach white claw, Nov 2026). DRUMSPLIT_DARK_SNARE_BOOST=n plays them n times as often.
    boost = int(os.environ.get('DRUMSPLIT_DARK_SNARE_BOOST', '1') or 1)
    if boost > 1 and BANK.get('snare'):
        dark = _name_list('bank_dark_snares.txt')
        extra = [e for e in BANK['snare'] if f'{e[0]}/{e[1].name}' in dark]
        BANK['snare'] = BANK['snare'] + extra * (boost - 1)
    # toms filed under perc (oneshots-v2: 1,044 of 13,593 by name) play as toms: Satyr learns them as their
    # own stem; for Helyx prep.py sums toms into perc, so nothing changes there. No files are moved.
    toms = [e for e in BANK.get('perc', []) if drumroles.TOMS.search(e[1].stem)]
    if toms:
        BANK['perc'] = [e for e in BANK['perc'] if not drumroles.TOMS.search(e[1].stem)]
        BANK['toms'] = BANK.get('toms', []) + toms
    return {c: len(v) for c, v in BANK.items()}


def _real(cls, rng):
    """A real one-shot for the class: mono, at SR, peak 1, trimmed to its hit. None if unreadable."""
    d, f = BANK[cls][rng.integers(len(BANK[cls]))]
    try:
        x, sr = sf.read(str(f), dtype='float32', always_2d=True)
    except Exception:
        return None
    x = x.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        x = resample_poly(x, SR, sr).astype(np.float32)
    pk = np.abs(x).max()
    if len(x) < 200 or pk < 1e-4:
        return None
    x = x[int(np.argmax(np.abs(x) > 0.05 * pk)):] / pk     # start at the hit, no lead silence
    fd = min(len(x) // 4, int(0.01 * SR))
    x[-fd:] *= np.linspace(1, 0, fd)
    return {'clap': 'clap', 'openhat': 'hat open', 'shaker': 'shaker', 'hat': 'hat closed'}.get(d, cls) + ' (real)', x


def pick_sounds(cls, genre, rng, k):
    """k sound variants for one class, leaning on the genre's favorites; real one-shots when a bank is
    loaded."""
    opts = synth.CLASSES[cls]
    fav = patterns.FAVOR.get(genre, {}).get(cls)
    out = []
    for _ in range(k):
        real = _real(cls, rng) if cls in BANK and rng.random() < REAL_P else None
        if real:
            name, sound = real
            pan = rng.uniform(-0.6, 0.6) if cls not in ('kick', 'snare') else rng.uniform(-0.1, 0.1)
            out.append((name, sound, pan))
            continue
        if fav and rng.random() < 0.75:
            name = fav[rng.integers(len(fav))]
            gen = dict(opts)[name]
        else:
            name, gen = opts[rng.integers(len(opts))]
        sound = gen(rng)
        pan = rng.uniform(-0.6, 0.6) if cls not in ('kick', 'snare', 'log') else rng.uniform(-0.1, 0.1)
        out.append((name, sound, pan))
    return out


def leftover_music(n, bpm, rng):
    """Quiet bass + chord tones, like what Demucs leaves in its drum stem."""
    t = np.arange(n) / SR
    beat = 60 / bpm
    root = 55 * 2 ** (rng.integers(0, 12) / 12)
    bass = np.zeros(n)
    for b in range(int(n / SR / beat)):
        i = int(b * beat * SR)
        f = root * 2 ** (rng.choice([0, 3, 5, 7, 10]) / 12)
        seg = np.sin(2 * np.pi * f * t[:int(beat * SR)]) * np.exp(-t[:int(beat * SR)] / 0.3)
        bass[i:i + len(seg)] += seg[:n - i]
    chord = sum(np.sin(2 * np.pi * root * 4 * 2 ** (s / 12) * t) for s in (0, 3, 7)) / 3
    x = 0.6 * bass + 0.2 * chord
    return np.stack([x, x])


def render_clip(rng, genre=None, bars=8):
    genre = genre or list(patterns.GENRES)[rng.integers(len(patterns.GENRES))]
    g = patterns.GENRES[genre]
    bpm = rng.uniform(*g['bpm'])
    swing = rng.uniform(*g['swing'])
    step = 60 / bpm / 4
    n = int((bars * 16 * step + 3.0) * SR)       # + tail for the last hits
    tracks = {c: np.zeros((2, n)) for c in STEMS}
    used, kit, kick_at = {}, {}, []
    for cls, grids in g['parts'].items():
        if cls not in STEMS:
            continue
        if cls in ('toms', 'ride', 'crash') and rng.random() < 0.3:
            continue                             # not every beat has every piece
        sounds = pick_sounds(cls, genre, rng, 1 if cls in ('kick', 'crash') else int(rng.integers(1, 3)))
        used[cls] = [s[0] for s in sounds]
        kit[cls] = sounds
        if cls == 'log':                         # a bassline: one preset, notes from the key, glides
            patch = synth.log_patch(rng)
            root = 41.2 * 2 ** (rng.integers(0, 9) / 12)          # E1..C2
            scale = [0, 0, 0, 7, 7, 3, 5, 10, 12, -2]             # root and fifth most of the time
            note, last_i = root, -10 ** 9
        grid = grids[rng.integers(len(grids))]
        for b in range(bars):
            if b % 4 == 0 and rng.random() < 0.3:
                grid = grids[rng.integers(len(grids))]       # switch variations every 4 bars sometimes
            if cls == 'crash' and b % 4:
                continue
            for s, p in enumerate(grid):
                if rng.random() >= p:
                    continue
                t = (b * 16 + s) * step + (swing * step if s % 2 else 0) + rng.normal(0, 0.004)
                i = max(0, int(t * SR))
                name, snd, pan = sounds[rng.integers(len(sounds))]
                if cls == 'log':
                    prev = note
                    note = root * 2 ** (scale[rng.integers(len(scale))] / 12) if rng.random() < 0.6 else note
                    close = (i - last_i) < 3 * step * SR              # notes this close slide into each other
                    snd = synth.log_drum(rng, f=note, glide_from=prev if close and prev != note and
                                         rng.random() < 0.7 else None, patch=patch)
                    last_i = i
                vel = rng.uniform(0.75, 1.0) if s % 4 == 0 else rng.uniform(0.45, 0.95)
                seg = snd[:n - i] * vel
                tracks[cls][0, i:i + len(seg)] += seg * (1 - pan) / 2 * 2 ** 0.5
                tracks[cls][1, i:i + len(seg)] += seg * (1 + pan) / 2 * 2 ** 0.5
                if cls == 'kick':
                    kick_at.append(i)
    stacked, quiet_db = 0, 0.0
    if kick_at and rng.random() < STACK_P:       # clap/snare layered dead on the kick
        layer = [s for s in kit.get('snare', []) if s[0] in ('clap', 'snare')] or \
                [s for s in pick_sounds('snare', genre, rng, 3) if s[0] in ('clap', 'snare')] or \
                pick_sounds('snare', genre, rng, 1)
        q = rng.uniform(0.25, 0.9)               # share of kicks that get the layer
        for i in kick_at:
            if rng.random() >= q:
                continue
            name, snd, pan = layer[rng.integers(len(layer))]
            seg = snd[:n - i] * rng.uniform(0.6, 1.0)
            tracks['snare'][0, i:i + len(seg)] += seg * (1 - pan) / 2 * 2 ** 0.5
            tracks['snare'][1, i:i + len(seg)] += seg * (1 + pan) / 2 * 2 ** 0.5
            stacked += 1
        used.setdefault('snare', [])
        used['snare'] = sorted(set(used['snare']) | {s[0] for s in layer})
        quiet_db = rng.uniform(0, 20)            # often well under the kick, like TABLAaLAS2am's clap (~22 dB)
    for cls in STEMS:
        if np.abs(tracks[cls]).max() > 0:
            x = process(tracks[cls], rng)
            lvl = LEVEL_DB[cls] + rng.uniform(-4, 4) - (quiet_db if cls == 'snare' else 0)
            x *= 10 ** (lvl / 20) / (np.abs(x).max() + 1e-9)
            tracks[cls] = x
    rest = leftover_music(n, bpm, rng) * 10 ** (rng.uniform(-34, -20) / 20) if rng.random() < 0.6 else np.zeros((2, n))
    mix = sum(tracks.values()) + rest
    gain = 0.89 / (np.abs(mix).max() + 1e-9)
    tracks = {k: v * gain for k, v in tracks.items()}
    meta = dict(genre=genre, bpm=round(bpm, 1), swing=round(swing, 3), bars=bars, sounds=used,
                stacked=stacked, stacked_quiet_db=round(quiet_db, 1))
    return tracks, rest * gain, mix * gain, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--genre', default=None)
    a = ap.parse_args()
    out = Path(a.out)
    for k in range(a.n):
        rng = np.random.default_rng(a.seed * 1_000_003 + k)
        tracks, rest, mix, meta = render_clip(rng, a.genre)
        d = out / f'clip_{a.seed:03d}_{k:05d}'
        d.mkdir(parents=True, exist_ok=True)
        for c, x in tracks.items():
            sf.write(str(d / f'{c}.flac'), x.T, SR, subtype='PCM_24')
        sf.write(str(d / 'rest.flac'), rest.T, SR, subtype='PCM_24')
        sf.write(str(d / 'mix.flac'), mix.T, SR, subtype='PCM_24')
        (d / 'meta.json').write_text(json.dumps(meta))
        print(d.name, meta['genre'], meta['bpm'], 'bpm', {k: v for k, v in meta['sounds'].items()})


if __name__ == '__main__':
    main()
