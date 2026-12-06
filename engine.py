"""engine.py - full mix -> drums (Demucs) -> kit pieces.

Stage 2 is either the public MDX23C DrumSep (kick/snare/toms/hh/ride/crash) or our fine-tune Helyx
(kick/snare/perc/hh: toms, congas, ride and crash all land in perc). Models(helyx=...) picks Helyx.

Same two-stage chain Xport Studio's "drum kit" add-on uses, via python-audio-separator.
Pure functions plus a small model cache, no web code. app.py calls process() once per job.
"""
import copy
import inspect
import logging
import re
import shutil
import sys
from pathlib import Path

AUDIO_EXTS = {'.mp3', '.wav', '.flac', '.m4a', '.aiff', '.aif', '.ogg', '.opus'}

MIX_MODELS = {                       # option value -> audio-separator model file (or MSST checkpoint)
    'htdemucs_ft': 'htdemucs_ft.yaml',   # best drums, slowest (4-model bag)
    'htdemucs':    'htdemucs.yaml',      # ~4x faster, slightly bleedier
    'htdemucs_6s': 'htdemucs_6s.yaml',   # also splits guitar + piano
    'bs_roformer_4stem': 'model_bs_roformer_ep_17_sdr_9.6568.ckpt',   # band-split, run with MSST (below)
}
# Stage-1 models run with MSST instead of audio-separator: key -> (checkpoint, config, release URL).
# ZFTurbo's 4-stem BS-RoFormer (MSST release v1.0.12, MIT; drums SDR 11.6 MUSDB / 11.3 Multisong per MSST's
# pretrained_models.md). Outputs drums, bass, other, vocals.
MSST_MIX = {
    'bs_roformer_4stem': ('model_bs_roformer_ep_17_sdr_9.6568.ckpt', 'config_bs_roformer_384_8_2_485100.yaml',
                          'https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/'),
}
DRUMSEP = 'MDX23C-DrumSep-aufr33-jarredou.ckpt'
DRUMSEP_YAML = 'config_drumsep_mdx23c.yaml'
KIT = ['kick', 'snare', 'toms', 'hh', 'ride', 'crash']
HELYX_KIT = ['kick', 'snare', 'perc', 'hh']            # Helyx's 5th stem, 'other', is music bleed: dropped
KIT_LABEL = {'hh': 'hi-hat', 'perc': 'percussion'}
MIX_ORDER = ['drums', 'bass', 'vocals', 'guitar', 'piano', 'other']
PREVIEW_SR = 44100

MODEL_DIR = Path.home() / '.drumsplit' / 'models'
XPORT_MODELS = Path.home() / 'XportStudio' / 'Cache' / 'SeparatorModels'

log = logging.getLogger('drumqueue')


def safe_name(s):
    s = re.sub(r"[^\w\-\. ()&']+", '_', s).strip(' ._')
    return s or 'track'


def _label_of(filename):
    """'input_(Drums)_htdemucs_ft.wav' -> 'drums'  (last '(...)' group)."""
    a, b = filename.rfind('('), filename.rfind(')')
    return filename[a + 1:b].strip().lower() if 0 <= a < b else None


def link_xport_drumsep():
    """Reuse the DrumSep checkpoint Xport Studio already downloaded (437 MB)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for f in (DRUMSEP, DRUMSEP_YAML):
        src, dst = XPORT_MODELS / f, MODEL_DIR / f
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy2(src, dst)


def download_msst_mix(key):
    """Fetch an MSST stage-1 checkpoint + config into MODEL_DIR (image build, or first use)."""
    import urllib.request
    ck, cf, url = MSST_MIX[key]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for f in (ck, cf):
        if not (MODEL_DIR / f).exists():
            urllib.request.urlretrieve(url + f, str(MODEL_DIR / f))


def _msst_dir():
    """MSST checkout: $MSST_DIR, /msst (the site's image), or ~/Music-Source-Separation-Training."""
    import os
    for d in (os.environ.get('MSST_DIR'), '/msst', str(Path.home() / 'Music-Source-Separation-Training')):
        if d and Path(d, 'utils', 'settings.py').exists():
            return d
    raise RuntimeError('MSST not found: set MSST_DIR to a Music-Source-Separation-Training checkout')


def ensure_ffmpeg():
    """audio-separator refuses to start without an `ffmpeg` on PATH. Use, in order: one already
    on PATH, Xport Studio's bundled copy, or the one from the imageio-ffmpeg package."""
    import os
    if shutil.which('ffmpeg'):
        return shutil.which('ffmpeg')
    cands = [XPORT_MODELS.parent / 'bin' / 'ffmpeg']
    try:
        import imageio_ffmpeg
        cands.append(Path(imageio_ffmpeg.get_ffmpeg_exe()))
    except Exception:
        pass
    for exe in cands:
        if exe.is_file() and os.access(exe, os.X_OK):
            bindir = Path.home() / '.drumsplit' / 'bin'      # PATH needs a file literally named ffmpeg
            bindir.mkdir(parents=True, exist_ok=True)
            link = bindir / 'ffmpeg'
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(exe)
            os.environ['PATH'] = f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"
            return str(link)
    return None


def friendly_error(e):
    msg = str(e).strip() or type(e).__name__
    if 'CERTIFICATE_VERIFY_FAILED' in msg or 'SSLError' in msg or 'SSL:' in msg:
        return ('Model download failed with an SSL certificate error (same thing that broke Xport\'s '
                'drum split). Turn off any VPN / web filter and retry, or run '
                '"/Applications/Python 3.11/Install Certificates.command" if you have python.org Python.')
    if 'ffmpeg' in msg.lower():
        return ('ffmpeg not found. Run "./setup.sh" again (it now installs one), then restart ./run.sh and Retry.')
    if any(k in msg for k in ('ConnectionError', 'Max retries', 'NameResolution', 'timed out')):
        return 'Could not download the model (no internet?). It only needs to download once. ' + msg[:200]
    return msg


# ------------------------------------------------------------- model cache
class Models:
    """Keeps the loaded separators between jobs, so only the first song pays the load time.
    Only touched from the single worker thread."""

    def __init__(self, work_dir, helyx=None, helyx2=None, take=''):
        """helyx: (checkpoint, config.yaml, MSST repo dir) to use our model for the kit pieces.
        helyx2 + take: best of both - the stems named in take ('kick=b,perc=b') from this second model."""
        self.work = Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.mix = self.mix_key = None
        self.kit = self.kit_key = None
        self.helyx = helyx
        self.helyx2, self.take = helyx2, take
        self.kit_names = HELYX_KIT if helyx else KIT

    def _make(self, overlap=4):
        ensure_ffmpeg()
        from audio_separator.separator import Separator
        return Separator(output_dir=str(self.work), model_file_dir=str(MODEL_DIR), output_format='WAV',
                         log_level=logging.WARNING,
                         mdxc_params={'segment_size': 256, 'override_model_segment_size': False,
                                      'batch_size': 1, 'overlap': overlap, 'pitch_shift': 0})

    def get_mix(self, key):
        if self.mix_key != key:
            cache = self.__dict__.setdefault('_mixes', {})     # every stage-1 model used stays loaded
            if key in cache:
                self.mix, self.mix_key = cache[key], key
                return self.mix
            self.mix = None
            if key in MSST_MIX:
                download_msst_mix(key)
                ck, cf, _ = MSST_MIX[key]
                s = MsstMix(MODEL_DIR / ck, MODEL_DIR / cf, self.helyx[2] if self.helyx else _msst_dir())
            else:
                s = self._make()
                s.load_model(model_filename=MIX_MODELS[key])
            self.mix, self.mix_key = s, key
            cache[key] = s
        return self.mix

    def get_kit(self, overlap):
        if self.helyx:
            if self.kit is None:
                kit = HelyxKit(*self.helyx)
                if self.helyx2:
                    kit = ComboKit(kit, HelyxKit(*self.helyx2), self.take)
                self.kit, self.kit_key = kit, overlap
            return self.kit
        if self.kit_key != overlap:
            self.kit = None
            link_xport_drumsep()
            s = self._make(overlap)
            s.load_model(model_filename=DRUMSEP)
            self.kit, self.kit_key = s, overlap
        return self.kit

    def run(self, sep, audio):
        for f in self.work.iterdir():              # leftovers from a crashed job
            if f.is_file():
                f.unlink()
        if isinstance(sep, (HelyxKit, ComboKit, MsstMix)):
            return sep.split(audio, self.work)
        out = {}
        for o in sep.separate(str(audio)):
            p = Path(o)
            if not p.is_absolute():
                p = self.work / p
            lab = _label_of(p.name)
            if lab:
                out[lab] = p
        return out


def _msst_compat(msst_dir):
    """MSST's RoFormer attention asks for sdpa_kernel(set_priority=True), torch >= 2.6 only (train/msst_patch.py)."""
    import torch
    if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) >= (2, 6):
        return
    for f in Path(msst_dir, 'models').rglob('*.py'):
        t = f.read_text()
        if 'set_priority=True' in t:
            try:
                f.write_text(t.replace(', set_priority=True)', ')'))
            except OSError:
                pass


class MsstMix:
    """A stage-1 model (full mix -> drums/bass/other/vocals) run with MSST's loader and demix."""

    def __init__(self, ckpt, config, msst_dir):
        import torch
        if str(msst_dir) not in sys.path:
            sys.path.insert(0, str(msst_dir))
        _msst_compat(msst_dir)
        from utils.settings import get_model_from_config
        model, cfg = get_model_from_config('bs_roformer', str(config))
        sd = torch.load(str(ckpt), map_location='cpu', weights_only=False)
        for k in ('state_dict', 'model_state_dict', 'state'):
            if isinstance(sd, dict) and k in sd:
                sd = sd[k]
        model.load_state_dict({k.replace('_orig_mod.', ''): v for k, v in sd.items()})
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, self.cfg = model.to(self.dev).eval(), cfg

    def split(self, audio, work):
        import numpy as np
        import soundfile as sf
        import torch
        from utils.model_utils import demix
        x, sr = sf.read(str(audio), dtype='float32', always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, 1)
        if sr != 44100:                                  # the model's rate; back to the song's rate after
            import librosa
            x = librosa.resample(x.T, orig_sr=sr, target_sr=44100).T
        with torch.inference_mode():
            res = demix(self.cfg, self.model, torch.tensor(x[:, :2].T), self.dev, 'bs_roformer')
        out = {}
        for k, y in res.items():
            y = np.asarray(y)
            if sr != 44100:
                import librosa
                y = librosa.resample(y, orig_sr=44100, target_sr=sr)
            p = Path(work) / f'{k}.wav'
            sf.write(str(p), y.T, sr, subtype='PCM_24')
            out[k] = p
        return out


class HelyxKit:
    """Our drum model (Helyx = MDX23C, Satyr / test-app = BS-RoFormer; MSST names the checkpoint file by
    model type), run with MSST's own loader and demix (the same code as eval/batch_eval.py)."""

    def __init__(self, ckpt, config, msst_dir):
        import torch
        if str(msst_dir) not in sys.path:
            sys.path.insert(0, str(msst_dir))
        from utils.settings import get_model_from_config
        self.arch = 'bs_roformer' if 'bs_roformer' in Path(ckpt).name else 'mdx23c'
        model, cfg = get_model_from_config(self.arch, str(config))
        sd = torch.load(str(ckpt), map_location='cpu', weights_only=False)
        for k in ('state_dict', 'model_state_dict', 'state'):
            if isinstance(sd, dict) and k in sd:
                sd = sd[k]
        model.load_state_dict({k.replace('_orig_mod.', ''): v for k, v in sd.items()})
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, self.cfg = model.to(self.dev).eval(), cfg

    def supports_head_selection(self, instruments):
        training = self.cfg.training
        if (self.arch != 'bs_roformer' or getattr(training, 'target_instrument', None)
                or sorted(training.instruments) != sorted(instruments)):
            return False
        try:
            return 'active_stem_ids' in inspect.signature(self.model.forward).parameters
        except (TypeError, ValueError):
            return False

    def demix(self, audio, *, outputs=None):
        """Return stem arrays and sample rate, with all heads enabled by default."""
        import numpy as np
        import soundfile as sf
        import torch
        from utils.model_utils import demix

        cfg, model = self.cfg, self.model
        if outputs is not None:
            instruments = list(cfg.training.instruments)
            indices = [i for i, name in enumerate(instruments) if name in outputs]
            cfg = copy.deepcopy(cfg)
            cfg.training.instruments = [instruments[i] for i in indices]

            class SelectedHeads(torch.nn.Module):
                def __init__(self, base_model):
                    super().__init__()
                    self.base_model = base_model

                def forward(self, audio):
                    return self.base_model(audio, active_stem_ids=indices)

            model = SelectedHeads(model).eval()

        x, sr = sf.read(str(audio), dtype='float32', always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, 1)
        with torch.inference_mode():
            res = demix(cfg, model, torch.tensor(x[:, :2].T), self.dev, self.arch)
        return {k: np.asarray(v) for k, v in res.items()}, sr

    def split(self, audio, work):
        res, sr = self.demix(audio)
        return write_kit_stems(res, sr, work)


class ComboKit:
    """Best of both (kitcombo.py): two drum models, each kit stem from the one that does it best."""

    def __init__(self, a, b, take):
        import kitcombo
        self.a, self.b, self.take = a, b, kitcombo.parse_take(take)

    def split(self, audio, work):
        import kitcombo
        primary = ('snare', 'toms', 'hh', 'cymbals')
        secondary = ('kick', 'perc')
        if (self.take == {'kick': 'b', 'perc': 'b'}
                and self.a.supports_head_selection((*primary, 'kick'))
                and self.b.supports_head_selection((*primary, *secondary, 'other'))):
            # Toms and cymbals still contribute to the final percussion WAV.
            ra, sr = self.a.demix(audio, outputs=primary)
            rb, _ = self.b.demix(audio, outputs=secondary)
        else:
            ra, sr = self.a.demix(audio)
            rb, _ = self.b.demix(audio)
        return write_kit_stems(kitcombo.combine(ra, rb, self.take), sr, work)


def write_kit_stems(res, sr, work):
    """A drum model's stems -> the site's kit (kick/snare/perc/hh WAVs): toms/cymbals fold into perc."""
    import numpy as np
    import soundfile as sf
    import kitcombo
    res = kitcombo.fold_perc(res)
    out = {}
    for k in HELYX_KIT:
        if k in res:
            p = Path(work) / f'{k}.wav'
            sf.write(str(p), np.asarray(res[k]).T, sr, subtype='PCM_24')
            out[k] = p
    return out


# ------------------------------------------------------------------ helpers
def analyze(path):
    """Filename tempo when supplied; otherwise estimate folded into 70-150. Also duration."""
    bpm, dur = None, 0.0
    try:
        import librosa
        import numpy as np
        dur = float(librosa.get_duration(path=str(path)))
        from kitmatch.groove import bpm_from_name
        named_bpm = bpm_from_name(Path(path).stem)
        if named_bpm is not None:
            return named_bpm, dur
        y, sr = librosa.load(str(path), sr=22050, mono=True, offset=min(15, dur / 4), duration=120)
        t, _ = librosa.beat.beat_track(y=y, sr=sr)
        b = float(np.atleast_1d(t)[0])
        if b > 0:
            while b < 70:
                b *= 2
            while b >= 150:
                b /= 2
            bpm = round(b, 1)
    except Exception:
        pass
    return bpm, dur


def to_wav(src, dst):
    """Hand the separator a plain 44.1k stereo WAV so mp3/m4a never need ffmpeg."""
    import librosa
    import numpy as np
    import soundfile as sf
    y, sr = librosa.load(str(src), sr=44100, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    sf.write(str(dst), y.T, sr, subtype='PCM_16')


def save_preview(src, dst):
    """Keep the stem's stereo image and audible high end in mixer previews."""
    import librosa
    import soundfile as sf
    y, _ = librosa.load(str(src), sr=PREVIEW_SR, mono=False)
    # librosa returns channels-first; soundfile writes frames-first. A mono
    # stem remains mono, while stereo stems retain both original channels.
    audio = y.T
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.suffix.lower() == '.mp3':
        sf.write(str(dst), audio, PREVIEW_SR, format='MP3', subtype='MPEG_LAYER_III',
                 compression_level=0.4, bitrate_mode='CONSTANT')
    else:
        sf.write(str(dst), audio, PREVIEW_SR, subtype='PCM_24')



def rms_db(path):
    try:
        import numpy as np
        import soundfile as sf
        y, _ = sf.read(str(path), dtype='float32')
        r = float(np.sqrt(np.mean(np.square(y)))) if y.size else 0.0
        return -120.0 if r <= 0 else round(float(20 * np.log10(r)), 1)
    except Exception:
        return None


def unique_dir(root, name):
    d, n = root / name, 2
    while d.exists():
        d, n = root / f'{name} ({n})', n + 1
    return d


# ------------------------------------------------------------------ the job
class TooLong(ValueError):
    pass


def process(job, out_root, models, stage, preview_fmt='wav', max_seconds=None):
    """Split one song. Returns fields to merge into the job record.
    preview_fmt: 'wav' for the local app, 'mp3' for the website (much smaller).
    max_seconds: refuse longer songs before any GPU work happens."""
    opts = job['opts']
    src = Path(job['src'])
    out_root = Path(out_root)
    out_dir = Path(job['out_dir']) if job.get('out_dir') else unique_dir(out_root, safe_name(Path(job['name']).stem))
    out_dir = out_root / out_dir.name
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / 'preview').mkdir(parents=True)

    stage('Reading audio')
    bpm, dur = analyze(src)
    if max_seconds and dur > max_seconds:
        raise TooLong(f'Song is {dur / 60:.1f} min; the limit is {max_seconds / 60:.0f} min.')
    wav = models.work.parent / 'input.wav'
    to_wav(src, wav)

    stage('Loading mix model' if models.mix_key != opts['model'] else 'Splitting drums from the mix')
    mix = models.get_mix(opts['model'])
    stage('Splitting drums from the mix')
    stems = models.run(mix, wav)
    wav.unlink(missing_ok=True)
    if 'drums' not in stems:
        raise RuntimeError(f'The mix model gave no drums stem (got {sorted(stems)})')
    shutil.move(str(stems.pop('drums')), out_dir / 'drums.wav')
    for lab, p in stems.items():
        if opts.get('keep_full', True):
            shutil.move(str(p), out_dir / f'{lab}.wav')
        else:
            p.unlink(missing_ok=True)

    stage('Loading kit model' if models.kit_key != opts['overlap'] else 'Splitting kit pieces')
    kit = models.get_kit(opts['overlap'])
    stage('Splitting kit pieces')
    pieces = models.run(kit, out_dir / 'drums.wav')
    for lab, p in pieces.items():
        shutil.move(str(p), out_dir / f'{lab}.wav')

    stage('Making previews')
    out = []
    kit_names = getattr(models, 'kit_names', KIT)
    for name in kit_names + MIX_ORDER:
        f = out_dir / f'{name}.wav'
        if not f.exists():
            continue
        pv = f'{name}.{preview_fmt}'
        save_preview(f, out_dir / 'preview' / pv)
        level = rms_db(f)
        out.append(dict(name=f.name, preview=pv, stem=name, label=KIT_LABEL.get(name, name),
                        group='kit' if name in kit_names else 'mix',
                        quiet=bool(level is not None and level < -60), db=level))
    # kit stems: judge by the loud hits, not the song-wide average (a sparse kick stem isn't silent), and call
    # a stem that only holds bleed from the others silent too - the kit maker skips exactly these
    try:
        import numpy as np, soundfile as sf
        sys.path.insert(0, str(Path(__file__).resolve().parent / 'kitmatch'))
        import clean as _kc
        gone = _kc.silent_stems({o['stem']: sf.read(str(out_dir / o['name']), dtype='float32')[0]
                                 for o in out if o['group'] == 'kit'})
        for o in out:
            if o['group'] == 'kit':
                o['quiet'] = o['stem'] in gone
    except Exception:
        pass
    missing = [k for k in kit_names if not (out_dir / f'{k}.wav').exists()]
    note = f'Missing kit pieces: {", ".join(missing)}' if missing else ''

    stage('Making one-shots')
    shots = []
    try:                                       # a nice extra; never fail the split over it
        song = safe_name(Path(job['name']).stem)[:60]
        say = lambda line: stage(f'Making one-shots — {line}')   # noqa: E731
        if getattr(models, 'helyx', None):     # Helyx stems: average every hit, snare+perc read together
            kd = str(Path(__file__).resolve().parent / 'kitmatch')
            if kd not in sys.path:
                sys.path.insert(0, kd)
            import clean
            made = clean.write_kit(out_dir, out_dir / 'one-shots', prefix=f'{song} - ', log=say,
                                   ref=Path(kd) / 'soundid_ref.npz')
        else:
            import oneshots
            made = oneshots.make_kit(out_dir, out_dir / 'one-shots', prefix=f'{song} - ', log=say)
        shots = [dict(name=r['name'], label=r['label'], piece=r['piece'], seconds=r['seconds'],
                      count=r['count']) for r in made]
    except Exception as e:
        print(f'one-shots failed: {type(e).__name__}: {e}', flush=True)
    groove = next((f.name for f in sorted((out_dir / 'one-shots').glob('*Groove.mid'))), None) \
        if (out_dir / 'one-shots').exists() else None
    loops = []                                 # bar-aligned loops (kitmatch write_loops), previewed on the page
    for f in sorted((out_dir / 'one-shots').glob('* loop *bars).wav')) if (out_dir / 'one-shots').exists() else []:
        m = re.search(r'((?:Kick|Snare-Perc|Hats)(?: \d+)?|[^-]+?) loop (?:([\d.]+) BPM )?\((\d+) bars?\)\.wav$', f.name)  # kitmatch LOOP_NAME (+ ' 2': a second groove)
        if m:
            loops.append(dict(name=f.name, label=m.group(1).strip() + ' loop', bars=int(m.group(3)),
                              bpm=float(m.group(2)) if m.group(2) else None))
    return dict(stems=out, shots=shots, loops=loops, groove=groove, out_dir=out_dir.name, bpm=bpm,
                duration=round(dur, 1), note=note)


def separator_available():
    import importlib.util
    try:
        return importlib.util.find_spec('audio_separator') is not None
    except Exception:
        return False


if __name__ == '__main__':
    print('engine ok; python', sys.version.split()[0])
