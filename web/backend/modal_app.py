"""modal_app.py - runs the website's backend on Modal (GPU billed per second, $0 when idle).

  modal deploy web/backend/modal_app.py

Pieces:
  api        CPU web server (FastAPI, from service.py). Takes uploads, reports status, serves files.
  Splitter   L4 GPU worker. Runs engine.py: Demucs -> Helyx (our fine-tuned MDX23C). Models are baked
             into the image: Helyx is copied from the training volume at deploy time, so later training
             runs never change the live model - redeploy to pick up a new one (HELYX_RUN).
  cleanup    Every hour: deletes splits older than KEEP_HOURS.

State: a modal.Volume holds files, a modal.Dict holds job records and daily counters.
Secrets (modal secret create drumsplit-secrets ...): PROXY_SECRET, IP_SALT, TURNSTILE_SECRET.
                 drumsplit-team: TEAM_CODE (the beta team link; kept splits land in /team on the volume).
"""
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

# ---- knobs ---------------------------------------------------------------
MIX_MODEL = 'htdemucs_ft'      # 'htdemucs' is ~4x cheaper per song, slightly bleedier drums
HELYX_RUN = 'runs/helyx-4'     # kit model: this run's last_mdx23c.ckpt on the drumsplit-train volume;
                               # '' = back to the public MDX23C DrumSep (kick/snare/toms/hh/ride/crash)
# Staging (a full test copy: own app, storage and job list; see web/DEPLOY.md "Staging"):
#   DRUMSPLIT_STAGE=staging modal deploy web/backend/modal_app.py
# and to try a new model there first:  DRUMSPLIT_HELYX=runs/helyx-6 (same command).
# A checkpoint file works too (Satyr, test-app): DRUMSPLIT_HELYX=runs/test-app/model_bs_roformer_test_app.ckpt
# Best of both (kitcombo.py): a second model and the stems taken from it, e.g.
#   DRUMSPLIT_HELYX2=runs/satyr-5/model_bs_roformer_ep_18_sdr_5.5479.ckpt DRUMSPLIT_TAKE=perc=b
# Stage 1 the same way: DRUMSPLIT_MIX=bs_roformer_4stem (engine.MIX_MODELS; band-split, MIT) - A/B on staging first.
# Both are baked into the containers' environment, so code running in the cloud resolves the same names.
STAGE = os.environ.get('DRUMSPLIT_STAGE', '').strip()
if STAGE not in ('', 'staging'):
    raise SystemExit(f"DRUMSPLIT_STAGE must be empty (live site) or 'staging', not {STAGE!r}")
HELYX_RUN = os.environ.get('DRUMSPLIT_HELYX') or os.environ.get('HELYX_RUN') or HELYX_RUN
HELYX2_RUN = os.environ.get('DRUMSPLIT_HELYX2') or os.environ.get('HELYX2_RUN') or ''
KIT_TAKE = os.environ.get('DRUMSPLIT_TAKE') or os.environ.get('KIT_TAKE') or ''
if HELYX2_RUN and not HELYX_RUN:
    raise SystemExit('DRUMSPLIT_HELYX2 needs DRUMSPLIT_HELYX (model a)')
MIX_MODEL = os.environ.get('DRUMSPLIT_MIX') or os.environ.get('MIX_MODEL') or MIX_MODEL
# The team (?team= link) can pick stage 1 per upload; MIX_MODEL (first) is the default and the public's.
MIX_CHOICES = [MIX_MODEL] + [m for m in ('htdemucs_ft', 'bs_roformer_4stem') if m != MIX_MODEL]
MSST_COMMIT = '1d4b3c431b37de696b3795ed2018493aacba946f'   # same code that trained and graded Helyx
HELYX_DIR = '/models/helyx'
HELYX2_DIR = '/models/helyx2'
# Drum models (stage 2) the TEAM can pick per upload, to A/B them on real songs: name -> (model a, model b,
# stems taken from b; see kitcombo.py). The public always gets the site's own model above (HELYX_RUN ...),
# which is listed first under its run name. Each is baked into the image; one is loaded the first time a
# team upload asks for it. Turn the picker off with DRUMSPLIT_TEAM_KITS='' (or list some names).
KIT_OPTIONS = {
    'helyx-10': ('runs/helyx-10', '', ''),
    'test-app': ('runs/test-app/model_bs_roformer_test_app.ckpt', '', ''),
    'best-of-both': ('runs/test-app/model_bs_roformer_test_app.ckpt',
                     'runs/satyr-5/model_bs_roformer_ep_18_sdr_5.5479.ckpt', 'perc=b'),
    # v2 (Dec 7, 2026): only perc from satyr-5. Its kick dropped live kicks (Motown kit: 6 of 89 found; live
    # drums 78% of kicks) where test-app's found 100%; on Brando's 24 beats the two kicks score the same.
}
KITS_DIR = '/models/kits'


def _kit_name(a, b, take):
    """The site model's name for the picker: the KIT_OPTIONS entry it matches, else its run folder."""
    for name, opt in KIT_OPTIONS.items():
        if opt == (a, b or '', take or ''):
            return name
    run = lambda r: Path(r).parent.name if r.endswith('.ckpt') else Path(r).name   # noqa: E731
    return run(a) + (f'+{run(b)}' if b else '')


SITE_KIT = _kit_name(HELYX_RUN, HELYX2_RUN, KIT_TAKE) if HELYX_RUN else ''
_team = os.environ.get('DRUMSPLIT_TEAM_KITS')
TEAM_KITS = [k for k in (KIT_OPTIONS if _team is None else [x.strip() for x in _team.split(',') if x.strip()])
             if k in KIT_OPTIONS and k != SITE_KIT] if SITE_KIT else []
KIT_CHOICES = [SITE_KIT] + TEAM_KITS if TEAM_KITS else []
# Tried in order; Modal uses whichever has capacity (a lone 'L4' can sit in a queue for minutes).
# L4 ~$0.00022/s, A10 ~$0.00031/s (faster), T4 ~$0.00016/s (slower) - similar cost per song.
# L40S / A100 cost ~3-5x per second but finish faster; they're only used when the cheap ones are
# all taken, so a busy hour costs a few cents more instead of leaving visitors stuck in the queue.
GPU = ['L4', 'A10', 'T4', 'L40S', 'A100-40GB']
MAX_GPUS = 2                   # most songs splitting at once; extra jobs wait in line
MAX_MINUTES = 8
KEEP_HOURS = 24
PUBLIC_ENV = dict(MAX_MINUTES=str(MAX_MINUTES), KEEP_HOURS=str(KEEP_HOURS),
                  LIMIT_PER_IP='3', DAILY_CAP='300', MAX_UPLOAD_MB='50')
if STAGE:                      # testing shares the Modal budget with the live site: keep it small
    MAX_GPUS = 1
    PUBLIC_ENV.update(LIMIT_PER_IP='15', DAILY_CAP='15')
PUBLIC_ENV['DRUMSPLIT_STAGE'] = STAGE
PUBLIC_ENV['MIX_CHOICES'] = ','.join(MIX_CHOICES)
PUBLIC_ENV['KIT_CHOICES'] = ','.join(KIT_CHOICES)
SUFFIX = f'-{STAGE}' if STAGE else ''
# --------------------------------------------------------------------------

app = modal.App('drumsplit' + SUFFIX)
vol = modal.Volume.from_name('drumsplit-data' + SUFFIX, create_if_missing=True)
kv = modal.Dict.from_name('drumsplit-state' + SUFFIX, create_if_missing=True)
secrets = [modal.Secret.from_name('drumsplit-secrets')]
# TEAM_CODE for the beta team link (service.Settings.team_code). Create once:
#   modal secret create drumsplit-team TEAM_CODE=<a long random code>
team_secret = [modal.Secret.from_name('drumsplit-team')]
train_vol = modal.Volume.from_name('drumsplit-train')


def _download_models():
    """Runs once at image build, so containers start with both models on disk."""
    import engine
    from audio_separator.separator import Separator
    engine.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    s = Separator(model_file_dir=str(engine.MODEL_DIR), output_dir='/tmp')
    for m in MIX_CHOICES:                            # every stage-1 model the team can pick
        if m in engine.MSST_MIX:                     # band-split, run with MSST
            engine.download_msst_mix(m)
        else:
            s.download_model_files(engine.MIX_MODELS[m])
    s.download_model_files(engine.DRUMSEP)


def _copy_one(run, dst):
    """A run folder (its last_mdx23c.ckpt) or a checkpoint file, plus the config.yaml beside it. The file
    keeps its name: engine.HelyxKit reads the model type (mdx23c / bs_roformer) from it."""
    import shutil
    src = Path('/train') / run
    ck = src if src.suffix == '.ckpt' else src / 'last_mdx23c.ckpt'
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(ck, dst / ck.name)
    shutil.copy(ck.parent / 'config.yaml', dst / 'config.yaml')
    print(f'drum model from {ck}: {(dst / ck.name).stat().st_size / 1e6:.0f} MB')


def _copy_helyx():
    """Image build: copy the chosen drum model(s) + config out of the training volume, and every model the
    team can pick (one copy per checkpoint, shared by the options that use it)."""
    if HELYX_RUN:
        _copy_one(HELYX_RUN, HELYX_DIR)
    if HELYX2_RUN:
        _copy_one(HELYX2_RUN, HELYX2_DIR)
    for name in TEAM_KITS:
        for run in KIT_OPTIONS[name][:2]:
            if run and not Path(_kit_dir(run)).exists():
                _copy_one(run, _kit_dir(run))


def _kit_dir(run):
    return f"{KITS_DIR}/{run.replace('/', '__')}"


def _kit_model(d):
    """(checkpoint, config, MSST dir) of a model copied by _copy_one."""
    return (str(next(Path(d).glob('*.ckpt'))), f'{d}/config.yaml', '/msst')


# Names one-shots (Snare, Clap, Cowbell...) by the one-shot library they sound like. Built on the Mac
# with kitmatch/soundid.py build; fingerprints and categories only. Missing = generic names.
SOUNDID_REF = next((p for p in (Path.home() / 'DrumSplits' / 'soundmatch' / 'soundid_ref.npz',
                                 Path.home() / 'DrumSplits' / 'Helyx' / 'soundmatch' / 'soundid_ref.npz')   # moved Nov 2026
                    if p.exists()), Path.home() / 'DrumSplits' / 'soundmatch' / 'soundid_ref.npz')

gpu_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('ffmpeg', 'libsndfile1')
    .uv_pip_install('audio-separator[gpu]==0.44.2', 'librosa==0.10.2.post1',   # 1.0 breaks audio-separator
                    'soundfile', 'audioread', 'mutagen',
                    'fastapi', 'python-multipart')
    .env(PUBLIC_ENV)
    .add_local_file(REPO / 'engine.py', '/root/engine.py', copy=True)
    .add_local_file(REPO / 'oneshots.py', '/root/oneshots.py', copy=True)
    .add_local_file(REPO / 'kitmatch' / 'clean.py', '/root/kitmatch/clean.py', copy=True)
    .add_local_file(REPO / 'kitmatch' / 'hits.py', '/root/kitmatch/hits.py', copy=True)
    .add_local_file(REPO / 'kitmatch' / 'soundmatch.py', '/root/kitmatch/soundmatch.py', copy=True)
    .add_local_file(REPO / 'kitmatch' / 'soundid.py', '/root/kitmatch/soundid.py', copy=True)
    .add_local_file(REPO / 'kitmatch' / 'groove.py', '/root/kitmatch/groove.py', copy=True)
    .add_local_file(REPO / 'kitmatch' / 'junk.py', '/root/kitmatch/junk.py', copy=True)
    .add_local_file(REPO / 'kitcombo.py', '/root/kitcombo.py', copy=True)
    .add_local_file(HERE / 'service.py', '/root/service.py', copy=True)
    .env({'MIX_MODEL': MIX_MODEL})                 # the build container re-reads MIX_MODEL from this
    .run_function(_download_models)
    .apt_install('git')
    .run_commands('git clone -q https://github.com/ZFTurbo/Music-Source-Separation-Training /msst && '
                  f'cd /msst && git checkout -q {MSST_COMMIT}')
    .uv_pip_install('ml_collections', 'omegaconf', 'pyyaml', 'tqdm')
    .env({'HELYX_RUN': HELYX_RUN, 'HELYX2_RUN': HELYX2_RUN, 'KIT_TAKE': KIT_TAKE,   # a change forces a fresh copy
          'DRUMSPLIT_TEAM_KITS': ','.join(TEAM_KITS)})
    .run_function(_copy_helyx, volumes={'/train': train_vol})
)
if SOUNDID_REF.exists():
    gpu_image = gpu_image.add_local_file(SOUNDID_REF, '/root/kitmatch/soundid_ref.npz', copy=True)

web_image = (
    modal.Image.debian_slim(python_version='3.11')
    .uv_pip_install('fastapi[standard]', 'python-multipart', 'mutagen')
    .env(PUBLIC_ENV)
    # copy=True bakes service.py into the image. Mounted at container start instead, the hourly cleanup
    # failed with "No module named 'service'" (Dec 5, 2026) while the same file reached the web server.
    .add_local_file(HERE / 'service.py', '/root/service.py', copy=True)
)


class DictStore:
    """service.py's store interface on top of modal.Dict."""

    def __init__(self, d):
        self.d = d

    def get(self, k, default=None):
        return self.d.get(k, default)

    def put(self, k, v):
        self.d[k] = v

    def pop(self, k):
        try:
            self.d.pop(k)
        except KeyError:
            pass

    def keys(self):
        return list(self.d.keys())


@app.cls(image=gpu_image, gpu=GPU, volumes={'/data': vol}, secrets=secrets, timeout=900,
         max_containers=MAX_GPUS, scaledown_window=90)
class Splitter:
    @modal.enter()
    def load(self):
        import engine
        helyx = _kit_model(HELYX_DIR) if HELYX_RUN else None
        helyx2 = _kit_model(HELYX2_DIR) if HELYX2_RUN else None
        self.models = engine.Models('/tmp/dq/work', helyx=helyx, helyx2=helyx2, take=KIT_TAKE)
        for m in reversed(MIX_CHOICES):         # warm every stage-1 model (default last = current)
            self.models.get_mix(m)
        self.models.get_kit(4)
        self.team_models = {}                   # drum models the team picked, loaded on first use

    def _models_for(self, kit):
        """engine.Models for a team-picked drum model; the site's own for anything else. They share the
        stage-1 models already loaded (engine.Models keeps those in _mixes)."""
        import engine
        if not kit or kit == SITE_KIT or kit not in TEAM_KITS:
            return self.models
        if kit not in self.team_models:
            a, b, take = KIT_OPTIONS[kit]
            m = engine.Models('/tmp/dq/work', helyx=_kit_model(_kit_dir(a)),
                              helyx2=_kit_model(_kit_dir(b)) if b else None, take=take)
            m.__dict__['_mixes'] = self.models.__dict__.setdefault('_mixes', {})
            self.team_models[kit] = m
        return self.team_models[kit]

    @modal.method()
    def split(self, jid: str):
        import service
        vol.reload()
        try:
            kit = (DictStore(kv).get(f'job:{jid}') or {}).get('kit')     # a team upload may pick the drum model
            service.run_job(jid, '/data', DictStore(kv), self._models_for(kit), MIX_MODEL, MAX_MINUTES * 60,
                            publish=vol.commit)
        finally:
            vol.commit()
            album = (DictStore(kv).get(f'job:{jid}') or {}).get('album')
            if album:                           # an album song finished: start the album's next one
                try:
                    service.album_feed(DictStore(kv), album, lambda n: Splitter().split.spawn(n).object_id,
                                       int(os.environ.get('ALBUM_GPUS', '1')))
                except Exception as e:
                    print(f'album {album}: could not start the next song: {e!r}', flush=True)


@app.function(image=web_image, volumes={'/data': vol}, secrets=secrets + team_secret, scaledown_window=300,
              timeout=1800)                     # a full split's zip is a few hundred MB on a slow connection
@modal.concurrent(max_inputs=40)
@modal.asgi_app()
def api():
    import service

    def submit(jid):
        vol.commit()                            # make the upload visible to the GPU container
        return Splitter().split.spawn(jid).object_id

    def cancel(call_id):
        modal.FunctionCall.from_id(call_id).cancel()

    def refresh():
        try:
            vol.reload()
        except Exception:                       # reload refuses while files are open; retry next time
            pass

    return service.create_app('/data', DictStore(kv), submit, refresh=refresh, cancel=cancel, commit=vol.commit)


@app.function(image=web_image, volumes={'/data': vol}, secrets=secrets, schedule=modal.Period(hours=1))
def cleanup():
    import service
    vol.reload()
    n = service.cleanup('/data', DictStore(kv), KEEP_HOURS)
    vol.commit()
    print(f'removed {n} old splits')


@app.function(image=web_image, secrets=secrets)
def stats(days: int = 14):
    """Daily split counts:  modal run web/backend/modal_app.py::stats   (add --days 30 for more)"""
    import service
    print(service.stats_report(DictStore(kv), days))
