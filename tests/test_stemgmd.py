"""train/stemgmd.py: reading files out of a split zip by byte ranges, what gets picked, the folder made."""
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
import stemgmd  # noqa: E402

INSTS = ['kick', 'snare', 'hihat_closed', 'hihat_open', 'low_tom', 'mid_tom', 'hi_tom', 'crash', 'ride']


def wav_bytes(seconds=1.0, at=0.1):
    x = np.zeros((int(44100 * seconds), 2), np.float32)
    x[int(44100 * at):int(44100 * at) + 50] = 0.5
    b = io.BytesIO()
    sf.write(b, x, 44100, format='WAV', subtype='PCM_16')
    return b.getvalue()


def names():
    out = ['StemGMD/info.csv']
    for sess, perf in (('session1', '51_rock-shuffle_125_beat_4-4'), ('session1', '4_jazz-funk_116_beat_4-4'),
                       ('session2', '7_funk-groove7_95_fill_4-4'), ('eval_session', '8_rock-groove8_65_beat_4-4')):
        for kit in ('heavy', 'portland', 'retro_rock'):
            out += [f'StemGMD/audio/drummer1/{sess}/{kit}/{i}/{perf}.wav' for i in INSTS]
    return out


class SplitZip(unittest.TestCase):
    def test_reads_files_across_pieces(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
            for n in names()[:12]:
                with z.open(n, 'w', force_zip64=True) as f:
                    f.write(wav_bytes() if n.endswith('.wav') else b'drummer,session\n')
        data = buf.getvalue()
        cuts = [0, len(data) // 3, 2 * len(data) // 3, len(data)]          # 3 pieces, like z01, z02, .zip
        pieces = {f'p{i}': data[cuts[i]:cuts[i + 1]] for i in range(3)}
        reads = []

        def fetch(url, off, n):
            reads.append(n)
            return pieces[url][off:off + n]
        rz = stemgmd.RemoteZip([(k, len(v)) for k, v in pieces.items()], fetch=fetch)
        ents = rz.entries()
        self.assertEqual([e['name'] for e in ents], names()[:12])
        for e in ents:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                self.assertEqual(rz.get(e), z.read(e['name']), e['name'])
        self.assertLess(max(reads), len(data))                              # never the whole archive


class Picking(unittest.TestCase):
    def entries(self):
        return [dict(name=n, csize=10) for n in names()]

    def test_roles_styles(self):
        self.assertEqual(stemgmd.stem_role('hihat_open'), 'hh')
        self.assertEqual({stemgmd.stem_role(t) for t in ('low_tom', 'mid_tom', 'hi_tom')}, {'toms'})
        self.assertEqual({stemgmd.stem_role('crash'), stemgmd.stem_role('ride')}, {'cymbals'})
        self.assertEqual(stemgmd.style_of('91_neworleans-funk_93_beat_4-4'), 'neworleans')
        self.assertIsNone(stemgmd.parse_path('StemGMD/midi/drummer1/session1/x.mid'))

    def test_plan_by_kit_names(self):
        todo = stemgmd.plan(self.entries(), styles=('rock', 'funk'), kits=('heavy', 'retro'))
        got = sorted(n for n, _ in todo)
        self.assertEqual(len(got), 4)                                       # rock + funk takes x 2 kits
        self.assertTrue(all('jazz' not in n and 'eval' not in n and 'portland' not in n for n in got))
        files = dict(todo)[got[0]]
        self.assertEqual(len(files['toms']), 3)
        self.assertEqual(len(files['hh']), 2)
        self.assertEqual(stemgmd.download_size(todo), 4 * 9 * 10)

    def test_plan_by_count_is_stable_and_eval_only(self):
        a = stemgmd.plan(self.entries(), styles=('rock',), kits=2)
        self.assertEqual(a, stemgmd.plan(self.entries(), styles=('rock',), kits=2))
        self.assertEqual(len(a), 2)
        ev = stemgmd.plan(self.entries(), styles=('rock',), kits=3, eval_only=True)
        self.assertTrue(ev and all('eval_session' in n for n, _ in ev))


class Convert(unittest.TestCase):
    def test_convert_writes_training_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            files = {}
            for i, (role, name) in enumerate([('kick', 'kick'), ('snare', 'snare'), ('hh', 'hihat_closed'),
                                              ('toms', 'low_tom'), ('toms', 'hi_tom'), ('cymbals', 'ride')]):
                p = t / f'{name}.wav'
                p.write_bytes(wav_bytes(6, at=i))
                files.setdefault(role, []).append(str(p))
            secs = stemgmd.convert(files, t / 'out')
            self.assertAlmostEqual(secs, 6, places=2)
            for k in ('kick', 'snare', 'hh', 'toms', 'cymbals', 'other_drums', 'perc_only'):
                self.assertTrue((t / 'out' / f'{k}.flac').exists(), k)
            toms, _ = sf.read(str(t / 'out' / 'toms.flac'))
            self.assertGreater(np.abs(toms[44100 * 3:44100 * 3 + 100]).max(), 0.1)
            self.assertGreater(np.abs(toms[44100 * 4:44100 * 4 + 100]).max(), 0.1)
            od, _ = sf.read(str(t / 'out' / 'other_drums.flac'))
            self.assertGreater(np.abs(od[44100 * 5:44100 * 5 + 100]).max(), 0.1)

    def test_live_test_beat(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            files = {}
            for i, role in enumerate(('kick', 'snare', 'hh', 'toms', 'cymbals')):
                p = t / f'{role}.wav'
                p.write_bytes(wav_bytes(30, at=i + 1))
                files[role] = [str(p)]
            stemgmd.convert(files, t / 'stems')
            music = t / 'rock' / 'rest.flac'
            music.parent.mkdir()
            sf.write(str(music), np.full((44100 * 7, 2), 0.05, np.float32), 44100)
            secs = stemgmd.live_beat(t / 'stems', music, t / 'beat (live)', seconds=20)
            self.assertAlmostEqual(secs, 20, places=1)
            out = t / 'beat (live)'
            for k in ('mix', 'kick', 'snare', 'hh', 'toms', 'cymbals', 'other_drums', 'perc_only', 'rest'):
                self.assertTrue((out / f'{k}.flac').exists(), k)
            mix, _ = sf.read(str(out / 'mix.flac'))
            parts = sum(sf.read(str(out / f'{k}.flac'))[0] for k in ('kick', 'snare', 'hh', 'other_drums', 'rest'))
            np.testing.assert_allclose(mix, parts, atol=1e-4)            # the answer key adds up to the mix
            self.assertLessEqual(np.abs(mix).max(), 0.9 + 1e-4)
            self.assertTrue(json.loads((out / 'roles.json').read_text())['test_only'])


class LivePick(unittest.TestCase):
    def test_only_held_out_long_beats_one_per_kit(self):
        ents = []
        for i, perf in enumerate(('1_rock-a_100_beat_4-4', '2_funk-b_95_beat_4-4', '3_rock-c_90_fill_4-4')):
            for kit in ('heavy', 'socal', 'roots'):
                for sess, secs in (('eval_session', 40 - i), ('session1', 60)):
                    ents += [dict(name=f'StemGMD/audio/drummer1/{sess}/{kit}/{inst}/{perf}.wav', csize=1,
                                  usize=int(secs * 44100 * 4)) for inst in ('kick', 'snare', 'hihat_closed')]
        got = stemgmd.pick_live(ents, n=8)
        self.assertEqual(len(got), 2)                                    # 2 eval beats (the fill is out)
        self.assertTrue(all('eval_session' in n and '_beat_' in n for n, _ in got))
        self.assertEqual(len({n.split('__')[1] for n, _ in got}), 2)     # different kits


if __name__ == '__main__':
    unittest.main()
