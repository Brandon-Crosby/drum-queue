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


if __name__ == '__main__':
    unittest.main()
