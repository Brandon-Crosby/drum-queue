"""Album uploads: up to 20 songs in, one kit out (team only for now)."""
import io
import os
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'web/backend')]
import service  # noqa: E402

TEAM = 'team-code-123'
ENV = {'MIX_CHOICES': 'htdemucs_ft,bs_roformer_4stem', 'KIT_CHOICES': 'best-of-both,helyx-10',
       'TEAM_CODE': TEAM, 'ALBUM_GPUS': '1', 'ALBUM_MAX_SONGS': '20'}


class Album(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        self.env = patch.dict(os.environ, ENV); self.env.start()
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.store = service.MemoryStore()
        self.submitted, self.commits = [], []
        self.client = TestClient(service.create_app(self.root, self.store, submit=self.submitted.append,
                                                    commit=lambda: self.commits.append(1)))

    def tearDown(self):
        self.env.stop(); self.tmp.cleanup()

    def album(self, songs=3, name='Peach Season', team=TEAM, **kw):
        return self.client.post('/api/albums', data={'team': team, 'name': name, 'songs': songs,
                                                     'mix': 'bs_roformer_4stem', 'kit': 'best-of-both', **kw})

    def upload(self, aid, title, team=TEAM):
        return self.client.post('/api/jobs', files={'file': (f'{title}.wav', b'RIFF0000WAVE', 'audio/wav')},
                                data={'team': team, 'album': aid})

    def make(self, n=3):
        aid = self.album(n).json()['id']
        return aid, [self.upload(aid, f'Song {i + 1}').json()['id'] for i in range(n)]

    def finish(self, jid, piece_files=()):
        """Pretend the GPU split jid (with these one-shots), then do what the GPU container does next."""
        j = self.store.get(f'job:{jid}')
        song = Path(j['name']).stem
        d = self.root / 'jobs' / jid / 'out' / song / 'one-shots'
        d.mkdir(parents=True, exist_ok=True)
        shots = []
        for piece, label in piece_files:
            name = f'{song} - {label}.wav'
            (d / name).write_bytes(b'RIFF' + name.encode())
            shots.append({'name': name, 'label': label, 'piece': piece})
        loop = f'{song} - Hats loop 115 BPM (4 bars).wav'
        (d / loop).write_bytes(b'loop')
        (d / f'{song} - Groove.mid').write_bytes(b'MThd')
        service.update_job(self.store, jid, status='done', out_dir=song, shots=shots, groove=f'{song} - Groove.mid',
                           loops=[{'name': loop, 'label': 'Hats loop', 'bars': 4, 'bpm': 115.0}])
        service.album_feed(self.store, j['album'], self.submitted.append, 1)


class AlbumTests(Album):
    def test_songs_split_one_at_a_time(self):
        aid, ids = self.make(3)
        self.assertEqual(self.submitted, [ids[0]], 'only the first song is on a GPU; the public keeps the other')
        self.assertTrue(self.store.get(f'job:{ids[1]}')['held'])
        self.assertEqual(self.client.get(f'/api/jobs/{ids[1]}').json()['stage'], service.ALBUM_WAIT)
        self.assertTrue(self.commits, 'uploads are made visible to the GPU containers')
        self.finish(ids[0])
        self.assertEqual(self.submitted, ids[:2])
        self.finish(ids[1]); self.finish(ids[2])
        self.assertEqual(self.submitted, ids)

    def test_album_picks_the_models(self):
        aid, ids = self.make(2)
        j = self.store.get(f'job:{ids[1]}')
        self.assertEqual((j['mix'], j['kit'], j['team'], j['album']), ('bs_roformer_4stem', 'best-of-both', True, aid))

    def test_waiting_songs_are_not_timed_out(self):
        aid, ids = self.make(2)
        service.update_job(self.store, ids[1], created=time.time() - 3600)
        self.assertEqual(self.client.get(f'/api/jobs/{ids[1]}').json()['status'], 'queued')

    def test_a_failed_or_cancelled_song_frees_its_turn(self):
        aid, ids = self.make(3)
        self.client.post(f'/api/jobs/{ids[0]}/cancel')
        self.assertEqual(self.submitted, ids[:2])

    def test_status(self):
        aid, ids = self.make(2)
        self.finish(ids[0], [('kick', 'Kick 1')])
        a = self.client.get(f'/api/albums/{aid}').json()
        self.assertEqual((a['name'], a['expected']), ('Peach Season', 2))
        self.assertEqual([(s['name'], s['status'], s['shots'], s['loops']) for s in a['songs']],
                         [('Song 1.wav', 'done', 1, 1), ('Song 2.wav', 'queued', 0, 0)])

    def test_kit_zip(self):
        aid, ids = self.make(2)
        self.finish(ids[0], [('kick', 'Kick 1'), ('snare', 'Snare 1'), ('perc', 'Perc 1'), ('hh', 'Hats 1')])
        self.finish(ids[1], [('kick', 'Kick 1'), ('kick', 'Kick 2'), ('toms', 'Tom 1')])
        r = self.client.get(f'/api/albums/{aid}/zip', params={'name': 'My Kit: Vol/1'})
        self.assertEqual(r.status_code, 200)
        self.assertIn('My%20Kit%20Vol%201.zip', r.headers['content-disposition'])
        names = sorted(zipfile.ZipFile(io.BytesIO(r.content)).namelist())
        self.assertEqual(names, [
            'My Kit Vol 1/Hats/Song 1 - Hats 1.wav',
            'My Kit Vol 1/Kick/Song 1 - Kick 1.wav',
            'My Kit Vol 1/Kick/Song 2 - Kick 1.wav',
            'My Kit Vol 1/Kick/Song 2 - Kick 2.wav',
            'My Kit Vol 1/Loops/Song 1 - Hats loop 115 BPM (4 bars).wav',
            'My Kit Vol 1/Loops/Song 2 - Hats loop 115 BPM (4 bars).wav',
            'My Kit Vol 1/MIDI/Song 1 - Groove.mid',
            'My Kit Vol 1/MIDI/Song 2 - Groove.mid',
            'My Kit Vol 1/Percussion/Song 1 - Perc 1.wav',
            'My Kit Vol 1/Snare/Song 1 - Snare 1.wav',
            'My Kit Vol 1/Toms/Song 2 - Tom 1.wav',
        ])

    def test_kit_zip_default_name_and_partial(self):
        aid, ids = self.make(2)
        self.assertEqual(self.client.get(f'/api/albums/{aid}/zip').status_code, 409)   # nothing done yet
        self.finish(ids[0], [('kick', 'Kick 1')])
        names = zipfile.ZipFile(io.BytesIO(self.client.get(f'/api/albums/{aid}/zip').content)).namelist()
        self.assertIn('Peach Season/Kick/Song 1 - Kick 1.wav', names)

    def test_same_title_twice(self):
        aid = self.album(2).json()['id']
        ids = [self.upload(aid, 'Intro').json()['id'] for _ in range(2)]
        for jid in ids:
            self.finish(jid, [('kick', 'Kick 1')])
        names = zipfile.ZipFile(io.BytesIO(self.client.get(f'/api/albums/{aid}/zip').content)).namelist()
        self.assertIn('Peach Season/Kick/Intro - Kick 1.wav', names)
        self.assertIn('Peach Season/Kick/Intro - Kick 1 (2).wav', names)

    def test_limits(self):
        self.assertEqual(self.album(21).status_code, 400)
        self.assertEqual(self.album(1).status_code, 400)
        aid, ids = self.make(2)
        self.assertEqual(self.upload(aid, 'one too many').status_code, 400)

    def test_team_only(self):
        self.assertEqual(self.album(team='').status_code, 403)
        aid = self.album().json()['id']
        self.assertEqual(self.upload(aid, 'x', team='').status_code, 403)
        self.assertEqual(self.upload('0' * 16, 'x').status_code, 403)

    def test_album_creation_needs_the_bot_check_songs_dont(self):
        with patch.object(service, 'verify_turnstile', return_value=(False, 'missing-input-response')):
            self.assertEqual(self.album().status_code, 403)
        aid = self.album().json()['id']
        with patch.object(service, 'verify_turnstile', return_value=(False, 'missing-input-response')):
            self.assertEqual(self.upload(aid, 'Song').status_code, 200)

    def test_cleanup_drops_old_albums(self):
        aid, ids = self.make(2)
        a = self.store.get(f'album:{aid}'); a['created'] -= 25 * 3600; self.store.put(f'album:{aid}', a)
        service.cleanup(self.root, self.store, 24)
        self.assertEqual(self.client.get(f'/api/albums/{aid}').status_code, 404)


if __name__ == '__main__':
    unittest.main()
