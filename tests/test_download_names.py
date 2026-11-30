"""Team splits carry their setup (stage 1 + drum model) in every download name; public ones don't."""
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'web/backend')]
import service  # noqa: E402

JID = '0123456789abcdef'


class DownloadNameTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        self.td = tempfile.TemporaryDirectory()
        out = Path(self.td.name) / 'jobs' / JID / 'out' / 'song'
        (out / 'one-shots').mkdir(parents=True)
        (out / 'kick.wav').write_bytes(b'RIFF')
        (out / 'one-shots' / 'song - Kick 1.wav').write_bytes(b'RIFF')
        (out / 'one-shots' / 'song - Hats loop 115 BPM (4 bars).wav').write_bytes(b'RIFF')
        (out / 'one-shots' / 'song - Groove.mid').write_bytes(b'MThd')
        self.store = service.MemoryStore()
        with patch.dict(os.environ, {'TEAM_CODE': 'x'}):
            self.client = TestClient(service.create_app(self.td.name, self.store, submit=lambda jid: None))

    def tearDown(self):
        self.td.cleanup()

    def job(self, team):
        self.store.put(f'job:{JID}', {'status': 'done', 'name': 'song.mp3', 'out_dir': 'song', 'created': 9e9,
                                      'team': team, 'mix': 'htdemucs_ft', 'kit': 'best-of-both',
                                      'stems': [{'name': 'kick.wav', 'group': 'kit', 'label': 'kick'}],
                                      'shots': [{'name': 'song - Kick 1.wav'}], 'groove': 'song - Groove.mid'})

    def disp(self, url):
        r = self.client.get(url)
        self.assertEqual(r.status_code, 200, r.text)
        from urllib.parse import unquote
        return unquote(r.headers.get('content-disposition', ''))

    def test_team_names_say_the_setup(self):
        self.job(True)
        self.assertIn('song - Demucs + Best of both - Kick 1.wav', self.disp(f'/api/jobs/{JID}/shots/song - Kick 1.wav?dl=1'))
        self.assertIn('song - Demucs + Best of both - kick.wav', self.disp(f'/api/jobs/{JID}/files/kick.wav?dl=1'))
        self.assertIn('song - Demucs + Best of both - Groove.mid', self.disp(f'/api/jobs/{JID}/groove'))
        r = self.client.get(f'/api/jobs/{JID}/zip?shots=1')
        names = zipfile.ZipFile(__import__('io').BytesIO(r.content)).namelist()
        self.assertIn('song - Demucs + Best of both - one-shots/song - Demucs + Best of both - Kick 1.wav', names)
        self.assertIn('song - Demucs + Best of both - one-shots/Loops/song - Demucs + Best of both - Hats loop 115 BPM (4 bars).wav', names)

    def test_public_names_unchanged(self):
        self.job(False)
        self.assertIn('song - Kick 1.wav', self.disp(f'/api/jobs/{JID}/shots/song - Kick 1.wav?dl=1'))
        self.assertNotIn('Demucs', self.disp(f'/api/jobs/{JID}/shots/song - Kick 1.wav?dl=1'))
        self.assertIn('song - kick.wav', self.disp(f'/api/jobs/{JID}/files/kick.wav?dl=1'))


if __name__ == '__main__':
    unittest.main()
