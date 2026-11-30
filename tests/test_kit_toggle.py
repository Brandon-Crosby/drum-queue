"""Team mode can pick the drum model (stage 2) per upload; the public always gets the site's own."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'web/backend')]
import service  # noqa: E402


class KitToggleTests(unittest.TestCase):
    def upload(self, team='', kit='', kits='helyx-10,test-app,best-of-both'):
        from fastapi.testclient import TestClient
        env = {'MIX_CHOICES': 'htdemucs_ft', 'KIT_CHOICES': kits, 'TEAM_CODE': 'team-code-123'}
        with patch.dict(os.environ, env), tempfile.TemporaryDirectory() as d:
            store = service.MemoryStore()
            client = TestClient(service.create_app(d, store, submit=lambda jid: None))
            self.assertEqual(client.get('/api/mixes').json()['kits'], [k for k in kits.split(',') if k])
            r = client.post('/api/jobs', files={'file': ('song.wav', b'RIFF0000WAVE', 'audio/wav')},
                            data={'team': team, 'kit': kit})
            self.assertEqual(r.status_code, 200, r.text)
            jid = r.json()['id']
            return store.get(f'job:{jid}'), client.get(f'/api/jobs/{jid}').json()

    def test_team_picks_best_of_both(self):
        job, pub = self.upload(team='team-code-123', kit='best-of-both')
        self.assertEqual(job['kit'], 'best-of-both')
        self.assertEqual(pub['kit'], 'best-of-both')

    def test_public_gets_the_sites_model_even_if_it_asks(self):
        job, pub = self.upload(kit='best-of-both')
        self.assertEqual(job['kit'], 'helyx-10')
        self.assertNotIn('kit', pub)

    def test_unknown_choice_falls_back(self):
        job, _ = self.upload(team='team-code-123', kit='satyr-99')
        self.assertEqual(job['kit'], 'helyx-10')

    def test_no_picker_configured(self):
        job, _ = self.upload(team='team-code-123', kit='best-of-both', kits='')
        self.assertEqual(job['kit'], '')


if __name__ == '__main__':
    unittest.main()
