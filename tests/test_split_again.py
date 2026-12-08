"""Team splits can be split again with other models (POST /api/jobs/<id>/redo), reusing the kept upload."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'web/backend')]
import service  # noqa: E402

TEAM = 'team-code-123'
ENV = {'MIX_CHOICES': 'htdemucs_ft,bs_roformer_4stem', 'KIT_CHOICES': 'best-of-both,helyx-10,test-app',
       'TEAM_CODE': TEAM}


class Base(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        self.env = patch.dict(os.environ, ENV); self.env.start()
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.store = service.MemoryStore()
        self.submitted = []
        self.client = TestClient(service.create_app(self.root, self.store, submit=self.submitted.append))

    def tearDown(self):
        self.env.stop(); self.tmp.cleanup()

    def split(self, team=TEAM, mix='htdemucs_ft', kit='helyx-10'):
        """Upload, then pretend the GPU finished: done, and (team) the upload kept like run_job does."""
        r = self.client.post('/api/jobs', files={'file': ('4th quarter.wav', b'RIFF0000WAVE', 'audio/wav')},
                             data={'team': team, 'mix': mix, 'kit': kit})
        self.assertEqual(r.status_code, 200, r.text)
        jid = r.json()['id']
        service.update_job(self.store, jid, status='done', duration=200)
        if self.store.get(f'job:{jid}')['team']:
            service.keep_team(self.root, self.store, jid)
        return jid

    def redo(self, jid, team=TEAM, **kw):
        return self.client.post(f'/api/jobs/{jid}/redo', data={'team': team, **kw})


class SplitAgainTests(Base):

    def test_same_song_other_models(self):
        jid = self.split()
        r = self.redo(jid, mix='bs_roformer_4stem', kit='test-app')
        self.assertEqual(r.status_code, 200, r.text)
        new = r.json()['id']
        self.assertNotEqual(new, jid)
        self.assertEqual(self.submitted[-1], new)
        j = self.store.get(f'job:{new}')
        self.assertEqual((j['mix'], j['kit'], j['name'], j['team'], j['status']),
                         ('bs_roformer_4stem', 'test-app', '4th quarter.wav', True, 'queued'))
        self.assertEqual((self.root / 'jobs' / new / 'input' / '4th quarter.wav').read_bytes(), b'RIFF0000WAVE')
        pub = self.client.get(f'/api/jobs/{new}').json()
        self.assertEqual((pub['mix'], pub['kit'], pub['redo_of']), ('bs_roformer_4stem', 'test-app', jid))

    def test_unknown_models_fall_back_to_the_sites(self):
        new = self.redo(self.split(), mix='nope', kit='satyr-99').json()['id']
        j = self.store.get(f'job:{new}')
        self.assertEqual((j['mix'], j['kit']), ('htdemucs_ft', 'best-of-both'))

    def test_no_bot_check(self):
        # the bot check is on, but Split again doesn't use it: the team code is the gate
        jid = self.split()
        with patch.object(service, 'verify_turnstile', return_value=(False, 'missing-input-response')):
            self.assertEqual(self.redo(jid).status_code, 200)

    def test_needs_the_team_code(self):
        jid = self.split()
        self.assertEqual(self.redo(jid, team='').status_code, 403)
        self.assertEqual(self.redo(jid, team='wrong').status_code, 403)

    def test_public_splits_cannot_be_redone(self):
        jid = self.split(team='')
        self.assertEqual(self.redo(jid).status_code, 403)

    def test_not_while_running(self):
        jid = self.split()
        service.update_job(self.store, jid, status='running')
        self.assertEqual(self.redo(jid).status_code, 409)

    def test_upload_not_kept(self):
        r = self.client.post('/api/jobs', files={'file': ('a.wav', b'RIFF0000WAVE', 'audio/wav')}, data={'team': TEAM})
        jid = r.json()['id']
        service.update_job(self.store, jid, status='done')          # finished but never kept
        self.assertEqual(self.redo(jid).status_code, 404)

    def test_redo_of_a_redo(self):
        first = self.redo(self.split(), kit='test-app').json()['id']
        service.update_job(self.store, first, status='done')
        service.keep_team(self.root, self.store, first)
        self.assertEqual(self.redo(first, kit='best-of-both').status_code, 200)


class TakesTests(Base):
    """POST /api/jobs/<id>/takes: every split of the same song, so the page can switch between them."""
    def takes(self, jid, team=TEAM):
        r = self.client.post(f'/api/jobs/{jid}/takes', data={'team': team})
        return r.status_code, r.json().get('takes')

    def test_lists_every_take_of_the_song(self):
        first = self.split(mix='bs_roformer_4stem', kit='best-of-both')
        second = self.split(mix='htdemucs_ft', kit='best-of-both')          # uploaded again, not a redo
        third = self.redo(first, kit='test-app').json()['id']                # still splitting, not kept yet
        self.split(team='')                                                  # a visitor's: never listed
        for jid in (first, second, third):
            code, takes = self.takes(jid)
            self.assertEqual(code, 200)
            got = {t['id']: (t['mix'], t['kit']) for t in takes}
            self.assertIn(first, got); self.assertIn(second, got)
            self.assertEqual(got[first], ('bs_roformer_4stem', 'best-of-both'))
            self.assertEqual(len(got), 3 if jid == third else 2)              # the redo knows where it came from

    def test_other_songs_and_failed_takes_are_left_out(self):
        jid = self.split()
        bad = self.split()
        service.update_job(self.store, bad, status='error')
        r = self.client.post('/api/jobs', files={'file': ('other song.wav', b'RIFF0000WAVE', 'audio/wav')}, data={'team': TEAM})
        service.update_job(self.store, r.json()['id'], status='done'); service.keep_team(self.root, self.store, r.json()['id'])
        self.assertEqual([t['id'] for t in self.takes(jid)[1]], [jid])

    def test_expired_takes_are_left_out(self):
        old, jid = self.split(), self.split()
        self.store.pop(f'job:{old}')                                         # page gone after 24 h; kept copy stays
        self.assertEqual([t['id'] for t in self.takes(jid)[1]], [jid])

    def test_team_only(self):
        jid = self.split()
        self.assertEqual(self.takes(jid, team='')[0], 403)
        self.assertEqual(self.takes(self.split(team=''))[0], 403)


if __name__ == '__main__':
    unittest.main()
