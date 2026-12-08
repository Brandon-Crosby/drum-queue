// Team mode: picking several songs makes an album; the album page tracks each song and offers one kit.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {JSDOM, VirtualConsole} = require('jsdom');
const dist = process.env.DS_UI_DIST;
assert.ok(dist, 'Set DS_UI_DIST to the built site (web/dist)');
const html = fs.readFileSync(path.join(dist, 'index.html'), 'utf8');
const script = fs.readFileSync(path.join(dist, 'app.js'), 'utf8');
const AID = 'aaaaaaaaaaaaaaaa';

async function until(ok, what, ms = 5000) {
  for (const end = Date.now() + ms; Date.now() < end; await new Promise(r => setTimeout(r, 10))) if (ok()) return;
  assert.fail('timed out waiting for ' + what);
}

function open(team) {
  const errors = [], posts = [];
  const vc = new VirtualConsole(); vc.on('jsdomError', e => errors.push(e.message));
  const dom = new JSDOM(html, {url: 'http://localhost/', runScripts: 'outside-only', virtualConsole: vc});
  const w = dom.window;
  w.HTMLElement.prototype.scrollIntoView = function () {};
  w.scrollTo = () => {};
  w.SITE = {};
  w.requestAnimationFrame = () => 1; w.cancelAnimationFrame = () => {};
  if (team) w.localStorage.setItem('dsTeam', 'team-code-123');
  const songs = [];
  w.XMLHttpRequest = class { constructor() { this.upload = {}; } open(m, u) { this.u = u; } send(fd) { posts.push([this.u, Object.fromEntries(fd.entries())]); } };
  w.fetch = async (url, opt) => {
    const ok = body => ({ok: true, status: 200, json: async () => body});
    if (opt && opt.method === 'POST') {
      const body = Object.fromEntries(opt.body.entries());
      posts.push([url, body]);
      if (url === '/api/albums') return ok({id: AID});
      if (url === '/api/jobs') {
        if (body.file.name === 'Too long.mp3') return {ok: false, status: 400, json: async () => ({error: 'Song is 9.0 minutes; the limit is 8.'})};
        const id = String(songs.length).padStart(16, '0');
        songs.push({id, name: body.file.name, status: songs.length ? 'queued' : 'running',
                    stage: songs.length ? "Waiting for the album's earlier songs" : 'Splitting the kit into pieces',
                    mix: 'htdemucs_ft', kit: 'best-of-both', shots: 0, loops: 0});
        return ok({id, team: true});
      }
    }
    if (url === `/api/albums/${AID}`) return ok({id: AID, name: 'Peach Season', expected: 4, songs});
    if (url === '/api/limits') return ok({left: 3, per_day: 3, max_minutes: 8, max_mb: 50});
    if (url === '/api/mixes') return ok({choices: ['htdemucs_ft', 'bs_roformer_4stem'], kits: ['best-of-both', 'helyx-10']});
    return ok({});
  };
  w.eval(script);
  return {w, errors, posts, songs};
}

function pickFiles(w, names) {
  const input = w.document.querySelector('#file');
  const files = names.map(n => new w.File([new Uint8Array(10)], n, {type: 'audio/mpeg'}));
  Object.defineProperty(input, 'files', {value: files, configurable: true});
  input.dispatchEvent(new w.Event('change'));
}

test('several songs make an album: one bot check, songs upload in order, one kit', async () => {
  const {w, errors, posts, songs} = open(true);
  const d = w.document;
  assert.equal(d.querySelector('#file').multiple, true);
  pickFiles(w, ['02 Peach.mp3', '10 Outro.mp3', '01 Intro.mp3', 'Too long.mp3', 'cover.jpg']);
  await until(() => posts.filter(p => p[0] === '/api/jobs').length === 4 && !d.querySelector('#albumv').hidden
    && /Download album kit/.test(d.querySelector('#azip').textContent), 'every song to upload');
  const album = posts.find(p => p[0] === '/api/albums')[1];
  assert.equal(album.songs, '4'); assert.equal(album.team, 'team-code-123'); assert.equal(album.name, 'Album kit');
  assert.deepEqual(posts.filter(p => p[0] === '/api/jobs').map(p => [p[1].file.name, p[1].album]),
    [['01 Intro.mp3', AID], ['02 Peach.mp3', AID], ['10 Outro.mp3', AID], ['Too long.mp3', AID]]);
  assert.equal(w.location.hash, '#album-' + AID);
  await until(() => d.querySelectorAll('#asongs li').length === 4, 'the song list');
  const rows = [...d.querySelectorAll('#asongs li')].map(li => li.textContent);
  assert.match(rows[0], /^01 Intro.*Splitting the kit/);
  assert.match(rows[1], /^02 Peach.*Waiting for the album's earlier songs/);
  assert.match(rows[3], /^Too long.*Not uploaded: Song is 9.0 minutes/);
  const zip = d.querySelector('#azip');
  assert.equal(zip.getAttribute('aria-disabled'), 'true', 'nothing to download yet');

  songs[0].status = 'done'; songs[0].shots = 6; songs[0].loops = 2;
  await until(() => zip.getAttribute('aria-disabled') === 'false', 'the first song to finish', 8000);
  assert.match(d.querySelector('#ameta').textContent, /^1 of 3 songs done · Demucs \+ Best of both/);
  assert.equal(zip.textContent, 'Download album kit so far (1 of 3 songs)');
  assert.match(d.querySelector('#asongs li').textContent, /6 sounds, 2 loops · Open/);
  d.querySelector('#aname').value = 'Peach Season Vol 1';
  d.querySelector('#aname').dispatchEvent(new w.Event('input'));
  assert.equal(zip.getAttribute('href'), `/api/albums/${AID}/zip?name=Peach%20Season%20Vol%201`);
  assert.deepEqual(errors, []);
  w.close();                                       // stops the album page's polling
});

test('the public still splits one song', async () => {
  const {w, posts} = open(false);
  assert.equal(w.document.querySelector('#file').multiple, false);
  pickFiles(w, ['a.mp3', 'b.mp3']);
  await until(() => posts.length, 'the upload');
  assert.deepEqual(posts.map(p => [p[0], p[1].file.name]), [['/api/jobs', 'a.mp3']]);
  w.close();
});
