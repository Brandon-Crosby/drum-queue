// Team mode: a finished split offers "split this song again with" other models; the public never sees it.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {JSDOM, VirtualConsole} = require('jsdom');
const dist = process.env.DS_UI_DIST;
assert.ok(dist, 'Set DS_UI_DIST to the extracted desktop package web/dist');
const html = fs.readFileSync(path.join(dist, 'index.html'), 'utf8');
const script = fs.readFileSync(path.join(dist, 'app.js'), 'utf8');
const ID = '0123456789abcdef', NEW = 'fedcba9876543210';

async function open(team, withTakes = false) {
  const errors = [], posts = [];
  const vc = new VirtualConsole(); vc.on('jsdomError', e => errors.push(e.message));
  const dom = new JSDOM(html, {url: `http://localhost/#${ID}`, runScripts: 'outside-only', virtualConsole: vc});
  const w = dom.window;
  w.HTMLElement.prototype.scrollIntoView = function () {};
  w.scrollTo = () => {};
  w.SITE = {};
  w.requestAnimationFrame = () => 1; w.cancelAnimationFrame = () => {};
  w.HTMLCanvasElement.prototype.getContext = () => ({clearRect(){}, drawImage(){}, fillRect(){}});
  const sources = [];
  w.AudioContext = class { constructor() {this.currentTime = 0; this.destination = {}; w.audioContext = this;}
    resume() {return Promise.resolve();} createGain() {return {connect(){}, disconnect(){}, gain:{setValueAtTime(){}, setTargetAtTime(){}}};}
    createBufferSource() {const src = {connect(){}, stop(){}, start(when, offset){src.offset = offset;}}; sources.push(src); return src;}
    async decodeAudioData() {return {duration:12, getChannelData:()=>new Float32Array(1000)};} };
  if (team) w.localStorage.setItem('dsTeam', 'team-code-123');
  const stems = ['kick', 'bass'].map(stem => ({stem, label:stem, group:stem === 'kick' ? 'kit' : 'mix', name:stem + '.wav', preview:stem + '.mp3'}));
  const jobs = {[ID]: {status:'done', name:'4th quarter.wav', duration:12, created:1, expires:Date.now()/1000+3600, stems, shots:[],
    ...(team ? {mix:'htdemucs_ft', kit:'best-of-both'} : {})}};
  jobs[NEW] = {...jobs[ID], created:2, mix:'bs_roformer_4stem'};
  const takes = [{id:ID, mix:'htdemucs_ft', kit:'best-of-both', status:'done', created:1},
                 {id:NEW, mix:'bs_roformer_4stem', kit:'best-of-both', status:'done', created:2}];
  w.fetch = async (url, opt) => {
    if (opt && opt.method === 'POST' && url.endsWith('/takes')) return {ok:true, json:async()=>({takes: withTakes ? takes : takes.slice(0, 1)})};
    if (opt && opt.method === 'POST') { posts.push([url, Object.fromEntries(opt.body.entries())]); return {ok:true, json:async()=>({id:NEW, team:true})}; }
    const body = url === '/api/limits' ? {left:3, per_day:3, max_minutes:8, max_mb:50}
      : url === '/api/mixes' ? {choices:['htdemucs_ft', 'bs_roformer_4stem'], kits:['best-of-both', 'helyx-10', 'test-app']}
      : url.startsWith('/api/jobs/') ? jobs[url.split('/')[3]] : {};
    return {ok:true, json:async()=>body, arrayBuffer:async()=>new ArrayBuffer(8)};
  };
  w.eval(script);
  for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r));
  return {w, errors, posts, sources};
}

test('team split shows the row and starts a split with the picked models', async () => {
  const {w, errors, posts} = await open(true);
  const box = w.document.querySelector('#redo');
  await until(() => !box.hidden, 'the split-again row');
  const [mix, kit] = box.querySelectorAll('select');
  assert.equal(mix.value, 'htdemucs_ft'); assert.equal(kit.value, 'best-of-both');
  const btn = box.querySelector('button');
  assert.equal(btn.textContent, 'Split again (same setup)');
  mix.value = 'bs_roformer_4stem'; mix.onchange();
  kit.value = 'helyx-10'; kit.onchange();
  assert.equal(btn.textContent, 'Split again');
  btn.click();
  await until(() => posts.length && w.location.hash === '#' + NEW, 'the new split to start');
  assert.deepEqual(posts, [[`/api/jobs/${ID}/redo`, {token:'', team:'team-code-123', mix:'bs_roformer_4stem', kit:'helyx-10'}]]);
  assert.equal(w.location.hash, '#' + NEW);
  const recent = JSON.parse(w.localStorage.getItem('ds_recent'));
  assert.deepEqual(recent.map(r => [r.id, r.setup]), [[NEW, 'BS-RoFormer + Helyx-10'], [ID, 'Demucs + Best of both']]);
  assert.deepEqual(errors, []);
});

test('public split has no row', async () => {
  const {w, errors} = await open(false);
  assert.equal(w.document.querySelector('#redo').hidden, true);
  assert.deepEqual(errors, []);
});

const settle = async () => { for (let i = 0; i < 8; i++) await new Promise(r => setImmediate(r)); };
// Wait for the page to get somewhere (CI machines are slower than a fixed number of ticks).
async function until(ok, what, ms = 5000) {
  for (const end = Date.now() + ms; Date.now() < end; await new Promise(r => setTimeout(r, 10))) if (ok()) return;
  assert.fail('timed out waiting for ' + what);
}

test('takes row switches to the other take, keeping position, mutes and playback', async () => {
  const {w, errors, sources} = await open(true, true);
  const d = w.document, box = d.querySelector('#takes');
  await until(() => !box.hidden && d.querySelector('[aria-label="Mute bass"]'), 'the takes row and mixer');
  const btns = [...box.querySelectorAll('button')];
  assert.deepEqual(btns.map(b => b.textContent), ['Demucs + Best of both', 'BS-RoFormer + Best of both']);
  assert.equal(btns[0].disabled, true, 'the take on screen is marked, not clickable');
  d.querySelector('[aria-label="Mute bass"]').click();                 // bass on in this take
  d.querySelector('#play').click();
  await until(() => d.querySelector('#play').textContent === '❚❚ Pause', 'playback to start');
  w.audioContext.currentTime = 5;
  btns[1].click();
  assert.equal(w.location.hash, '#' + NEW);
  await until(() => d.querySelector('#takes [aria-current]')?.textContent === 'BS-RoFormer + Best of both'
    && d.querySelector('#play').textContent === '❚❚ Pause', 'the other take to load and play');
  assert.match(d.querySelector('#jname').textContent, /BS-RoFormer/);
  assert.equal(d.querySelector('[aria-label="Mute bass"]').getAttribute('aria-pressed'), 'false', 'bass stays on');
  assert.equal(d.querySelector('#play').textContent, '❚❚ Pause', 'keeps playing');
  assert.ok(Math.abs(sources[sources.length - 1].offset - 4.94) < .01, 'picks up where the other take was');
  assert.equal(d.querySelector('#takes [aria-current]').textContent, 'BS-RoFormer + Best of both');
  assert.deepEqual(errors, []);
});

test('one take only: no row', async () => {
  const {w} = await open(true);
  assert.equal(w.document.querySelector('#takes').hidden, true);
});
