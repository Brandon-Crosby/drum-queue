"""launch_bar.py - is the model good enough to go public? Checked on every eval (eval/batch_eval.py).

The bar (agreed Nov 29, 2026): kick and snare about 90% clean, hats next. Two measures from each eval:

  clean = share of our stem that really is that piece (the eval's 'leakage' numbers). 90% clean means the
          leftovers are about 10 dB under the sound.
  hits  = share of the real hits (not stacked on the other piece) that land in the right stem.

A stem passes when its median beat AND its worst beat clear the bar: one bad beat is what a customer hears.

The snare is judged the way the kit uses it (Nov 30, 2026): the kit pools the snare and perc stems into
"Snare-Perc", so a clap, rim or snare that lands in perc is not dirt there. 'Snare-Perc' = the snare and perc
(the eval's 'toms') stems together; right = real snare or other drums; its hits = real snare hits whose
energy stays in the pool. The snare stem on its own (the stem download) is still shown, outside the bar.
Beats with no real snare hits at all are left out of both.

    python eval/launch_bar.py eval_results/2026-11-29-satyr-5-ep18.json
"""
import json
import statistics as st
import sys

# piece: (median clean %, worst-beat clean %, hits-in-the-right-stem %) ; None = not checked yet
BAR = {'kick': (90, 75, 90), 'sp': (90, 75, 90), 'hh': (85, None, None)}
INFO = {'snare': (90, 75, 90)}          # shown, but not part of the bar
NAMES = {'kick': 'Kick', 'sp': 'Snare-Perc (kit)', 'snare': 'Snare stem', 'hh': 'Hats'}
POOL = ('snare', 'toms', 'ride', 'crash')   # the kit's Snare-Perc: snare + perc (the eval calls perc 'toms')
POOL_RIGHT = ('snare', 'other_drums')


def has_snare(r):
    """Does this beat have a real snare to judge (alone or stacked on a kick)?"""
    h = (r.get('hits') or {}).get('snare')
    return True if h is None else h.get('total', 0) > 0


def pool_clean(r):
    """% of the Snare-Perc pool that is real snare or other drums, mixing the stems by their energy."""
    lk = r.get('leakage') or {}
    tot = right = 0.0
    for s in POOL:
        d = lk.get(s)
        if not d or d.get('_level_db', -200) < -60:
            continue
        e = 10 ** (d['_level_db'] / 10)
        tot += e
        right += e * sum(d.get(k, 0) for k in POOL_RIGHT) / 100
    return 100 * right / tot if tot else None


def clean_by_beat(results, piece):
    """{beat: % of our `piece` stem that is really `piece`}, for beats that have that piece."""
    out = {}
    for r in results:
        if piece in ('snare', 'sp') and not has_snare(r):
            continue
        if piece == 'sp':
            if 'snare' in (r.get('sdr') or {}) and pool_clean(r) is not None:
                out[r['beat']] = pool_clean(r)
            continue
        lk = (r.get('leakage') or {}).get(piece) or {}
        if piece in lk and piece in (r.get('sdr') or {}):
            out[r['beat']] = lk[piece]
    return out


def hits_right(results, piece):
    """Pooled share of judged real hits (not stacked) that landed only/also in the right stem, in %."""
    right = judged = 0
    if piece == 'sp':                       # real snare hits (alone) whose energy stays in snare + perc
        for r in results:
            ro = (r.get('routing') or {}).get('snare') or {}
            n = (ro.get('hits') or {}).get('alone') or 0
            a = ro.get('alone') or {}
            if n and a.get('snare') is not None:
                judged += n
                right += n * ((a.get('snare') or 0) + (a.get('toms') or 0))
        return 100.0 * right / judged if judged else None
    for r in results:
        h = (r.get('hits') or {}).get(piece)
        if not h:
            continue
        judged += h.get('total', 0) - h.get('stacked_skipped', 0)
        right += h.get('right', 0) + h.get('both', 0)
    return 100.0 * right / judged if judged else None


def check(results, info=False):
    """-> list of {piece, clean_median, worst_beat, worst, hits, passed, misses: [str]} (info: the stems
    shown outside the bar instead)"""
    rows = []
    for piece, (med_bar, worst_bar, hits_bar) in (INFO if info else BAR).items():
        c = clean_by_beat(results, piece)
        if not c:
            continue
        med = st.median(c.values())
        wb = min(c, key=c.get)
        hr = hits_right(results, piece) if hits_bar is not None else None
        misses = []
        if med < med_bar:
            misses.append(f'median {med:.0f}% < {med_bar}%')
        if worst_bar is not None and c[wb] < worst_bar:
            below = sorted((b for b, v in c.items() if v < worst_bar), key=c.get)
            misses.append(f'{len(below)} beat(s) under {worst_bar}%: ' + ', '.join(f'{b} {c[b]:.0f}%' for b in below[:4])
                          + (' ...' if len(below) > 4 else ''))
        if hr is not None and hr < hits_bar:
            misses.append(f'hits in the right stem {hr:.0f}% < {hits_bar}%')
        rows.append({'piece': piece, 'clean_median': round(med, 1), 'worst_beat': wb, 'worst': c[wb],
                     'hits': None if hr is None else round(hr, 1), 'passed': not misses, 'misses': misses})
    return rows


def report(results):
    rows = check(results)
    lines = ['\nLaunch bar (kick and Snare-Perc ~90% clean on every beat; hats 85%):']
    for x in rows:
        hits = f", hits {x['hits']:.0f}%" if x['hits'] is not None else ''
        lines.append(f"  {'PASS' if x['passed'] else 'FAIL'}  {NAMES[x['piece']]:16} clean {x['clean_median']:.0f}% "
                     f"(worst {x['worst']:.0f}% {x['worst_beat'][:28]}){hits}")
        for m in x['misses']:
            lines.append(f'          - {m}')
    if rows:
        n = sum(x['passed'] for x in rows)
        lines.append(f'  {n}/{len(rows)} kit pieces at the bar' + ('  -> ready to launch' if n == len(rows) else ''))
    for x in check(results, info=True):
        hits = f", hits {x['hits']:.0f}%" if x['hits'] is not None else ''
        lines.append(f"  (stem download, not in the bar) {NAMES[x['piece']]}: clean {x['clean_median']:.0f}% "
                     f"(worst {x['worst']:.0f}% {x['worst_beat'][:28]}){hits}")
    return '\n'.join(lines)


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(p, report(json.load(open(p))), sep='')
