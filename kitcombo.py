"""kitcombo.py - "best of both": build one set of drum stems from two models, each stem from the model
that does it best. Used by the site (engine.py) and the eval (eval/batch_eval.py), so what we score is
what we ship.

Nov 2026: satyr-5 (Satyr fine-tuned from test-app) makes the best kick on the board, but forgot part of
test-app's snare (snares filed as toms). So: kick and perc from satyr-5, everything else from test-app.

    take = parse_take('kick=b,perc=b')        # every stem not named comes from model a
    res = combine(res_a, res_b, take)         # {stem: audio (channels, samples)}
    res = fold_perc(res)                      # toms/cymbals/ride/crash into perc, like Helyx's 4 kit stems
"""

FOLD_INTO_PERC = ('toms', 'cymbals', 'ride', 'crash')


def parse_take(s):
    """'kick=b,perc=b' -> {'kick': 'b', 'perc': 'b'}. Empty -> {} (all from a)."""
    take = {}
    for part in (s or '').split(','):
        part = part.strip()
        if not part:
            continue
        stem, _, who = part.partition('=')
        stem, who = stem.strip(), who.strip().lower()
        if who not in ('a', 'b') or not stem:
            raise ValueError(f'bad take {part!r}: write stem=a or stem=b, e.g. kick=b,perc=b')
        take[stem] = who
    return take


def combine(res_a, res_b, take):
    """One stem set from two. A stem named in `take` comes from that model; any other stem comes from
    a if a has it, else from b (e.g. Satyr's 'perc' or 'other' when a is a 5-stem model)."""
    src = {'a': res_a or {}, 'b': res_b or {}}
    for stem, who in take.items():
        if stem not in src[who]:
            raise ValueError(f'model {who} has no {stem!r} stem (it has: {", ".join(sorted(src[who]))})')
    out = {}
    for stem in list(src['a']) + [s for s in src['b'] if s not in src['a']]:
        who = take.get(stem) or ('a' if stem in src['a'] else 'b')
        out[stem] = src[who][stem]
    return out


def fold_perc(res):
    """Toms, cymbals, ride and crash added into one 'perc' stem (the site's kit has kick/snare/perc/hh)."""
    res = dict(res)
    parts = [res.pop(k) for k in FOLD_INTO_PERC if k in res]
    if 'perc' in res:
        parts.insert(0, res.pop('perc'))
    if parts:
        n = min(p.shape[-1] for p in parts)
        total = parts[0][..., :n].copy()
        for p in parts[1:]:
            total = total + p[..., :n]
        res['perc'] = total
    return res


def bound_percussion_level(res, mixture):
    """Reduce an overlevelled folded percussion stem with one track-wide gain.

    The gain is shared by both channels and every sample, preserving timbre and
    stereo balance. This is a level guard, not further source separation.
    Mixture power is a heuristic bound because sources can cancel in the mix.
    """
    import math
    import numpy as np

    if 'perc' not in res:
        return res
    percussion = np.asarray(res['perc'])
    mixture = np.asarray(mixture)
    if percussion.ndim != 2 or percussion.shape != mixture.shape or not percussion.size:
        print(f'Percussion level guard skipped: percussion {percussion.shape}, mixture {mixture.shape}', flush=True)
        return res
    if not np.isfinite(percussion).all() or not np.isfinite(mixture).all():
        print('Percussion level guard skipped: non-finite audio', flush=True)
        return res
    output_power = float(np.mean(np.square(percussion, dtype=np.float64)))
    input_power = float(np.mean(np.square(mixture, dtype=np.float64)))
    if input_power <= 1e-12 or output_power <= input_power:
        return res
    result = dict(res)
    result['perc'] = percussion * math.sqrt(input_power / output_power)
    return result
