"""How many good subbands does a value need?  Check of the fit without the bad subbands (exopipe/phase1/diffractive_scale.py,
_good_subbands_fit, REFIT_MIN_SUBBANDS_NO_OUTER; Gregg 2026-12-25, "yes" to: an hour with one or two bad subbands, or without the outer
antennas, gets a measured value from its good subbands, the bad ones named).

WHAT IS COMPARED.  (1) Good hours of the archive (status 'measured'): every admitted source is fitted again from subsets of 3 to 9 of
its subbands above 40 MHz with the step's own joint fit, gate and combination of sources: without the highest 1, 2, ... ones (what
missing outer antennas leave), without the lowest ones, without 6 random choices of each number, and without the choices found bad in the
archive.  Each value is set against the hour's value from all subbands, in units of the quoted (widened) error.  (2) Hours without a
value: the value from the good subbands against D(1 km) of the same source from 18 to 32 MHz, subbands that no fit here uses.

THE CRITERION, written down on 2026-12-26 01:14 UTC after one of the hours had been looked at.  The smallest n such that for n and every
larger number, of the subsets that pass the step's tests, for D(1 km), beta and r_diff(60 MHz): the median of the difference is below a
quarter of the median quoted error, and at least 95% lie within the quoted error of the value from all subbands.  REFIT_MIN_SUBBANDS_NO_OUTER
may be larger than that, never smaller.  By itself no kind of subset has to meet it: 'by_kind' says how the subsets without the highest
subbands do, the case of hours without the outer antennas.
BOTH SIDES OF THE ALPHA TEST.  The rows of 2026-12-26 were made while only its shallow side refused this fit; the summary leaves out the
subsets that its steep side refuses too, by the exponents that every row holds (passes).

Run, one hour at a time, then the summary:
    python tests/calibrate_diffractive_scale_good_subbands.py --raw RAW.jsonl diffscaleReduced_*_LST02h_*.npz
    python tests/calibrate_diffractive_scale_good_subbands.py --raw RAW.jsonl --records DIR --low LOW.json \\
        --out tests/fixtures/diffractive_scale_good_subbands.json
DIR holds hour records (those of the hours without a value until version 1.8 count), LOW.json {hour: {source, D1km_low}} from 18 to 32 MHz.
diffractive_scale.GOOD_SUBBANDS_CHECK names the result file with its sha256."""
import argparse
import glob
import itertools
import json
import math
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from exopipe.phase1 import diffractive_scale as ds  # noqa: E402

BIAS_LIMIT, COVERAGE_LIMIT = 0.25, 0.95
VALUES = {'D1km': ('D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_widened_jackknife_rad2'), 'beta': ('beta', 'beta_err_widened_jackknife'),
          'r_diff_60MHz': ('r_diff_60MHz_m', 'r_diff_60MHz_err_widened_jackknife_m')}
KEYS = [k for v in VALUES.values() for k in v]
ARCHIVE = (('59MHz',), ('78MHz',), ('59MHz', '78MHz'), ('69MHz', '78MHz'), ('59MHz', '82MHz'), ('69MHz', '73MHz', '78MHz', '82MHz'))


def subsets(bands, rng, n_random=6):
    """[(kind, subbands left out)]."""
    out, n = [], len(bands)
    for k in range(1, n - 2):
        out += [('highest', tuple(bands[n - k:])), ('lowest', tuple(bands[:k]))]
        c = list(itertools.combinations(bands, k))
        rng.shuffle(c)
        out += [('random', x) for x in c[:n_random]]
    return out + [('archive', x) for x in ARCHIVE if set(x) <= set(bands)]


def one_hour(files):
    """The lines of one hour: a dict per subset, with the values of the subset and those of all subbands."""
    calls, real = [], ds._censored_fit

    def spy(*a):
        calls.append(a)
        return real(*a)
    ds._censored_fit = spy
    try:
        red = [ds.read_reduced(p) for p in files]
        rec = ds.analyze_hour(red, None, None, ds.exclusion_status(red[0]['lst'], red[0]['date'], [r['band'] for r in red], None, False))
    finally:
        ds._censored_fit = real
    h = rec['headline']
    if h['status'] != ds.MEASURED:
        return []
    fitted = [s for s in rec['sources'] if s['censored_above_40MHz']['case'] != ds.NOT_SOLVED or s['above_40MHz'].get('subbands')]
    assert len(fitted) == len(calls), (len(fitted), len(calls))
    srcs = [(s, c) for s, c in zip(fitted, calls) if s['source'] in h['sources']]
    bands = [x['band'] for x in srcs[0][1][0] if x['freq_min_hz'] >= ds.SECOND_FIT_ABOVE_HZ and x['present']]
    rows = []
    for kind, left in subsets(bands, random.Random(f'{rec["date"]} {rec["lst"]}')):
        entries = []
        for s, (sub, per, a40, *rest) in srcs:
            idx = [i for i, x in enumerate(sub) if x['band'] in a40['subbands'] and x['band'] not in left]
            if len(idx) < 3:
                continue
            law, alpha = ds._dispersive(per, idx)
            e = {'source': s['source'], 'slant_factor_sq_mean': s['slant_factor_sq_mean'], 'reasons': list(law), 'alpha': alpha}
            ds._joint_above(e, idx, 'subset', sub, *rest)
            e['admitted'] = not e['reasons']
            entries.append(e)
        c = ds.combine_sources(entries, 'subset', secondary=True)
        rows.append(dict(date=rec['date'], lst=rec['lst'], kind=kind, left_out=list(left), n=len(bands) - len(left), n_all=len(bands),
                         sources=c['sources'], sources_all=h['sources'], alpha={e['source']: e['alpha'] for e in entries},
                         reasons={e['source']: e['reasons'] for e in entries}, value={k: c.get(k) for k in KEYS}, value_all={k: h[k] for k in KEYS}))
    return ds._clean(rows)


def difference(row, q):
    """The value of the subset against that of all subbands, and the quoted error of the latter: ln for D(1 km) and r_diff."""
    v, e = VALUES[q]
    a, b, s = row['value'][v], row['value_all'][v], row['value_all'][e]
    return (a - b, s) if q == 'beta' else (math.log(a / b), s / b)


def passes(row):
    """Whether the subset admits every source of the hour's value: by the gate and by both sides of the alpha test."""
    return row['sources'] == row['sources_all'] and all(abs(row['alpha'][n] - ds.ALPHA_EXPECTED) <= ds.ALPHA_TOLERANCE for n in row['sources'])


def of_rows(rows):
    """What the subsets say, over all of them."""
    same = [r for r in rows if passes(r)]
    out = {'subsets': len(rows), 'hours': len({(r['date'], r['lst']) for r in rows}), 'same_sources_admitted': len(same),
           'alpha_outside_two_sided_test': sum(abs(a - ds.ALPHA_EXPECTED) > ds.ALPHA_TOLERANCE for r in rows for a in r['alpha'].values() if a is not None),
           'alphas': sum(len(r['alpha']) for r in rows)}
    for q in VALUES:
        d = np.array([difference(r, q) for r in same]).reshape(-1, 2)
        if len(d):
            out[q] = {'median_difference': float(np.median(d[:, 0])), 'median_quoted_error': float(np.median(d[:, 1])),
                      'difference_68_percent': float(np.percentile(np.abs(d[:, 0]), 68.27)), 'difference_95_percent': float(np.percentile(np.abs(d[:, 0]), 95)),
                      'within_quoted_error': float(np.mean(np.abs(d[:, 0]) <= d[:, 1]))}
    return out


def smallest(by, q):
    """The smallest number of subbands that meets the criterion for the quantity q, with every larger one; None if none does."""
    ok = {n: q in o and abs(o[q]['median_difference']) < BIAS_LIMIT * o[q]['median_quoted_error'] and o[q]['within_quoted_error'] >= COVERAGE_LIMIT for n, o in by.items()}
    return min((n for n in by if all(ok[m] for m in by if m >= n)), default=None)


def limited_hours(records, low):
    """The sources of the hours without a value until version 1.8 that have good subbands: the fit from these, and D(1 km) of the
    same source from 18 to 32 MHz where LOW has it."""
    out = []
    for p in sorted(glob.glob(os.path.join(records, '**', 'diffscale_*.json'), recursive=True)):
        with open(p) as f:
            r = json.load(f)
        if r['status'] in (ds.MEASURED, ds.MEASURED_CENSORED):
            continue
        x = low.get(f'{r["lst"]}_{r["date"]}') or {}
        for s in r.get('sources', []):
            g = s.get('good_above_40MHz') or {}
            if len(g.get('subbands', [])) >= 3 and g.get('D1km_60MHz_vertical_rad2'):
                out.append({'lst': r['lst'], 'date': r['date'], 'source': s['source'], 'good_subbands': len(g['subbands']), 'bad_subbands': len(ds.bad_subbands(g['left_out_reasons'])),
                            'outer_antennas_missing': len(g['left_out_reasons']) - len(ds.bad_subbands(g['left_out_reasons'])),
                            'alpha': g['alpha'], 'admitted': g['admitted'],
                            'D1km_60MHz_vertical_rad2': g['D1km_60MHz_vertical_rad2'], 'elevation_mean_deg': s['limit_above_40MHz']['elevation_mean_deg'],
                            'D1km_60MHz_vertical_upper_rad2': s['limit_above_40MHz'].get('D1km_60MHz_vertical_upper_rad2'),
                            'D1km_60MHz_vertical_from_18_to_32MHz_rad2': x.get('D1km_low') if x.get('source') == s['source'] else None})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*')
    ap.add_argument('--raw', required=True)
    ap.add_argument('--records')
    ap.add_argument('--low')
    ap.add_argument('--out')
    a = ap.parse_args()
    ds.no_hugepage_madvise()
    if a.files:
        rows = one_hour(a.files)
        with open(a.raw, 'a') as f:
            f.write(''.join(json.dumps(r, default=ds._json_default) + '\n' for r in rows))
        print(len(rows), 'subsets of', rows[0]['lst'] if rows else 'an hour that is not measured', flush=True)
        return
    with open(a.raw) as f:
        rows = [json.loads(x) for x in f]
    by = {n: of_rows([r for r in rows if r['n'] == n]) for n in sorted({r['n'] for r in rows})}
    res = {'check': ds.GOOD_SUBBANDS_CHECK['id'], 'step_version': ds.STEP_VERSION, 'criterion': {'bias_limit': BIAS_LIMIT, 'coverage_limit': COVERAGE_LIMIT, 'text': ' '.join(__doc__.split('THE CRITERION, ')[1].split('\n\n')[0].split())},
           'hours': len({(r['date'], r['lst']) for r in rows}), 'subsets': len(rows), 'smallest_number_by_criterion': {q: smallest(by, q) for q in VALUES},
           'by_number_of_subbands': by, 'by_kind': {k: {n: of_rows([r for r in rows if r['kind'] == k and r['n'] == n]) for n in by if any(r['kind'] == k and r['n'] == n for r in rows)}
                                                    for k in ('highest', 'lowest', 'random', 'archive')},
           'minimum_subbands': ds.REFIT_MIN_SUBBANDS_NO_OUTER}
    if a.records:
        with open(a.low) as f:
            res['hours_without_a_value'] = limited_hours(a.records, json.load(f)['hours'])
    with open(a.out, 'w') as f:
        json.dump(ds._clean(res), f, indent=1, sort_keys=True)
        f.write('\n')
    print('smallest number by the criterion', res['smallest_number_by_criterion'])


if __name__ == '__main__':
    main()
