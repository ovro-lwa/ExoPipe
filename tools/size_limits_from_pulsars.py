#!/usr/bin/env python3
"""The size / axis rule's limits of a STOKES V detection, from the measured sizes of real point sources in Stokes I (Gregg
2026-12-22, R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS (5):
"the cut in size should be data driven! you measure the transient in Stokes V, but it's size is placed in the context of
statistical data on Stokes I sources.").

The sources are verified isolated pulsars, each detection fitted as the search fits its own (size_rule.measure_detection). Per
tier: the Stokes I rows with a fit at S/N >= 2, without the deep Full band (its size is not a point source's: FULL_BAND_SIZE;
its axis limits judge that band's rows all the same), the rows the search's structure test removed (veto 'mstruct_I') and the
fits whose 1 sigma size error exceeds the size (rule_eff <= 0: no size measured). The deep table holds the values of the ledgers
published on 2026-12-22; a detection of the older searches with no present one within 5 pixels is not in it. In bins of fitted S/N (EDGES; a bin under MIN_ROWS rows joins the next one up) the 99th
percentiles of (size - 1 sigma) / beam and of axis ratio / the beam's are taken, made non-increasing with S/N (the running
maximum from the high end), and stand at the bin's median S/N. The low band class (18-36 MHz and Red) has too few rows for
limits of its own, so both band classes hold the same ones. The product has the envelope's format (size_rule.Envelope:
'V_<low|high>_<S/N>') and a 'provenance' entry, which the rule does not read; it holds Stokes V only - Stokes I keeps the
injected limits.

Usage (python: the pipeline's env):
  python tools/size_limits_from_pulsars.py deep   --rows <pulsars_deep_present.csv> --out DIR
  python tools/size_limits_from_pulsars.py sublst --rows <pulsars_tenmin.csv>       --out DIR
Writes DIR/size_limits_v_<tier>.json only (the same bytes for the same table); the committed products are
exopipe/common/size_limits_v_<tier>.json (md5s: config/steps/search.py, tests/test_size_limits_stokes.py).
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import sys

import numpy as np

EDGES = (2, 3.5, 4.5, 5, 6, 7, 8, 10, 15, 1e9)   # fitted S/N
MIN_ROWS = 60                                    # rows a bin needs for its 99th percentile
RULING = ('R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS (5): '
          '"the cut in size should be data driven! you measure the transient in Stokes V, but it\'s size is placed in the '
          'context of statistical data on Stokes I sources."')


def read_rows(path):
    """(the rows the limits come from, a count of the others by reason)."""
    keep, left = [], collections.Counter()
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if r['stokes'] != 'I':
                continue
            why = ('the deep Full band' if r['band'] == 'Full' else
                   'removed by the structure test' if r['veto'] == 'mstruct_I' else 'no fit' if r['fit'] != 'ok' else
                   '1 sigma size error above the size' if not float(r['rule_eff']) > 0 else
                   f'S/N below {EDGES[0]}' if not float(r['rule_snr']) >= EDGES[0] else '')
            if why:
                left[why] += 1
            else:
                keep.append(dict(r, snr=float(r['rule_snr']), eff=float(r['rule_eff']), axis=float(r['rule_axis'])))
    return keep, left


def limits(rows, edges=EDGES, min_rows=MIN_ROWS):
    """[dict(lo, hi, n, snr, eff_q99, axis_q99)] per bin, from low to high S/N."""
    s, e, a = (np.array([r[k] for r in rows]) for k in ('snr', 'eff', 'axis'))
    edges = list(edges)
    while True:
        n = [int(((s >= lo) & (s < hi)).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
        k = next((i for i, x in enumerate(n[:-1]) if x < min_rows), None)
        if k is None:
            break
        del edges[k + 1]                         # the bin joins the next one up
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s < hi)
        out.append(dict(lo=lo, hi=hi, n=int(m.sum()), snr=float(np.median(s[m])), eff_q99=float(np.percentile(e[m], 99)),
                        axis_q99=float(np.percentile(a[m], 99))))
    for i in range(len(out) - 2, -1, -1):        # non-increasing with S/N
        for k in ('eff_q99', 'axis_q99'):
            out[i][k] = max(out[i][k], out[i + 1][k])
    return out


def product(path):
    """The product of one table: the limits under both band classes, and where they come from."""
    rows, left = read_rows(path)
    bins = limits(rows)
    per = collections.Counter(r['target'] for r in rows).most_common()
    per_class = collections.Counter(r['cls'] for r in rows)
    cal = {'V_%s_%.10g' % (cls, b['snr']): dict(n=b['n'], eff_q99=b['eff_q99'], axis_q99=b['axis_q99'])
           for cls in ('low', 'high') for b in bins}
    with open(path, 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    cal['provenance'] = dict(
        what='limits of a Stokes V detection: the 99th percentile sizes and axis ratios of verified isolated pulsars in Stokes I',
        ruling=RULING, date='2026-12-22', script='tools/size_limits_from_pulsars.py', source=os.path.basename(path),
        source_sha256=sha, rows=len(rows), rows_left_out=dict(sorted(left.items())), rows_per_pulsar=dict(per),
        rows_per_band_class=dict(sorted(per_class.items())), bins=[[b['lo'], b['hi'], b['n']] for b in bins],
        limits_of_the_sample=[f'{len(per)} pulsars; {per[0][0]} gives {100 * per[0][1] / len(rows):.0f}% of the rows',
                              f'{per_class["low"]} rows in the low band class (18-36 MHz, Red): too few for limits of their own',
                              'a 99% limit removes about 1% of real point sources per test'])
    return cal


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('tier', choices=('deep', 'sublst'))
    ap.add_argument('--rows', required=True, help='CSV of the pulsar detections with their fits (rule_snr, rule_eff, rule_axis)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    cal = product(a.rows)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, f'size_limits_v_{a.tier}.json')
    with open(p, 'w') as f:
        json.dump(cal, f, indent=1)
        f.write('\n')
    with open(p, 'rb') as f:
        print(f'{p}: md5 {hashlib.md5(f.read()).hexdigest()}, {cal["provenance"]["rows"]} rows, bins {cal["provenance"]["bins"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
