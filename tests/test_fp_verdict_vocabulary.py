#!/usr/bin/env python3
"""The fp_gate_verdicts content test (lib/search/tests.every_survivor) knows every verdict the v110 gate writes
(FINDING-20261216-V2-FP-VERDICT-AMBIGUOUS-POLARITY-REFUSES-UNIT: the 08h 2026-12-12 23 MHz V sub-LST search unit
refused for one survivor's legitimate v110 verdict 'ambiguous-polarity', a strong artifact predicted with the opposite
sign).

  test_every_v110_verdict_passes       a verdict file with each of v110's five verdicts passes
  test_unverdicted_or_unknown_fails    a blank verdict (a survivor unverdicted, gate E30) or one v110 never writes fails
  test_catalog_keeps_ambiguous_polarity  a V catalogue row carrying 'ambiguous-polarity' (its own verdict) passes; one
                                       carrying the removed verdict 'FP' fails
  test_vocabulary_is_v110s             FP_VERDICTS = v110's vorder less ''; on a host with the production gate, read
                                       from it

Data-free (scratch CSV files; the production gate file is read only where it exists).
"""
import csv
import os
import re
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
V110 = '/lustre/gh/main/exopipe_ops/design/FP_PREDICTION/fp_gate_v110.py'
FIVE = ('FP', 'marginal', 'ambiguous-polarity', 'inconclusive', 'not-FP')


def _write(path, cols, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    return path


def _verdicts(d, preds):
    return _write(os.path.join(d, 'V_top100_fp_gate_p3.csv'), ['cand_id', 'ra', 'dec', 'date', 'fp_prediction'],
                  [[f'VD_P3_08h_23MHz_2026-12-12T02_{i:04d}', f'{120 + i:.5f}', '-3.03470', '2026-12-12T02', p]
                   for i, p in enumerate(preds)])


def _test():
    from exopipe.phase3.lib.search import tests as T
    return T


def test_every_v110_verdict_passes():
    d = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
    try:
        ok, n, det = _test().every_survivor(_verdicts(d, FIVE))
        assert ok and n == 5, (ok, n, det)
    finally:
        shutil.rmtree(d)


def test_unverdicted_or_unknown_fails():
    d = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
    try:
        for bad in ('', 'probably-FP', 'ambiguous'):
            ok, n, det = _test().every_survivor(_verdicts(d, ('not-FP', bad)))
            assert not ok and repr(bad) in det, (bad, ok, det)
    finally:
        shutil.rmtree(d)


def test_catalog_keeps_ambiguous_polarity():
    d = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
    try:
        v = _verdicts(d, ('not-FP', 'ambiguous-polarity'))
        cols = ['cand_id', 'stokes', 'ra', 'dec', 'date', 'fp_prediction']
        row = ['VD_P3_08h_23MHz_2026-12-12T02_0001', 'V', '121.00000', '-3.03470', '2026-12-12T02']
        cat = _write(os.path.join(d, 'master_catalog.csv'), cols, [row + ['ambiguous-polarity']])
        ok, n, det = _test().every_survivor(v, catalog=cat)
        assert ok, det
        cat = _write(os.path.join(d, 'master_catalog.csv'), cols, [row + ['FP']])
        ok, n, det = _test().every_survivor(v, catalog=cat)
        assert not ok and 'removed verdict' in det, det
    finally:
        shutil.rmtree(d)


def test_vocabulary_is_v110s():
    T = _test()
    assert T.FP_VERDICTS == frozenset(FIVE), sorted(T.FP_VERDICTS)
    if os.path.exists(V110):                 # the cluster: the production gate's own verdict order
        src = open(V110).read()
        m = re.search(r"vorder = \{([^}]*)\}", src)
        assert m, 'no vorder in the production gate'
        keys = set(re.findall(r"'([^']*)'\s*:", m.group(1))) - {''}
        assert keys == set(T.FP_VERDICTS), (sorted(keys), sorted(T.FP_VERDICTS))
        print(f'      production gate {V110}: {sorted(keys)}')


TESTS = [test_every_v110_verdict_passes, test_unverdicted_or_unknown_fails, test_catalog_keeps_ambiguous_polarity,
         test_vocabulary_is_v110s]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'PASS  {t.__name__}', flush=True)
        except Exception as e:                 # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
