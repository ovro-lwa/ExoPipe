#!/usr/bin/env python3
"""Fitted positions on pixel centres (core.fitting.on_centre_excess): one chance row never refuses
(FINDING-20261216-V2-F4-SINGLE-CHANCE-ROW-REFUSES-SUBLST-UNIT: the 11h 2026-12-12 73 MHz V sub-LST search unit refused at F4
with 1 of 95 fitted rows within 0.01 px of a pixel centre; chance puts a fitted position there about 0.03 per cent of the time,
so 1 row in 95 is expected in about 3 per cent of such units).

  test_rule          more than max_frac of the fitted rows AND more than one row; from 100 fitted rows on the rule is the old
                     one (> 1 per cent); no fitted rows never refuse
  test_gates_share   the sub-LST search's unit note (tier_sublst.fit_sidecar), the sub-LST F4 at the LST pool
                     (lib/catalog/tier_sublst.fit_on_centre_pool; the unit no longer refuses:
                     tests/test_f4_lst_pool.py), the detection_positions content test (lib/search/tests.fitted)
                     and the catalog content test (lib/catalog/tests.fitted_positions) call on_centre_excess as
                     the test of an if (a discarded result fails), and none of them still compares a fraction with
                     its MAX_FRAC itself

Data-free.
"""
import ast
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
P3 = os.path.join(REPO, 'exopipe', 'phase3')


def test_rule():
    from exopipe.phase3.core.fitting import on_centre_excess as ex
    assert not ex(1, 95, 0.01)            # the 11h 73 MHz V unit: chance
    assert not ex(1, 26, 0.01)            # the smallest unit seen on 2026-12-12
    assert ex(2, 95, 0.01)                # two rows in 95: P(chance) ~ 4e-4
    assert ex(2, 26, 0.01)
    assert not ex(0, 0, 0.01) and not ex(1, 0, 0.01)
    for n in (100, 150, 199, 200, 1086, 13006):     # >= 100 fitted rows: unchanged (> 1 per cent)
        for on in range(0, n // 50 + 3):
            assert ex(on, n, 0.01) == (on / n > 0.01), (on, n)
    assert ex(2, 10, 0.1) is True and ex(1, 10, 0.1) is False and ex(2, 20, 0.1) is False


def _calls(path, func):
    """(number of ``if`` statements in ``func`` whose test is a call of ``on_centre_excess`` - a call whose result is
    discarded gates nothing and is not counted -, comparisons of anything with a name ending MAX_FRAC there)"""
    tree = ast.parse(open(path).read())
    fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func]
    assert len(fn) == 1, (path, func, len(fn))
    calls = cmps = 0
    for n in ast.walk(fn[0]):
        if isinstance(n, ast.If) and isinstance(n.test, ast.Call):
            f = n.test.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', '')
            calls += name == 'on_centre_excess'
        if isinstance(n, ast.Compare):
            for side in [n.left] + list(n.comparators):
                for m in ast.walk(side):
                    if (isinstance(m, ast.Attribute) and m.attr.endswith('MAX_FRAC')) or \
                            (isinstance(m, ast.Name) and m.id in ('on_max',)):
                        cmps += 1
    return calls, cmps


def test_gates_share():
    for rel, func in (('lib/search/tier_sublst.py', 'fit_sidecar'), ('lib/search/tests.py', 'fitted'),
                      ('lib/catalog/tests.py', 'fitted_positions'),
                      ('lib/catalog/tier_sublst.py', 'fit_on_centre_pool')):
        calls, cmps = _calls(os.path.join(P3, rel), func)
        assert calls == 1 and cmps == 0, (rel, func, calls, cmps)


TESTS = [test_rule, test_gates_share]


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
