#!/usr/bin/env python3
"""The search's row line is counted BEFORE the bright-source table (Gregg 2026-12-18, option (d), "All approved."): the row
line (Gregg 2026-09-05) removes every final detection of one epoch within +/-1 pixel row of a row on which 5 or more
detections of that epoch lie, Stokes I and V each on its own. Production counted the row before the table removed anything
(its table ran later, in the catalog step); v2's search applies the table first (once-in-search) and must still count the
detections the table removed. Which rules run is unchanged: a table removal keeps its 'table' ledger row, and only the
table's survivors are removed by the line.

The engine's own code is executed (lib/search/deep_search.py, read as SOURCE: the module needs the cluster's packages to
import): the whole Stokes I epoch loop and the whole Stokes V epoch loop of run_deep_cell, cut from the source and run in a
namespace of stand-ins (an identity WCS, far bodies, a table that cuts the detections the test marks), under the three ways
the table runs in the search - deep under the B-02 rules ('once-in-search': applied), the 10-minute cadence (applied), deep
under production's rules (record-only: nothing removed, so the count is the finals', as before):
  (1) rowline_drop: the indices of the finals on a line, counted over the finals and the table's removals; +/-1 row; the
      threshold; a table removal is never an index;
  (2) each Stokes and regime, four epochs in one run: A - five on one row +/-1, two of them cut by the table: the three
      survivors removed by the line, the two cuts keep 'table' (no second row); a far detection kept; B - four on a row,
      two cut: nothing removed by the line; C - four cuts and one survivor on a row: the survivor removed; D - after C, one
      detection on C's row: kept (the count is per epoch); record-only: A's five and C's five removed by the line, B and D
      kept, no 'table' row. Every detection has exactly one ledger row.
Run against the order before 2026-12-18 (the line counted over the table's survivors only), (2) fails on epochs A and C.
Data-free (numpy only). Run: python tests/test_search_rowline_count.py   (or under pytest)
"""
import ast
import os
import re
import sys
import textwrap
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_search.py')
I_LOOP = ('for d_, front, hdr_, ot_, drI_ in i_pending:', '# ── IN-CHAIN v110 VERDICT STAGE')
V_LOOP = ('for d, keptv, _vr, hdr, ot, _pm in v_pending:',
          'if _b02:                                                           # WAVE2 B-02 (rules b02-3d)')
REGIMES = (('deep', True, True), ('10min', False, True), ('deep', False, False))   # (cadence, B-02 rules, table applied)


def _src():
    with open(ENGINE) as f:
        return f.read()


def _cut(src, start, end):
    """The dedented lines of ``src`` from the one line that starts (stripped) with ``start`` to the first after it that starts
    (stripped) with ``end`` (excluded)."""
    ln = src.split('\n')
    i = [k for k, x in enumerate(ln) if x.strip().startswith(start)]
    assert len(i) == 1, (start, len(i))
    j = next(k for k in range(i[0] + 1, len(ln)) if ln[k].strip().startswith(end))
    return textwrap.dedent('\n'.join(ln[i[0]:j]))


def _engine_defs(src):
    """ROWLINE_MIN and rowline_drop (when the engine has it) of the engine's source, executed."""
    ns = {'np': np, 'ROWLINE_MIN': int(re.search(r'^ROWLINE_MIN = (\d+)', src, re.M).group(1))}
    fns = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'rowline_drop']
    if fns:
        exec(compile(ast.Module(body=fns, type_ignores=[]), ENGINE, 'exec'), ns)
    return ns


# ---------------------------------------------------------------------------------------------------------------------
# stand-ins
# ---------------------------------------------------------------------------------------------------------------------
_ATEAM = object()


class _Sky:
    def __init__(self, x, y):
        self.ra, self.dec = types.SimpleNamespace(deg=150.0 + 0.1 * x), types.SimpleNamespace(deg=40.0 + 0.1 * y)

    def separation(self, other):                    # every body and A-team source 90 deg away
        return types.SimpleNamespace(deg=np.full(6, 90.0) if other is _ATEAM else 90.0)


class _WCS:
    def __init__(self, hdr):
        self.celestial = self

    def pixel_to_world(self, x, y):
        return _Sky(x, y)


class _Tree:
    @staticmethod
    def query(uv, k=1):
        return np.array([0.5]), np.array([0])


class _RR:
    @staticmethod
    def frame_elevation(lst, ra, dec, hdr, epoch=None):
        return 60.0, 'the frame mid-time'

    @staticmethod
    def elevation_reason(el, words):
        return ''


def _gled_row(lst, scope, stokes, d, c, morph_pass, reason='', pass_ms='', jup_veto='', final=0):
    return dict(stokes=stokes, date=d, tag=c['tag'], pix_y=int(c['pix_y']), reason=reason, final=int(final))


def _table(cands, stokes, band, *a, **k):
    """The bright-source table: cuts the detections the test marks (c['cut'])."""
    return (np.array([bool(c['cut']) for c in cands], bool),
            [('table: parent S=500 at 0.30 bw (test)' if c['cut'] else '') for c in cands])


# the four epochs: (tag, pix_y, cut by the table)
EPOCHS = {'2025-01-01': [('A1', 300, False), ('A2', 301, True), ('A3', 299, True), ('A4', 300, False), ('A5', 301, False),
                         ('Afar', 100, False)],
          '2025-01-02': [('B1', 200, False), ('B2', 201, True), ('B3', 199, True), ('B4', 200, False), ('Bfar', 50, False)],
          '2025-01-03': [('C1', 250, True), ('C2', 250, True), ('C3', 251, True), ('C4', 249, True), ('C5', 251, False)],
          '2025-01-04': [('D1', 250, False)]}


def _cands(night, stokes):
    out = []
    for k, (tag, y, cut) in enumerate(EPOCHS[night]):
        x = 40 + 9 * k
        out.append(dict(tag=tag, cut=cut, pix_x=x, pix_y=y, coord=_Sky(x, y), local_snr=7.5, flux=0.5, global_snr=10.0,
                        _b02_pos=(150.0 + 0.1 * x, 40.0 + 0.1 * y), _b02_el=60.0, _pm=1))
    return out


def run_engine(src, stokes, cadence, b02):
    """Execute the engine's Stokes ``stokes`` epoch loop on the four epochs: (ledger rows, printed lines)."""
    said, gled = [], []
    nights = sorted(EPOCHS)
    ns = dict(_engine_defs(src))
    ns.update(np=np, print=lambda *a, **k: said.append(' '.join(map(str, a))), lst='05h', scope='78MHz', cadence=cadence,
              _b02=b02, gled_rows=gled, str_rows=[], _gled_row=_gled_row, _str_row=lambda *a: list(a),
              _table_and_inputs=_table, _b02_tnoise=lambda st, d: 0.2, _b02_psr=lambda *a: None,
              _fhI={d: {'BMAJ': 0.12} for d in nights}, _fhV={d: {'BMAJ': 0.13} for d in nights},
              _mid_hour_elev=lambda lst, ra, dec: np.full(len(ra), 45.0), hdr0={'CRVAL1': 150.0, 'CRVAL2': 40.0},
              em=1.5, cd=0.1, _parents=[[150.0, 40.0, 500.0]], _pa=np.array([[150.0, 40.0, 500.0]]), _ptree=_Tree(),
              _uv=lambda ra, dec: np.zeros((len(ra), 3)), GATE_LEDGER_ONLY=True, nwr=0, _tcut=[])
    if stokes == 'I':
        ns.update(i_pending=[(d, _cands(d, 'I'), {}, None, 0.25) for d in nights], WCS=_WCS, JUPITER_VETO_DEG={'Blue': 0.5},
                  MOON_VETO_DEG=0.25, ATEAM_VETO_DEG_I=5.0, _ATEAM6_COORDS=_ATEAM, _eph_time=lambda *a: '2025-01-01T10:00:00',
                  _body_skycoord=lambda body, t, d: body, _kd=lambda d: d, ebase='', _RR=_RR, _eep='frame-mid', _jtrack=None,
                  _gimgI={})
        code = _cut(src, *I_LOOP)
    else:
        ns.update(v_pending=[(d, _cands(d, 'V'), None, {}, None, 1) for d in nights], verdicts={}, _v110_removes={'FP'})
        code = _cut(src, *V_LOOP)
    exec(code, ns)
    return gled, said


def expected(applied):
    """{tag: (reason, final)} - every detection's one ledger row."""
    out = {}
    for night, rows in EPOCHS.items():
        for tag, _y, cut in rows:
            out[tag] = ('table', 0) if (cut and applied) else ('', 1)
    line = (['A1', 'A4', 'A5', 'C5'] if applied else ['A1', 'A2', 'A3', 'A4', 'A5', 'C1', 'C2', 'C3', 'C4', 'C5'])
    for tag in line:
        out[tag] = ('row-line', 0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# (1) the helper
# ---------------------------------------------------------------------------------------------------------------------
def test_rowline_drop():
    ns = _engine_defs(_src())
    assert 'rowline_drop' in ns, 'the engine has no rowline_drop (the row line counted over the finals only)'
    rd = ns['rowline_drop']
    c = lambda *ys: [dict(pix_y=y) for y in ys]
    assert ns['ROWLINE_MIN'] == 5
    assert rd(c(300, 301, 299, 300, 301), []) == {0, 1, 2, 3, 4}, 'five finals on one row +/-1'
    assert rd(c(300, 301, 299, 300), []) == set(), 'four finals are no line'
    assert rd(c(300, 302, 304, 306, 308), []) == set(), 'rows two apart are not one row +/-1'
    assert rd(c(300, 301, 300, 100), c(299, 300)) == {0, 1, 2}, ('three finals and two table removals on one row: the three '
                                                               'finals removed, the far one kept')
    assert rd(c(300), c(300, 300, 301, 299)) == {0}, 'four table removals and one final: the final removed'
    assert rd(c(300, 301), c(299)) == set(), 'three in all are no line'
    assert rd([], c(300, 300, 300, 300, 300)) == set(), 'a line of table removals alone removes nothing more'
    assert rd(c(300, 301, 299), c(300), min_n=4) == {0, 1, 2}, 'the threshold is the argument'
    assert rd(c(10, 11, 12, 13, 14, 15), []) == set(), 'a slope of rows is no line (each row +/-1 holds three)'


# ---------------------------------------------------------------------------------------------------------------------
# (2) the engine's epoch loops
# ---------------------------------------------------------------------------------------------------------------------
def engine_failures(src):
    """[(Stokes, regime, what)] of every difference between the engine's ledger and the order of 2026-12-18."""
    bad = []
    for stokes in ('I', 'V'):
        for cadence, b02, applied in REGIMES:
            reg = f'{cadence}{" B-02" if b02 else ""}'
            try:
                gled, said = run_engine(src, stokes, cadence, b02)
            except Exception as e:                                    # a broken loop is a failure, not an error of the test
                bad.append((stokes, reg, f'the loop raised {type(e).__name__}: {e}'))
                continue
            got = {}
            for r in gled:
                if r['tag'] in got:
                    bad.append((stokes, reg, f"{r['tag']}: a second ledger row ({r['reason'] or 'final'})"))
                got[r['tag']] = (r['reason'], r['final'])
            want = expected(applied)
            for tag in sorted(want):
                if got.get(tag) != want[tag]:
                    bad.append((stokes, reg, f'{tag}: {got.get(tag)} (want {want[tag]})'))
            n_line = sum(1 for s in said if 'ROW-LINE veto removed' in s)
            if n_line != 2:
                bad.append((stokes, reg, f'{n_line} row-line log lines (want 2: epochs A and C)'))
    return bad


def test_engine_counts_the_table_removals():
    bad = engine_failures(_src())
    assert not bad, bad


def main():
    fails = 0
    for name, fn in (('(1) rowline_drop: counted over the finals and the table removals, finals only removed', test_rowline_drop),
                     ('(2) the I and V epoch loops, deep B-02 / 10-minute / deep production rules', test_engine_counts_the_table_removals)):
        try:
            fn()
            print('PASS  ' + name)
        except AssertionError as e:
            fails += 1
            print('FAIL  ' + name + f'\n      {str(e)[:1500]}')
    print(f'{2 - fails} of 2 passed')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
