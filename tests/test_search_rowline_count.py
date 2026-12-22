#!/usr/bin/env python3
"""The search's row line is counted in PRODUCTION'S ORDER (Gregg 2026-12-18, option (d), "All approved.": "as production did",
archived and new nights sharing one count): the row line (Gregg 2026-09-05) removes every final detection of one epoch within
+/-1 pixel row of a row on which 5 or more detections of that epoch lie, Stokes I and V each on its own. Production's search
ran its line after its own gates (morphology, mstruct, size, the Jupiter / Moon / A-team vetoes, V's v110) and BEFORE the
elevation floor and the Jupiter track (B-02, its catalog step) and the bright-source table (its catalog step). v2's search
applies those three first (once-in-search) and must still count the detections they removed - a V one only when v110 keeps
it (production judged it with v110 before its line; the search judges it with the epoch's survivors and records the verdict on
its ledger row). Which rules run is unchanged: a removal keeps its own ledger row, and only finals are removed by the line.

The engine's own code is executed (lib/search/deep_search.py, read as SOURCE: the module needs the cluster's packages to
import): the whole Stokes I epoch loop; for Stokes V the per-epoch gate block (mstruct to the Jupiter track), the in-chain v110
stage and the whole post-v110 epoch loop of run_deep_cell, cut from the source and run in a namespace of stand-ins (an identity
WCS, far bodies, an elevation floor and a Jupiter track that remove the detections the test marks, a table that cuts the
detections the test marks, a v110 that gives each detection the verdict the test marks), under the three ways the rules run in
the search - deep under the B-02 rules ('once-in-search': floor, track and table applied), the 10-minute cadence (table
applied, no B-02), deep under production's rules (no B-02, the table record-only: the count is the finals'):
  (1) rowline_drop: the indices of the finals on a line, counted over the finals and the removals; +/-1 row; the threshold;
      a removal is never an index;
  (2) each Stokes and regime, seven epochs in one run, every detection's one ledger row compared with production's order (the
      oracle ``expected``): A - five on one row +/-1, two cut by the table: the three survivors removed by the line, the two
      cuts keep 'table'; a far detection kept; B - four on a row, two cut: nothing removed by the line; C - four cuts and one
      survivor on a row: the survivor removed; D - after C, one detection on C's row: kept (the count is per epoch); E - five
      on a row, one below the elevation floor, one on the Jupiter track, one cut by the table, two survivors: under B-02 the
      two survivors removed by the line (a V removal counted because v110 keeps it), its v110 verdict on the removal's
      ledger row; F - one below the floor that v110 judges FP, three survivors, one table cut: Stokes I's line (no v110)
      removes the three, Stokes V's count leaves the FP out (four: no line); G - after E and F, four on E's row: kept (the
      floor's and the track's removals are counted per epoch too).
Run against the order of #288's first head (the table's removals counted, not the floor's or the track's), (2) fails on E
(both Stokes) and F (I); against the order before 2026-12-18, also on A and C.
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
V_GATE = ("jup = _body_skycoord('jupiter', _te, _kd(d)) if jrad else None", '# RECORD the per-epoch surviving-candidate count')
V110 = ('# ── IN-CHAIN v110 VERDICT STAGE', '# Gregg 2026-09-04: FP removed')
V_LOOP = ('for d, keptv, _vr, hdr, ot, _pm in v_pending:',
          'if _b02:                                                           # WAVE2 B-02 (rules b02-3d)')
REGIMES = (('deep', True, True), ('10min', False, True), ('deep', False, False))   # (cadence, B-02 rules, table applied)
TRACK_NIGHT = '2025-01-03'                                  # the co-added night whose Jupiter track the test's track is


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


def _pos(x, y):
    return round(150.0 + 0.1 * x, 5), round(40.0 + 0.1 * y, 5)


class _RR:
    """The elevation floor (25 deg) and the Jupiter track: they remove the detections the test marks ('el', 'trk')."""
    LOW, TRACK = set(), set()

    @staticmethod
    def frame_elevation(lst, ra, dec, hdr, epoch=None, function=None):
        assert function == 'exact-altaz', f'the floor judged under {function!r}, not the engine\'s function (_efn)'
        return (20.0 if (round(ra, 5), round(dec, 5)) in _RR.LOW else 60.0), 'the frame mid-time'

    @staticmethod
    def frame_band_elevation(lst, ra, dec, hdr, epoch=None):
        """The table band's key (the formula at the floor's time): the same stand-in value as the floor's."""
        return 20.0 if (round(ra, 5), round(dec, 5)) in _RR.LOW else 60.0

    @staticmethod
    def deep_table_key(band_el, floor_el, epoch=None, function=None):
        assert (epoch, function) == ('frame-mid', 'exact-altaz')
        return band_el

    @staticmethod
    def elevation_reason(el, words):
        return f'elevation {el} deg < 25 deg at {words}' if el < 25.0 else ''

    @staticmethod
    def jupiter_track_hit(ra, dec, scope, track):
        return TRACK_NIGHT if (round(ra, 5), round(dec, 5)) in _RR.TRACK else None


def _gled_row(lst, scope, stokes, d, c, morph_pass, reason='', pass_ms='', jup_veto='', final=0):
    return dict(stokes=stokes, date=d, tag=c['tag'], pix_y=int(c['pix_y']), reason=reason, final=int(final))


def _v110(judged):
    """The in-chain v110 stand-in: each detection's marked verdict ('inconclusive' unmarked); ``judged`` collects the tags."""
    def verdicts(lst, scope, base, cell_work, master_I, hdr0, em, cd, v_pending):
        out = {}
        for d, keptv, *_rest in v_pending:
            for c in keptv:
                judged.append(c['tag'])
                out[f'{d}_{round(c["coord"].ra.deg, 5)}_{round(c["coord"].dec.deg, 5)}'] = c['v110'] or 'inconclusive'
        return out
    return verdicts


def _table(cands, stokes, band, *a, **k):
    """The bright-source table: cuts the detections the test marks (c['cut'])."""
    return (np.array([bool(c['cut']) for c in cands], bool),
            [('table: parent S=500 at 0.30 bw (test)' if c['cut'] else '') for c in cands])


# the seven epochs: (tag, pix_y, cut by the table, removed by the elevation floor 'el' / the Jupiter track 'trk', v110 verdict)
EPOCHS = {'2025-01-01': [('A1', 300, False, '', ''), ('A2', 301, True, '', ''), ('A3', 299, True, '', ''),
                         ('A4', 300, False, '', ''), ('A5', 301, False, '', ''), ('Afar', 100, False, '', '')],
          '2025-01-02': [('B1', 200, False, '', ''), ('B2', 201, True, '', ''), ('B3', 199, True, '', ''),
                         ('B4', 200, False, '', ''), ('Bfar', 50, False, '', '')],
          '2025-01-03': [('C1', 250, True, '', ''), ('C2', 250, True, '', ''), ('C3', 251, True, '', ''),
                         ('C4', 249, True, '', ''), ('C5', 251, False, '', '')],
          '2025-01-04': [('D1', 250, False, '', '')],
          '2025-01-05': [('E1', 350, False, 'el', ''), ('E2', 351, False, 'trk', ''), ('E3', 349, True, '', ''),
                         ('E4', 350, False, '', ''), ('E5', 351, False, '', ''), ('Efar', 150, False, '', '')],
          '2025-01-06': [('F1', 380, False, 'el', 'FP'), ('F2', 380, False, '', ''), ('F3', 381, False, '', ''),
                         ('F4', 379, False, '', ''), ('F5', 380, True, '', '')],
          '2025-01-07': [('G1', 350, False, '', ''), ('G2', 351, False, '', ''), ('G3', 349, False, '', ''),
                         ('G4', 350, False, '', '')]}
X0 = {'2025-01-05': 200, '2025-01-06': 300, '2025-01-07': 400}   # E's, F's and G's pixels apart from every other epoch's


def _cands(night, stokes):
    out = []
    for k, (tag, y, cut, mark, v110) in enumerate(EPOCHS[night]):
        x = X0.get(night, 40) + 9 * k
        out.append(dict(tag=tag, cut=cut, v110=v110, pix_x=x, pix_y=y, coord=_Sky(x, y), local_snr=7.5, flux=0.5,
                        global_snr=10.0, _b02_pos=_pos(x, y), _b02_el=60.0, _b02_key=60.0, _pm=1))
        (_RR.LOW if mark == 'el' else _RR.TRACK if mark == 'trk' else set()).add(_pos(x, y))
    return out


def run_engine(src, stokes, cadence, b02):
    """Execute the engine's Stokes ``stokes`` code on the seven epochs: (ledger rows, printed lines, the tags v110 judged)."""
    said, gled, judged = [], [], []
    nights = sorted(EPOCHS)
    _RR.LOW, _RR.TRACK = set(), set()
    ns = dict(_engine_defs(src))
    ns.update(np=np, os=os, print=lambda *a, **k: said.append(' '.join(map(str, a))), lst='05h', scope='78MHz',
              cadence=cadence, _b02=b02, gled_rows=gled, str_rows=[], _gled_row=_gled_row, _str_row=lambda *a: list(a),
              _GLED_FP='fp_prediction', _table_and_inputs=_table, _b02_tnoise=lambda st, d: 0.2, _b02_psr=lambda *a: None,
              _fhI={d: {'BMAJ': 0.12} for d in nights}, _fhV={d: {'BMAJ': 0.13} for d in nights},
              _mid_hour_elev=lambda lst, ra, dec: np.full(len(ra), 45.0), hdr0={'CRVAL1': 150.0, 'CRVAL2': 40.0},
              em=1.5, cd=0.1, _parents=[[150.0, 40.0, 500.0]], _pa=np.array([[150.0, 40.0, 500.0]]), _ptree=_Tree(),
              _uv=lambda ra, dec: np.zeros((len(ra), 3)), GATE_LEDGER_ONLY=True, nwr=0, _tcut=[], _RR=_RR,
              _eep='frame-mid', _efn='exact-altaz', _jtrack=['track'] if b02 else [], _body_skycoord=lambda body, t, d: body, _kd=lambda d: d)
    if stokes == 'I':
        ns.update(i_pending=[(d, _cands(d, 'I'), {}, None, 0.25) for d in nights], WCS=_WCS, JUPITER_VETO_DEG={'Blue': 0.5},
                  MOON_VETO_DEG=0.25, ATEAM_VETO_DEG_I=5.0, _ATEAM6_COORDS=_ATEAM, _eph_time=lambda *a: '2025-01-01T10:00:00',
                  ebase='', _gimgI={})
        exec(_cut(src, *I_LOOP), ns)
        return gled, said, judged
    # V: each epoch through the gate block (mstruct, the bodies, A-team, the floor, the track), then the cell's v110 stage,
    # then the post-v110 epoch loop (table, row line)
    gate = _cut(src, *V_GATE)
    ns.update(v_after={}, v_pending=[], vetoed_v=[], ms_destr=np.zeros((500, 500)), ms_raw=np.zeros((500, 500)), _ssA_V={},
              sstack_V=None, SIGMA_MSTRUCT=5.0, jrad=None, _te='2025-01-01T10:00:00', wcs=_WCS(None), MOON_VETO_DEG=0.25,
              _ATEAM6_COORDS=_ATEAM, ATEAM_VETO_DEG_V=3.0, _v110_cell_verdicts=_v110(judged), base='', cell_work='',
              master_I=None, _v110_removes={'FP'})
    for d in nights:
        ns.update(d=d, keptv=_cands(d, 'V'), vetoed_ms=[], vetoed_jup=[], vetoed_moon=[])
        exec(gate, ns)
        ns['v_pending'].append((d, ns['keptv'], None, {}, None, 1))
    exec(_cut(src, *V110), ns)
    exec(_cut(src, *V_LOOP), ns)
    return gled, said, judged


def expected(stokes, b02, applied):
    """Production's order, the oracle: ({tag: (reason, final)} - every detection's one ledger row, {tag: v110 verdict} of
    the floor's and the track's V removals, the number of epochs whose line removes a final). Per epoch: the B-02 rules
    (under b02), V's v110 (FP removed), the table (when applied) each remove a detection with its own row; the line counts
    every detection production's line counted - the finals and the floor's, track's and table's removals, a V one of the
    floor or track unless v110 judged it FP - and removes the finals within +/-1 row of a row holding 5 or more."""
    out, fp, n_ep = {}, {}, 0
    for night, rows in EPOCHS.items():
        counted = []
        for tag, y, cut, mark, v110 in rows:
            if b02 and mark:
                out[tag] = ('elevation' if mark == 'el' else f'jupiter-track:{TRACK_NIGHT}', 0)
                if stokes == 'V':
                    fp[tag] = v110 or 'inconclusive'
                if stokes == 'I' or v110 != 'FP':
                    counted.append((tag, y))
            elif stokes == 'V' and v110 == 'FP':
                out[tag] = ('v110:FP', 0)
            else:
                out[tag] = ('table', 0) if (cut and applied) else ('', 1)
                counted.append((tag, y))
        ys = [y for _t, y in counted]
        line = {t for t, y in counted if any(sum(abs(v - r) <= 1 for v in ys) >= 5 and abs(y - r) <= 1 for r in ys)}
        hit = [t for t in line if out[t] == ('', 1)]
        for t in hit:
            out[t] = ('row-line', 0)
        n_ep += bool(hit)
    return out, fp, n_ep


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
    assert rd(c(300, 301, 300, 100), c(299, 300)) == {0, 1, 2}, ('three finals and two removals on one row: the three '
                                                               'finals removed, the far one kept')
    assert rd(c(300), c(300, 300, 301, 299)) == {0}, 'four removals and one final: the final removed'
    assert rd(c(300, 301), c(299)) == set(), 'three in all are no line'
    assert rd([], c(300, 300, 300, 300, 300)) == set(), 'a line of removals alone removes nothing more'
    assert rd(c(300, 301, 299), c(300), min_n=4) == {0, 1, 2}, 'the threshold is the argument'
    assert rd(c(10, 11, 12, 13, 14, 15), []) == set(), 'a slope of rows is no line (each row +/-1 holds three)'


# ---------------------------------------------------------------------------------------------------------------------
# (2) the engine's epoch loops
# ---------------------------------------------------------------------------------------------------------------------
def engine_failures(src):
    """[(Stokes, regime, what)] of every difference between the engine's ledger and production's order."""
    bad = []
    for stokes in ('I', 'V'):
        for cadence, b02, applied in REGIMES:
            reg = f'{cadence}{" B-02" if b02 else ""}'
            try:
                gled, said, judged = run_engine(src, stokes, cadence, b02)
            except Exception as e:                                    # a broken loop is a failure, not an error of the test
                bad.append((stokes, reg, f'the code raised {type(e).__name__}: {e}'))
                continue
            got, fpg = {}, {}
            for r in gled:
                if r['tag'] in got:
                    bad.append((stokes, reg, f"{r['tag']}: a second ledger row ({r['reason'] or 'final'})"))
                got[r['tag']] = (r['reason'], r['final'])
                if 'fp_prediction' in r:
                    fpg[r['tag']] = r['fp_prediction']
            want, fp, n_ep = expected(stokes, b02, applied)
            for tag in sorted(want):
                if got.get(tag) != want[tag]:
                    bad.append((stokes, reg, f'{tag}: {got.get(tag)} (want {want[tag]})'))
            for tag in sorted(fp):              # the v110 verdict of a V floor / track removal, on its own ledger row
                if fpg.get(tag) != fp[tag]:
                    bad.append((stokes, reg, f'{tag}: ledger fp_prediction {fpg.get(tag)!r} (want {fp[tag]!r})'))
            if stokes == 'V' and len(judged) != len(set(judged)):
                bad.append((stokes, reg, f'v110 judged a detection twice: {sorted(judged)}'))
            n_line = sum(1 for s in said if 'ROW-LINE veto removed' in s)
            if n_line != n_ep:
                bad.append((stokes, reg, f'{n_line} row-line log lines (want {n_ep})'))
    return bad


def test_oracle_pins_the_order():
    """The oracle states the cases the test is for (so a wrong oracle cannot pass a wrong engine)."""
    w = lambda *a: expected(*a)[0]
    i_b02, v_b02, v_10 = w('I', True, True), w('V', True, True), w('V', False, True)
    assert [w('I', True, True)[t] for t in ('A1', 'A2', 'C5', 'D1')] == [('row-line', 0), ('table', 0), ('row-line', 0), ('', 1)]
    assert all(w(st, *r[1:])[t] == ('', 1) for st in ('I', 'V') for r in REGIMES for t in ('G1', 'G2', 'G3', 'G4'))
    assert [i_b02[t] for t in ('E1', 'E2', 'E3', 'E4', 'E5', 'Efar')] == [
        ('elevation', 0), (f'jupiter-track:{TRACK_NIGHT}', 0), ('table', 0), ('row-line', 0), ('row-line', 0), ('', 1)]
    assert [v_b02[t] for t in ('E4', 'E5')] == [('row-line', 0)] * 2, 'V: the floor / track removals v110 keeps are counted'
    assert [i_b02[t] for t in ('F2', 'F3', 'F4')] == [('row-line', 0)] * 3, 'I: the floor removal is counted (no v110)'
    assert [v_b02[t] for t in ('F1', 'F2', 'F3', 'F4', 'F5')] == [('elevation', 0), ('', 1), ('', 1), ('', 1), ('table', 0)], \
        'V: a floor removal v110 judges FP is not counted'
    assert expected('V', True, True)[1] == {'E1': 'inconclusive', 'E2': 'inconclusive', 'F1': 'FP'}
    assert [v_10[t] for t in ('E1', 'E2', 'E4', 'F1')] == [('row-line', 0)] * 3 + [('v110:FP', 0)], 'no B-02: survivors'
    assert [expected(st, *r[1:])[2] for st in ('I', 'V') for r in REGIMES] == [4, 4, 4, 3, 3, 3]


def test_engine_counts_in_productions_order():
    bad = engine_failures(_src())
    assert not bad, bad


def _engine_ledger_defs(src):
    """The engine's module-level ledger columns, its verdict column index _GLED_FP and its _gled_row, executed from its source."""
    names = {'GLED_COLS', 'GLED_COLS_V1', 'GLED_COLS_TABLE', '_GLED_FP', '_GLED_EXTRA'}
    body = [n for n in ast.parse(src).body
            if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == '_gled_row')]
    ns = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), ENGINE, 'exec'), ns)
    return ns


def test_verdict_column_is_the_ledgers():
    """The engine's _GLED_FP indexes the 'fp_prediction' column of the rows its own _gled_row writes. The tests above supply
    their own column name, so a wrong index would pass them and, at run time, leave a V floor / track removal's ledger row
    without its v110 verdict while overwriting another column (independent review of 12e62b00, 2026-12-19)."""
    ns = _engine_ledger_defs(_src())
    cols, i = ns['GLED_COLS'], ns['_GLED_FP']
    assert cols[i] == 'fp_prediction', (i, cols[i])
    row = ns['_gled_row']('10h', 'deep', 'V', '2026-12-09', {'ra': 1.0, 'dec': 2.0, 'fp_prediction': 'FP-MARK'}, 0)
    assert len(row) == len(cols), (len(row), len(cols))
    assert row[i] == 'FP-MARK' and row.count('FP-MARK') == 1, (i, row)


def main():
    fails = 0
    tests = (('(1) rowline_drop: counted over the finals and the removals, finals only removed', test_rowline_drop),
             ('(2a) the oracle states production\'s order', test_oracle_pins_the_order),
             ('(2b) the I and V code, deep B-02 / 10-minute / deep production rules', test_engine_counts_in_productions_order),
             ('(3) the V verdict goes to the ledger\'s fp_prediction column', test_verdict_column_is_the_ledgers))
    for name, fn in tests:
        try:
            fn()
            print('PASS  ' + name)
        except AssertionError as e:
            fails += 1
            print('FAIL  ' + name + f'\n      {str(e)[:1500]}')
    print(f'{len(tests) - fails} of {len(tests)} passed')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
