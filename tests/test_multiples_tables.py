"""The deep tier's separate bright-source tables for sources detected more than once (lib/catalog/multiples_tables.py; Gregg
2026-12-25: "I don't want them overturned without clear well defined rationale").

    python tests/test_multiples_tables.py [test ...]

The rule on synthetic detections: a detection the singles' table alone removes is judged by the multiples' table of its band,
Stokes and elevation band (Pool), and joins the catalog when it has a partner in another (LST hour, night) cell of its band and
its group holds the repeat (run_stage), until none leaves; Stokes I at 5-7 sigma, a row another rule removes and a row the
multiples' table keeps only by its pulsar exemption stay removed. The tables themselves: the 89 of 2026-10-08 in
parent_curve_tables.json, one for every band and Stokes the deep tier serves. The content test of the stage's catalog and the
group stage's guard, each against its defects. The chain: tests/test_catalog-deep.py (test_multiples_tables_in_the_chain); the
pool in the check: tests/test_conform_check.py; a night pass: tests/test_catalog_incremental_deep.py.

Nothing outside a temporary directory is written."""
import csv
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

from exopipe.phase3.config import CFG                                 # noqa: E402
from exopipe.phase3.lib.catalog import multiples_tables as MT         # noqa: E402

TMP = tempfile.mkdtemp(prefix='multiples_tables_')
N1, N2, N3 = '2030-01-01', '2030-01-02', '2030-01-03'
SZR = dict(rule='size-axis', full_band_size=False)


class PCT:
    """parent_curve_table's part the module reads: the tables' names and the elevation band's label."""
    keys = {'deep_V-multi_46MHz', 'deep_V-multi_46MHz_el40-50', 'deep_I-multi_46MHz'}

    @staticmethod
    def tables():
        return PCT.keys

    @staticmethod
    def _bands(el, n):
        return ['el40-50' if 40 <= e < 50 else 'el50-60' for e in el[:n]]


def refused(fn, *a, **k):
    try:
        fn(*a, **k)
    except MT.TablesRefused as e:
        return str(e)
    raise AssertionError(f'{fn.__name__} did not refuse')


def det(cid, ra, night, lst='05h', band='46MHz', stokes='V', snr='6.0', dec=40.0, **k):
    return dict(dict(cand_id=cid, lst=lst, date=night, band=band, stokes=stokes, ra=f'{ra:.5f}', dec=f'{dec:.5f}', snr=snr), **k)


def test_the_unit_is_one_image_of_a_band():
    """catalog_grouping.MULTIPLE_MIN of the deep tier (Gregg 2026-12-25): two LST hours of one night in the same band are two
    detections, and two nights are; two bands of one image are one detection, and so are one band of one hour and another band
    of the next. The grouping (grouping.multiplicity) and its content test (tests_grouping) count alike."""
    import numpy as np
    from exopipe.phase3.lib.catalog import grouping as G, tests_grouping as TG
    assert CFG.catalog_grouping.MULTIPLE_MIN == {'10min': ('windows', 2), 'deep': ('cells', 2)}, CFG.catalog_grouping.MULTIPLE_MIN
    cases = {'two hours of one night': ([('05h', N1, '46MHz'), ('06h', N1, '46MHz')], 2),
             'three hours, one band twice': ([('05h', N1, '46MHz'), ('06h', N1, '50MHz'), ('07h', N1, '50MHz')], 2),
             'two nights': ([('05h', N1, '46MHz'), ('05h', N2, '46MHz')], 2),
             'two nights, a band each': ([('05h', N1, '46MHz'), ('07h', N2, '50MHz')], 2),
             'two bands of one image': ([('05h', N1, '46MHz'), ('05h', N1, '50MHz')], 1),
             'a band in each of two hours': ([('05h', N1, '46MHz'), ('06h', N1, '50MHz')], 1),
             'one image, a second attempt': ([('05h', N1, '46MHz'), ('05h_b', N1, '46MHz')], 1)}
    rows = [dict(lst=l, night=n, band=b, group=g) for g, (ds, _k) in enumerate(cases.values()) for l, n, b in ds]
    d = {k: np.array([r[k] for r in rows], dtype=object if k == 'lst' else None) for k in ('lst', 'night', 'band')}
    labels = np.array([r['group'] for r in rows])
    got, flag = G.multiplicity(d, labels, 'deep'), G.is_multiple(d, labels, 'deep')
    for g, (name, (_ds, want)) in enumerate(cases.items()):
        assert set(got[labels == g]) == {want} and set(flag[labels == g]) == {want >= 2}, (name, got[labels == g], want)
        assert TG._cells([r for r in rows if r['group'] == g]) == want, name


def test_the_tables_of_2026_10_08_are_there_for_every_band():
    from exopipe.phase3.lib.search import parent_curve_table as P
    keys = [k for k in P.tables() if '-multi_' in k and k.startswith('deep_')]
    assert len(keys) == 89, len(keys)
    bands = ['Full', 'Red', 'Green', 'Blue'] + [f'{f}MHz' for f in (18, 23, 27, 32, 36, 41, 46, 50, 55, 59, 64, 69, 73, 78, 82)]
    for S in 'IV':
        for b in bands:
            for el in (25.0, 45.0, 60.0, 88.0):
                k = MT.table_key(P, S, b, el)
                assert k in P.tables() and k.startswith(f'deep_{S}-multi_{b}'), (S, b, el, k)
    assert any(MT.table_key(P, 'I', b, 27.0) != MT.table_key(P, 'I', b, 80.0) for b in bands), 'no elevation band is used'


def test_table_key_and_the_settings_refuse_what_they_cannot_apply():
    assert MT.table_key(PCT, 'V', '46MHz', 45.0) == 'deep_V-multi_46MHz_el40-50'
    assert MT.table_key(PCT, 'V', '46MHz', 55.0) == 'deep_V-multi_46MHz'
    assert 'no bright-source table deep_V-multi_50MHz' in refused(MT.table_key, PCT, 'V', '50MHz', 45.0)
    g = CFG.catalog_grouping
    keep = g.MULTIPLES_TABLES, g.MULTIPLES_RULE, g.MULTIPLE_MIN
    try:
        assert g.MULTIPLES_TABLES == ('deep',) and MT.active() and MT.table_minimum() == 2
        g.MULTIPLES_TABLES = ('deep', 'sublst')
        assert "['sublst']" in refused(MT.active)
        g.MULTIPLES_TABLES = ()
        assert not MT.active()
        g.MULTIPLES_TABLES, g.MULTIPLES_RULE = ('deep',), 'production'
        assert not MT.active(), 'production applies them in its own fork'
        g.MULTIPLE_MIN = dict(keep[2], deep=('windows', 2))
        assert "counts 'windows'" in refused(MT.table_minimum)
    finally:
        g.MULTIPLES_TABLES, g.MULTIPLES_RULE, g.MULTIPLE_MIN = keep


def led(i, stokes='V', snr='6.0', final='0', date=N1, x=None):
    return dict(lst='05h', scope='46MHz', stokes=stokes, date=date, final=final, ra=str(80 + i), dec='40', snr=snr, size_beams='1.0',
                size_flag='', axis_norm='1.0', pix_x=str(100 + (i if x is None else x)), pix_y='7', veto_reason='table')


def test_the_pool_judges_what_the_singles_table_alone_removes():
    rs = [led(0, snr='4.99'), led(1, snr='-5.0'), led(2, 'I', '6.99'), led(3, 'I', '7.0'), led(4), led(5), led(6), led(7, final='1'),
          led(8, final='1'), led(9, final='1')]
    pos = {id(r): (float(r['ra']), 40.0) for r in rs}
    say = {id(rs[4]): (True, 'table: cut'), id(rs[5]): (False, 'table-exempt: pulsar')}
    asked = []

    def decide(x):
        asked.extend(x)
        return {id(r): say.get(id(r), (False, '')) for r in x if r is not rs[6]}
    p = MT.Pool()
    p.judge(rs, {id(r): (True, 'table: 3 Jy') for r in rs}, decide, {id(r): 45.0 for r in rs}, pos, PCT, SZR)
    assert rs[0] not in asked and rs[2] not in asked, 'a detection below the multiples\' S/N minimum was judged'
    assert [x[0] for x in p.items] == [rs[1], rs[3], rs[7], rs[8], rs[9]], [x[0]['ra'] for x in p.items]
    assert [x[3] for x in p.items] == ['deep_V-multi_46MHz_el40-50', 'deep_I-multi_46MHz'] + ['deep_V-multi_46MHz_el40-50'] * 3
    assert p.n['below the S/N minimum'] == 2 and p.n['removed by the multiples table'] == 1 and p.n['not judged'] == 1 \
        and p.n['kept only by a pulsar exemption'] == 1, p.n
    # the rows: a final's catalog row (not one another rule removes too), a built row of the gate ledger, each once
    raw = [det('VD_1', 87.0, N1), det('VD_2', 88.0, N1), det('VD_3', 81.0, N1)]
    judged = [dict(cand_id='VD_1', rule='table'), dict(cand_id='VD_2', rule='table'), dict(cand_id='VD_2', rule='daytime')]
    p.items.append((led(3, 'I', '7.0'), pos[id(rs[3])], 'table: 3 Jy', 'deep_I-multi_46MHz'))        # a cell executed twice

    def build(r, q):
        return det(f"{r['stokes']}T_{r['pix_x']}", q[0], r['date'], stokes=r['stokes'], snr=r['snr'])
    got = p.rows(raw, {id(rs[7]): 0, id(rs[8]): 1}, judged, [], build)
    assert [r['cand_id'] for r in got] == ['IT_103', 'VD_1'], got
    assert got[1]['pool_source'] == 'judge-again' and got[0]['pool_source'] == 'search' and got[0]['pix_x'] == '103' \
        and got[1]['multiples_table'] == 'deep_V-multi_46MHz_el40-50' and got[1]['singles_note'] == 'table: 3 Jy', got
    assert p.n['removed by another rule too'] == 1 and p.n['in the catalog already'] == 1, p.n
    assert 'they keep 2 (Stokes I 1, V 1)' in p.words(got), p.words(got)


def test_the_size_rule_the_attempts_were_searched_under_still_removes():
    r = dict(led(1, 'I', '7.5'), size_beams='3.0')
    p = MT.Pool()
    from exopipe.phase3.lib.search import size_rule as SZ
    keep = SZ.final_findings
    try:
        SZ.final_findings = lambda rows, full_band: ['too large'] if rows[0]['size_beams'] == '3.0' and rows[0]['final'] == '1' else []
        szr = dict(rule='envelope', full_band_size=False)
        p.judge([r], {id(r): (True, 'x')}, lambda x: {id(q): (False, '') for q in x}, {id(r): 45.0}, {id(r): (81.0, 40.0)}, PCT, szr)
    finally:
        SZ.final_findings = keep
    assert not p.items and p.n['size or axis rule'] == 1, p.n


BEAMS = {('V', '46MHz'): 0.5, ('V', '50MHz'): 0.5, ('I', '46MHz'): 0.5}


def test_partner_first():
    cat = [det('c1', 10.0, N1), det('c2', 20.0, N1, lst='06h'), det('c3', 30.0, N1), det('c4', 40.0, N2, band='50MHz'),
           det('c5', 50.0, N2, stokes='I'), det('c6', 60.0, N2, snr='-6')]
    pool = [det('other_night', 10.1, N2), det('next_hour', 20.1, N1), det('same_cell', 30.1, N1), det('other_band', 40.0, N1),
            det('other_stokes', 50.0, N1), det('other_sign', 60.0, N1), det('p1', 70.0, N1), det('p2', 70.1, N3), det('far', 10.7, N2)]
    near = MT.partnered(pool, cat, BEAMS, 1.0)
    assert near == {'other_night', 'next_hour', 'other_sign', 'p1', 'p2'}, near
    # the distance is between the peak positions, not the fitted ones
    got = MT.partnered([det('p', 10.4, N2)], [det('c', 10.0, N1, peak_ra='11.5', peak_dec='40.0')], BEAMS, 1.0)
    assert not got
    assert 'no beam' in refused(MT.partnered, [det('x', 1.0, N1, band='Blue')], [], BEAMS, 1.0)


def table_of(rows, group):
    return [dict(cand_id=r['cand_id'], lst=r['lst'], date=r['date'], band=r['band'], multiples_id=group(r)) for r in rows]


def test_settle_until_every_row_that_joined_has_its_repeat():
    cat = [det('c1', 10.0, N1), det('c2', 30.0, N1, band='50MHz')]
    pool = [det('a', 10.1, N2), det('b', 30.0, N2), det('d', 50.0, N1), det('e', 50.0, N2)]
    # b's group holds two cells, but one of its own band; d and e belong together only while b is grouped
    calls = []

    def group(rows):
        ids = {r['cand_id'] for r in rows}
        calls.append(ids)
        return table_of(rows, lambda r: {'c1': 1, 'a': 1, 'c2': 2, 'b': 2, 'd': 3, 'e': 3 if 'b' in ids else 4}[r['cand_id']])
    keep, left, n = MT.settle(cat, pool, group, 2)
    assert [r['cand_id'] for r in keep] == ['a'] and left == {'b': 1, 'd': 2, 'e': 2} and n == 3, (keep, left, n)
    assert calls[-1] == {'c1', 'c2', 'a'} and MT.settle(cat, [], group, 2) == ([], {}, 0)


def wcsv(p, cols, rows):
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore', restval='')
        w.writeheader()
        w.writerows(rows)
    return p


COLS = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'snr', 'conform_note']
POS = ['pos_kind', 'pos_ra', 'pos_dec', 'peak_ra', 'peak_dec']


def fitted(rows):
    return [dict(r, pos_kind='template', pos_ra=r['ra'], pos_dec=r['dec'], peak_ra=r['ra'], peak_dec=r['dec']) for r in rows]


def world(name):
    d = os.path.join(TMP, name)
    os.makedirs(d)
    more = lambda t: dict(singles_note='table: x', multiples_table=t, pool_source='search', pix_x='1', pix_y='2')      # noqa: E731
    src = wcsv(f'{d}/src.csv', COLS + POS, fitted([det('c1', 10.0, N1), det('c2', 30.0, N1), det('i1', 10.0, N1, stokes='I', snr='9')]))
    pool = wcsv(f'{d}/pool.csv', COLS + MT.POOL_COLS, [dict(det('a', 10.1, N2), **more('deep_V-multi_46MHz')),
                                                      dict(det('b', 30.1, N2), **more('deep_V-multi_46MHz')),
                                                      dict(det('z', 80.0, N2), **more('deep_V-multi_46MHz')),
                                                      dict(det('e', 90.0, N2), **more('deep_V-multi_46MHz')),
                                                      dict(det('i2', 10.1, N2, stokes='I', snr='8'), **more('deep_I-multi_46MHz'))])
    bc = ['stokes', 'lst', 'band', 'date', 'bmaj_deg']
    beams = wcsv(f'{d}/beams.csv', bc, [dict(stokes=S, lst='05h', band='46MHz', date=n, bmaj_deg='0.5') for S in 'IV' for n in (N1, N2)])
    os.makedirs(f'{d}/before')                              # an earlier pass: its catalog, and what became of its pool beside it
    wcsv(f'{d}/before/{MT.RECORD}', MT.RECORD_COLS, [dict(det(c, ra, n, lst='07h', stokes=S), outcome=o) for c, ra, n, S, o in (
        ('V_z', 80.1, N3, 'V', MT.NO_PARTNER), ('V_c', 30.0, N3, 'V', MT.NO_REPEAT), ('V_in', 30.1, N3, 'V', MT.READMITTED),
        ('V_e', 90.2, N1, 'V', MT.NO_PARTNER), ('V_o1', 120.0, N3, 'V', MT.NO_PARTNER), ('V_o2', 120.1, N1, 'V', MT.NO_PARTNER), ('I_a', 10.1, N3, 'I', MT.NO_PARTNER))])
    before = (wcsv(f'{d}/before/master_catalog.csv', COLS + POS, fitted([det('old', 90.1, N3, lst='07h')])),
              wcsv(f'{d}/before_beams.csv', bc, [dict(stokes='V', lst='07h', band='46MHz', date=N3, bmaj_deg='0.5')]))
    return d, src, pool, beams, before


def stage(w, earlier=True, fit=None, seen=None):
    d, src, pool, beams, before = w
    group_id = {'c1': 1, 'a': 1, 'c2': 2, 'b': 3, 'e': 4, 'old': 4, 'i1': 5, 'i2': 5}          # b near c2, yet not its source

    def fit_(a, b):
        cols, rows = MT._read(a)
        wcsv(b, cols + POS, fitted(rows))

    def group_of(S, allbeams, scratch, state, label, mode, new):
        if seen is not None:
            seen[S] = [r['lst'] for r in MT._read(allbeams)[1]], mode, new
        return lambda rows: table_of(rows, lambda r: group_id[r['cand_id']])
    return MT.run_stage(src, pool, beams, d, None, fit or fit_, earlier=[before] if earlier else (), group_mode='incremental',
                        group_of=group_of)


def test_the_stage_writes_the_catalog_and_its_record():
    w = world('stage')
    d, src, pool, beams, before = w
    seen = {}
    n = stage(w, seen=seen)
    assert n == dict(I=dict(pool=1, no_partner=0, no_repeat=0, readmitted=1, rounds=1, waiting=0, waiting_earlier=1),
                     V=dict(pool=4, no_partner=1, no_repeat=1, readmitted=2, rounds=2, waiting=2, waiting_earlier=3)), n
    assert '07h' in seen['V'][0] and seen['V'][1:] == ('incremental', False), seen
    out = f'{d}/master_catalog.csv'
    cols, rows = MT._read(out)
    assert [r['cand_id'] for r in rows] == ['c1', 'c2', 'i1', 'a', 'e', 'i2'], rows           # never a row of an earlier night
    assert [r[MT.TABLE_COL] for r in rows] == ['singles'] * 3 + ['deep_V-multi_46MHz'] * 2 + ['deep_I-multi_46MHz']
    assert {r['cand_id']: r['outcome'] for r in MT._read(f'{d}/{MT.RECORD}')[1]} == {
        'a': MT.READMITTED, 'e': MT.READMITTED, 'i2': MT.READMITTED, 'b': MT.NO_REPEAT, 'z': MT.NO_PARTNER}
    assert not [x for x in os.listdir(d) if x.startswith('group_')], os.listdir(d)
    assert not MT.record_failures(out, src, pool), MT.record_failures(out, src, pool)
    # the content test against each defect of the catalog
    good = [dict(r) for r in rows]

    def bad(change, c=cols):
        rs = change([dict(r) for r in good])
        p = wcsv(f'{d}/defect/master_catalog.csv', c, rs)
        return MT.record_failures(p, src, pool)
    os.makedirs(f'{d}/defect')
    shutil.copy(f'{d}/{MT.RECORD}', f'{d}/defect/{MT.RECORD}')
    assert not bad(lambda r: r)

    def edit(i, **k):
        def f(rs):
            rs[i].update(k)
            return rs
        return f
    for what, change, words in (
            ('a changed catalog row', edit(0, snr='7'), 'not all there, unchanged'),
            ('a catalog row gone', lambda rs: rs[1:], 'not all there, unchanged'),
            ('a wrong table on a catalog row', edit(1, bright_table='deep_V-multi_46MHz'), "not marked as the singles'"),
            ('a row the record left out', lambda rs: rs + [dict(rs[3], cand_id='b')], 'are not those'),
            ('a row that joined gone', lambda rs: rs[:-1], 'are not those'),
            ('another table', edit(3, bright_table='deep_I-multi_46MHz'), 'judged by'),
            ('Stokes I below 7 sigma', edit(5, snr='6.9'), 'below the multiples'),
            ('no fitted position', edit(3, pos_kind=''), 'no fitted position'),
            ('a moved peak', edit(3, peak_ra='10.2'), 'no fitted position')):
        got = bad(change)
        assert any(words in x for x in got), (what, got)
    assert bad(lambda r: r, [c for c in cols if c != 'conform_note']), 'a missing column passed'
    # the guard of the group stage: the detection's own band must hold the repeat
    t = wcsv(f'{d}/det.csv', ['cand_id', 'lst', 'date', 'band', 'multiples_id'],
             table_of(good + [det('old', 90.1, N3, lst='07h')], lambda r: {'c1': 1, 'a': 1, 'e': 4, 'old': 4}.get(r['cand_id'], 9)))
    assert not MT.failures(t, out, 'V')
    t = wcsv(f'{d}/det2.csv', ['cand_id', 'lst', 'date', 'band', 'multiples_id'],
             table_of(good, lambda r: {'c1': 1, 'a': 1, 'e': 4}.get(r['cand_id'], 9)))
    assert "1 detection(s) only the multiples' bright-source tables keep" in MT.failures(t, out, 'V')[0]
    assert not MT.failures(t, src, 'V'), 'a catalog without the column has no such row'


def test_a_night_pass_counts_the_detections_that_wait_for_the_next_all_nights_pass():
    """Review of #336: the singles' table removes a source on two nights appended one after the other; neither night pass finds the
    other detection in a catalog. Counted: z of this night, b (its partner V_c), V_z, V_c and V_e (its partner e joined with this
    night) of the earlier one; not a detection whose partner the earlier pass took back (V_in), nor two of the earlier passes near
    each other (they have been counted)."""
    w = world('wait')
    d, src, pool, beams, before = w
    n = stage(w)
    words = MT.stage_words(n)
    assert ("2 of this night's detections left out and 3 left out before lie within a beam of each other or of this night's catalog "
            "and wait for the next all-nights pass") in words.split('; Stokes V')[1], words
    left, rows = [det('z', 80.0, N2), det('b', 30.1, N2)], [det('c1', 10.0, N1)]
    got = MT.waiting(left, rows, [before], {('V', '46MHz'): 0.5, ('I', '46MHz'): 0.5}, 1.0)
    assert got == ({'V': 2}, {'V': 2}), got                  # (I_a has no partner among these rows)
    cols, rec = MT._read(f'{d}/before/{MT.RECORD}')
    wcsv(f'{d}/before/{MT.RECORD}', cols, [r for r in rec if r['cand_id'] not in ('V_c', 'V_z')])
    n = stage(w)
    assert (n['V']['waiting'], n['V']['waiting_earlier']) == (0, 1), n
    # two hours of one night are two detections; the same image is not
    wcsv(f'{d}/before/{MT.RECORD}', cols, [dict(det('V_h', 80.1, N2, lst=L), outcome=MT.NO_PARTNER) for L in ('05h',)])
    assert stage(w)['V']['waiting'] == 0
    wcsv(f'{d}/before/{MT.RECORD}', cols, [dict(det('V_h', 80.1, N2, lst=L), outcome=MT.NO_PARTNER) for L in ('06h',)])
    assert stage(w)['V']['waiting'] == 1
    os.remove(f'{d}/before/{MT.RECORD}')
    n = stage(w)
    assert n['V']['waiting'] is None and 'is not known (a catalog before has no multiples_table_record.csv)' in MT.stage_words(n), n
    n = stage(w, earlier=False)                              # an all-nights pass judges every pair: nothing to count
    assert 'waiting' not in n['V'] and 'wait' not in MT.stage_words(n), n


def test_the_stage_refuses_inputs_that_do_not_belong():
    w = world('refuse')
    d, src, pool, beams, before = w
    assert stage(w, earlier=False)['V']['readmitted'] == 1, "without the earlier night e has no partner"
    assert 'does not hold the rows' in refused(stage, w, fit=lambda a, b: wcsv(b, COLS + MT.POOL_COLS + POS, []))
    cols, rows = MT._read(pool)
    wcsv(pool, cols, rows + [rows[0]])
    assert 'twice' in refused(stage, w)
    wcsv(pool, cols, rows + [dict(rows[0], cand_id='c1')])
    assert 'in the catalog' in refused(stage, w)
    wcsv(pool, [c for c in cols if c != 'singles_note'], rows)
    assert 'other columns' in refused(stage, w)
    wcsv(pool, cols, [])
    assert stage(w)['V'] == dict(pool=0, no_partner=0, no_repeat=0, readmitted=0, rounds=0, waiting=0, waiting_earlier=1)
    assert not MT.record_failures(f'{d}/master_catalog.csv', src, pool)
    scols, srows = MT._read(src)
    wcsv(src, scols + [MT.TABLE_COL], srows)
    assert 'already' in refused(stage, w)


ORDER = [k for k, v in list(globals().items()) if k.startswith('test_') and isinstance(v, types.FunctionType)]


def main(names):
    fails = 0
    try:
        for n in names or ORDER:
            try:
                globals()[n]()
                print(f'PASS {n}', flush=True)
            except Exception as e:                                                                     # noqa: BLE001
                import traceback
                fails += 1
                print(f'FAIL {n}: {type(e).__name__}: {e}', flush=True)
                traceback.print_exc()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(names or ORDER) - fails} of {len(names or ORDER)} passed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
