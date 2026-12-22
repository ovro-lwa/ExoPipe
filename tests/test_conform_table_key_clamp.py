"""The conformance's bright-parent table elevation BAND KEY clamp (P6 of lib/catalog/wraps/conform_noise.py; clv15
fix_ledger AMEND-20261222-ELEVATION-CONVENTIONS-A5-TENMIN-CONFORM-BRIGHT-SOURCE-TABLE-BAND-KEY-CLAMPED, with A4 under
DECISION-20261218-ELEVATION-FIX-CONVENTIONS).

The 10-minute floor is exact; the table step keys each row's table on the nominal-LST formula elevation. A row the exact
floor admitted with formula elevation in [24.0, 25.0) deg takes the el25-35 table and its note '[el25-35]' (the TABLE-NOTES
test, S-G13, refuses '[all-elevation]' where the band table is installed); below 24.0 deg the runner refuses; the pulsar
must-be-the-parent test keeps each row's own formula elevation; a band without an installed el25-35 table keeps
production's fallback (the all-elevation table, and S-G13 refuses its note).

Data-free: the stand-in conformance module and the stand-in parent_curve_table of tests/test_catalog_conform_noise.py (the
band split is production's own text), run through the runner as the chain runs it.
  key           rows at 24.0, 24.5, 24.999 deg take el25-35 (note and table), their per-band call receives their own
                elevation; 25.0 / 30 / 40 / 60 deg and NaN keep production's band; the done line counts the clamped rows
  identity      with no row below 25 deg the runner's table output equals the unpatched module's, byte for byte
  limit         23.99 deg refuses (exit 2), in every mode; 24.0 deg does not
  fallback      a (Stokes, band) without an installed el25-35 table: '[all-elevation]' (production's fallback), and
                tier_sublst.table_notes refuses it (S-G13 unchanged)
  env           at the 10-minute cadence with P3_TABLE_ELEV=1: no clamp env, a malformed one, min >= floor refuse; another
                cadence or P3_TABLE_ELEV unset needs none; the tables' lowest edge must equal the floor
  structure     a removals() whose per-band calls are not production's split refuses (another order, no _tab)
  config        tier_sublst.table_key_clamp_env is A4's one value (catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG, ELEV_FLOOR_DEG)
Run: python tests/test_conform_table_key_clamp.py
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

import test_catalog_conform_noise as B                                   # noqa: E402
from exopipe.phase3.lib.catalog.wraps import conform_noise as CN         # noqa: E402

B.T = os.path.join(os.environ.get('EXOPIPE3_TEST_SCRATCH') or '/tmp', f'exopipe3_tests_conform_key_clamp_{os.getpid()}')
COLS = B.ECOLS + ['el']
TABLES = '10min_I_27MHz_el25-35;10min_I_27MHz_el35-50;10min_V_27MHz_el35-50'
CLAMP = '24.0,25.0'
N, FAILS = [0], []


def check(name, ok, detail=''):
    N[0] += 1
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail and not ok else ''))
    if not ok:
        FAILS.append(name)


def row(cand, el, stokes='I', date='2025-05-02T03'):
    r = B.erow(cand, date, 200.0 + len(cand) * 0.01, 10.0, 9)
    r.update(stokes=stokes, band='27MHz', lst='19h', el=repr(el))
    return r


ROWS = [row('c240', 24.0), row('c245', 24.5), row('c2499', 24.999), row('e250', 25.0), row('e300', 30.0),
        row('e400', 40.0), row('e600', 60.0), row('enan', float('nan')),
        row('v245', 24.5, 'V'), row('v400', 40.0, 'V')]


def env(**k):
    e = {'P3_TABLE_ELEV': '1', 'STANDIN_TABLES': TABLES, CN.CLAMP_ENV: CLAMP}
    e.update(k)
    return {a: b for a, b in e.items() if b is not None}


def table(d):
    with open(os.path.join(d, 'table.csv')) as f:
        return {c: (cut, note) for c, cut, note in (ln.rstrip('\n').split('|', 2) for ln in f)}


def run(name, rows=ROWS, mode='passthrough', pct=B.PCT_STANDIN, **k):
    d, m = B.rundir(name, rows, pct=pct, cols=COLS)
    rc, out = B.child(m, d, mode, extra=env(**k))
    return d, m, rc, out


def test_key():
    d, m, rc, out = run('key')
    check('key: the runner ends rc 0 with the clamp\'s done line', rc == 0 and 'CONFORM-KEY-CLAMP done: 4 row(s)' in out, out[-800:])
    t = table(d)
    for c, el in (('c240', '24.0'), ('c245', '24.5'), ('c2499', '24.999')):
        check(f'key: formula {el} deg takes the el25-35 table, noted [el25-35]', t[c][1].startswith('[el25-35] table:'), t[c])
        check(f'key: formula {el} deg - the per-band call receives the row\'s own elevation (the pulsar test\'s input)',
              f'elev {el}' in t[c][1] and t[c][1].endswith('metric image-pixel'), t[c])
    check('key: 25.0 deg keeps production\'s el25-35, its own elevation', t['e250'][1].startswith('[el25-35]') and 'elev 25.0' in t['e250'][1])
    check('key: 30 / 40 deg keep production\'s bands', t['e300'][1].startswith('[el25-35]') and t['e400'][1].startswith('[el35-50]'))
    check('key: 60 deg (no el50-90 table installed) keeps the ruled fallback', t['e600'][1].startswith('[all-elevation]'))
    check('key: NaN keeps production\'s all-elevation', t['enan'][1].startswith('[all-elevation]') and 'elev nan' in t['enan'][1])
    check('key: V 24.5 deg without an installed el25-35 table keeps production\'s fallback (no other table invented)',
          t['v245'][1].startswith('[all-elevation]') and 'elev 24.5' in t['v245'][1] and t['v400'][1].startswith('[el35-50]'), t['v245'])
    check('key: one CONFORM-KEY-CLAMP line per clamped row (4: three I, one V)', out.count('CONFORM-KEY-CLAMP: ') == 4, out[-600:])
    check('key: the done line names the ruling and the elevation range',
          CN.CLAMP_RULE in out and '24.000-24.999 deg' in out, out[-400:])
    # the same rows through record and frozen modes
    d2, m2 = B.rundir('key_rec', ROWS, pct=B.PCT_STANDIN, cols=COLS)
    rec = os.path.join(d2, CN.FILE)
    rc2, out2 = B.child(m2, d2, 'record', record=rec, extra=env())
    check('key: record mode clamps the same rows', rc2 == 0 and table(d2) == t, out2[-600:])
    d3, m3 = B.rundir('key_frz', [r for r in ROWS if r['date'].startswith('2025-05-02')], pct=B.PCT_STANDIN, cols=COLS)
    rc3, out3 = B.child(m3, d3, 'frozen', record=rec, accepted=[B.norm_of(m3)], night='2025-05-02', extra=env())
    check('key: frozen mode (a night pass) clamps the same rows', rc3 == 0 and table(d3) == t, out3[-600:])


def test_identity():
    rows = [r for r in ROWS if r['cand_id'] in ('e250', 'e300', 'e400', 'e600', 'enan', 'v400')]
    d0, m0 = B.rundir('id0', rows, pct=B.PCT_STANDIN, cols=COLS)
    rc0, out0 = B.child(m0, d0, None, extra=env())
    d1, m1, rc1, out1 = run('id1', rows)
    with open(os.path.join(d0, 'table.csv')) as f, open(os.path.join(d1, 'table.csv')) as g:
        same = f.read() == g.read()
    check('identity: with no row below 25 deg the table output equals the unpatched module\'s, byte for byte',
          rc0 == 0 and rc1 == 0 and same and 'CONFORM-KEY-CLAMP done: 0 row(s)' in out1, out1[-400:])
    d2, m2 = B.rundir('id2', ROWS, pct=B.PCT_STANDIN, cols=COLS)
    rc2, out2 = B.child(m2, d2, None, extra=env())
    t2, t1 = table(d2), table(run('id3')[0])
    check('identity: unpatched, the same rows below 25 deg are noted [all-elevation] (what S-G13 refused)',
          rc2 == 0 and all(t2[c][1].startswith('[all-elevation]') for c in ('c240', 'c245', 'c2499')))
    check('identity: only the clamped rows differ from the unpatched run',
          {c for c in t2 if t2[c] != t1[c]} == {'c240', 'c245', 'c2499'}, {c for c in t2 if t2[c] != t1[c]})


def test_limit():
    for mode in ('passthrough', 'record', 'frozen'):
        d, m = B.rundir(f'lim_{mode}', ROWS + [row('low', 23.99)], pct=B.PCT_STANDIN, cols=COLS)
        rec = os.path.join(d, CN.FILE)
        if mode == 'frozen':
            B.child(m, d, 'record', record=rec, extra=env(**{CN.CLAMP_ENV: '23.0,25.0'}))
        rc, out = B.child(m, d, mode, record=rec if mode != 'passthrough' else None, accepted=[B.norm_of(m)],
                          night='2025-05-02', extra=env())
        check(f'limit: formula 23.99 deg refuses in {mode} mode (exit 2)',
              rc == 2 and 'CONFORM-NOISE REFUSING' in out and 'below 24 deg' in out and '23.990' in out, out[-400:])
    d, m, rc, out = run('lim_ok', ROWS + [row('edge', 24.0)])
    check('limit: 24.0 deg exactly is clamped, not refused', rc == 0 and table(d)['edge'][1].startswith('[el25-35]'), out[-300:])


def test_fallback_and_s_g13():
    import csv
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    d, m, rc, out = run('fb', [row('v245', 24.5, 'V'), row('c245', 24.5)])
    t = table(d)

    def notes(c):
        p = os.path.join(d, f'removed_{c}.csv')
        with open(p, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['cand_id', 'removal_reason'])
            w.writerow([c, t[c][1]])
        return TS.table_notes(p)
    check('fallback: S-G13 TABLE-NOTES refuses the V row\'s [all-elevation] note (no el25-35 table installed for V)',
          notes('v245')[1:] == (1, 1), notes('v245'))
    check('fallback: S-G13 TABLE-NOTES passes the clamped I row\'s [el25-35] note', notes('c245')[1:] == (1, 0), notes('c245'))


def test_env():
    for raw, what in ((None, 'is not set'), ('24', 'not "<min_deg>,<floor_deg>"'), ('25,24', 'below the floor'),
                      ('x,25', 'not "<min_deg>,<floor_deg>"'), ('nan,25', 'below the floor')):
        d, m, rc, out = run(f'env_{len(raw or "")}_{abs(hash(raw)) % 1000}', **{CN.CLAMP_ENV: raw})
        check(f'env: {CN.CLAMP_ENV}={raw!r} refuses at the 10-minute cadence with elevation bands', rc == 2 and what in out, out[-300:])
    d, m, rc, out = run('env_noelev', **{CN.CLAMP_ENV: None, 'P3_TABLE_ELEV': None})
    check('env: P3_TABLE_ELEV unset needs no clamp (no elevations: production\'s call)',
          rc == 0 and 'no band-key clamp' in out, out[-300:])
    d, m, rc, out = run('env_edge', P3_TABLE_ELEV_BANDS='24-35,35-50,50-90')
    check('env: tables whose lowest edge is not the floor refuse', rc == 2 and 'lowest edge' in out, out[-300:])


def test_structure():
    for name, old, new in (('order', 'for L in sorted(set(lab)):', 'for L in sorted(set(lab), reverse=True):'),
                           ('no _tab', 'elev=elev[idx], _tab=tab,', 'elev=elev[idx], _tab=None if L == "el25-35" else tab,')):
        assert B.PCT_STANDIN.count(old) == 1, old
        d, m, rc, out = run(f'st_{name.replace(" ", "")}', pct=B.PCT_STANDIN.replace(old, new))
        check(f'structure: a removals() whose per-band calls differ from production\'s split ({name}) refuses',
              rc == 2 and 're-port P6' in out, out[-300:])


def test_config():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    c = CFG.catalog_sublst
    e = TS.table_key_clamp_env(c)
    check('config: the clamp is A4\'s one value (PERTIE_FALLBACK_CLAMP_MIN_DEG, ELEV_FLOOR_DEG)',
          e == {CN.CLAMP_ENV: TS.pertie_clamp_env(c)[TS.PERTIE_CLAMP_ENV]} and e[CN.CLAMP_ENV] == '24.0,25.0', e)
    check('config: the value names both rulings', CN.CLAMP_RULE in c.RULED['PERTIE_FALLBACK_CLAMP_MIN_DEG']
          and any('A4' in x for x in c.RULED['PERTIE_FALLBACK_CLAMP_MIN_DEG']))
    live = B.LIVE
    if os.path.isfile(live):
        with open(live) as f:
            src = f.read()
        out, names = CN.patch(src)
        check('live: P6 applies to exopipe_ops p3s2_conform.py (once, the 10-minute call; the deep call untouched)',
              'P6-table-elev-key' in names and out.count('__CONFORM_NOISE__.removals(_PCT,') == 1
              and '_G.deep_target_beam(_l, _b, _gk[3][:10], _sp)' in out)


def main():
    shutil.rmtree(B.T, ignore_errors=True)
    os.makedirs(B.T)
    try:
        for name, fn in sorted(globals().items()):
            if name.startswith('test_') and callable(fn):
                fn()
    finally:
        shutil.rmtree(B.T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
