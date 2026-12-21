"""The 10-minute swap's served-removals gate (lib/serve/tenmin_removals.py) and the cumulative merge's per-LST re-judging
gate (lib/catalog/wraps/sublst_rejudge_per_lst.py, sublst_build.merge_call / scripts.run_through):

  1. the match: the same detection under the same cand_id, or renamed and moved within the band's radius, is KEPT (its
     source keeps its members); two candidates within the radius REFUSE; a band without a radius REFUSES;
  2. the gate: an unchanged version passes; a lost row, source or queue entry refuses without an approval and passes with
     one; a stale approval refuses; an incomplete served version refuses; an absent U is a first publish;
  3. the removal's reason from the records (elevation, deep omission, conformance, search-tier, envelope, row-line,
     measurement, another search veto, unexplained, not re-detected) and the reason check of a ruling of
     APPROVALS_REASON_CHECKED_TENMIN (row, source, queue);
  4. the switch: serve --tier sublst's switch_stage seals only through the gate (refused: U unchanged, the build back;
     approved: switched), and the dry form (removals_describe) says which;
  5. the committed approvals files (run SLSTB, one ruling each, pinned) and the match radii;
  6. the per-LST runner: its gates, its census of production's drop and merge (synthetic and, when present, the real
     files), a merge run through it (each LST's gate, the module value restored), its refusals; scripts.run_through.

Run: python3 tests/test_tenmin_removals.py, or pytest. Scratch under tempfile.gettempdir() (TMPDIR)."""
import contextlib
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TMP = os.path.join(tempfile.gettempdir(), 'exopipe3_tests_tenmin_removals')

from exopipe.phase3.config import CFG                            # noqa: E402
from exopipe.phase3.core.record import Refusal                   # noqa: E402
from exopipe.phase3.lib.serve import served_removals as SR       # noqa: E402
from exopipe.phase3.lib.serve import tenmin_removals as TR       # noqa: E402

RUNNER = os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'catalog', 'wraps', 'sublst_rejudge_per_lst.py')
RAD = {'23MHz': 14.06, '32MHz': 10.6}
R0, RE = 'R-TEST-PLAIN', 'R-TEST-ELEV'      # an unchecked ruling; a ruling checked by 'elevation'
CHECKED = {RE: 'elevation'}
MC_COLS = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'snr', 'peak_ra', 'peak_dec']
A, B2, LOST, IK = ('V1_13h_2025-04-01T01_23MHz_0001', 'V1_13h_2025-04-01T01_23MHz_0002', 'V1_13h_2025-04-01T02_23MHz_0000',
                   'I1_13h_2025-04-01T01_23MHz_0003')


def load_runner():
    import importlib.util
    spec = importlib.util.spec_from_file_location('sublst_rejudge_per_lst_test', RUNNER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def write_csv(path, cols, rows, header=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        if header:
            w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, '') for c in cols] if isinstance(r, dict) else r)


def mc_row(cid, ra, dec, snr='7.0'):
    p = cid.split('_')
    return dict(cand_id=cid, lst=p[1], date=p[2], band=p[3], stokes=p[0][0], ra=ra + 0.001, dec=dec, snr=snr, peak_ra=ra,
                peak_dec=dec)


def make_run(d, rows, sources, queues):
    """A 10-minute run: master_catalog.csv / selected_all.csv of ``rows``; ``sources`` {(cat dir, band, source_id):
    [cand_ids]}; ``queues`` {queue file: [page ids]}."""
    write_csv(f'{d}/master_catalog.csv', MC_COLS, rows)
    write_csv(f'{d}/selected_all.csv', ['cand_id'], [{'cand_id': r['cand_id']} for r in rows])
    for sub in ('source_catalogs_V', 'source_catalogs_I'):
        os.makedirs(f'{d}/{sub}', exist_ok=True)
    by = {}
    for (sub, band, sid), mem in sources.items():
        by.setdefault((sub, band), []).append((sid, mem))
    for (sub, band), xs in by.items():
        write_csv(f'{d}/{sub}/{band}_sources_survivors.csv', ['source_id', 'identity_id'],
                  [{'source_id': s, 'identity_id': s} for s, _ in xs])
        write_csv(f'{d}/{sub}/{band}_source_members.csv', ['source_id', 'band', 'cand_id'],
                  [{'source_id': s, 'band': band, 'cand_id': c} for s, m in xs for c in m])
    for q, ids in queues.items():
        write(f'{d}/judgements/{q}', '# selection\n' + ''.join(i + '\n' for i in ids))
    return d


def served_world(d):
    return make_run(d, [mc_row(A, 100.0, 30.0), mc_row(B2, 101.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(IK, 120.0, 10.0)],
                    {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'J0644+3000'): [B2],
                     ('source_catalogs_V', '23MHz', 'J0720+2000'): [LOST],
                     ('source_catalogs_V_multi', '23MHz', 'J0720+2000'): [LOST],      # the multi pages' catalog
                     ('source_catalogs_I', '23MHz', 'J0800+1000'): [IK]},
                    {'queue_p3s3_V.txt': ['J0640+3000_13h_2025-04-01T01_23MHz', 'J0720+2000_13h_2025-04-01T02_23MHz'],
                     'queue_p3s3_V_multi.txt': ['J0720+2000_13h_2025-04-01T02_23MHz'],
                     'queue_p3s3_I.txt': ['J0800+1000_13h_2025-04-01T01_23MHz']})


def new_world(d, keep_lost=False, extra=(), queue_v=None):
    """The new version: A kept, B2 renamed to _0005 and moved 2 arcmin, IK kept; LOST gone unless ``keep_lost``."""
    b5 = 'V1_13h_2025-04-01T01_23MHz_0005'
    rows = [mc_row(A, 100.0, 30.0), mc_row(b5, 101.0 + 2 / 60 / 0.866, 30.0), mc_row(IK, 120.0, 10.0)] + list(extra)
    src = {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'J0644+3000'): [b5],
           ('source_catalogs_I', '23MHz', 'J0800+1000'): [IK]}
    qv, qm = ['J0640+3000_13h_2025-04-01T01_23MHz'], []
    if keep_lost:
        rows.append(mc_row('V1_13h_2025-04-01T02_23MHz_0009', 110.0, 20.0))
        src[('source_catalogs_V', '23MHz', 'J0720+2000')] = ['V1_13h_2025-04-01T02_23MHz_0009']
        src[('source_catalogs_V_multi', '23MHz', 'J0720+2000')] = ['V1_13h_2025-04-01T02_23MHz_0009']
        qv.append('J0720+2000_13h_2025-04-01T02_23MHz')
        qm.append('J0720+2000_13h_2025-04-01T02_23MHz')
    return make_run(d, rows, src, {'queue_p3s3_V.txt': qv if queue_v is None else queue_v, 'queue_p3s3_V_multi.txt': qm,
                                   'queue_p3s3_I.txt': ['J0800+1000_13h_2025-04-01T01_23MHz']})


def refuses(fn, *a, **k):
    try:
        fn(*a, **k)
    except Refusal as e:
        return str(e)
    except SystemExit as e:
        return f'SystemExit {e.code}'
    return None


@contextlib.contextmanager
def patch(*triples):
    old = [(o, n, getattr(o, n)) for o, n, _ in triples]
    try:
        for o, n, v in triples:
            setattr(o, n, v)
        yield
    finally:
        for o, n, v in reversed(old):
            setattr(o, n, v)


def fresh(name):
    d = os.path.join(TMP, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def gate_in(d, entries, served=None, checked=None, ev=None):
    """TR.gate on the world of ``d`` (served at d/Run_SLSTB, a plain legacy directory), the deep root = d."""
    U = f'{d}/Run_SLSTB'
    with patch((SR, 'deep_root', lambda: d)):
        return TR.gate(U, served or U, entries, 'SLSTB', checked=checked if checked is not None else {}, radius=RAD,
                       evidence=ev or TR.Evidence(lambda L: f'{d}/lst_{L}', lambda L, b, S: f'{d}/jobs/{L}_{b}_{S}'))


def run_gate(d, entries, new, **k):
    g = gate_in(d, entries, **k)
    with patch((SR, 'deep_root', lambda: d)):
        try:
            return g(new), g.lines
        except Refusal as e:
            return str(e), g.lines


# ---- 1. the match ------------------------------------------------------------------------------------------------------
def test_match():
    d = fresh('match')
    S, N = served_world(f'{d}/Run_SLSTB'), new_world(f'{d}/new')
    m = TR.match(TR.catalog_rows(S), TR.catalog_rows(N), RAD)
    assert m['map'] == {A: A, 'V1_13h_2025-04-01T01_23MHz_0005': B2, IK: IK} and not m['ambiguous'], m
    assert [x[:2] for x in m['renamed']] == [(B2, 'V1_13h_2025-04-01T01_23MHz_0005')] and len(m['moved']) == 1 \
        and 1.9 < m['moved'][0][2] < 2.1, m
    # the renamed detection's source keeps its member (translated), so nothing of it is lost
    st = TR.translate(SR.read_state(N, layout=TR.LAYOUT), m['map'])
    assert st['sources'][('V', '23MHz', 'J0644+3000')]['members'] == frozenset([B2]), st['sources']
    assert all(c in st['rows']['master_catalog.csv'] for c in (A, B2, IK)), st['rows']
    # an unmatched new row keeps its cand_id under 'new:'; a row of another band, window or Stokes never matches
    other = mc_row('V1_13h_2025-04-01T01_32MHz_0000', 100.0, 30.0)
    m2 = TR.match(TR.catalog_rows(S), {**TR.catalog_rows(N), other['cand_id']: TR.catalog_rows(
        make_run(f'{d}/o', [other], {}, {}))[other['cand_id']]}, RAD)
    assert other['cand_id'] not in m2['map'], m2['map']
    assert TR.translate({'rows': {'master_catalog.csv': {'X'}}, 'sources': {}}, {})['rows']['master_catalog.csv'] == {'new:X'}
    # two candidates within the radius of one served row: AMBIGUOUS
    amb = [mc_row(A, 100.0, 30.0), mc_row('V1_13h_2025-04-01T01_23MHz_0007', 101.02, 30.0),
           mc_row('V1_13h_2025-04-01T01_23MHz_0008', 100.98, 30.0), mc_row(IK, 120.0, 10.0)]
    m3 = TR.match(TR.catalog_rows(S), TR.catalog_rows(make_run(f'{d}/amb', amb, {}, {})), RAD)
    assert m3['ambiguous'] and m3['ambiguous'][0][0] == B2, m3
    # the same cand_id beyond the radius is not the same detection
    far = [dict(mc_row(A, 100.0, 30.0), peak_ra=100.0, peak_dec=31.0)]
    m4 = TR.match(TR.catalog_rows(S), TR.catalog_rows(make_run(f'{d}/far', far, {}, {})), RAD)
    assert A not in m4['map'].values(), m4
    # a band without a radius, and a row without a finite position, REFUSE
    assert 'has no match radius' in refuses(TR.match, TR.catalog_rows(S), TR.catalog_rows(N), {'32MHz': 1.0})
    bad = make_run(f'{d}/bad', [dict(mc_row(A, 100.0, 30.0), peak_ra='nan')], {}, {})
    assert 'no finite position' in refuses(TR.catalog_rows, bad)
    write_csv(f'{d}/nocol/master_catalog.csv', ['cand_id', 'lst'], [])
    assert 'has no column' in refuses(TR.catalog_rows, f'{d}/nocol')
    assert TR.radii({'23MHz': '14.06'}) == {'23MHz': 14.06} and 'no match radius' in refuses(TR.radii, {})


# ---- 2. the gate -------------------------------------------------------------------------------------------------------
def test_gate():
    d = fresh('gate')
    served_world(f'{d}/Run_SLSTB')
    same = new_world(f'{d}/same', keep_lost=True)
    ok, lines = run_gate(d, (), same)
    assert ok[0] is True and '0 rows, 0 sources and 0 queue entries no longer served' in ok[1] \
        and '2 rows renamed or moved' in ok[1], ok
    N = new_world(f'{d}/new')
    why, lines = run_gate(d, (), N)
    assert why.startswith('served_removals_approved: the version') and 'without an approved entry' in why \
        and LOST in why and 'V/23MHz:J0720+2000' in why and 'V_multi/23MHz:J0720+2000' in why, why
    # the row alone approved: the source and its queue entry still refuse
    why, _ = run_gate(d, (('SLSTB', LOST, R0),), N)
    assert 'without an approved entry' in why and 'V/23MHz:J0720+2000' in why, why
    why, _ = run_gate(d, (('SLSTB', LOST, R0), ('SLSTB', 'V/23MHz:J0720+2000', R0)), N)
    assert 'without an approved entry' in why and 'V_multi/23MHz:J0720+2000' in why, why     # the multi pages' source
    APP = (('SLSTB', LOST, R0), ('SLSTB', 'V/23MHz:J0720+2000', R0), ('SLSTB', 'V_multi/23MHz:J0720+2000', R0))
    ok, lines = run_gate(d, APP, N)
    assert ok[0] is True and '1 rows, 2 sources and 2 queue entries no longer served, each approved' in ok[1], ok
    assert any('reason ' + LOST in x for x in lines) and any(x.startswith('matched: ') for x in lines), lines
    # a stale approval (names nothing served) refuses; another run's approval is ignored (it must name a run of the root)
    os.makedirs(f'{d}/Run_P3SX')
    why, _ = run_gate(d, APP + (('SLSTB', 'V1_none', R0),), N)
    assert 'approval names nothing served' in why and 'V1_none' in why, why
    ok, _ = run_gate(d, APP + (('P3SX', 'V1_none', R0),), N)
    assert ok[0] is True, ok
    # an ambiguous match refuses even when nothing is lost
    amb = make_run(f'{d}/amb', [mc_row(A, 100.0, 30.0), mc_row('V1_13h_2025-04-01T01_23MHz_0007', 101.02, 30.0),
                                mc_row('V1_13h_2025-04-01T01_23MHz_0008', 100.98, 30.0), mc_row(IK, 120.0, 10.0),
                                mc_row('V1_13h_2025-04-01T02_23MHz_0009', 110.0, 20.0)], {}, {})
    why, _ = run_gate(d, (), amb)
    assert 'ambiguously' in why and 'AMBIGUOUS: served ' + B2 in why, why
    # the served side: incomplete -> refused; U absent -> a first publish (passes, nothing compared)
    os.remove(f'{d}/Run_SLSTB/selected_all.csv')
    why, _ = run_gate(d, (), same)
    assert 'holds no selected_all.csv' in why, why
    e = fresh('gate_absent')
    with patch((SR, 'deep_root', lambda: e)):
        g2 = TR.gate(f'{e}/Run_SLSTB', None, (), 'SLSTB', checked={}, radius=RAD)
        assert g2(same)[0] is True and 'first publish' in g2(same)[1]


# ---- 3. the reasons and the reason check -------------------------------------------------------------------------------
def reasons_world(d):
    """Served rows lost in windows T03..T13, each with one record (T03 also with a ledger veto: the elevation record wins)."""
    W = lambda k: f'V1_13h_2025-04-01T{k:02d}_23MHz_0000'
    rows = [mc_row(W(k), 100.0 + k, 30.0, snr='6.5') for k in range(3, 14)]
    S = make_run(f'{d}/Run_SLSTB', rows + [mc_row(A, 100.0, 30.0)],
                 {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'JX'): [W(3)]}, {})
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0)], {('source_catalogs_V', '23MHz', 'J0640+3000'): [A]}, {})
    L = f'{d}/lst_13h'
    write_csv(f'{L}/master_catalog_elevation_floor_fitted.csv', MC_COLS + ['window_elevation_deg'],
              [dict(mc_row('V1_13h_2025-04-01T03_23MHz_0004', 103.05, 30.0), window_elevation_deg='24.9')])
    write_csv(f'{L}/master_catalog.csv', MC_COLS, [mc_row('V1_13h_2025-04-01T04_23MHz_0002', 104.02, 30.0)])
    write_csv(f'{N}/deep_omission_dropped.csv', ['kind', 'lst', 'stokes', 'view', 'source_id', 'band', 'cand_id', 'night',
                                                'why', 'detail'],
              [dict(kind='member', lst='13h', stokes='V', view='main', source_id='JY', band='23MHz',
                    cand_id='V1_13h_2025-04-01T04_23MHz_0002', night='2025-04-01', why='omitted', detail='')])
    write_csv(f'{L}/rejected.csv', ['veto', 'cell', 'subband', 'stokes', 'tier', 'ts', 'ra_deg', 'dec_deg', 'snr',
                                    'pos_err_arcsec', 'cand_id', 'detail'],
              [dict(veto='per-band table: parent', cell='13h_23MHz', subband='23MHz', stokes='V', ra_deg=105.01,
                    dec_deg=30.0, cand_id='V1_13h_2025-04-01T05_23MHz_0003')])
    J = f'{d}/jobs/13h_23MHz_V'
    write_csv(f'{J}/refusals/13h_23MHz{TR.SEARCHTIER}', None, [['13h', '23MHz', '2025-04-01T06', 'V', '0.9', '0.5',
                                                               'ratio2xmedian', 'utc'],
                                                              ['13h', '23MHz', '2025-04-01T07', 'I', '0.9', '0.5',
                                                               'ratio2xmedian', 'utc']], header=False)
    led = ['date', 'ra', 'dec', 'snr', 'final', 'veto_reason', 'size_role', 'size_verdict']
    write_csv(f'{J}/v_deep_ledger.csv', led, [
        dict(date='2025-04-01T03', ra=103.0, dec=30.0, snr=6.4, final=0, veto_reason='row-line'),
        dict(date='2025-04-01T07', ra=107.03, dec=30.0, snr=6.0, final=0, veto_reason='gaussfit-size',
             size_role='gate:envelope', size_verdict='gaussfit-size'),
        dict(date='2025-04-01T07', ra=107.0, dec=30.0, snr=9.0, final=1, veto_reason=''),   # nearer, but the S/N decides
        dict(date='2025-04-01T08', ra=108.0, dec=30.0, snr=6.6, final=0, veto_reason='row-line'),
        dict(date='2025-04-01T09', ra=109.0, dec=30.0, snr=5.1, final=0, veto_reason='reject_local_snr'),
        dict(date='2025-04-01T10', ra=110.0, dec=30.0, snr=6.5, final=0, veto_reason='sanity'),
        dict(date='2025-04-01T11', ra=111.0, dec=30.0, snr=6.5, final=1, veto_reason=''),
        dict(date='2025-04-01T12', ra=112.0, dec=31.0, snr=6.5, final=0, veto_reason='row-line'),   # 60 arcmin away
        dict(date='2025-04-01T13', ra=113.0, dec=30.0, snr=6.5, final=0, veto_reason='gaussfit-size',
             size_role='flag', size_verdict='gaussfit-size')])
    return S, N, W


def test_reasons():
    d = fresh('reasons')
    S, N, W = reasons_world(d)
    ev = TR.Evidence(lambda L: f'{d}/lst_{L}', lambda L, b, S_: f'{d}/jobs/{L}_{b}_{S_}')
    lost = [W(k) for k in range(3, 14)]
    why = TR.removal_reasons(lost, TR.catalog_rows(S), N, RAD, ev)
    got = {k: why[W(k)][0] for k in range(3, 14)}
    assert got == {3: 'elevation', 4: 'deep_omission', 5: 'conformance', 6: 'search_tier', 7: 'envelope', 8: 'row_line',
                   9: 'measurement', 10: 'search_veto', 11: 'unexplained', 12: 'not_redetected',
                   13: 'search_veto'}, (got, why)
    assert 'master_catalog_elevation_floor_fitted.csv' in why[W(3)][1] and 'omitted' in why[W(4)][1] \
        and 'per-band table' in why[W(5)][1] and 'ratio2xmedian' in why[W(6)][1], why
    # a missing search job: unexplained (named); a selected_all row the served catalog lacks: unexplained
    ev2 = TR.Evidence(lambda L: f'{d}/lst_{L}', lambda L, b, S_: f'{d}/nojobs')
    assert TR.removal_reasons([W(12)], TR.catalog_rows(S), N, RAD, ev2)[W(12)][0] == 'unexplained'
    assert TR.removal_reasons(['V1_x'], {}, N, RAD, ev)['V1_x'][0] == 'unexplained'
    # a dropped cand_id the LST run does not hold refuses (no position to match by)
    write_csv(f'{d}/new2/deep_omission_dropped.csv', ['kind', 'lst', 'stokes', 'band', 'cand_id', 'why'],
              [dict(kind='m', lst='13h', stokes='V', band='23MHz', cand_id='V1_13h_2025-04-01T04_23MHz_0099', why='w')])
    assert 'does not hold' in refuses(TR.removal_reasons, [W(4)], TR.catalog_rows(S), f'{d}/new2', RAD, ev)


def test_reason_check():
    d = fresh('reasoncheck')
    S, N, W = reasons_world(d)
    ev = TR.Evidence(lambda L: f'{d}/lst_{L}', lambda L, b, S_: f'{d}/jobs/{L}_{b}_{S_}')
    rest = tuple(('SLSTB', W(k), R0) for k in range(4, 14))
    # the row removed by the elevation floor and its source (every member lost by it): pass under the elevation ruling
    ok, _ = run_gate(d, rest + (('SLSTB', W(3), RE), ('SLSTB', 'V/23MHz:JX', RE)), N, checked=CHECKED, ev=ev)
    assert ok[0] is True, ok
    # the source under the checked ruling, its member approved under an unchecked ruling: passes (its member is approved
    # and removed by the rule)
    ok, _ = run_gate(d, rest + (('SLSTB', W(3), R0), ('SLSTB', 'V/23MHz:JX', RE)), N, checked=CHECKED, ev=ev)
    assert ok[0] is True, ok
    # a row approved under the elevation ruling that another rule removed: REASON NOT
    why, _ = run_gate(d, tuple(x for x in rest if x[1] != W(5)) + (('SLSTB', W(5), RE), ('SLSTB', W(3), RE),
                                                                    ('SLSTB', 'V/23MHz:JX', RE)), N, checked=CHECKED, ev=ev)
    assert f"approval {W(5)} ({RE}) REASON NOT 'elevation'" in why and 'conformance' in why, why
    # a source under the elevation ruling whose member is removed by another rule (the ruling checked by 'conformance')
    why, _ = run_gate(d, rest + (('SLSTB', W(3), RE), ('SLSTB', 'V/23MHz:JX', 'R-TEST-CONF')), N,
                      checked=dict(CHECKED, **{'R-TEST-CONF': 'conformance'}), ev=ev)
    assert "approval V/23MHz:JX (R-TEST-CONF) REASON NOT 'conformance'" in why \
        and "no lost member removed by 'conformance'" in why, why
    # a queue entry lost while its source is kept, approved under a checked ruling: REASON NOT
    e = fresh('reasoncheck_q')
    served_world(f'{e}/Run_SLSTB')
    Nq = new_world(f'{e}/new', keep_lost=True, queue_v=['J0640+3000_13h_2025-04-01T01_23MHz'])
    why, _ = run_gate(e, (('SLSTB', 'V/23MHz:J0720+2000', RE),), Nq, checked=CHECKED)
    assert 'lost the source, which the new version still serves' in why, why
    # the configured map: rules of RULES only
    assert 'not among' in refuses(TR.reason_checked, types.SimpleNamespace(APPROVALS_REASON_CHECKED_TENMIN={'R': 'x'}))


# ---- 4. the switch and its dry form ------------------------------------------------------------------------------------
def test_switch():
    from exopipe.phase3.core.record import Run
    from exopipe.phase3.lib.serve import flow, sublst_build as SB, versions
    d = fresh('switch')
    U = f'{d}/Run_SLSTB'
    B = U + CFG.serve.SUBLST_BUILD_SUFFIX
    served_world(U)
    new_world(B)
    J = CFG.serve.SUBLST_JOURNALS[0]
    write(f'{U}/{J}/judgements.jsonl', '{"a": 1}\n')                     # the served journal, carried to the build
    write(f'{B}/{J}/judgements.jsonl', '{"a": 1}\n')
    plan = types.SimpleNamespace(U=U, U_src=U, run_name='Run_SLSTB', parity=False, pages=[], tier='sublst', lsts=['13h'])
    cc = CFG.catalog_conform
    stubs = [(flow, 'build_page_index', lambda u, R, publisher=False: None), (flow, '_index_current', lambda R: ''),
             (SR, 'deep_root', lambda: d), (SB, 'lst_run', lambda L: f'{d}/lst_{L}'), (CFG.paths, 'SUBLST_ROOT', d),
             (cc, 'APPROVED_SERVED_REMOVALS', ()), (cc, 'APPROVED_SERVED_REMOVALS_FILES', ()),
             (cc, 'APPROVALS_REASON_CHECKED_TENMIN', {})]
    with patch(*stubs):
        dry = SB.removals_describe(plan)
        assert 'the switch REFUSES (unapproved loss or stale approval)' in dry[0] and LOST in '\n'.join(dry), dry
        run = Run('serve', ['test'], f'{d}/out', CFG, config_sections=None)
        state = flow.new_state()
        state.update(version=versions.place(U, B), carry_src=U, design_b=False, marks={})
        u = SB.switch_stage(run, plan, state)
        assert u.status == 'refused' and (u.reason or '').startswith('served_removals_approved: the version') \
            and os.path.isdir(B) and not os.path.islink(U) and os.path.isfile(f'{U}/master_catalog.csv'), (u.status,
                                                                                                          u.reason)
        with patch((cc, 'APPROVED_SERVED_REMOVALS', (('SLSTB', LOST, R0), ('SLSTB', 'V/23MHz:J0720+2000', R0),
                                                     ('SLSTB', 'V_multi/23MHz:J0720+2000', R0)))):
            dry = SB.removals_describe(plan)
            assert 'the switch passes' in dry[0], dry
            state['version'] = v = versions.place(U, B)
            u = SB.switch_stage(run, plan, state)
        assert u.status == 'done' and os.path.islink(U) and u.meta.get('version') == v.vid \
            and 'each approved' in str(u.meta.get('served_removals')) \
            and any('served removals (served_removals_approved)' in n for n in u.notes), (u.status, u.reason, u.meta)
        # a parity switch has no served-removals check (its source is the parity run)
        assert "if not plan.parity:" in open(SB.__file__).read()


# ---- 5. the committed approvals and radii ------------------------------------------------------------------------------
TENMIN_FILES = {'approvals/tenmin_envelope_20261219.csv': ('envelope', 1233, 61),
                'approvals/tenmin_search_tier_20261219.csv': ('search_tier', 93, 24),
                'approvals/tenmin_row_line_20261219.csv': ('row_line', 52, 10),
                'approvals/tenmin_measurement_4_sources_20261219.csv': ('measurement', 4, 4),
                'approvals/tenmin_elevation_exact_20261219.csv': ('elevation', 335, 142)}


def test_committed():
    cc = CFG.catalog_conform
    files = dict(cc.APPROVED_SERVED_REMOVALS_FILES)
    assert set(TENMIN_FILES) <= set(files), files
    chk = TR.reason_checked()
    assert chk == cc.APPROVALS_REASON_CHECKED_TENMIN and set(chk.values()) == {v[0] for v in TENMIN_FILES.values()}, chk
    for rel, (rule, n_rows, n_keys) in TENMIN_FILES.items():
        es = SR.file_entries(((rel, files[rel]),))
        rulings = {e[2] for e in es}
        assert {e[0] for e in es} == {'SLSTB'} and len(rulings) == 1 and chk[rulings.pop()] == rule, (rel, es[:3])
        keys = [e[1] for e in es]
        assert sum('/' in k and ':' in k for k in keys) == n_keys and len(keys) - n_keys == n_rows, (rel, len(keys))
        assert all(k.split('_')[0] in ('V1', 'I1') for k in keys if '/' not in k), rel
    four = {k for e in SR.file_entries((('approvals/tenmin_measurement_4_sources_20261219.csv',
                                         files['approvals/tenmin_measurement_4_sources_20261219.csv']),)) for k in [e[1]]
            if '/' in k}
    assert four == {'V/23MHz:J1516+0702', 'V/23MHz:J0219+6541', 'V/32MHz:J2004+3552', 'V/32MHz:J0900+4638'}, four
    # every reader refuses a file changed without its pin; the protected keys
    assert {'APPROVED_SERVED_REMOVALS_FILES', 'APPROVALS_REASON_CHECKED_TENMIN'} <= set(cc.PROTECTED_KEYS)
    assert 'SUBLST_REMOVALS_MATCH_ARCMIN' in CFG.serve.PROTECTED_KEYS
    rad = TR.radii()
    assert set(rad) == {f'{m}MHz' for m in (18, 23, 27, 32, 36, 41, 46, 50, 55, 59, 64, 69, 73, 78, 82)} | {
        'Blue', 'Green', 'Red'} and all(4 < r < 17 for r in rad.values()), rad
    assert rad['18MHz'] > rad['82MHz'] and rad['Red'] > rad['Green'] > rad['Blue'], rad


# ---- 6. the per-LST runner ---------------------------------------------------------------------------------------------
DROP_OK = '''import os
SIZE_GATE_7_8 = float(os.environ.get('P3_SIZE_GATE_7_8', '1.7'))


def filter_rows(L):
    return _rejudge(L, 1)


def _rejudge(L, x):
    return SIZE_GATE_7_8
'''
MERGE_OK = '''import json
import sys
import sublst_deep_omission_drop as OMIT
out = {L: OMIT.filter_rows(L) for L in sys.argv[2:]}
with open(sys.argv[1] + '/gates.json', 'w') as f:
    json.dump(dict(out=out, after=OMIT.SIZE_GATE_7_8, name=__name__, argv0=sys.argv[0]), f)
'''


def test_runner_gates_and_census():
    R = load_runner()
    assert R.gates('{"13h": "inf", "00h": 1.7}', ['13h', '00h']) == {'13h': float('inf'), '00h': 1.7}
    for raw, lsts, want in (('', ['13h'], 'is not set'), ('x', ['13h'], 'not JSON'), ('[1]', ['13h'], 'not {LST: gate}'),
                            ('{"13h": "a"}', ['13h'], 'not a number'), ('{"13h": "nan"}', ['13h'], 'not a positive'),
                            ('{"13h": 0}', ['13h'], 'not a positive'), ('{"13h": 1}', ['13h', '00h'], 'the merge takes')):
        got = R.gates(raw, lsts)
        assert isinstance(got, str) and want in got, (raw, got)
    assert R.census_drop(DROP_OK) == [] and R.census_merge(MERGE_OK) == []
    bad = {
        'read outside': DROP_OK + '\n\ndef other():\n    return SIZE_GATE_7_8\n',
        'assigned 2 time': DROP_OK + '\nSIZE_GATE_7_8 = 2.0\n',
        'assigned or deleted again': DROP_OK.replace('    return SIZE_GATE_7_8', '    SIZE_GATE_7_8 = 3\n    return 1'),
        'global': DROP_OK.replace('def _rejudge(L, x):\n', 'def _rejudge(L, x):\n    global SIZE_GATE_7_8\n'),
        'other than as the callee': DROP_OK + '\nF = _rejudge\n',
        'decorated': DROP_OK.replace('def _rejudge(L, x):', '@staticmethod\ndef _rejudge(L, x):'),
        'first parameter': DROP_OK.replace('def _rejudge(L, x):', 'def _rejudge(x, L):'),
        'as an attribute': DROP_OK + '\nimport sys\nsys.modules[__name__].SIZE_GATE_7_8\n',
        'bound by an import': DROP_OK + '\nfrom os import path as _rejudge\n',
        'not read from P3_SIZE_GATE_7_8': DROP_OK.replace("'P3_SIZE_GATE_7_8'", "'OTHER'"),
        'defined 0 time': DROP_OK.replace('def _rejudge(L, x):\n    return SIZE_GATE_7_8', 'def _other(L):\n    return 1'),
        'does not parse': DROP_OK + '\ndef (:\n',
    }
    for want, src in bad.items():
        got = R.census_drop(src)
        assert any(want in g for g in got), (want, got)
    assert R.census_merge(MERGE_OK.replace('import sublst_deep_omission_drop as OMIT', 'import x')) \
        and R.census_merge(MERGE_OK + 'import sublst_deep_omission_drop as OMIT\n')
    # production's own files, where this node holds them (the wrap holds on the code that runs)
    ops = '/lustre/gh/main/exopipe_ops'
    drop, merge = f'{ops}/sublst_deep_omission_drop.py', f'{ops}/sublst_cumulative.py'
    if os.path.isfile(drop) and os.path.isfile(merge):
        with open(drop) as f:
            assert R.census_drop(f.read()) == [], 'the census fails on production\'s drop'
        with open(merge) as f:
            assert R.census_merge(f.read()) == [], 'the census fails on production\'s merge'


def run_runner(ops, out, lsts, gates, extra_env=None):
    env = {k: v for k, v in os.environ.items() if k != 'P3_SIZE_GATE_7_8'}
    if gates is not None:
        env['EXOPIPE3_SUBLST_REJUDGE_GATES'] = gates
    env.update(extra_env or {})
    return subprocess.run([sys.executable, RUNNER, f'{ops}/sublst_cumulative.py', out] + lsts, env=env,
                          capture_output=True, text=True, timeout=120)


def test_runner_merge():
    d = fresh('runner')
    ops, out = f'{d}/ops', f'{d}/out'
    write(f'{ops}/sublst_deep_omission_drop.py', DROP_OK)
    write(f'{ops}/sublst_cumulative.py', MERGE_OK)
    os.makedirs(out)
    p = run_runner(ops, out, ['00h', '13h'], '{"13h": "inf", "00h": "1.7"}')     # the module value restored after 13h
    assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
    got = json.load(open(f'{out}/gates.json'))
    assert got['out'] == {'13h': float('inf'), '00h': 1.7} and got['after'] == 1.7 and got['name'] == '__main__' \
        and got['argv0'] == f'{ops}/sublst_cumulative.py', got
    assert 'per-LST re-judging gate of 13h: inf beams' in p.stdout and 'of 00h: 1.7 beams' in p.stdout, p.stdout
    for gates, lsts, env, want in (('{"13h": "inf"}', ['13h'], {'P3_SIZE_GATE_7_8': 'inf'}, 'P3_SIZE_GATE_7_8 is set'),
                                   (None, ['13h'], {}, 'is not set'),
                                   ('{"13h": "inf"}', ['13h', '00h'], {}, 'the merge takes')):
        os.remove(f'{out}/gates.json') if os.path.exists(f'{out}/gates.json') else None
        p = run_runner(ops, out, lsts, gates, env)
        assert p.returncode == 2 and want in p.stderr and not os.path.exists(f'{out}/gates.json'), (want, p.stderr)
    # a production edit that bypasses the per-LST value refuses before the merge writes anything
    write(f'{ops}/sublst_deep_omission_drop.py', DROP_OK + '\n\ndef other():\n    return SIZE_GATE_7_8\n')
    p = run_runner(ops, out, ['13h'], '{"13h": "inf"}')
    assert p.returncode == 2 and 'does not hold on production' in p.stderr and 'read outside' in p.stderr \
        and not os.path.exists(f'{out}/gates.json'), p.stderr
    # an LST the merge re-judges without a gate refuses (the drop called for an LST outside argv)
    write(f'{ops}/sublst_deep_omission_drop.py', DROP_OK)
    write(f'{ops}/sublst_cumulative.py', MERGE_OK.replace("for L in sys.argv[2:]}", "for L in sys.argv[2:] + ['05h']}"))
    p = run_runner(ops, out, ['13h'], '{"13h": "inf"}')
    assert p.returncode == 2 and "re-judging of LST '05h'" in p.stderr, p.stderr


def test_run_through():
    from exopipe.phase3.core import legacy
    from exopipe.phase3.lib.serve import scripts
    d = fresh('run_through')
    script = f'{d}/sublst_cumulative.py'
    write(script, '# stand-in\n')
    calls = []
    with patch((legacy, 'run', lambda *a, **k: calls.append((a, k)) or 'R'), (scripts, 'path', lambda name: script),
               (scripts, 'ops_root', lambda: d)):
        r = scripts.run_through(RUNNER, 'sublst_cumulative', ['B', '13h'], env={'X': '1', 'Y': '', 'Z': None})
    assert r == 'R' and calls[0][0] == (RUNNER, [script, 'B', '13h']) and calls[0][1]['env'] == {'X': '1'} \
        and calls[0][1]['cwd'] == d and calls[0][1]['timeout'] == CFG.serve.LEGACY_TIMEOUT_S, calls


def main():
    tests = [test_match, test_gate, test_reasons, test_reason_check, test_switch, test_committed,
             test_runner_gates_and_census, test_runner_merge, test_run_through]
    fails = 0
    for t in tests:
        try:
            t()
            print(f'PASS {t.__name__}')
        except Exception as e:          # noqa: BLE001 - every test runs; the failures are counted
            fails += 1
            print(f'FAIL {t.__name__}: {type(e).__name__}: {str(e)[:2000]}')
    shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(tests) - fails} of {len(tests)} passed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
