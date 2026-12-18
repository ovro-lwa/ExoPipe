#!/usr/bin/env python3
"""Tests of the served-removals gate of the deep run (lib/serve/served_removals.py; OPTB_CATALOG_PLAN 2c): data-free,
plain checks, runnable with python in seconds. Scratch under $TMPDIR.

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_served_removals.py

A served run of catalog rows (master_catalog.csv, selected_all.csv) and sources (the main catalogs, a forced set, a
multiples view, with their members and page indexes) against a copy changed one way at a time:
1. unchanged: the gate passes, no note;
2. a removed row, a removed survivor source, a removed forced-set source and a removed multiples entry each refuse, the
   refusal naming it - a source with its served panel (the forced set's from the union page index, its own review_dir
   absent) and the served catalog rows among its members the new version lacks (never a member the served catalog had
   removed);
3. an approved row or source passes, its ruling in the report; an entry naming another key does not;
4. an added row and an added source pass; a row that stays in the catalog but leaves its source is a note; a source
   renamed with its identity is a note (one-to-one); a split (two new sources of the identity) and a merge (two served
   sources of one identity into one new source) refuse, naming the sources of the identity;
5. a row file the new version lacks refuses every row; a file without a column it needs and a malformed approval
   entry refuse; no served version passes only when U does not exist (a first publish): U that exists (a directory, a
   dangling link) refuses, and so does a served version without master_catalog.csv or without any source;
6. the dry form's derivation (derived_views): the views stage's own builders run on a copy serve exactly the derived
   sources; a work directory's stale views lose nothing, derived they lose what the seal will see lost; a malformed fork
   raw queue id and a union without a stokes column refuse; the dry form (deep.removals_describe) passes, refuses
   naming the source, or says it did not compare;
7. the config: the 7 rows of R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED, a protected key; `serve` declares the
   section.
"""
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TMP = os.path.join(tempfile.gettempdir(), 'exopipe3_tests_served_removals')

from exopipe.phase3.core.record import Refusal                  # noqa: E402
from exopipe.phase3.lib.serve import served_removals as SR      # noqa: E402

FAILS, N = [], [0]
RULING = 'R-TEST-20261218'


def check(what, ok, detail=''):
    N[0] += 1
    if not ok:
        FAILS.append(f'{what}: {detail}')
        print('FAIL ', what, str(detail)[:600])


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


ROWS = ['VD_1', 'VD_2', 'VD_3', 'ID_4', 'ID_5', 'ID_6', 'VD_7', 'ID_8']
# (catalog directory, band, source_id, identity_id, members, review_dir of the survivors row)
SOURCES = [('source_catalogs_V', '23MHz', 'J0001+0001', 'J0001+0001', ['VD_1', 'VD_2'],
            'candidates/I/J0001+0001_05h'),
           ('source_catalogs_V', '23MHz', 'J0002+0002', 'J0002+0002', ['VD_3'], 'candidates/I/J0002+0002_05h'),
           ('source_catalogs_I', 'Red', 'J0004+0004', 'J0004+0004', ['ID_4'], 'candidates/I/J0004+0004_05h'),
           # a forced set: its review_dir is not the page's (the union's page index names it); a member the served
           # catalog removed (ID_99)
           ('source_catalogs_I_fsb', '23MHz', 'J0005+0005', 'J0005+0005', ['ID_5', 'ID_99'], 'candidates/23MHz/rank1'),
           ('views/source_catalogs_V_multi', '23MHz', 'J0006+0006', 'J0006+0006', ['ID_6'],
            'candidates/I/J0006+0006_05h')]


def served_run(d, rows=ROWS, sources=SOURCES, selected=None):
    """A run directory: the row files, each catalog's survivors and members, its page index; every page directory."""
    write(f'{d}/master_catalog.csv', 'cand_id,ra\n' + ''.join(f'{c},1.0\n' for c in rows))
    write(f'{d}/selected_all.csv', 'cand_id\n' + ''.join(f'{c}\n' for c in (rows if selected is None else selected)))
    by = {}
    for sub, band, sid, ident, members, rd in sources:
        by.setdefault((sub, band), []).append((sid, ident, members, rd))
    for (sub, band), lst in by.items():
        write(f'{d}/{sub}/{band}_sources_survivors.csv', 'rank,source_id,identity_id,review_dir\n'
              + ''.join(f'r{i},{sid},{ident},{rd}\n' for i, (sid, ident, _, rd) in enumerate(lst)))
        write(f'{d}/{sub}/{band}_source_members.csv', 'source_id,band,cand_id\n'
              + ''.join(f'{sid},{band},{c}\n' for sid, _, members, _ in lst for c in members))
        for sid, _, _, rd in lst:
            if not rd.startswith('candidates/23MHz'):
                os.makedirs(f'{d}/{rd}', exist_ok=True)
    # the union page index of the forced set: the page '<source_id>_<LST>_<date>_<band>' and its review directory
    write(f'{d}/source_catalogs/23MHz_pages_index_I_fsb.csv',
          'source_id,band,review_dir\nJ0005+0005_05h_2025-01-01_23MHz,23MHz,candidates/I/J0005+0005_05h\n')
    os.makedirs(f'{d}/candidates/I/J0005+0005_05h', exist_ok=True)
    return d


def gate(S, W, entries=(), U=None):
    """(passed detail or None, refusal text or None, the report lines). ``U``: the served path (default: S itself)."""
    g = SR.gate(U or S, S, entries)
    try:
        ok, detail = g(W)
        return detail if ok else None, None, g.lines
    except Refusal as e:
        return None, str(e), g.lines


def test_unchanged():
    S = served_run(f'{TMP}/u/S')
    W = served_run(f'{TMP}/u/W')
    ok, why, lines = gate(S, W)
    check('unchanged: the gate passes, nothing lost, no note', ok and why is None and 'no longer served, each approved'
          in ok and not [x for x in lines if 'note:' in x] and lines[0].startswith('0 served catalog rows and 0 of 5'),
          (ok, why, lines))
    st = SR.read_state(S)
    check('read_state: the rows of both files, every catalog\'s sources by (catalog, band, source_id) with '
          'identity and members',
          st['rows']['master_catalog.csv'] == set(ROWS) and st['rows']['selected_all.csv'] == set(ROWS)
          and sorted(st['sources']) == [('I', 'Red', 'J0004+0004'), ('I_fsb', '23MHz', 'J0005+0005'),
                                        ('V', '23MHz', 'J0001+0001'), ('V', '23MHz', 'J0002+0002'),
                                        ('V_multi', '23MHz', 'J0006+0006')]
          and st['sources'][('V', '23MHz', 'J0001+0001')]['members'] == {'VD_1', 'VD_2'}, st)


def test_each_removal_refuses():
    S = served_run(f'{TMP}/r/S')
    cases = [
        ('a removed row (in no source)', dict(rows=[c for c in ROWS if c != 'VD_7']), 'row VD_7 (master_catalog.csv '
         'and selected_all.csv) NOT APPROVED', None),
        ('a row removed from selected_all.csv alone', dict(selected=[c for c in ROWS if c != 'ID_8']),
         'row ID_8 (selected_all.csv) NOT APPROVED', None),
        ('a removed survivor source (its row kept)', dict(sources=[s for s in SOURCES if s[2] != 'J0002+0002']),
         'source V/23MHz:J0002+0002 (identity J0002+0002) NOT APPROVED: served panel '
         f'{TMP}/r/S/candidates/I/J0002+0002_05h; members no longer in the catalog: none (of 1)', 'V/23MHz:J0002+0002'),
        ('a removed source of the main I catalog with its row',
         dict(rows=[c for c in ROWS if c != 'ID_4'], sources=[s for s in SOURCES if s[2] != 'J0004+0004']),
         f'source I/Red:J0004+0004 (identity J0004+0004) NOT APPROVED: served panel {TMP}/r/S/candidates/I/'
         'J0004+0004_05h; members no longer in the catalog: ID_4 (of 1)', 'I/Red:J0004+0004'),
        ('a removed forced-set source: its served panel from the union page index, the served catalog rows among its '
         'members only',
         dict(rows=[c for c in ROWS if c != 'ID_5'], sources=[s for s in SOURCES if s[2] != 'J0005+0005']),
         f'source I_fsb/23MHz:J0005+0005 (identity J0005+0005) NOT APPROVED: served panel {TMP}/r/S/candidates/I/'
         'J0005+0005_05h; members no longer in the catalog: ID_5 (of 2)', 'I_fsb/23MHz:J0005+0005'),
        ('a removed multiples entry', dict(sources=[s for s in SOURCES if s[0] != 'views/source_catalogs_V_multi']),
         f'source V_multi/23MHz:J0006+0006 (identity J0006+0006) NOT APPROVED: served panel {TMP}/r/S/candidates/I/'
         'J0006+0006_05h', 'V_multi/23MHz:J0006+0006')]
    for i, (what, kw, words, key) in enumerate(cases):
        W = served_run(f'{TMP}/r/W{i}', **kw)
        ok, why, _ = gate(S, W)
        check(f'{what}: refused, named', ok is None and why and why.startswith('served_removals_approved: the version')
              and 'not sealed, not switched' in why and words in why
              and why.count(') NOT APPROVED') == (2 if 'with its row' in what or 'forced' in what else 1), (words, why))
        if key:
            check(f'{what}: the catalog\'s count named', f'catalog {key.split("/")[0]}: 1 sources lost' in why, why)


def test_approved_and_added():
    S = served_run(f'{TMP}/a/S')
    W = served_run(f'{TMP}/a/W', rows=[c for c in ROWS if c != 'ID_5'],
                   sources=[s for s in SOURCES if s[2] != 'J0005+0005'])
    ok, why, lines = gate(S, W, [('ID_5', RULING), ('I_fsb/23MHz:J0005+0005', RULING)])
    check('an approved row and an approved source pass; the report names each with its ruling', ok and why is None
          and f'  row ID_5 (master_catalog.csv and selected_all.csv) approved ({RULING})' in lines
          and any(x.startswith(f'  source I_fsb/23MHz:J0005+0005 (identity J0005+0005) approved ({RULING})')
                  for x in lines) and '1 rows and 1 sources no longer served, each approved' in ok, (ok, why, lines))
    ok, why, _ = gate(S, W, [('ID_5', RULING)])
    check('the row approved, its source not: refused, naming the source alone', ok is None
          and why.count(') NOT APPROVED') == 1 and 'source I_fsb/23MHz:J0005+0005' in why
          and 'NOT approved: 0 rows, 1 sources' in why, why)
    ok, why, _ = gate(S, W, [('ID_6', RULING), ('I_fsb/23MHz:J0005+0006', RULING), ('V/23MHz:J0005+0005', RULING)])
    check('entries naming other keys approve nothing', ok is None and 'NOT approved: 1 rows, 1 sources' in why, why)
    W2 = served_run(f'{TMP}/a/W2', rows=ROWS + ['ID_9'],
                    sources=SOURCES + [('source_catalogs_I', 'Red', 'J0009+0009', 'J0009+0009', ['ID_9'], 'x')])
    ok, why, _ = gate(S, W2)
    check('an added row and an added source pass, counted', ok and 'added 1 rows, 1 sources' in ok, (ok, why))
    # a row that stays in the catalog but leaves its source (the source kept, renamed or not): a note, never a refusal
    moved = [s if s[2] != 'J0001+0001' else s[:4] + (['VD_1'],) + s[5:] for s in SOURCES]
    W3 = served_run(f'{TMP}/a/W3', sources=moved)
    ok, why, lines = gate(S, W3)
    check('a row that stays but whose source loses one member: a note, passed', ok and why is None
          and '  note: V/23MHz:J0001+0001: kept, without 1 of its 2 members (VD_2)' in lines and '1 notes' in ok,
          (ok, why, lines))
    renamed = [s if s[2] != 'J0002+0002' else (s[0], s[1], 'J0002+0003') + s[3:] for s in SOURCES]
    W4 = served_run(f'{TMP}/a/W4', sources=renamed)
    ok, why, lines = gate(S, W4)
    check('a source renamed with its identity: kept, a note', ok and why is None
          and '  note: V/23MHz:J0002+0002: served as J0002+0003 now (identity J0002+0002)' in lines
          and '(1 renamed)' in ok, (ok, why, lines))
    two = renamed + [('source_catalogs_V', '23MHz', 'J0002+0004', 'J0002+0002', ['VD_3'], 'y')]
    W5 = served_run(f'{TMP}/a/W5', sources=two)
    ok, why, _ = gate(S, W5)
    check('a split - two new sources of the identity: not matched, refused, the sources of the identity named',
          ok is None and 'source V/23MHz:J0002+0002 (identity J0002+0002) NOT APPROVED' in why
          and 'identity shared: served -; new J0002+0003, J0002+0004' in why, why)
    other = [s if s[2] != 'J0002+0002' else (s[0], s[1], 'J0002+0003', 'J0001+0001') + s[4:] for s in SOURCES]
    W6 = served_run(f'{TMP}/a/W6', sources=other)
    ok, why, _ = gate(S, W6)
    check('a new source of an identity a served source keeps (its source_id served): not a rename, refused',
          ok is None and 'source V/23MHz:J0002+0002' in why, why)
    # J0002+0002 gone; the served J0001+0001, kept by its source_id, now carries J0002+0002's identity: not its rename
    took = [(s[0], s[1], s[2], 'J0002+0002') + s[4:] if s[2] == 'J0001+0001' else s for s in SOURCES
            if s[2] != 'J0002+0002']
    W7 = served_run(f'{TMP}/a/W7', sources=took)
    ok, why, _ = gate(S, W7)
    check('a served source_id that now carries the identity of a lost source: not its rename, refused', ok is None
          and 'source V/23MHz:J0002+0002 (identity J0002+0002) NOT APPROVED' in (why or ''), why)
    # a merge: served A and B of one identity X disappear into one new source C of X - neither is C's rename
    SM = served_run(f'{TMP}/a/SM', rows=['ID_a', 'ID_b'],
                    sources=[('source_catalogs_I', '27MHz', 'A', 'X', ['ID_a'], 'candidates/I/A'),
                             ('source_catalogs_I', '27MHz', 'B', 'X', ['ID_b'], 'candidates/I/B')])
    WM = served_run(f'{TMP}/a/WM', rows=['ID_a', 'ID_b'],
                    sources=[('source_catalogs_I', '27MHz', 'C', 'X', ['ID_a', 'ID_b'], 'candidates/I/C')])
    ok, why, _ = gate(SM, WM)
    check('a merge - two served sources of one identity into one new source: both refused, the sources of the identity '
          'named', ok is None and why.count(') NOT APPROVED') == 2
          and 'source I/27MHz:A (identity X) NOT APPROVED' in why
          and 'source I/27MHz:B (identity X) NOT APPROVED' in why
          and 'identity shared: served B; new C' in why and 'identity shared: served A; new C' in why, why)
    res = SR.compare(SR.read_state(SM), SR.read_state(WM))
    check('the merge in compare: 2 lost, 0 kept, 0 renamed, C added', [x['key'] for x in res['sources']]
          == ['I/27MHz:A', 'I/27MHz:B'] and (res['kept'], res['renamed'], res['added_sources']) == (0, 0, 1), res)
    WR = served_run(f'{TMP}/a/WR', rows=['ID_a', 'ID_b'],
                    sources=[('source_catalogs_I', '27MHz', 'A', 'X', ['ID_a'], 'candidates/I/A'),
                             ('source_catalogs_I', '27MHz', 'C', 'X', ['ID_b'], 'candidates/I/C')])
    ok, why, lines = gate(SM, WR)
    check('one of the two served sources of the identity kept, the other into a fresh source: a one-to-one rename, '
          'passed with its note', ok and why is None and '  note: I/27MHz:B: served as C now (identity X)' in lines,
          (ok, why, lines))


def test_files_and_entries():
    S = served_run(f'{TMP}/f/S')
    W = served_run(f'{TMP}/f/W')
    os.remove(f'{W}/selected_all.csv')
    ok, why, _ = gate(S, W)
    check('a row file the new version lacks: every row of it refused', ok is None
          and f'NOT approved: {len(ROWS)} rows, 0 sources' in why and 'row VD_1 (selected_all.csv)' in why, why)
    W = served_run(f'{TMP}/f/W1')
    write(f'{W}/source_catalogs_V/23MHz_sources_survivors.csv', 'rank,identity_id\nr0,J0001+0001\n')
    ok, why, _ = gate(S, W)
    check('a survivors file without source_id: refused, named', ok is None and 'has no column source_id' in why, why)
    W = served_run(f'{TMP}/f/W2')
    write(f'{W}/master_catalog.csv', 'id\nVD_1\n')
    ok, why, _ = gate(S, W)
    check('a row file without cand_id: refused, named',
          ok is None and 'master_catalog.csv has no column cand_id' in why, why)
    for bad in ([('VD_1',)], [('VD_1', '')], ['VD_1'], [('VD_1', RULING, 'x')]):
        ok, why, _ = gate(S, served_run(f'{TMP}/f/W3'), bad)
        check(f'a malformed approval entry {bad!r}: refused', ok is None and 'is not (cand_id or source key, ruling ID)'
              in (why or ''), why)
    ok, why, _ = gate(None, f'{TMP}/f/W3', U=f'{TMP}/f/no_U')
    check('no served version, U does not exist (a first publish): passes',
          ok and 'does not exist: a first publish' in ok, (ok, why))
    ok, why, _ = gate(None, f'{TMP}/f/W3', U=S)
    check('no served version but U exists (a broken pointer, a plain directory): refused, naming U', ok is None
          and f'{S} exists but serves no version' in (why or ''), why)
    os.symlink(f'{TMP}/f/nowhere', f'{TMP}/f/U_dangling')
    ok, why, _ = gate(None, f'{TMP}/f/W3', U=f'{TMP}/f/U_dangling')
    check('no served version, U a dangling link: refused', ok is None and 'exists but serves no version' in (why or ''),
          why)
    S0 = served_run(f'{TMP}/f/S0')
    os.remove(f'{S0}/master_catalog.csv')
    ok, why, _ = gate(S0, f'{TMP}/f/W3')
    check('a served version without master_catalog.csv: refused (a wrong path)', ok is None
          and f'the served version {S0} of {S0} holds no master_catalog.csv' in (why or ''), why)
    S1 = served_run(f'{TMP}/f/S1', sources=[])
    ok, why, _ = gate(S1, f'{TMP}/f/W3')
    check('a served version without a source in any catalog: refused (a wrong path)', ok is None
          and 'holds no source in any catalog of SOURCE_DIRS' in (why or ''), why)
    got = [SR._panel(S, ['candidates/I/nope', 'candidates/I/J0001+0001_05h']), SR._panel(S, ['candidates/I/nope', '']),
           SR._panel(S, ['', ''])]
    check('the served panel: the first named directory the served run holds; else the first named, marked absent; '
          'else none named', got == [f'{S}/candidates/I/J0001+0001_05h', f'{S}/candidates/I/nope (absent from the '
                                     'served run)', '(no page index names it)'], got)


def derive_run(d):
    """A work directory as the pass leaves it: the union, the singles tiers, the forced sets and the I fork raw queues;
    stale main catalogs and multiples views (the served version's, cloned) that the publish's views stage rebuilds."""
    write(f'{d}/source_catalogs/23MHz_sources_survivors.csv', 'source_id,band,stokes,identity_id,review_dir\n'
          'J1,23MHz,V,J1,x\nJ2,23MHz,V,J2,x\nJ3,23MHz,V,J3,x\nJ4,23MHz,I,J4,x\nJ1,23MHz,I,J1,x\nJ11,23MHz,I,J11,x\n')
    write(f'{d}/source_catalogs/Red_sources_survivors.csv', 'source_id,band,stokes,identity_id,review_dir\n'
          'J5,Red,I,J5,x\n')
    for K, band, rows in (('V_wb', '23MHz', [('J1', 'VD_1'), ('J1', 'VD_2')]),
                          ('V_sb', '23MHz', [('J2', 'VD_3'), ('J11', 'VD_11')]), ('I_wb', '23MHz', [('J4', 'ID_4')]),
                          ('I_sb', 'Red', [('J5', 'ID_5')]),
                          ('I_fsb', '23MHz', [('J6', 'ID_6'), ('J7', 'ID_7')]), ('I_fsb', 'Full', [('J10', 'ID_10')]),
                          ('I_fwb', 'Full', [('J8', 'ID_8')]), ('V_fsb', '23MHz', [('J9', 'VD_9')])):
        sids = sorted({sid for sid, _ in rows})
        write(f'{d}/source_catalogs_{K}/{band}_sources_survivors.csv', 'source_id,band,identity_id,best_cand_id,'
              'best_date,review_dir\n' + ''.join(f'{x},{band},{x},,,y\n' for x in sids))
        write(f'{d}/source_catalogs_{K}/{band}_source_members.csv', 'source_id,band,cand_id\n'
              + ''.join(f'{x},{band},{c}\n' for x, c in rows))
    write(f'{d}/judgements/queue_p3s3_I_fsb_raw.txt', '# a header\nJ6_05h_2025-01-01_23MHz\nJ10_05h_2025-01-01_Full\n')
    write(f'{d}/judgements/queue_p3s3_I_fwb_raw.txt', 'J8_05h_2025-01-01_Full\n\n')
    write(f'{d}/source_catalogs_V/23MHz_sources_survivors.csv', 'source_id,identity_id\nJ1,J1\nJ2,J2\nJ3,J3\n')
    write(f'{d}/views/source_catalogs_V_multi/23MHz_sources_survivors.csv', 'source_id\nJ9\n')
    write(f'{d}/views/source_catalogs_I_multi/23MHz_sources_survivors.csv', 'source_id\nJ6\nJ7\n')
    return d


def test_derived_views():
    """The dry form's derivation against the views stage's own builders run on a copy (parity), and what it changes."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.serve import queues, views
    tiers = (CFG.serve.DEEP_SINGLES_TIERS, CFG.serve.DEEP_FORK_TIERS)
    R = derive_run(f'{TMP}/d/R')
    B = f'{TMP}/d/B'
    shutil.copytree(R, B)
    for ST in ('V', 'I'):
        views.deep_stokes_view(B, ST)
        try:
            _, keep, _ = queues.deep_multi_queue(B, ST)
        except Refusal:
            continue                              # V: no fork raw queue, the page refused (G3), its view as it was
        views.deep_multi_view(B, ST, keep)
    built = {k: (v['identity'], v['members']) for k, v in SR.read_state(B)['sources'].items()}
    der = {k: (v['identity'], v['members']) for k, v in SR.read_state(R, derive=tiers)['sources'].items()}
    check('derived_views: the views stage\'s own builders on a copy serve exactly the derived sources, identities and '
          'members (the main catalogs from the union by Stokes and singles tier, the I multiples view from the forced '
          'sets by the fork raw queues - of two files of one name the later path wins - and the V multiples view, '
          'without a raw queue, as the run holds it)', built == der and sorted(k for k in der if k[0] == 'I_multi')
          == [('I_multi', '23MHz', 'J6'), ('I_multi', 'Full', 'J8')] and ('V_multi', '23MHz', 'J9') in der
          and ('V', '23MHz', 'J3') not in der and ('V', '23MHz', 'J11') not in der   # J11: a union row of Stokes I only
          and der[('V', '23MHz', 'J1')] == ('J1', frozenset({'VD_1', 'VD_2'})),
          (sorted(set(built) ^ set(der)), [k for k in set(built) & set(der) if built[k] != der[k]]))
    # the served version serves J3 and J7 (its views built when a tier and the raw queue held them); the work directory
    # holds those stale views: read as it is, nothing is lost; derived, J3 and J7 are
    S = served_run(f'{TMP}/d/S', rows=[],
                   sources=[('source_catalogs_V', '23MHz', x, x, [], 'r') for x in ('J1', 'J2', 'J3')]
                   + [('views/source_catalogs_I_multi', '23MHz', x, x, [], 'r') for x in ('J6', 'J7')])
    plain = SR.compare(SR.read_state(S), SR.read_state(R))
    dry = SR.compare(SR.read_state(S), SR.read_state(R, derive=tiers))
    check('the dry form counts what the seal will: the work directory\'s stale views lose nothing, the derived views '
          'lose J3 (no longer in a singles tier) and J7 (in no fork raw queue)', not plain['sources']
          and sorted(x['key'] for x in dry['sources']) == ['I_multi/23MHz:J7', 'V/23MHz:J3'], (plain, dry['sources']))
    write(f'{R}/judgements/queue_p3s3_I_fwb_raw.txt', 'J8_Full\n')
    why = None
    try:
        SR.read_state(R, derive=tiers)
    except Refusal as e:
        why = str(e)
    check('a fork raw queue id not <J-name>_<LST>_<date>_<band>: refused, named', why and "names 'J8_Full'" in why, why)
    write(f'{R}/judgements/queue_p3s3_I_fwb_raw.txt', 'J8_05h_2025-01-01_Full\n')
    write(f'{R}/source_catalogs/Red_sources_survivors.csv', 'source_id,band\nJ5,Red\n')
    why = None
    try:
        SR.read_state(R, derive=tiers)
    except Refusal as e:
        why = str(e)
    check('a union file without a stokes column: refused (G2, as the views stage)', why and 'G2 deep union' in why, why)


def test_dry_form():
    """deep.removals_describe, the gate's dry form: the work directory (views derived) against the served version."""
    import types
    from exopipe.phase3.lib.serve import deep, versions
    S = served_run(f'{TMP}/x/S', rows=[],
                   sources=[('source_catalogs_V', '23MHz', x, x, [], 'r') for x in ('J1', 'J2')])
    W = derive_run(f'{TMP}/x/W')                 # stale source_catalogs_V: J1 J2 J3; derived: J1 J2
    old = versions.served, versions.work_path
    versions.served, versions.work_path = (lambda U: types.SimpleNamespace(run=S, vid='v-test')), (lambda U: W)
    try:
        passed = deep.removals_describe('U')
        write(f'{W}/source_catalogs_V_sb/23MHz_sources_survivors.csv', 'source_id,band\nJ11,23MHz\n')  # J2 left
        refused = deep.removals_describe('U')
        versions.work_path = lambda U: f'{TMP}/x/none'
        none = deep.removals_describe('U')
        versions.work_path = lambda U: W
        S0 = served_run(f'{TMP}/x/S0')
        os.remove(f'{S0}/master_catalog.csv')
        versions.served = lambda U: types.SimpleNamespace(run=S0, vid='v-test')
        nomaster = deep.removals_describe('U')
        versions.served = lambda U: None
        broken, first = deep.removals_describe(S), deep.removals_describe(f'{TMP}/x/no_U')
    finally:
        versions.served, versions.work_path = old
    check('the dry form refuses as the gate: U exists but serves no version; a served version without '
          'master_catalog.csv; U absent: not compared (a first publish)',
          broken[0].startswith(f'  served removals: WOULD REFUSE THE SWITCH - served_removals_approved: {S} exists but '
                               'serves no version')
          and nomaster[0].startswith('  served removals: WOULD REFUSE THE SWITCH - ') and 'holds no master_catalog.csv'
          in nomaster[0] and first == [f'  served removals: not compared ({TMP}/x/no_U does not exist: a first '
                                       'publish)'], (broken, nomaster, first))
    check('the dry form: the derived views lose nothing - the switch would pass', 'the switch would pass' in passed[0]
          and 'as the views stage would rebuild them' in passed[0], passed)
    check('the dry form: a source the derived views lose - WOULD REFUSE THE SWITCH, named with its served panel',
          'WOULD REFUSE THE SWITCH - 0 rows and 1 sources' in refused[0]
          and any(x.startswith('    source V/23MHz:J2 (identity J2) NOT APPROVED: served panel ') for x in refused),
          refused)
    check('the dry form without a work directory: not compared, said', none == [f'  served removals: not compared (no '
                                                                             f'work directory {TMP}/x/none)'], none)


def test_config():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.steps import serve
    c, OPTB = CFG.catalog_conform, 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED'
    seven = ('VD_03h_2025-10-14_18MHz_0046', 'ID_03h_2024-12-22_18MHz_0016', 'VD_08h_2024-12-20_18MHz_0005',
             'VD_08h_2025-01-03_18MHz_0013', 'VD_08h_2025-01-07_18MHz_0026', 'ID_18h_2025-04-22_23MHz_0102',
             'ID_18h_2025-05-01_23MHz_0119')
    check('APPROVED_SERVED_REMOVALS: exactly the 7 approved rows (OPTB_CATALOG_PLAN item 4 T4), each with '
          'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED; ID_08h_2025-01-06_18MHz_0418 not approved',
          SR.approvals(c.APPROVED_SERVED_REMOVALS) == dict.fromkeys(seven, OPTB)
          and len(c.APPROVED_SERVED_REMOVALS) == 7, c.APPROVED_SERVED_REMOVALS)
    check('APPROVED_SERVED_REMOVALS is protected (changed only by a commit); serve declares catalog_conform',
          'APPROVED_SERVED_REMOVALS' in c.PROTECTED_KEYS and 'catalog_conform' in serve.CONFIG, serve.CONFIG)


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    try:
        test_unchanged()
        test_each_removal_refuses()
        test_approved_and_added()
        test_files_and_entries()
        test_derived_views()
        test_dry_form()
        test_config()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


def test_all():
    assert main() == 0


if __name__ == '__main__':
    sys.exit(main())
