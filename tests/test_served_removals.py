#!/usr/bin/env python3
"""Tests of the served-removals gate of the deep run (lib/serve/served_removals.py; OPTB_CATALOG_PLAN 2c): data-free,
plain checks, runnable with python in seconds. Scratch under $TMPDIR.

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_served_removals.py

A served run of catalog rows (master_catalog.csv, selected_all.csv) and sources (the main catalogs, a tier catalog of the
multiples fork, a multiples view, with their members and page indexes) against a copy changed one way at a time:
1. unchanged: the gate passes, no note;
2. a removed row, a removed survivor source, a removed source of a fork catalog and a removed multiples entry each refuse, the
   refusal naming it - a source with its served panel (the fork's from the union page index, its own review_dir
   absent) and the served catalog rows among its members the new version lacks (never a member the served catalog had
   removed);
3. an approved row or source passes, its ruling in the report; an entry naming another key does not; an entry is
   (deep run label, key, ruling ID) and only the switched run's entries count (another run's neither approve nor go
   stale; 'Run_X' = 'X'; the production config's Run_P3S5 entries leave another run's switch alone);
4. an added row and an added source pass; a served source is followed by its detections (test_followed_by_detections): a
   rename, a split and a merge are notes, whatever the identities; a detection that stays in the catalog but on no source of
   its catalog and band refuses, and so does a source whose name alone is left;
5. a row file the new version lacks refuses every row; a file without a column it needs and a malformed approval
   entry refuse; no served version passes only when U does not exist (a first publish): U that exists (a directory, a
   dangling link) refuses, and so does a served version without master_catalog.csv or without any source;
6. the dry form's derivation (derived_views): the views stage's own builders run on a copy serve exactly the derived
   sources; a work directory's stale views lose nothing, derived they lose what the seal will see lost; a malformed fork
   raw queue id and a union without a stokes column refuse; the dry form (deep.removals_describe) passes, refuses
   naming the source, or says it did not compare;
7. the config: the 7 rows of R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED, a protected key; `serve` declares the
   section;
8. round 2 of the review: the served side complete (a served version without selected_all.csv or source_catalogs_I,
   or not a directory, refuses; the parts it may lack are named), an approval naming nothing served refuses (stale or
   mistyped) and one naming something kept is reported unused, a source whose name holds other detections only
   refuses, the served queues compared (a source a served queue names that the new queue
   no longer names refuses, with the queue, its pages and the served panel), the derivation run by the views code's
   read-only mode (writing nothing), the snapshot's prune of a vanished band, and the dry form's refusals (never "the
   switch would pass");
9. round 3 of the review: an approval whose run label names no deep run under the deep served-run root refuses at every
   switch (R3-5); a kept source with no member in the new version is lost (R3-6); the read-only views create no
   directory (R3-3); a view directory whose real path lies outside the snapshot run is neither written nor pruned
   (R3-4); an empty later fork file of a name removes the earlier one's rows (R3-7); without a fork raw queue each
   multiples page is refused, G3 (R3-2; the one rule's retirement of those pages: tests/test_retired_multiples.py);
10. round 4 of the review: every test - run by main() as a script, or collected one by one under pytest - sees the
   scratch deep served-run root (make_world: main() and the module fixture _world), and a test that makes runs in the
   root refuses before any write unless the root lies under TMP (scratch_root; M1: pytest ran test_unknown_run_label
   against the production root); an unapproved loss that another run's approval names says so (N1); an absent deep
   root is named as absent on this node (N2); a view file that is a link is never copied through (N3).

11. the approvals of 2026-12-22 (answer 8): a ruling whose entries each record their own cause (test_per_entry_causes), the
   real approvals files (test_config), and by hand, not in CI, on the node that serves the deep run and read-only on it,
   the config's entries against Run_P3S5 as served and a conform check's output (real):
       tests/test_served_removals.py --real <directory of master_catalog.csv and conform_judged_again.csv>

The deep served-run root (paths[serve.RUN_ROOT_KEY['deep']]) is a scratch directory holding the runs the tests name.
Run it as a script or under pytest (each test then asserts its own checks):

    env TMPDIR=<scratch> python -m pytest -q tests/test_served_removals.py
"""
import contextlib
import json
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
CHECKED = {RULING: None}             # a ruling whose entries' cause is not checked (APPROVALS_REASON_CHECKED)
LABEL = 'P3SX'                       # the deep run the gate switches
# approvals/deep_table_removals_20261222.csv: its source entries by catalog, and its row entries by Stokes
TABLE_SOURCES = dict(V=23, I=153, V_fsb=2, V_fwb=0, I_fsb=44, I_fwb=5, V_multi=2, I_multi=49)
TABLE_ROWS = dict(I=184, V=23)
SIZE_SOURCES = dict(V=22, I=0, V_fsb=1, V_fwb=0, I_fsb=0, I_fwb=0, V_multi=1, I_multi=0)     # deep_v_size_limits_20261225.csv
SIZE_ROWS = 124
TABLE2_SOURCES = dict(V=0, I=2, V_fsb=0, V_fwb=0, I_fsb=60, I_fwb=10, V_multi=0, I_multi=70)    # deep_table_removals_20261225.csv
TABLE2_ROWS = dict(I=396, V=295)
# which detections and sources the deep approvals files name, not only how many: the sha256 of the sorted keys, one a line
KEYS_SHA256 = dict(elevation_rows='66fa4bae7383cc37fe7d3704cc4f616fd228400494818c7b6d69dd323a85dccd',
                   table_rows='638af29d9ba1230c956d057bd39f3e94a5f219256b02653d33004d567c884d86',
                   table_sources='6d5866f7cd8d1a3eaca3478babfc940db5737a50b29021f11cbf17b93ec2381f',
                   size_rows='22f80b4f2d0a2d639ed0d8d6bb3f111213681fccb5f5306d39eb12fec5f35e2a',
                   size_sources='4460b343fd1f63f4b71abc995511ec4750d670ba82836e50cb1735c46e3cd43c',
                   table2_rows='fb2d8c56e41934f7f6e73bf61048ea8c17061ff4a88ca478741240244bcc3db7',
                   table2_sources='6aa1ba0bcfbff61ac5629637e7f14654deccbedfc15eb1095ba37d7347a49d75')
# the approvals prepared for Gregg's answer on the deep multiples that disappear, entered or not: its parts, each (detections,
# sources, the sha256 of its sorted 'key,cause' lines), the ruling column until he answers, the page row with an entry of its own, and the
# detections that the pass keeps
MULTIPLES = 'approvals/deep_multiples_rows_20261225.csv'
MULTIPLES_PARTS = {'part-1-noise-test': (1383, 1382, 'c58580a492a0fb78c2b5b701e608c7e6c1c216595f62ff49edfd625c0515c957'),
                   'part-2-table': (999, 914, '4336ab8a8c7511dc6a497d321cdac9d670ed8855be54e4bca8ed07f748d44411'),
                   'part-3-both': (426, 356, '9128e928bf53298c24ff8042c1f794437625062582e5c0de39d7147c70d697d7'),
                   'part-4-other-rows': (802, 532, '2c4ba71e1e1a68c09135061ee189a94dba8e8ea5db3ad399185dc56ad477626e'),
                   'part-5-main-rows-not-shown': (72, 67, 'b44fdc87c5363b0c2b2f1809f3d0dc6639c41dd48dcd9883e068c2cc2181d045')}
# what the page he accepted from (2026-12-22) showed as going: on rows marked as going, and on rows marked as staying
ACCEPTED = 'approvals/deep_singles_accepted_20261225.csv'
ACCEPTED_PARTS = {'row-shown-as-going': (733, 495, '56da357a1a5bde18563e788ef2b56f4a036e56cf10edb9304ac67d2cad0e046a'),
                  'detections-shown-as-going': (279, 243, '85f690e7ef83122cc6c55657ee4918cfc7c3c3c57cdc5ba93f408be7d6f9f9e0')}
ANSWERS = ('R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-MULTIPLES-TABLES-STAND-DIFFRACTIVE-SCALE-FROM-'
           'SOURCE-MOTION')
WAITING, LABELED = 'AWAITING-GREGG-ANSWER', ('V/Blue:J1842+4256', 'V/Green:J1316+1326')      # (two rows he labeled lean-real)
LABELED_DETECTIONS = ('VD_10h_2025-04-09_Green_0309', 'VD_13h_2025-04-14_Green_0103', 'VD_14h_2025-05-05_Green_0196',
                      'VD_15h_2025-04-05_Blue_0036', 'VD_17h_2025-05-01_Blue_0252', 'VD_18h_2025-05-06_Blue_0331', 'VD_21h_2025-09-01_Blue_0312')
STAY = ('ID_21h_2025-09-09_32MHz_0424', 'ID_14h_2025-05-05_36MHz_0253', 'ID_20h_2025-08-17_18MHz_0045')
STAY_SOURCES = ('I_multi/32MHz:J0135+3814', 'I_multi/36MHz:J1115+3314', 'I_multi/18MHz:J2252+4049')
RUNS = ('P3SX', 'P3SY', 'P3S5', 'SLSTB')     # the runs of the scratch served-run root (the approvals name them: the
#                                               committed files name Run_P3S5 and the 10-minute Run_SLSTB)


def make_world():
    """THE SCRATCH WORLD every test runs in, as a script (main) and under pytest (the module fixture _world): TMP made
    fresh, the deep served-run root (paths[serve.RUN_ROOT_KEY['deep']]) redirected to TMP/deeproot holding the RUNS
    (R3-5: an approval naming no run there refuses). Returns the function that restores the root and removes TMP.
    Review of #278 round 4, M1: the redirect lived in main() alone, so pytest ran each collected test against the
    production root and test_unknown_run_label made Run_P3SV.versions and Run_P3SL in /data07/gh/phase3/transients.
    The world's multiples rule is the fork's ('production'): these tests compare the fork sets and the multiples views as any
    catalog; what the configured rule 'one-rule' does to them is tests/test_retired_multiples.py's."""
    from exopipe.phase3.config import CFG
    key = CFG.serve.RUN_ROOT_KEY['deep']
    was = getattr(CFG.paths, key)
    rule = CFG.catalog_grouping.MULTIPLES_RULE
    CFG.catalog_grouping.MULTIPLES_RULE = 'production'

    def restore():
        setattr(CFG.paths, key, was)
        CFG.catalog_grouping.MULTIPLES_RULE = rule
        shutil.rmtree(TMP, ignore_errors=True)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    setattr(CFG.paths, key, f'{TMP}/deeproot')
    try:
        root = scratch_root()
        for lab in RUNS:
            os.makedirs(f'{root}/Run_{lab}')
    except BaseException:
        restore()
        raise
    return restore


def scratch_root():
    """SR.deep_root(), REFUSED (AssertionError, before the caller writes anything) unless its real path lies under
    TMP's: every test and helper that makes runs in the deep served-run root takes the root from here (M1)."""
    root = SR.deep_root()
    real, tmp = os.path.realpath(root), os.path.realpath(TMP)
    if not real.startswith(tmp + os.sep):
        raise AssertionError(f'the deep served-run root {root} (real path {real}) is not under the test scratch {tmp}: '
                             f'a test makes runs in it - REFUSED, nothing written')
    return root


try:
    import pytest
except ImportError:                  # run as a script: main() makes the world
    pytest = None
if pytest is not None:
    @pytest.fixture(autouse=True, scope='module')
    def _world():
        restore = make_world()
        try:
            yield
        finally:
            restore()

    @pytest.fixture(autouse=True)
    def _each(request):
        """Every collected test: the deep served-run root under TMP before it runs (each_test_guard), and none of its
        checks failed (check records a failure without raising)."""
        each_test_guard(request.node.name)
        before = len(FAILS)
        yield
        assert len(FAILS) == before, FAILS[before:]


EACH = []       # the tests each_test_guard passed (under pytest, through _each): test_scratch_root_guard reads it


def each_test_guard(name):
    """The guard of every collected test (the autouse fixture _each): scratch_root, then ``name`` noted in EACH - so
    test_scratch_root_guard notices a missing _each, or one that no longer calls this (review of #278, NIT 3)."""
    scratch_root()
    EACH.append(name)


def A(key, label=LABEL):
    """An APPROVED_SERVED_REMOVALS entry of run ``label``."""
    return (label, key, RULING)


def check(what, ok, detail=''):
    N[0] += 1
    if not ok:
        FAILS.append(f'{what}: {detail}')
        print('FAIL ', what, str(detail)[:600])


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


@contextlib.contextmanager
def pages_judged(yes=True):
    """While it holds, the comparison's result bears the mark of the retired multiples pages' check ('retired')."""
    real_compare = SR.compare
    if yes:
        SR.compare = lambda served, new, layout=None: dict(real_compare(served, new, layout), retired={})
    try:
        yield
    finally:
        SR.compare = real_compare


ROWS = ['VD_1', 'VD_2', 'VD_3', 'ID_4', 'ID_5', 'ID_6', 'VD_7', 'ID_8']
# (catalog directory, band, source_id, identity_id, members, review_dir of the survivors row)
SOURCES = [('source_catalogs_V', '23MHz', 'J0001+0001', 'J0001+0001', ['VD_1', 'VD_2'],
            'candidates/I/J0001+0001_05h'),
           ('source_catalogs_V', '23MHz', 'J0002+0002', 'J0002+0002', ['VD_3'], 'candidates/I/J0002+0002_05h'),
           ('source_catalogs_I', 'Red', 'J0004+0004', 'J0004+0004', ['ID_4'], 'candidates/I/J0004+0004_05h'),
           # a tier catalog of the multiples fork: its review_dir is not the page's (the union's page index names it)
           ('source_catalogs_I_fsb', '23MHz', 'J0005+0005', 'J0005+0005', ['ID_5'], 'candidates/23MHz/rank1'),
           ('views/source_catalogs_V_multi', '23MHz', 'J0006+0006', 'J0006+0006', ['ID_6'],
            'candidates/I/J0006+0006_05h')]


SNR = {'VD_3': -7.02}           # the S/N column of the member files; the other detections have none


WHERE = 'rank,source_id,identity_id,review_dir,band,ra,dec,pos_err_arcsec,best_snr,best_cand_id\n'      # a survivors file's columns


def position(sid):
    """'<ra>,<dec>' (deg) that the source name gives, '0.0,0.0' for another text"""
    h = sid[1:5] + sid[6:10]
    return f'{15 * int(h[:2]) + int(h[2:4]) / 4},{int(h[4:6]) + int(h[6:8]) / 60}' if len(h) == 8 and h.isdigit() else '0.0,0.0'


def served_run(d, rows=ROWS, sources=SOURCES, selected=None, queues=None, removed=('ID_99',)):
    """A run directory: the row files, each catalog's survivors and members, its page index; every page directory; the
    main catalogs' directories always (a served version holds them); ``queues`` {name: [page ids]} under judgements/;
    ``removed``: the cand_ids of the run's own removal record (None: no such file)."""
    write(f'{d}/master_catalog.csv', 'cand_id,ra\n' + ''.join(f'{c},1.0\n' for c in rows))
    for sub in SR.REQUIRED_DIRS:
        os.makedirs(f'{d}/{sub}', exist_ok=True)
    if removed is not None:
        write(f'{d}/{SR.REMOVED_FILE}', 'cand_id,removal_reason\n' + ''.join(f'{c},table\n' for c in removed))
    for name, ids in (queues or {}).items():
        write(f'{d}/judgements/{name}', f'# queue_name: {name}\n# selection: test\n' + ''.join(f'{i}\n' for i in ids))
    write(f'{d}/selected_all.csv', 'cand_id\n' + ''.join(f'{c}\n' for c in (rows if selected is None else selected)))
    by = {}
    for sub, band, sid, ident, members, rd in sources:
        by.setdefault((sub, band), []).append((sid, ident, members, rd))
    for (sub, band), lst in by.items():
        write(f'{d}/{sub}/{band}_sources_survivors.csv', WHERE + ''.join(
            f'r{i},{sid},{ident},{rd},{band},{position(sid)},60.0,'
            f'{SNR.get((m or [""])[0], 7.5)},{(m or [""])[0]}\n' for i, (sid, ident, m, rd) in enumerate(lst)))
        write(f'{d}/{sub}/{band}_source_members.csv', 'source_id,band,cand_id,det_snr\n'
              + ''.join(f'{sid},{band},{c},{SNR.get(c, "")}\n' for sid, _, members, _ in lst for c in members))
        for sid, _, _, rd in lst:
            if not rd.startswith('candidates/23MHz'):
                os.makedirs(f'{d}/{rd}', exist_ok=True)
    # the union page index of the fork catalog: the page '<source_id>_<LST>_<date>_<band>' and its review directory
    write(f'{d}/source_catalogs/23MHz_pages_index_I_fsb.csv',
          'source_id,band,review_dir\nJ0005+0005_05h_2025-01-01_23MHz,23MHz,candidates/I/J0005+0005_05h\n')
    os.makedirs(f'{d}/candidates/I/J0005+0005_05h', exist_ok=True)
    return d


def gate(S, W, entries=(), U=None, label=LABEL, checked=CHECKED):
    """(passed detail or None, refusal text or None, the report lines). ``U``: the served path (default: S itself);
    ``label``: the deep run being switched; ``checked``: the rulings an entry may cite."""
    g = SR.gate(U or S, S, entries, label, checked=checked)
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
    check('unchanged: the fork catalogs, multiples views and queues the served version lacks are named, not compared',
          '  served side: source_catalogs_V_fsb, source_catalogs_V_fwb, source_catalogs_I_fwb, '
          'views/source_catalogs_I_multi, judgements/queue_p3s3_V.txt, judgements/queue_p3s3_I.txt, '
          'judgements/queue_p3s3_V_multi.txt, judgements/queue_p3s3_I_multi.txt, judgements/queue_strat_V.txt, '
          'judgements/queue_strat_I.txt absent from the served version - nothing of them served, not compared' in lines,
          lines)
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
         f'{TMP}/r/S/candidates/I/J0002+0002_05h; members: 1; still in the catalog, in no V source of 23MHz: VD_3 (-7.02 sigma)',
         'V/23MHz:J0002+0002'),
        ('a removed source of the main I catalog with its row',
         dict(rows=[c for c in ROWS if c != 'ID_4'], sources=[s for s in SOURCES if s[2] != 'J0004+0004']),
         f'source I/Red:J0004+0004 (identity J0004+0004) NOT APPROVED: served panel {TMP}/r/S/candidates/I/'
         'J0004+0004_05h; members no longer in the catalog: ID_4 (of 1)', 'I/Red:J0004+0004'),
        ('a removed source of a fork catalog: its served panel from the union page index, the served catalog rows among its '
         'members only',
         dict(rows=[c for c in ROWS if c != 'ID_5'], sources=[s for s in SOURCES if s[2] != 'J0005+0005']),
         f'source I_fsb/23MHz:J0005+0005 (identity J0005+0005) NOT APPROVED: served panel {TMP}/r/S/candidates/I/'
         'J0005+0005_05h; members no longer in the catalog: ID_5 (of 1)', 'I_fsb/23MHz:J0005+0005'),
        ('a removed multiples entry', dict(sources=[s for s in SOURCES if s[0] != 'views/source_catalogs_V_multi']),
         f'source V_multi/23MHz:J0006+0006 (identity J0006+0006) NOT APPROVED: served panel {TMP}/r/S/candidates/I/'
         'J0006+0006_05h', 'V_multi/23MHz:J0006+0006')]
    for i, (what, kw, words, key) in enumerate(cases):
        W = served_run(f'{TMP}/r/W{i}', **kw)
        ok, why, _ = gate(S, W)
        check(f'{what}: refused, named', ok is None and why and why.startswith('served_removals_approved: the version')
              and 'not sealed, not switched' in why and words in why
              and why.count(') NOT APPROVED') == (2 if 'with its row' in what or 'fork' in what else 1), (words, why))
        if key:
            check(f'{what}: the catalog\'s count named', f'catalog {key.split("/")[0]}: 1 sources lost' in why, why)


def test_approved_and_added():
    S = served_run(f'{TMP}/a/S')
    W = served_run(f'{TMP}/a/W', rows=[c for c in ROWS if c != 'ID_5'],
                   sources=[s for s in SOURCES if s[2] != 'J0005+0005'])
    ok, why, lines = gate(S, W, [A('ID_5'), A('I_fsb/23MHz:J0005+0005')])
    check('an approved row and an approved source pass; the report names each with its ruling', ok and why is None
          and f'  row ID_5 (master_catalog.csv and selected_all.csv) approved ({RULING})' in lines
          and any(x.startswith(f'  source I_fsb/23MHz:J0005+0005 (identity J0005+0005) approved ({RULING})')
                  for x in lines) and '1 rows, 1 sources and 0 queue entries no longer served, each approved' in ok,
          (ok, why, lines))
    ok, why, _ = gate(S, W, [A('ID_5')])
    check('the row approved, its source not: refused, naming the source alone', ok is None
          and why.count(') NOT APPROVED') == 1 and 'source I_fsb/23MHz:J0005+0005' in why
          and 'NOT approved: 0 rows, 1 sources' in why, why)
    ok, why, _ = gate(S, W, [A('ID_6'), A('I_fsb/23MHz:J0005+0006'), A('V/23MHz:J0005+0005')])
    check('entries naming other keys approve nothing', ok is None and 'NOT approved: 1 rows, 1 sources' in why, why)
    check('an entry naming nothing served (a source key of no served source): STALE OR MISTYPED, refused, named; one '
          'naming a served row the new version still serves: unused, a note', ok is None
          and '2 STALE OR MISTYPED approvals' in why
          and f'  approval I_fsb/23MHz:J0005+0006 ({RULING}) STALE OR MISTYPED: neither a served cand_id' in why
          and f'  approval V/23MHz:J0005+0005 ({RULING}) STALE OR MISTYPED' in why
          and f'  note: approval ID_6 ({RULING}) names something served that the new version still serves: unused'
          in why, why)
    ok, why, lines = gate(S, W, [A('ID_5'), A('I_fsb/23MHz:J0005+0005'), A('VD_nope')])
    check('every loss approved but one approval a mistyped cand_id: refused as stale, the losses approved', ok is None
          and 'NOT approved: 0 rows, 0 sources, 0 queue entries; 1 STALE OR MISTYPED approvals' in why
          and f'approval VD_nope ({RULING}) STALE OR MISTYPED' in why and 'or an approval names nothing served' in why,
          why)
    ok, why, lines = gate(S, W, [A('ID_5'), A('I_fsb/23MHz:J0005+0005'), A('VD_1')])
    check('an approval of a served row the new version keeps: passed, reported unused', ok and why is None
          and '1 unused approvals' in ok and f'  note: approval VD_1 ({RULING}) names something served that the new '
          'version still serves: unused' in lines, (ok, why, lines))
    W2 = served_run(f'{TMP}/a/W2', rows=ROWS + ['ID_9'],
                    sources=SOURCES + [('source_catalogs_I', 'Red', 'J0009+0009', 'J0009+0009', ['ID_9'], 'x')])
    ok, why, _ = gate(S, W2)
    check('an added row and an added source pass, counted', ok and 'added 1 rows, 1 sources' in ok, (ok, why))


def swap(sid, *new):
    """SOURCES with the source ``sid`` replaced by ``new``: (source_id, identity_id, members), in its catalog and band."""
    out = []
    for s in SOURCES:
        out += [s] if s[2] != sid else [(s[0], s[1], n, ident, mem, s[5]) for n, ident, mem in new]
    return out


def test_followed_by_detections():
    """A served source is kept when each of its served detections still in the catalog is on a source of its catalog and
    band, under any name (coordinator 2026-12-22): renamed, split and merged pass with a note; a detection on no source, on
    another band's or another catalog's, and a source of which the name alone is left refuse."""
    S = served_run(f'{TMP}/f/S')
    n = [0]

    def run(sources, ent=(), of=S, **kw):
        n[0] += 1
        return gate(of, served_run(f'{TMP}/f/W{n[0]}', sources=sources, **kw), ent)

    for what, ident in (('its identity', 'J0002+0002'), ('another identity', 'J0001+0001'), ('an identity never served', 'J9')):
        ok, why, lines = run(swap('J0002+0002', ('J0002+0003', ident, ['VD_3'])))
        check(f'a source under another name, with {what}: kept, a note', ok and why is None
              and '  note: V/23MHz:J0002+0002: served as J0002+0003 now' in lines
              and '5 sources kept (1 renamed, 0 split; 0 new sources hold several served ones), 1 notes' in ok
              and 'added 0 rows, 0 sources' in ok, (ok, why, lines))
    ok, why, lines = run(swap('J0001+0001', ('J0001+0001', 'J0001+0001', ['VD_1']), ('J0001+0002', 'J0001+0001', ['VD_2'])))
    check('a source split, its own name one of the two: kept, reported as split with the detections of each', ok and why is None
          and '  note: V/23MHz:J0001+0001: split, its detections are served under 2 names now: J0001+0001 (VD_1); '
          'J0001+0002 (VD_2)' in lines and '(0 renamed, 1 split; 0 new' in ok and 'added 0 rows, 0 sources' in ok,
          (ok, why, lines))
    ok, why, lines = run(swap('J0001+0001', ('J0001+0003', 'X1', ['VD_1']), ('J0001+0002', 'X2', ['VD_2', 'VD_7'])))
    check('split under two other names of other identities: the same', ok and why is None
          and any('split, its detections are served under 2 names now: J0001+0002 (VD_2); J0001+0003 (VD_1)' in x
                  for x in lines), (ok, why, lines))
    both = [s for s in SOURCES if s[2] not in ('J0001+0001', 'J0002+0002')]
    ok, why, lines = run(both + [('source_catalogs_V', '23MHz', 'J0001+0001', 'X', ['VD_1', 'VD_2', 'VD_3'], 'y')])
    check('two served sources merged under the name of one: both kept, the merge a note', ok and why is None
          and '  note: V/23MHz:J0001+0001: holds detections of 2 served sources: J0001+0001, J0002+0002' in lines
          and '  note: V/23MHz:J0002+0002: served as J0001+0001 now' in lines
          and '5 sources kept (1 renamed, 0 split; 1 new sources hold several' in ok, (ok, why, lines))

    # the other direction: a served detection that no page would show
    ok, why, lines = run(swap('J0001+0001', ('J0001+0001', 'J0001+0001', ['VD_1'])))
    check('a detection that stays in the catalog but on no source, its source kept by name: refused, the detection and the '
          'rest named', ok is None and 'source V/23MHz:J0001+0001 (identity J0001+0001) NOT APPROVED' in (why or '')
          and '; members: 2; still in the catalog, in no V source of 23MHz: VD_2 (no S/N) (its others: J0001+0001)' in (why or '')
          and 'NOT approved: 0 rows, 1 sources' in (why or ''), (ok, why))
    ok, why, _ = run(swap('J0001+0001', ('J0001+0001', 'J0001+0001', ['VD_1'])), [A('VD_1'), A('VD_2')])
    note = f'  note: approval %s ({RULING}) names something served that %s: unused'
    check('... an approval of each detection approves neither: unused, the one said to leave the page with its source, the other '
          'to be served still', ok is None and 'NOT approved: 0 rows, 1 sources' in why and 'STALE' not in why
          and note % ('VD_1', 'the new version still serves') in why.split('\n')
          and note % ('VD_2', 'leaves the page with its lost source V/23MHz:J0001+0001, which the approval of that source '
                      'decides') in why.split('\n'), why)
    ok, why, _ = run(swap('J0001+0001', ('J0001+0001', 'J0001+0001', ['VD_1'])), [A('V/23MHz:J0001+0001')])
    check('... approved by its source key: passed', ok and why is None, why)
    gone = [s for s in SOURCES if s[2] != 'J0002+0002']
    for what, extra in (('another band', ('source_catalogs_V', '27MHz')), ('the other Stokes', ('source_catalogs_I', '23MHz')),
                        ('a fork catalog only', ('source_catalogs_V_fsb', '23MHz'))):
        ok, why, _ = run(gone + [extra + ('J0002+0002', 'J0002+0002', ['VD_3'], 'y')])
        check(f'its detection on a source of {what}: refused', ok is None and 'source V/23MHz:J0002+0002 ' in (why or '')
              and '; still in the catalog, in no V source of 23MHz: VD_3 (-7.02 sigma)' in (why or '')
              and why.count(') NOT APPROVED') == 1, (ok, why))
    ok, why, _ = run(swap('J0002+0002', ('J0002+0002', 'J0002+0002', ['VD_7'])))
    check('its name left with another detection only: refused, what the name holds now said', ok is None
          and 'VD_3 (-7.02 sigma); the new source of its name holds VD_7' in (why or ''), (ok, why))
    ok, why, _ = run(swap('J0002+0002', ('J0002+0002', 'J0002+0002', [])))
    check('its name left without a detection (review of #278, R3-6): refused, said', ok is None
          and 'VD_3 (-7.02 sigma); the new source of its name holds no detection' in (why or ''), (ok, why))

    # detections removed from the catalog: rows, approved as rows; the source stands on what is left
    left = [c for c in ROWS if c != 'VD_2']
    ok, why, lines = run(swap('J0001+0001', ('J0001+0009', 'X', ['VD_1'])), [A('VD_2')], rows=left)
    check('one detection lawfully removed (its row approved), the other under another name: kept, both said', ok
          and why is None and '  note: V/23MHz:J0001+0001: served as J0001+0009 now' in lines
          and '  note: V/23MHz:J0001+0001: kept, without 1 of its 2 members (VD_2: no longer in the catalog)' in lines,
          (ok, why, lines))
    ok, why, _ = run(swap('J0001+0001', ('J0001+0009', 'X', ['VD_1'])), rows=left)
    check('... the row not approved: refused for the row, the source not lost', ok is None
          and 'NOT approved: 1 rows, 0 sources' in (why or '') and '  row VD_2 ' in (why or ''), why)
    ok, why, _ = run(swap('J0001+0001'), [A('VD_2')], rows=left)
    check('one detection removed (approved), the other on no source: refused, the source lost', ok is None
          and 'NOT approved: 0 rows, 1 sources' in (why or '') and 'members no longer in the catalog: VD_2 (of 2); still '
          'in the catalog, in no V source of 23MHz: VD_1 (no S/N)' in (why or ''), why)
    ok, why, _ = run(swap('J0001+0001'), [A('VD_1'), A('VD_2')], rows=[c for c in left if c != 'VD_1'])
    check('every detection removed, each row approved: the source is lost and needs its own approval', ok is None
          and 'NOT approved: 0 rows, 1 sources' in (why or '') and 'members no longer in the catalog: VD_1, VD_2 (of 2)\n'
          in (why or '') + '\n', why)
    # a fork source may hold rows the served catalog had removed (ID_99): kept with them, kept without them
    S9 = served_run(f'{TMP}/f/S9', sources=swap('J0005+0005', ('J0005+0005', 'J0005+0005', ['ID_5', 'ID_99'])))
    ok, why, lines = run(swap('J0005+0005', ('J0005+0006', 'X', ['ID_5'])), [A('ID_99')], of=S9)
    check('a fork source without the member that the served catalog had removed (approved): kept, a note', ok and why is None
          and '  note: I_fsb/23MHz:J0005+0005: kept, without 1 of its 2 members (ID_99: no longer in the catalog), 1 of '
          'them removed from the served catalog before' in lines, (ok, why, lines))
    ok, why, lines = run(swap('J0005+0005', ('J0005+0006', 'X', ['ID_99'])), [A('ID_5')], of=S9,
                         rows=[c for c in ROWS if c != 'ID_5'])
    check('... and one left with that member alone: kept', ok and why is None
          and '  note: I_fsb/23MHz:J0005+0005: served as J0005+0006 now' in lines, (ok, why, lines))
    # a served source without a recorded member: by its own name alone
    bare = served_run(f'{TMP}/f/S2', sources=swap('J0002+0002', ('J0002+0002', 'J0002+0002', [])))
    ok, why, _ = run(SOURCES, of=bare)
    check('a served source without a recorded member, its name still there: kept', ok and why is None, why)
    ok, why, _ = run(swap('J0002+0002', ('J0002+0003', 'J0002+0002', ['VD_3'])), of=bare)
    check('... renamed: nothing to follow it by, refused', ok is None and 'source V/23MHz:J0002+0002 ' in (why or ''), why)
    res = SR.compare(SR.read_state(S), SR.read_state(served_run(f'{TMP}/f/R', sources=both + [
        ('source_catalogs_V', '23MHz', n, 'X', mem, 'y')
        for n, mem in (('N1', ['VD_1', 'VD_3']), ('N2', ['VD_2']), ('N3', ['VD_7']))])))
    check('the counts of compare: a split and a merge at once', (res['sources'], res['kept'], res['renamed'], res['split'],
                                                                 res['merged'], res['added_sources']) == ([], 5, 1, 1, 1, 1), res)


def test_members_only_a_source_shows():
    """A detection only a source shows (one of the multiples fork's own, 5 to 7 sigma, FI5_*, in its tier catalog and the
    multiples view, never in master_catalog.csv) is a served row: lost, it needs an approval of its own, beside its source's
    (review of #311: 27MHz:J1107+3617, whose list showed Gregg two detections and whose multiples pages show three)."""
    TWO, F = ['ID_15h_2025-04-12_27MHz_0602', 'ID_15h_2025-05-03_27MHz_0691'], 'FI5_15h_2025-04-10_27MHz_0735306'
    J, fsb, multi = 'J1107+3617', 'source_catalogs_I_fsb', 'views/source_catalogs_I_multi'
    keys = [f'I_fsb/27MHz:{J}', f'I_multi/27MHz:{J}']
    rows = ROWS + TWO
    src = [(sub, '27MHz', J, J, TWO + [F], 'y') for sub in (fsb, multi)]
    S = served_run(f'{TMP}/o/S', rows=rows, sources=SOURCES + src)
    n = [0]

    def run(sources, ent=(), of=S, rows=ROWS, checked=CHECKED, judged=(), **kw):
        n[0] += 1
        W = served_run(f'{TMP}/o/W{n[0]}', rows=rows, sources=SOURCES + sources, **kw)
        judged_again(W, [(c, 'table') for c in judged])
        g = SR.gate(of, of, ent, LABEL, checked=checked)
        try:
            return g(W)[1], None, g.lines
        except Refusal as e:
            return None, str(e), g.lines
    ent = [A(k) for k in keys + TWO]
    ok, why, _ = run([], ent)
    check('a source and the two detections of its list approved, the fork\'s detection gone with them: refused, that '
          'detection alone not approved, named with the catalogs that showed it', ok is None
          and why.count(') NOT APPROVED') == 1
          and f'  row {F} ({fsb} and {multi}) NOT APPROVED' in why and 'NOT approved: 1 rows, 0 sources, 0 queue' in why
          and '3 served catalog rows (1 of them detections that only a source shows, outside master_catalog.csv)' in why
          and 'STALE' not in why, why)
    ok, why, lines = run([], ent + [A(F)])
    check('... with an approval of its own: passed, not stale', ok and why is None
          and f'  row {F} ({fsb} and {multi}) approved ({RULING})' in lines and '3 rows, 2 sources' in ok, (ok, why, lines))
    ok, why, _ = run([], [x + ('table',) for x in ent + [A(F)]], checked={RULING: SR.PER_ENTRY}, judged=TWO)
    check('... under a ruling checked by cause, the judge-again not having judged it: refused, named', ok is None
          and f'  approval {F} ({RULING}) REASON NOT \'table\': the row\'s removal is not in the judge-again report' in why
          and why.count('REASON NOT') == 1, why)
    ok, why, _ = run([(sub, '27MHz', J, J, TWO, 'y') for sub in (fsb, multi)], rows=rows)
    check('the source kept with its two catalog rows, the fork\'s detection gone: refused for it alone', ok is None
          and why.count(') NOT APPROVED') == 1 and f'  row {F} ({fsb} and {multi}) NOT APPROVED' in why
          and f'  note: I_fsb/27MHz:{J}: kept, without 1 of its 3 members ({F}: no longer in the catalog)' in why, why)
    ok, why, _ = run([(fsb, '27MHz', J, J, TWO + [F], 'y'), (multi, '27MHz', J, J, TWO, 'y')], rows=rows)
    check('gone from the multiples view only: refused, that catalog named', ok is None
          and f'  row {F} ({multi}) NOT APPROVED' in why and why.count(') NOT APPROVED') == 1, why)
    ok, why, lines = run([(fsb, '27MHz', 'J1107+3618', 'X', [F], 'y'), (multi, '27MHz', 'J1107+3618', 'X', [F], 'y')],
                         [A(c) for c in TWO])
    check('the two catalog rows removed (approved), the fork\'s detection on a source of another name: both sources kept', ok
          and why is None and '2 rows, 0 sources' in ok, (ok, why, lines))
    # a lost row of selected_all.csv that a fork source also shows is a row of a file, not one "that only a source shows"
    Sx = served_run(f'{TMP}/o/Sx', rows=rows, selected=rows + [F], sources=SOURCES + src)
    ok, why, _ = run([(sub, '27MHz', J, J, TWO, 'y') for sub in (fsb, multi)], of=Sx, rows=rows)
    check('a detection outside master_catalog.csv that selected_all.csv holds: a lost row, not counted as one that only a '
          'source shows', ok is None and f'  row {F} (selected_all.csv and {fsb} and {multi}) NOT APPROVED' in why
          and '1 served catalog rows and 0 of' in why and 'only a source shows' not in why, why)


def test_removed_before():
    """A detection that a source shows and that the served version's own removal record names (removed from the served
    catalog before). Of a source of the multiples fork's catalogs, whose pages are retired: no approval as a row where the
    check of the retired pages judged its source (the result's 'retired'), each counted and named; where that check did not
    run, and on a source of a main catalog always, a lost row as any other. Its source, when it disappears, is lost whatever
    was removed before. An approval of such a detection that is no lost row: unused where a source of the fork shows it, else
    stale (reviews of #319, 2026-12-22)."""
    TWO, F, G = ['ID_15h_2025-04-12_27MHz_0602', 'ID_15h_2025-05-03_27MHz_0691'], 'ID_15h_2025-04-10_27MHz_0735', 'FI5_X'
    J, fsb, multi = 'J1107+3617', 'source_catalogs_I_fsb', 'views/source_catalogs_I_multi'
    keys = [f'I_fsb/27MHz:{J}', f'I_multi/27MHz:{J}']
    rows = ROWS + TWO
    n = [0]

    def fork(mem, sid=J):
        return [(sub, '27MHz', sid, sid, mem, 'y') for sub in (fsb, multi)]

    def state(name, sources, removed=('ID_99', 'ID_98', 'ID_97', F), rows=rows):
        return served_run(f'{TMP}/b/{name}', rows=rows, sources=SOURCES + sources, removed=removed)

    def run(of, sources, ent=(), rows=rows, retired=True, **kw):
        """The gate; ``retired``: with a check of the retired pages that judged the fork's sources (its mark in the result)."""
        n[0] += 1
        W = served_run(f'{TMP}/b/W{n[0]}', rows=rows, sources=SOURCES + sources, **kw)
        with pages_judged(retired):
            return gate(of, W, ent)

    def said(d, src):
        return (f'{d} detections of {src} served sources were removed from the served catalog before (master_catalog_removed.csv '
                f'of the served version names them): no approval as rows, each named with its source below; the check of the '
                f'retired multiples pages judged their sources')
    ent = [A(k) for k in keys + TWO]
    S = state('S', fork(TWO + [F]))
    ok, why, lines = run(S, [], ent, rows=ROWS)
    check('a fork source gone, its detection of the removal record judged by the retired-page check: no approval as a row, '
          'named with its source', ok and why is None
          and sum(f'(of 3); removed from the served catalog before: {F}' in x for x in lines) == 2
          and not any(x.startswith(f'  row {F}') for x in lines), (ok, why, lines))
    check('... the report and the seal\'s own text say how many, of how many sources (the fork\'s catalog and its page\'s '
          'view hold one source, counted once), and what judged those', ok and lines[2] == '  ' + said(1, 1)
          and ok.endswith('; ' + said(1, 1)), (ok, lines[:3]))
    for what, new, e in (('its source gone', [], ent), ('its source kept', fork(TWO), [])):
        ok, why, _ = run(S, new, e, rows=rows if new else ROWS, retired=False)
        check(f'the same, no check of the retired pages having run, {what}: refused, a lost row, the reason said', ok is None
              and f'  row {F} ({fsb} and {multi}) NOT APPROVED' in why and why.count(') NOT APPROVED') == 1
              and 'NOT approved: 1 rows, 0 sources' in why and 'no approval as rows' not in why
              and '(1 of them detections that only a source shows, outside master_catalog.csv)' in why
              and '  note: 1 of the lost rows were removed from the served catalog before (master_catalog_removed.csv of the '
              'served version names them): counted as rows, because no check of the retired multiples pages judged their '
              'sources' in why, why)
    ok, why, _ = run(S, [], ent + [A(F)], rows=ROWS, retired=False)
    check('... approved as a row there: passed, not stale', ok and why is None, why)
    ok, why, lines = run(S, [(fsb, '27MHz', J, J, TWO, 'y'), (multi, '27MHz', J, J, TWO + [F], 'y')])
    check('... gone from one of the two catalogs, both sources kept: one source counted', ok and why is None
          and lines[1] == '  ' + said(1, 1), (ok, why, lines[:3]))
    # the counts and the notes: three detections of one source, two of them of a second; beside one not removed before
    S4 = state('S4', fork(TWO + [F, 'ID_98', 'ID_97']) + fork(['ID_98', F, 'ID_5'], 'J1107+3700'))
    ok, why, lines = run(S4, fork(TWO) + fork(['ID_5'], 'J1107+3700'))
    check('three such detections on two sources: 3 of 2, neither summed over the catalogs nor over the detections', ok
          and why is None and lines[1] == '  ' + said(3, 2), (ok, why, lines[:3]))
    S5 = state('S5', fork(TWO + [F, G]))
    ok, why, _ = run(S5, fork(TWO))
    check('a source kept that lost one such detection and one that nothing removed before: the note counts both, and the '
          'one removed before; the other is refused as a row', ok is None and f'  row {G} ({fsb} and {multi}) NOT APPROVED' in why
          and why.count(') NOT APPROVED') == 1 and f'  note: I_fsb/27MHz:{J}: kept, without 2 of its 4 members ({G}, {F}: no '
          'longer in the catalog), 1 of them removed from the served catalog before' in why.split('\n'), why)
    # every detection of the source was removed before: the source itself is lost, refused until approved
    S6 = state('S6', fork([F, 'ID_98']))
    ok, why, _ = run(S6, [])
    check('a source whose EVERY detection was removed before, gone: refused, the source lost under both its keys', ok is None
          and 'NOT approved: 0 rows, 2 sources, 0 queue' in why and all(f'  source {k} (identity {J}) NOT APPROVED' in why
                                                                       for k in keys)
          and why.count(f'; members: 2; removed from the served catalog before: {F}, ID_98') == 2
          and 'STALE' not in why, why)
    ok, why, _ = run(S6, [], ent[:2])
    check('... approved by its source keys: passed', ok and why is None and '0 rows, 2 sources' in ok, (ok, why))
    # a main catalog's source: never excepted (no check of the retired pages judges it)
    for what, m, rec in (('that the removal record names', F, True), ('that nothing removed before', G, False)):
        Sm = state(f'M{m[:3]}', [('source_catalogs_I', '27MHz', J, J, TWO + [m], 'y')])
        ok, why, lines = run(Sm, [('source_catalogs_I', '27MHz', J, J, TWO, 'y')])
        check(f'a source of a MAIN catalog kept without a detection {what}: refused as a row, retired-page check or not',
              ok is None and f'  row {m} (source_catalogs_I) NOT APPROVED' in why and why.count(') NOT APPROVED') == 1
              and 'no approval as rows' not in why and f'({m}: no longer in the catalog)' in why
              and 'of them removed from the served catalog before' not in why, why)
        ok, why, _ = run(Sm, [('source_catalogs_I', '27MHz', J, J, TWO, 'y')], [A(m)])
        check('... approved as a row: passed, not stale', ok and why is None, why)
    # an approval of a detection of the removal record that is no lost row approves nothing
    for what, new in (('that the retired-page check judged', fork(TWO)), ('that the new version shows too', fork(TWO + [F]))):
        ok, why, lines = run(S, new, [A(F)])
        check(f'an approval of a detection of the removal record {what}: unused, not stale', ok and why is None
              and ', 1 unused approvals' in ok and sum(x.startswith(f'  note: approval {F} ({RULING}) names something served '
                                                                    'that ') and x.endswith(': unused') for x in lines) == 1
              and 'STALE' not in '\n'.join(lines), (ok, why, lines))
    main = [('source_catalogs_I', '27MHz', J, J, TWO + [F], 'y')]
    for what, of, new, k in (('that only a source of a main catalog shows, still there', state('S7', main), main, F),
                             ('that no source shows', S, fork(TWO + [F]), 'ID_98')):
        ok, why, _ = run(of, new, [A(k)])
        check(f'an approval of a detection of the removal record {what}: refused as stale', ok is None
              and f'  approval {k} ({RULING}) STALE OR MISTYPED: ' in why and 'or a detection master_catalog_removed.csv of it '
              'names, removed before' in why and '1 STALE OR MISTYPED approvals' in why and 'unused' not in why, why)
    # the record that counts is the served version's
    S3 = state('S3', fork(TWO + [F]), removed=None)
    ok, why, _ = run(S3, fork(TWO + [F]))
    check('a served version without a removal record, nothing lost: passed, nothing said of earlier removals', ok
          and why is None and 'removed from the served catalog before' not in ok, (ok, why))
    ok, why, _ = run(S3, [], ent, rows=ROWS)
    check('... a member lost: nothing says it was removed before, refused', ok is None and f'  row {F} (' in why, why)
    ok, why, _ = run(S3, [], ent, rows=ROWS, removed=('ID_99', F))
    check('only the served version\'s record counts, not the new one\'s: refused', ok is None and f'  row {F} (' in why, why)


def test_per_run_approvals():
    """An entry is (deep run label, key, ruling ID): only the entries of the run being switched are checked; another
    run's entries neither approve a loss nor count as stale there; 'Run_X' and 'X' are one run; the production config's
    entries (Run_P3S5's) do not touch another run's switch."""
    from exopipe.phase3.config import CFG
    S = served_run(f'{TMP}/pr/S')
    W = served_run(f'{TMP}/pr/W', rows=[c for c in ROWS if c != 'ID_5'],
                   sources=[s for s in SOURCES if s[2] != 'J0005+0005'])
    other = [A('ID_5', 'P3SY'), A('I_fsb/23MHz:J0005+0005', 'P3SY')]
    ok, why, _ = gate(S, W, other)
    check('another run\'s entries naming the losses approve nothing here: refused, both named', ok is None
          and 'NOT approved: 1 rows, 1 sources' in (why or '') and 'of run P3SX' in (why or ''), why)
    hint = f'NOT APPROVED - an approval keyed to Run_P3SY ({RULING}) matches this loss'
    check('N1: each loss another run\'s approval names says so, naming that run and its ruling (row and source)',
          f'  row ID_5 (master_catalog.csv and selected_all.csv) {hint}' in (why or '').splitlines()
          and any(x.startswith(f'  source I_fsb/23MHz:J0005+0005 (identity J0005+0005) {hint}: served panel ')
                  for x in (why or '').splitlines()) and (why or '').count('an approval keyed to') == 2, why)
    ok, why, _ = gate(S, W, other, label='P3SY')
    check('the same entries at their own run\'s switch approve the losses', ok and why is None, why)
    ok, why, lines = gate(S, W, [A('ID_5'), A('I_fsb/23MHz:J0005+0005'), A('VD_nope', 'P3SY'), A('VD_1', 'P3SY')])
    check('another run\'s entries naming nothing served here, or something kept: neither stale nor unused here',
          ok and why is None and 'STALE' not in '\n'.join(lines) and 'unused' not in '\n'.join(lines), (why, lines))
    ok, why, _ = gate(S, W, [A('ID_5', 'Run_P3SX'), A('I_fsb/23MHz:J0005+0005')], label='Run_P3SX')
    check('\'Run_P3SX\' and \'P3SX\' name one run (entry and switch alike)', ok and why is None, why)
    U = served_run(f'{TMP}/pr/U')
    ok, why, _ = gate(U, served_run(f'{TMP}/pr/U2'), CFG.catalog_conform.APPROVED_SERVED_REMOVALS,
                      checked=SR.reason_checked())
    check('the production config\'s entries (Run_P3S5\'s) at another run\'s switch: ignored, the gate passes',
          ok and why is None, why)
    ok, why, _ = gate(U, served_run(f'{TMP}/pr/U3'), CFG.catalog_conform.APPROVED_SERVED_REMOVALS, label='P3S5',
                      checked=SR.reason_checked())
    n = len(CFG.catalog_conform.APPROVED_SERVED_REMOVALS)
    check('the same entries at a P3S5 switch that serves none of them: refused, each as a stale approval', ok is None and n >= 7
          and f'{n} STALE OR MISTYPED approvals' in (why or ''), why)
    ok, why, _ = gate(S, W, [A('ID_5')], label='')
    check('no deep run label: refused', ok is None and 'no deep run label' in (why or ''), why)


def test_unknown_run_label():
    """R3-5: an approval whose run label names no deep run under the deep served-run root (neither Run_<label> nor its
    versions root) refuses at EVERY switch - its own label's would-be run, another run's, a first publish, the dry
    form; a run known by its versions root alone, or by a link, is a deep run. N2 (round 4): a deep served-run root that
    is absent on this node is named so (never "names no deep run"); with no entry to check it is not read."""
    root = scratch_root()                       # M1: before ANY write - this test makes runs in the deep root
    import socket
    import types
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.serve import deep, versions
    S = served_run(f'{TMP}/ul/S')
    W = served_run(f'{TMP}/ul/W', rows=[c for c in ROWS if c != 'ID_5'],
                   sources=[s for s in SOURCES if s[2] != 'J0005+0005'])
    good = [A('ID_5'), A('I_fsb/23MHz:J0005+0005')]
    ok, why, _ = gate(S, W, good)
    check('the approvals of known runs: passed', ok and why is None, why)
    typo = good + [A('VD_1', 'P3SZ')]
    for label in (LABEL, 'P3SY', 'Run_P3SY'):
        ok, why, _ = gate(S, W, typo, label=label)
        check(f'an entry of run P3SZ (no such deep run) at the switch of {label}: refused, the label named',
              ok is None and 'run label(s) P3SZ name no deep run under ' in (why or '')
              and 'neither Run_<label> nor its versions root' in (why or ''), why)
    ok, why, _ = gate(f'{TMP}/ul/no_U', None, typo)
    check('... and at a first publish (nothing served)', ok is None and 'P3SZ name no deep run' in (why or ''), why)
    old = versions.served, versions.work_path, CFG.catalog_conform.APPROVED_SERVED_REMOVALS, \
        CFG.catalog_conform.APPROVALS_REASON_CHECKED
    CFG.catalog_conform.APPROVALS_REASON_CHECKED = {**old[3], **CHECKED}
    versions.served, versions.work_path = (lambda U: types.SimpleNamespace(run=S, vid='v-test')), (lambda U: W)
    CFG.catalog_conform.APPROVED_SERVED_REMOVALS = tuple(typo)
    try:
        dry = deep.removals_describe('U', LABEL)
    finally:
        versions.served, versions.work_path, CFG.catalog_conform.APPROVED_SERVED_REMOVALS, \
            CFG.catalog_conform.APPROVALS_REASON_CHECKED = old
    check('... and in the dry form', dry[0].startswith('  served removals: WOULD REFUSE THE SWITCH - ')
          and 'P3SZ name no deep run' in dry[0], dry)
    os.makedirs(versions.root_of(os.path.join(root, 'Run_P3SV')))           # a versions root, no run directory
    os.makedirs(f'{TMP}/ul/elsewhere/Run_P3SL')
    os.symlink(f'{TMP}/ul/elsewhere/Run_P3SL', os.path.join(root, 'Run_P3SL'))     # a link, as Run_P3S5
    ok, why, _ = gate(S, W, good + [A('VD_1', 'P3SV'), A('VD_1', 'Run_P3SL')])
    check('a run known by its versions root alone, or by a link in the root: a deep run, passed', ok and why is None,
          why)
    check('unknown_runs: the labels without a run, each once', SR.unknown_runs(typo + [A('X', 'Run_P3SZ'),
                                                                                       A('X', 'Q1')]) == ['P3SZ', 'Q1'],
          SR.unknown_runs(typo))
    key = CFG.serve.RUN_ROOT_KEY['deep']
    gone = f'{TMP}/ul/no_deep_root'
    old = getattr(CFG.paths, key)
    setattr(CFG.paths, key, gone)
    try:
        ok, why, _ = gate(S, W, good)
        empty = SR.approvals([], LABEL)
    finally:
        setattr(CFG.paths, key, old)
    check('N2: the deep served-run root absent on this node: refused naming the root, the node and where to run - '
          'never "names no deep run"; with no entry nothing is checked', ok is None
          and f'the deep served-run root {gone} is not present on {socket.gethostname()} - the approvals\' run labels '
          f'cannot be checked here: run on the node that holds it' in (why or '') and 'name no deep run' not in
          (why or '') and empty == {}, why)


def test_scratch_root_guard():
    """M1 (round 4): with the deep served-run root outside TMP - the redirect missing (the root configured elsewhere),
    deep_root itself patched elsewhere, a root under TMP that is a link out of it - the test that makes runs in the root
    REFUSES before any write: no check run, nothing written under TMP or the outside root."""
    from exopipe.phase3.config import CFG
    key = CFG.serve.RUN_ROOT_KEY['deep']
    out = f'{TMP}_outside'               # outside TMP; a scratch path still, never a production one
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f'{out}/deeproot')
    link = f'{TMP}/linkroot'
    if not os.path.lexists(link):
        os.symlink(f'{out}/deeproot', link)
    tree = lambda: sorted((os.path.join(dp, f), os.lstat(os.path.join(dp, f)).st_mtime_ns)
                          for top in (TMP, out) for dp, ds, fs in os.walk(top) for f in fs + ds)
    real_deep_root, root_was = SR.deep_root, getattr(CFG.paths, key)
    got = {}
    try:
        for case in ('configured elsewhere', 'deep_root patched', 'a link out of TMP'):
            t0, n0, f0 = tree(), N[0], len(FAILS)
            if case == 'configured elsewhere':
                setattr(CFG.paths, key, f'{out}/deeproot')
            elif case == 'deep_root patched':
                SR.deep_root = lambda: f'{out}/deeproot'
            else:
                setattr(CFG.paths, key, link)
            try:
                test_unknown_run_label()
                got[case] = 'ran'
            except AssertionError as e:
                got[case] = str(e)
            finally:
                SR.deep_root = real_deep_root
                setattr(CFG.paths, key, root_was)
            got[case] = (got[case], tree() == t0, N[0] == n0 and len(FAILS) == f0)
    finally:
        SR.deep_root = real_deep_root
        setattr(CFG.paths, key, root_was)
        if os.path.lexists(link):
            os.remove(link)
        listed = os.listdir(f'{out}/deeproot')
        shutil.rmtree(out, ignore_errors=True)
    check('M1: the deep served-run root outside TMP (configured elsewhere, deep_root patched, a link out of TMP): the '
          'test refuses before any write - no check run, nothing written in TMP or the outside root',
          all(v[0].startswith('the deep served-run root ') and 'is not under the test scratch' in v[0] and v[1] and v[2]
              for v in got.values()) and len(got) == 3 and listed == [], (got, listed))
    # review of #278, NIT 3: the per-test guard itself refuses a root outside TMP, and under pytest the autouse fixture
    # _each ran it for this test (a missing _each, or one that skips the guard, fails here - asserted, since a check
    # failure surfaces under pytest only through _each)
    keep = SR.deep_root
    SR.deep_root = lambda: f'{TMP}_outside/deeproot'
    try:
        each_test_guard('probe')
        why_each = 'ran'
    except AssertionError as e:
        why_each = str(e)
    finally:
        SR.deep_root = keep
    check('NIT 3: each_test_guard (run by the autouse fixture _each) refuses a deep served-run root outside TMP',
          'is not under the test scratch' in why_each and 'probe' not in EACH, why_each)
    if os.environ.get('PYTEST_CURRENT_TEST'):
        assert EACH[-1:] == ['test_scratch_root_guard'], \
            f'the autouse fixture _each did not run each_test_guard for this test (EACH ends {EACH[-3:]})'


QUEUED = {'queue_p3s3_V.txt': ['J0001+0001_05h_2025-01-01_23MHz', 'J0002+0002_05h_2025-01-01_23MHz',
                               'J0002+0002_06h_2025-01-02_23MHz'],
          'queue_p3s3_V_multi.txt': ['J0006+0006_05h_2025-01-01_23MHz'],
          'queue_strat_I.txt': ['J0004+0004_05h_2025-01-01_Red', 'J0099+0099_05h_2025-01-01_Red']}


def test_queues():
    """The served queues: a source a served queue names that the new queue of that name no longer names refuses, with
    the queue, its served pages and the source's served panel, unless its source key is approved."""
    S = served_run(f'{TMP}/q/S', queues=QUEUED)
    st = SR.read_state(S)
    check('read_state: each queue\'s sources by (J-name, band), with their page ids',
          st['queues']['queue_p3s3_V.txt'] == {('J0001+0001', '23MHz'): ['J0001+0001_05h_2025-01-01_23MHz'],
                                               ('J0002+0002', '23MHz'): ['J0002+0002_05h_2025-01-01_23MHz',
                                                                         'J0002+0002_06h_2025-01-02_23MHz']}
          and 'judgements/queue_p3s3_I.txt' in st['absent'] and 'judgements/queue_p3s3_V.txt' not in st['absent'],
          st['queues'])
    ok, why, lines = gate(S, served_run(f'{TMP}/q/W0', queues=QUEUED))
    check('the same queues: passed, the queue entries counted', ok and '5 queue entries served' in ok
          and lines[0].startswith('0 served catalog rows and 0 of 5 served sources, 0 of 5 served queue entries'),
          (ok, why, lines))
    drop = dict(QUEUED, **{'queue_p3s3_V.txt': QUEUED['queue_p3s3_V.txt'][:1]})
    ok, why, _ = gate(S, served_run(f'{TMP}/q/W1', queues=drop))
    check('a source the new queue no longer names (its catalog source kept): refused, the queue, its served pages and '
          'the served panel named', ok is None and '  queue queue_p3s3_V.txt: 1 sources no longer named' in (why or '')
          and '  queue queue_p3s3_V.txt: source V/23MHz:J0002+0002 (served pages J0002+0002_05h_2025-01-01_23MHz, '
          f'J0002+0002_06h_2025-01-02_23MHz) NOT APPROVED: served panel {S}/candidates/I/J0002+0002_05h' in (why or '')
          and 'NOT approved: 0 rows, 0 sources, 1 queue entries' in (why or ''), why)
    ok, why, _ = gate(S, f'{TMP}/q/W1', [A('V/23MHz:J0002+0002')])
    check('approved by its source key: passed', ok and why is None and '1 queue entries no longer served, each '
          'approved' in ok, (ok, why))
    moved = dict(QUEUED, **{'queue_p3s3_V.txt': QUEUED['queue_p3s3_V.txt'][:1] + ['J0002+0002_07h_2025-01-03_23MHz']})
    ok, why, _ = gate(S, served_run(f'{TMP}/q/W2', queues=moved))
    check('the source named under another page id (another cell of it): still named, passed', ok and why is None,
          (ok, why))
    renamed = [s if s[2] != 'J0002+0002' else (s[0], s[1], 'J0002+0003') + s[3:] for s in SOURCES]
    rq = dict(QUEUED, **{'queue_p3s3_V.txt': QUEUED['queue_p3s3_V.txt'][:1] + ['J0002+0003_05h_2025-01-01_23MHz']})
    ok, why, lines = gate(S, served_run(f'{TMP}/q/W3', sources=renamed, queues=rq))
    check('a source renamed in its catalog and named in the queue by its new source_id: passed, the rename a note',
          ok and why is None and '  note: V/23MHz:J0002+0002: served as J0002+0003 now' in lines,
          (ok, why, lines))
    ok, why, _ = gate(S, served_run(f'{TMP}/q/W3b', sources=renamed, queues=QUEUED))
    check('renamed in the catalog, the queue still naming the served id: refused, the page would not show its detections',
          ok is None and 'NOT approved: 0 rows, 0 sources, 1 queue entries' in (why or '')
          and '; the new queue does not name J0002+0003, which holds its detections' in (why or ''), (ok, why))
    cut = [s if s[2] != 'J0001+0001' else s[:4] + (['VD_1'],) + s[5:] for s in SOURCES]
    cut.append(('source_catalogs_V', '23MHz', 'J0001+0002', 'J0001+0001', ['VD_2'], 'y'))
    ok, why, _ = gate(S, served_run(f'{TMP}/q/W3c', sources=cut, queues=QUEUED))
    check('split in the catalog, the queue naming one of the two: refused, the other named', ok is None
          and 'source V/23MHz:J0001+0001 (served pages' in (why or '')
          and '; the new queue does not name J0001+0002, which holds its detections' in (why or ''), why)
    cq = dict(QUEUED, **{'queue_p3s3_V.txt': QUEUED['queue_p3s3_V.txt'] + ['J0001+0002_05h_2025-01-01_23MHz']})
    ok, why, _ = gate(S, served_run(f'{TMP}/q/W3d', sources=cut, queues=cq))
    check('... naming both: passed', ok and why is None, why)
    strat = [s if s[2] != 'J0004+0004' else (s[0], s[1], 'J0004+0005') + s[3:] for s in SOURCES]
    ok, why, _ = gate(S, served_run(f'{TMP}/q/W3e', sources=strat, queues=QUEUED))
    check('a stratified sample (page ids drawn once) that still names the served id of a renamed source: passed', ok
          and why is None, why)
    noq = {k: v for k, v in QUEUED.items() if k != 'queue_strat_I.txt'}
    ok, why, _ = gate(S, served_run(f'{TMP}/q/W4', queues=noq))
    check('a queue the new version does not hold names nothing: each of its sources refused; a queued source no '
          'served catalog holds named without a panel', ok is None and '  queue queue_strat_I.txt: 2 sources no longer '
          'named' in (why or '') and '  queue queue_strat_I.txt: source I/Red:J0099+0099 (served pages '
          'J0099+0099_05h_2025-01-01_Red) NOT APPROVED: served panel (not a served I source: no panel of '
          'J0099+0099_05h_2025-01-01_Red named)' in (why or '')
          and 'source I/Red:J0004+0004 (served pages' in (why or ''), why)
    ok, why, _ = gate(S, f'{TMP}/q/W4', [A('I/Red:J0004+0004'), A('I/Red:J0099+0099')])
    check('approved by source keys - one of a source only a queue names (not stale): passed', ok and why is None,
          (ok, why))
    mq = dict(QUEUED, **{'queue_p3s3_V_multi.txt': []})
    ok, why, _ = gate(S, served_run(f'{TMP}/q/W5', queues=mq))
    check('the multiples queue empty, its view kept: the multiples queue entry refused', ok is None
          and '  queue queue_p3s3_V_multi.txt: source V_multi/23MHz:J0006+0006' in (why or ''), why)
    write(f'{S}/judgements/queue_strat_V.txt', 'J0001_Red\n')
    why = None
    try:
        SR.read_state(S)
    except Refusal as e:
        why = str(e)
    check('a served queue id not <J-name>_<LST>_<date>_<band>: refused, named', why and "names 'J0001_Red'" in why, why)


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
    for bad in ([('VD_1', RULING)], [(LABEL, 'VD_1', '')], [('', 'VD_1', RULING)], ['VD_1'],
                [(LABEL, 'VD_1', RULING, 'table', 'x')], [A('VD_1'), ('OTHER', 'VD_1')]):
        ok, why, _ = gate(S, served_run(f'{TMP}/f/W3'), bad)
        check(f'a malformed approval entry {bad!r} (another run\'s too): refused', ok is None
              and 'is not (deep run label, cand_id or source key, ruling ID)' in (why or ''), why)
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
    S2 = served_run(f'{TMP}/f/S2')
    os.remove(f'{S2}/selected_all.csv')
    ok, why, _ = gate(S2, f'{TMP}/f/W3')
    check('a served version without selected_all.csv: refused (incomplete), never "nothing of it served"', ok is None
          and f'the served version {S2} of {S2} holds no selected_all.csv - a served version is compared whole'
          in (why or ''), why)
    S3 = served_run(f'{TMP}/f/S3')
    shutil.rmtree(f'{S3}/source_catalogs_I')
    ok, why, _ = gate(S3, f'{TMP}/f/W3')
    check('a served version without source_catalogs_I (its V sources there): refused, named', ok is None
          and 'holds no source_catalogs_I - a served version is compared whole' in (why or ''), why)
    shutil.rmtree(f'{S3}/source_catalogs_V')
    os.remove(f'{S3}/master_catalog.csv')
    ok, why, _ = gate(S3, f'{TMP}/f/W3')
    check('each part a served version lacks named', ok is None and 'holds no master_catalog.csv, source_catalogs_V, '
          'source_catalogs_I' in (why or ''), why)
    write(f'{TMP}/f/S4', 'a file\n')
    ok, why, _ = gate(f'{TMP}/f/S4', f'{TMP}/f/W3')
    check('a served version that is not a directory: refused', ok is None and 'is not a directory' in (why or ''), why)
    W = served_run(f'{TMP}/f/W5')
    shutil.rmtree(f'{W}/source_catalogs_I')
    ok, why, _ = gate(S, W)
    check('the NEW side without source_catalogs_I serves none of it: its sources refused (not "incomplete")',
          ok is None and 'source I/Red:J0004+0004 (identity J0004+0004) NOT APPROVED' in (why or '')
          and 'compared whole' not in (why or ''), why)
    got = [SR._panel(S, ['candidates/I/nope', 'candidates/I/J0001+0001_05h']), SR._panel(S, ['candidates/I/nope', '']),
           SR._panel(S, ['', ''])]
    check('the served panel: the first named directory the served run holds; else the first named, marked absent; '
          'else none named', got == [f'{S}/candidates/I/J0001+0001_05h', f'{S}/candidates/I/nope (absent from the '
                                     'served run)', '(no page index names it)'], got)


def derive_run(d):
    """A work directory as the pass leaves it: the union, the singles tiers, the I fork's catalogs and raw queues;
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
    # the tier queues the pass wrote (the views stage sections them and p3s3_stokes_queue.py merges them)
    write(f'{d}/judgements/queue_p3s3_V_wb.txt', '# queue_name: V_wb\nJ1_05h_2025-01-01_23MHz\n')
    write(f'{d}/judgements/queue_p3s3_V_sb.txt',
          '# queue_name: V_sb\nJ2_05h_2025-01-01_23MHz\nJ1_06h_2025-01-02_23MHz\n')
    write(f'{d}/judgements/queue_p3s3_I_wb.txt', 'J4_05h_2025-01-01_23MHz\n')
    write(f'{d}/source_catalogs_V/23MHz_sources_survivors.csv', 'source_id,identity_id\nJ1,J1\nJ2,J2\nJ3,J3\n')
    write(f'{d}/source_catalogs_V/Full_sources_survivors.csv', 'source_id,identity_id\nJ77,J77\n')  # a band gone
    write(f'{d}/views/source_catalogs_V_multi/23MHz_sources_survivors.csv', 'source_id\nJ9\n')
    write(f'{d}/views/source_catalogs_I_multi/23MHz_sources_survivors.csv', 'source_id\nJ6\nJ7\n')
    return d


def build(R, B, prune=True):
    """The publish's views stage's builders (views, queues) run on a copy B of R, as in a snapshot (``prune``)."""
    from exopipe.phase3.lib.serve import queues, views
    shutil.copytree(R, B)
    pruned = {}
    for ST in ('V', 'I'):
        pruned[ST] = views.deep_stokes_view(B, ST, prune=prune)['pruned']
        try:
            _, keep, _ = queues.deep_multi_queue(B, ST)
        except Refusal:
            continue                              # V: no fork raw queue, the page refused (G3), its view as it was
        pruned[f'{ST}_multi'] = views.deep_multi_view(B, ST, keep, prune=prune)['pruned']
    return pruned


def test_derived_views():
    """The dry form's derivation (the views code's read-only mode) against the same code writing a copy (parity), what
    it changes, and the snapshot's prune of the band files a view no longer writes."""
    R = derive_run(f'{TMP}/d/R')
    before = {os.path.join(dp, f): open(os.path.join(dp, f)).read() for dp, _, fs in os.walk(R) for f in fs}
    pruned = build(R, f'{TMP}/d/B')
    built = {k: (v['identity'], v['members']) for k, v in SR.read_state(f'{TMP}/d/B')['sources'].items()}
    st = SR.read_state(R, derive=True)
    der = {k: (v['identity'], v['members']) for k, v in st['sources'].items()}
    check('derived_views: the views stage\'s own code writing a copy serves exactly the derived sources, identities '
          'and members (the main catalogs from the union by Stokes and singles tier, the I multiples view from the '
          'fork catalogs by the fork raw queues - of two files of one name the later path wins - and the V multiples '
          'view, without a raw queue, as the run holds it)', built == der
          and sorted(k for k in der if k[0] == 'I_multi') == [('I_multi', '23MHz', 'J6'), ('I_multi', 'Full', 'J8')]
          and ('V_multi', '23MHz', 'J9') in der
          and ('V', '23MHz', 'J3') not in der and ('V', '23MHz', 'J11') not in der   # J11: a union row of Stokes I only
          and ('V', 'Full', 'J77') not in der and der[('V', '23MHz', 'J1')] == ('J1', frozenset({'VD_1', 'VD_2'})),
          (sorted(set(built) ^ set(der)), [k for k in set(built) & set(der) if built[k] != der[k]]))
    after = {os.path.join(dp, f): open(os.path.join(dp, f)).read() for dp, _, fs in os.walk(R) for f in fs}
    check('the derivation writes nothing (the read-only mode)', before == after, sorted(set(before) ^ set(after)))
    check('the snapshot\'s views prune the band file the view no longer writes (and only it)',
          pruned == {'V': ['Full_sources_survivors.csv'], 'I': [], 'I_multi': []}, pruned)
    build(R, f'{TMP}/d/B2', prune=False)
    check('without the prune (in place, as production) the vanished band would still be served',
          ('V', 'Full', 'J77') in SR.read_state(f'{TMP}/d/B2')['sources'])
    q = st['queues']
    check('derived queues: queue_p3s3_<S>.txt every id of the tier queues, queue_p3s3_I_multi.txt the fork raw '
          'queues\'; no V multiples queue derived (no raw queue: as the run holds it)',
          q['queue_p3s3_V.txt'] == {('J1', '23MHz'): ['J1_05h_2025-01-01_23MHz', 'J1_06h_2025-01-02_23MHz'],
                                    ('J2', '23MHz'): ['J2_05h_2025-01-01_23MHz']}
          and q['queue_p3s3_I.txt'] == {('J4', '23MHz'): ['J4_05h_2025-01-01_23MHz']}
          and set(q['queue_p3s3_I_multi.txt']) == {('J6', '23MHz'), ('J10', 'Full'), ('J8', 'Full')}
          and 'queue_p3s3_V_multi.txt' not in q, q)
    check('the derived multiples queue equals the one the views code writes',
          SR.read_state(f'{TMP}/d/B')['queues']['queue_p3s3_I_multi.txt'] == q['queue_p3s3_I_multi.txt'])
    # the served version serves J3 and J7 (its views built when a tier and the raw queue held them); the work directory
    # holds those stale views: read as it is, nothing is lost; derived, J3 and J7 are
    S = served_run(f'{TMP}/d/S', rows=[],
                   sources=[('source_catalogs_V', '23MHz', x, x, [], 'r') for x in ('J1', 'J2', 'J3')]
                   + [('views/source_catalogs_I_multi', '23MHz', x, x, [], 'r') for x in ('J6', 'J7')],
                   queues={'queue_p3s3_V.txt': ['J1_05h_2025-01-01_23MHz', 'J3_05h_2025-01-01_23MHz']})
    write(f'{R}/judgements/queue_p3s3_V.txt', 'J1_05h_2025-01-01_23MHz\nJ3_05h_2025-01-01_23MHz\n')   # stale
    plain = SR.compare(SR.read_state(S), SR.read_state(R))
    dry = SR.compare(SR.read_state(S), SR.read_state(R, derive=True))
    check('the dry form counts what the seal will: the work directory\'s stale views and queue lose nothing, the '
          'derived ones lose J3 (no longer in a singles tier nor its queues) and J7 (in no fork raw queue)',
          not plain['sources']
          and not plain['queues'] and sorted(x['key'] for x in dry['sources']) == ['I_multi/23MHz:J7', 'V/23MHz:J3']
          and [(x['queue'], x['key']) for x in dry['queues']] == [('queue_p3s3_V.txt', 'V/23MHz:J3')],
          (plain, dry['sources'], dry['queues']))
    write(f'{R}/judgements/queue_p3s3_I_fwb_raw.txt', 'J8_Full\n')
    why = None
    try:
        SR.read_state(R, derive=True)
    except Refusal as e:
        why = str(e)
    check('a fork raw queue id not <J-name>_<LST>_<date>_<band>: the views code fails on it, refused, named',
          why and "the views stage's code fails on" in why and 'ValueError' in why, why)
    write(f'{R}/judgements/queue_p3s3_I_fwb_raw.txt', 'J8_05h_2025-01-01_Full\n')
    write(f'{R}/judgements/queue_p3s3_I_sb.txt', 'J4_Red\n')
    why = None
    try:
        SR.read_state(R, derive=True)
    except Refusal as e:
        why = str(e)
    check('a tier queue id not <J-name>_<LST>_<date>_<band>: the derived queue refused, named',
          why and "the derived queue_p3s3_I.txt names 'J4_Red'" in why, why)
    os.remove(f'{R}/judgements/queue_p3s3_I_sb.txt')
    write(f'{R}/source_catalogs/Red_sources_survivors.csv', 'source_id,band\nJ5,Red\n')
    why = None
    try:
        SR.read_state(R, derive=True)
    except Refusal as e:
        why = str(e)
    check('a union file without a stokes column: refused (G2, as the views stage)', why and 'G2 deep union' in why, why)


def test_views_round3():
    """R3-3: the read-only views create no directory. R3-4: a view directory whose real path lies outside the snapshot
    run (a link into the served version) is neither written nor pruned - refused, the other side untouched; a link
    inside the run is the run's own. R3-7: of two fork files of one name the later decides, an empty one too - the
    earlier file's rows are not served (derived and written alike)."""
    from exopipe.phase3.lib.serve import queues, views
    R = derive_run(f'{TMP}/r3/R')
    for sub in ('source_catalogs_V', 'source_catalogs_I', 'views'):
        shutil.rmtree(f'{R}/{sub}', ignore_errors=True)
    dirs = lambda: sorted(os.path.relpath(dp, R) for dp, _, _ in os.walk(R))
    before = dirs()
    SR.read_state(R, derive=True)
    _q, keep, _s = queues.deep_multi_queue(R, 'I', write=False)
    views.deep_stokes_view(R, 'V', write=False, prune=True)
    views.deep_multi_view(R, 'I', keep, write=False, prune=True)
    check('R3-3: the read-only views (write=False) create no directory, the prune asked or not', dirs() == before
          and not os.path.exists(f'{R}/source_catalogs_V') and not os.path.exists(f'{R}/views'),
          sorted(set(dirs()) ^ set(before)))
    # R3-4: the snapshot B's view directories are links to the served side O
    O = f'{TMP}/r3/O'
    write(f'{O}/multi/Old_sources_survivors.csv', 'source_id\nJold\n')
    write(f'{O}/stokes/Old_sources_survivors.csv', 'source_id\nJold\n')
    snap = lambda: {os.path.join(dp, f): open(os.path.join(dp, f)).read() for dp, _, fs in os.walk(O) for f in fs}
    o0 = snap()
    B = f'{TMP}/r3/B'
    shutil.copytree(R, B)
    os.makedirs(f'{B}/views')
    os.symlink(f'{O}/multi', f'{B}/views/source_catalogs_I_multi')
    os.symlink(f'{O}/stokes', f'{B}/source_catalogs_V')
    _q, keep, _s = queues.deep_multi_queue(B, 'I', write=False)
    out = {}
    for name, fn in (('multi', lambda: views.deep_multi_view(B, 'I', keep, prune=True)),
                     ('stokes', lambda: views.deep_stokes_view(B, 'V', prune=True)),
                     ('prune', lambda: views._prune(f'{B}/views/source_catalogs_I_multi', set(), ('*',), B))):
        try:
            fn()
            out[name] = None
        except Refusal as e:
            out[name] = str(e)
    check('R3-4: a snapshot view directory linked outside the run: the multiples view, the Stokes view and the prune '
          'each refuse, nothing written or removed on the other side', all(
              out[k] and 'lies outside the run' in out[k] and 'REFUSED' in out[k] for k in out) and snap() == o0,
          (out, sorted(snap())))
    I = f'{TMP}/r3/I'
    shutil.copytree(R, I)
    os.makedirs(f'{I}/elsewhere_in_run/multi')
    os.makedirs(f'{I}/views')
    os.symlink(f'{I}/elsewhere_in_run/multi', f'{I}/views/source_catalogs_I_multi')
    write(f'{I}/elsewhere_in_run/multi/Gone_sources_survivors.csv', 'source_id\nJgone\n')
    v = views.deep_multi_view(I, 'I', keep, prune=True)
    check('R3-4: a view directory linked inside the run is its own: written and pruned',
          v['pruned'] == ['Gone_sources_survivors.csv']
          and os.path.exists(f'{I}/elsewhere_in_run/multi/23MHz_sources_survivors.csv'), v)
    # R3-7: I_fsb/Red holds J20 (queued), the later I_fwb/Red only J21 (not queued): the later, empty, decides
    E = f'{TMP}/r3/E'
    shutil.copytree(R, E)
    write(f'{E}/source_catalogs_I_fsb/Red_sources_survivors.csv', 'source_id,band,identity_id,best_cand_id,best_date,'
          'review_dir\nJ20,Red,J20,,,y\n')
    write(f'{E}/source_catalogs_I_fsb/Red_source_members.csv', 'source_id,band,cand_id\nJ20,Red,ID_20\n')
    write(f'{E}/source_catalogs_I_fwb/Red_sources_survivors.csv', 'source_id,band,identity_id,best_cand_id,best_date,'
          'review_dir\nJ21,Red,J21,,,y\n')
    write(f'{E}/judgements/queue_p3s3_I_fsb_raw.txt', 'J6_05h_2025-01-01_23MHz\nJ20_05h_2025-01-01_Red\n')
    der = SR.read_state(E, derive=True)['sources']
    pruned = build(E, f'{TMP}/r3/EB')
    built = SR.read_state(f'{TMP}/r3/EB')['sources']
    check('R3-7: an empty later fork file of a name overrides the earlier one: no Red source in the I multiples view, '
          'derived or written (the written file removed)', not [k for k in der if k[:2] == ('I_multi', 'Red')]
          and not [k for k in built if k[:2] == ('I_multi', 'Red')]
          and not os.path.exists(f'{TMP}/r3/EB/views/source_catalogs_I_multi/Red_sources_survivors.csv')
          and ('I_multi', '23MHz', 'J6') in der, (sorted(k for k in der if k[0] == 'I_multi'), pruned))
    build(E, f'{TMP}/r3/EP', prune=False)              # in place (no prune): the view itself removes the earlier file
    check('R3-7: ... without the prune too (the view removes the file the earlier fork file wrote)',
          not os.path.exists(f'{TMP}/r3/EP/views/source_catalogs_I_multi/Red_sources_survivors.csv')
          and not [k for k in SR.read_state(f'{TMP}/r3/EP')['sources'] if k[:2] == ('I_multi', 'Red')])
    # N3 (round 4): a view file that is a link (to the served side) is never copied through - the deep Stokes view (in a
    # snapshot and in place), the multiples view and the sub-LST Stokes view refuse; the file the link names untouched
    L = f'{TMP}/r3/L'
    shutil.copytree(R, L)
    write(f'{L}/source_catalogs/23MHz_pages_index_V.csv', 'source_id,band,review_dir\n')
    write(f'{L}/source_catalogs/23MHz_pages_index_I_fsb.csv', 'source_id,band,review_dir\n')
    M = f'{TMP}/r3/M'                                  # a sub-LST run: one tier's members file, nothing else
    M2 = f'{TMP}/r3/M2'                                # a sub-LST run: its union's page index, nothing else
    write(f'{M2}/source_catalogs/23MHz_pages_index_V.csv', 'source_id,band,review_dir\n')
    write(f'{M}/source_catalogs_V_{views._S().SUBLST_TIERS[0]}/23MHz_source_members.csv', 'source_id,band,cand_id\n')
    for name in ('V.csv', 'I.csv', 'members.csv', 'V2.csv'):
        write(f'{O}/idx/{name}', 'served\n')
    for target, at in (('V.csv', f'{L}/source_catalogs_V/23MHz_pages_index_V.csv'),
                       ('I.csv', f'{L}/views/source_catalogs_I_multi/23MHz_pages_index_I_fsb.csv'),
                       ('members.csv', f'{M}/source_catalogs_V/23MHz_source_members.csv'),
                       ('V2.csv', f'{M2}/source_catalogs_V/23MHz_pages_index_V.csv')):
        os.makedirs(os.path.dirname(at), exist_ok=True)
        os.symlink(f'{O}/idx/{target}', at)
    o1 = snap()
    _q, keep_l, _s = queues.deep_multi_queue(L, 'I', write=False)
    out = {}
    for name, fn in (('stokes', lambda: views.deep_stokes_view(L, 'V', prune=True)),
                     ('stokes in place', lambda: views.deep_stokes_view(L, 'V')),
                     ('multi', lambda: views.deep_multi_view(L, 'I', keep_l, prune=True)),
                     ('sub-LST', lambda: views.sublst_stokes_view(M, 'V')),
                     ('sub-LST index', lambda: views.sublst_stokes_view(M2, 'V'))):
        try:
            fn()
            out[name] = None
        except Refusal as e:
            out[name] = str(e)
    check('N3: a view file that is a link: each view refuses before the copy, naming it; the file it names untouched',
          all(v and v.startswith(('view file ' + L + '/', 'view file ' + M + '/', 'view file ' + M2 + '/'))
              and 'is a link (to ' in v and 'nothing copied, REFUSED' in v for v in out.values()) and len(out) == 5
          and 'source_members.csv' in out['sub-LST'] and 'pages_index_V.csv' in out['sub-LST index'] and snap() == o1,
          (out, snap()))


def test_dry_form():
    """deep.removals_describe, the gate's dry form: the work directory (views derived) against the served version."""
    import types
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.serve import deep, versions
    S = served_run(f'{TMP}/x/S', rows=[],
                   sources=[('source_catalogs_V', '23MHz', x, x, [], 'r') for x in ('J1', 'J2')],
                   queues={'queue_p3s3_V.txt': ['J1_05h_2025-01-01_23MHz']})
    W = derive_run(f'{TMP}/x/W')                 # stale source_catalogs_V: J1 J2 J3; derived: J1 J2
    old = versions.served, versions.work_path, CFG.catalog_conform.APPROVED_SERVED_REMOVALS, \
        CFG.catalog_conform.APPROVALS_REASON_CHECKED
    CFG.catalog_conform.APPROVALS_REASON_CHECKED = {**old[3], **CHECKED}
    versions.served, versions.work_path = (lambda U: types.SimpleNamespace(run=S, vid='v-test')), (lambda U: W)
    CFG.catalog_conform.APPROVED_SERVED_REMOVALS = ()
    try:
        passed = deep.removals_describe('U', LABEL)
        label_refusals, SR.label_refusals = SR.label_refusals, lambda *a: ['  a label that finds no page row']
        labeled = deep.removals_describe('U', LABEL)
        SR.label_refusals = label_refusals
        CFG.catalog_conform.APPROVED_SERVED_REMOVALS = (A('V/23MHz:J9'),)       # J9 is served by no catalog
        stale = deep.removals_describe('U', LABEL)
        CFG.catalog_conform.APPROVED_SERVED_REMOVALS = ()
        tq = {t: open(f'{W}/judgements/queue_p3s3_V_{t}.txt').read() for t in ('wb', 'sb')}
        for t in ('wb', 'sb'):                                                         # J1 left the derived queue
            write(f'{W}/judgements/queue_p3s3_V_{t}.txt', 'J2_05h_2025-01-01_23MHz\n')
        unqueued = deep.removals_describe('U', LABEL)
        for t, text in tq.items():
            write(f'{W}/judgements/queue_p3s3_V_{t}.txt', text)
        write(f'{W}/source_catalogs_V_sb/23MHz_sources_survivors.csv', 'source_id,band\nJ11,23MHz\n')  # J2 left
        refused = deep.removals_describe('U', LABEL)
        CFG.catalog_conform.APPROVED_SERVED_REMOVALS = (A('V/23MHz:J2', 'P3SY'),)    # the loss, keyed to another run
        keyed = deep.removals_describe('U', LABEL)
        CFG.catalog_conform.APPROVED_SERVED_REMOVALS = ()
        versions.work_path = lambda U: f'{TMP}/x/none'
        none = deep.removals_describe('U', LABEL)
        versions.work_path = lambda U: W
        S0 = served_run(f'{TMP}/x/S0')
        os.remove(f'{S0}/master_catalog.csv')
        versions.served = lambda U: types.SimpleNamespace(run=S0, vid='v-test')
        nomaster = deep.removals_describe('U', LABEL)
        versions.served = lambda U: None
        broken, first = deep.removals_describe(S, LABEL), deep.removals_describe(f'{TMP}/x/no_U', LABEL)
    finally:
        versions.served, versions.work_path, CFG.catalog_conform.APPROVED_SERVED_REMOVALS, \
            CFG.catalog_conform.APPROVALS_REASON_CHECKED = old
    check('the dry form: nothing unapproved, a real-type label without a page row beside a row that loses detections - WOULD REFUSE',
          f'WOULD REFUSE THE SWITCH - a {SR.LABELED}' in labeled[0] and 'the switch would pass' not in labeled[0]
          and labeled[1] == '    a label that finds no page row', labeled[:3])
    check('the dry form refuses as the gate: U exists but serves no version; a served version without '
          'master_catalog.csv (never "would pass"); U absent: not compared (a first publish)',
          'the switch would pass' not in ' '.join(broken + nomaster) and
          broken[0].startswith(f'  served removals: WOULD REFUSE THE SWITCH - served_removals_approved: {S} exists but '
                               'serves no version')
          and nomaster[0].startswith('  served removals: WOULD REFUSE THE SWITCH - ') and 'holds no master_catalog.csv'
          in nomaster[0] and first == [f'  served removals: not compared ({TMP}/x/no_U does not exist: a first '
                                       'publish)'], (broken, nomaster, first))
    check('the dry form: the derived views lose nothing - the switch would pass', 'the switch would pass' in passed[0]
          and 'as the views stage would rebuild them' in passed[0] and 'WOULD REFUSE' not in passed[0], passed)
    check('the dry form: a source the derived views lose - WOULD REFUSE THE SWITCH (never "would pass"), named with '
          'its served panel', refused[0].startswith('  served removals of the work directory ')
          and 'WOULD REFUSE THE SWITCH - 0 rows and 1 sources and 0 queue entries without an approved entry'
          in refused[0]
          and 'the switch would pass' not in refused[0]
          and any(x.startswith('    source V/23MHz:J2 (identity J2) NOT APPROVED: served panel ') for x in refused),
          refused)
    check('N1: the dry form names the approval keyed to another run that matches the loss',
          'WOULD REFUSE THE SWITCH - 0 rows and 1 sources' in keyed[0]
          and any(x.startswith('    source V/23MHz:J2 (identity J2) NOT APPROVED - an approval keyed to Run_P3SY '
                               f'({RULING}) matches this loss: served panel ') for x in keyed), keyed)
    check('the dry form: a source the derived queue no longer names - WOULD REFUSE THE SWITCH, the queue named',
          'WOULD REFUSE THE SWITCH - 0 rows and 0 sources and 1 queue entries' in unqueued[0]
          and 'the switch would pass' not in unqueued[0]
          and any(x.startswith('    queue queue_p3s3_V.txt: source V/23MHz:J1 (served pages J1_05h_2025-01-01_23MHz) '
                               'NOT APPROVED: served panel ') for x in unqueued), unqueued)
    check('the dry form: a stale approval - WOULD REFUSE THE SWITCH, named', '1 stale or mistyped approvals' in stale[0]
          and 'the switch would pass' not in stale[0]
          and f'    approval V/23MHz:J9 ({RULING}) STALE OR MISTYPED: neither a served cand_id of master_catalog.csv / '
          'selected_all.csv or of a served source nor a served source key - it names nothing the served version serves, '
          f'or a detection {SR.REMOVED_FILE} of it names, removed before' in stale, stale)
    check('the dry form without a work directory: not compared, said', none == [f'  served removals: not compared (no '
                                                                             f'work directory {TMP}/x/none)'], none)


def test_views_stage_prunes_in_a_snapshot():
    """deep.views_stage asks the views to prune the band files they no longer write in a snapshot version (marker
    False, the publish) and never in place (marker True: a parity mirror, as production's heredocs leave them)."""
    import types
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core.record import Run
    from exopipe.phase3.lib.serve import common, deep, flow, queues, register, scripts, views
    U = f'{TMP}/vs/U'
    os.makedirs(U)
    got = []

    def view(*a, **k):
        got.append((a[1], 'multi' if len(a) > 2 else 'single', k.get('prune')))
        return {'rows': 0, 'dir': U, 'review_dir_changed': [], 'pruned': []}
    stubs = [(flow, 'excl_note', lambda u, tier=None: None), (views, 'deep_merge_current', lambda U: (True, 'current')),
             (register, 'set_hold', lambda U, text: ('hold', True)), (views, 'deep_stokes_view', view),
             (views, 'deep_multi_view', view), (common, 'has_j_line', lambda p: True),
             (scripts, 'run', lambda *a, **k: types.SimpleNamespace(ok=True, tail=[], reason=None)),
             (queues, 'deep_multi_queue', lambda U, ST: (f'{U}/q.txt', set(), []))]
    old = [(o, k, getattr(o, k)) for o, k, _ in stubs]
    for o, k, v in stubs:
        setattr(o, k, v)
    plan = types.SimpleNamespace(U=U, U_src=U, parity=False, label='T', log_path=f'{U}/log', run_name='Run_T', retired=[],
                                 pages=[types.SimpleNamespace(kind='single', stokes='V', key='V'),
                                        types.SimpleNamespace(kind='multi', stokes='I', key='I_multi')])
    try:
        for marker in (False, True):
            deep.views_stage(Run('serve', ['test'], f'{TMP}/vs/rec', CFG, config_sections=None), plan,
                             {'refused': {}}, marker=marker)
    finally:
        for o, k, v in old:
            setattr(o, k, v)
    check('the views stage: a snapshot prunes (each view), in place never', got == [
        ('V', 'single', True), ('I', 'multi', True), ('V', 'single', False), ('I', 'multi', False)], got)


def test_views_stage_without_a_fork():
    """MULTIPLES_RULE 'production' without a fork raw queue: each multiples page is refused (G3) as before; a parity mirror
    (production's products, in place) likewise, under the one rule too. What a publish does under the one rule:
    tests/test_retired_multiples.py."""
    import types
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core.record import Run
    from exopipe.phase3.lib.serve import deep, flow, mirror, register, scripts, views
    U = f'{TMP}/or/snapshot/Run_T'
    for ST in ('V', 'I'):                   # the served multiples chain, cloned; no fork raw queue, no fork set
        write(f'{U}/views/source_catalogs_{ST}_multi/23MHz_sources_survivors.csv',
              'source_id,band,review_dir\nJ9,23MHz,x\n')
        write(f'{U}/judgements/queue_p3s3_{ST}_multi.txt', f'# queue_name: {ST}_multi\nJ9_05h_2025-01-01_23MHz\n')
    stubs = [(flow, 'excl_note', lambda u, tier=None: None),
             (views, 'deep_merge_current', lambda U: (True, 'current')),
             (register, 'set_hold', lambda U, text: ('hold', True)),
             (mirror, 'build', lambda src, dst: {'copied': [], 'linked': 0}),
             (scripts, 'run', lambda *a, **k: types.SimpleNamespace(ok=True, tail=[], reason=None))]
    old = [(o, k, getattr(o, k)) for o, k, _ in stubs] + [(CFG.catalog_grouping, 'MULTIPLES_RULE',
                                                           CFG.catalog_grouping.MULTIPLES_RULE)]
    for o, k, v in stubs:
        setattr(o, k, v)
    pages = [types.SimpleNamespace(kind='multi', stokes=S, key=f'{S}_multi', family='review') for S in ('V', 'I')]
    res = {}
    try:
        for rule, parity in (('one-rule', True), ('production', False)):
            CFG.catalog_grouping.MULTIPLES_RULE = rule
            state = {'refused': {}}
            p = types.SimpleNamespace(U=U, U_src=U, parity=parity, label='T', log_path=f'{TMP}/or/log', run_name='Run_T',
                                      pages=pages, retired=[])
            u = deep.views_stage(Run('serve', ['test'], f'{TMP}/or/rec_{rule}_{parity}', CFG, config_sections=None),
                                 p, state, marker=parity)
            res[(rule, parity)] = (u.status, u.reason or '', dict(state['refused']),
                                   os.path.isdir(f'{U}/views/source_catalogs_V_multi'))
    finally:
        for o, k, v in old:
            setattr(o, k, v)
    for key, what in ((('one-rule', True), 'a parity mirror under the one rule'),
                      (('production', False), 'MULTIPLES_RULE production')):
        st, why, refused, there = res[key]
        check(f'R3-2: {what}: without a fork raw queue each multiples page is refused (G3) as before, its view kept',
              st != 'refused' and set(refused) == {'V_multi', 'I_multi'} and there
              and all('G3 deep multiples need the fork' in v for v in refused.values()), res[key])


RULING_EL = 'R-TEST-ELEVATION-20261219'     # a reason-checked ruling of the tests: {RULING_EL: 'elevation'}


def test_dry_form_reason_checked():
    """The dry form checks each approval's recorded cause as the gate does, against the work directory's own judge-again
    report: a loss approved under another cause is never 'would pass'."""
    import types
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.serve import deep, versions
    c = CFG.catalog_conform
    S = served_run(f'{TMP}/xr/S', rows=['VD_7', 'VD_8'],
                   sources=[('source_catalogs_V', '23MHz', x, x, [], 'r') for x in ('J1', 'J2')])
    W = derive_run(f'{TMP}/xr/W')                # the derived views lose no source; the catalog loses the row VD_7
    for name in SR.ROW_FILES:
        write(f'{W}/{name}', 'cand_id\nVD_8\n')
    old = versions.served, versions.work_path, c.APPROVED_SERVED_REMOVALS, c.APPROVALS_REASON_CHECKED
    versions.served, versions.work_path = (lambda U: types.SimpleNamespace(run=S, vid='v-test')), (lambda U: W)
    c.APPROVALS_REASON_CHECKED = {**old[3], RULING_EL: 'elevation', RULING_PE: SR.PER_ENTRY}
    try:
        got = {}
        for ruling, ent in (('one rule', ('P3SX', 'VD_7', RULING_EL)), ('per entry', ('P3SX', 'VD_7', RULING_PE, 'table'))):
            c.APPROVED_SERVED_REMOVALS = (ent,)
            for rule in ('elevation', 'table'):
                judged_again(W, [('VD_7', rule)])
                got[(ruling, rule)] = deep.removals_describe('U', LABEL)
        os.remove(f'{W}/{SR.REASON_REPORT}')
        got['no report'] = deep.removals_describe('U', LABEL)
    finally:
        versions.served, versions.work_path, c.APPROVED_SERVED_REMOVALS, c.APPROVALS_REASON_CHECKED = old
    for k in (('one rule', 'elevation'), ('per entry', 'table')):
        check(f'the dry form: a row removed by the cause its approval records ({k[0]}): the switch would pass',
              'the switch would pass' in got[k][0] and 'WOULD REFUSE' not in ' '.join(got[k]), got[k])
    for k, ruling, cause in ((('one rule', 'table'), RULING_EL, 'elevation'), (('per entry', 'elevation'), RULING_PE, 'table')):
        check(f'the dry form: a row removed by another rule than its approval records ({k[0]}): WOULD REFUSE THE SWITCH, '
              'the approval and the rule named', 'the switch would pass' not in ' '.join(got[k])
              and 'WOULD REFUSE THE SWITCH - 1 approvals under a reason-checked ruling' in got[k][0]
              and any(f'approval VD_7 ({ruling}) REASON NOT {cause!r}: the row\'s removal is {k[1]}' in x for x in got[k]),
              got[k])
    check('the dry form: no judge-again report in the work directory: WOULD REFUSE THE SWITCH, the report named',
          'WOULD REFUSE THE SWITCH' in got['no report'][0] and f'{SR.REASON_REPORT} absent' in got['no report'][0],
          got['no report'])


def judged_again(W, rows):
    """W's judge-again report (served_removals.REASON_REPORT): one line per (cand_id, rule) of ``rows``."""
    from exopipe.phase3.lib.catalog import conform_check as CC
    write(f'{W}/{SR.REASON_REPORT}', ','.join(CC.JUDGE_AGAIN_COLS) + '\n' + ''.join(
        ','.join({'level': 'row', 'rule': rule, 'cand_id': c}.get(k, '') for k in CC.JUDGE_AGAIN_COLS) + '\n'
        for c, rule in rows))


def test_reason_checked():
    """An approval under a reason-checked ruling (catalog_conform.APPROVALS_REASON_CHECKED; the exact-elevation design
    2026-12-19, section 7) approves a loss only when its rule made it, read from the new version's judge-again report:
    a row by its first rule in production's order; a source by every served member it lost, none left in the catalog; a
    queue entry only with its source lost. A table removal never passes under the elevation ruling; the same losses under
    a ruling that is not reason-checked pass as before."""
    S = served_run(f'{TMP}/rc/S')
    E = {RULING_EL: 'elevation', **CHECKED}

    def el(k):
        return ('P3SX', k, RULING_EL)

    def run(name, judged, **kw):
        W = served_run(f'{TMP}/rc/{name}', **kw)
        if judged is not None:
            judged_again(W, judged)
        return W

    def g(W, ent):
        gt = SR.gate(S, S, ent, LABEL, checked=E)
        try:
            return gt(W)[1], None
        except Refusal as e:
            return None, str(e)
    no7 = dict(rows=[c for c in ROWS if c != 'VD_7'])
    ok, why = g(run('w1', [('VD_7', 'elevation')], **no7), [el('VD_7')])
    check('a row the elevation floor removed, approved under the elevation ruling: passed', ok and why is None, why)
    ok, why = g(run('w2', [('VD_7', 'table')], **no7), [el('VD_7')])
    check('a row the TABLE removed, approved under the elevation ruling: REFUSED, naming its rule', ok is None
          and "approval VD_7 (R-TEST-ELEVATION-20261219) REASON NOT 'elevation': the row's removal is table" in why
          and 'not sealed, not switched' in why, why)
    ok, why = g(run('w3', [('VD_7', 'table'), ('VD_7', 'elevation')], **no7), [el('VD_7')])
    check('a row both rules judged: its first rule in production\'s order (elevation before table) - passed',
          ok and why is None, why)
    ok, why = g(run('w4', [('VD_7', 'duplicate'), ('VD_7', 'elevation')], **no7), [el('VD_7')])
    check('a row a rule before the floor removed (duplicate): REFUSED under the elevation ruling', ok is None
          and "the row's removal is duplicate" in why, why)
    ok, why = g(run('w5', None, **no7), [el('VD_7')])
    check('no judge-again report in the version: REFUSED (the approval approves nothing unchecked)', ok is None
          and f'{SR.REASON_REPORT} absent' in why, why)
    ok, why = g(run('w6', [('VD_8', 'elevation')], **no7), [el('VD_7')])
    check('a row the report does not name: REFUSED', ok is None and 'not in the judge-again report' in why, why)
    ok, why = g(run('w7', [('VD_7', 'altitude')], **no7), [el('VD_7')])
    check('a report naming a rule outside production\'s order: REFUSED', ok is None and "rule 'altitude' is not one of"
          in why, why)
    ok, why = g(run('w8', [('VD_7', 'table')], **no7), [A('VD_7')])
    check('the same table removal under a ruling that is not reason-checked: passed, as before', ok and why is None, why)
    # a source: J0001+0001 (VD_1, VD_2)
    gone = dict(rows=[c for c in ROWS if c not in ('VD_1', 'VD_2')], sources=[x for x in SOURCES if x[2] != 'J0001+0001'])
    src = 'V/23MHz:J0001+0001'
    ok, why = g(run('s1', [('VD_1', 'elevation'), ('VD_2', 'elevation')], **gone), [el(src), el('VD_1'), el('VD_2')])
    check('a source whose every served member the floor removed, approved with its rows: passed', ok and why is None, why)
    ok, why = g(run('s2', [('VD_1', 'elevation'), ('VD_2', 'table')], **gone), [el(src), el('VD_1'), A('VD_2')])
    check('a source one of whose members the table removed: REFUSED for the source, naming the member', ok is None
          and f"approval {src} (R-TEST-ELEVATION-20261219) REASON NOT 'elevation': members removed by another rule: VD_2 "
          'table' in why, why)
    part = dict(rows=[c for c in ROWS if c != 'VD_1'], sources=[x for x in SOURCES if x[2] != 'J0001+0001'])
    ok, why = g(run('s3', [('VD_1', 'elevation')], **part), [el(src), el('VD_1')])
    check('a source lost with a member still in the catalog: REFUSED (not the floor\'s loss)', ok is None
          and 'members still in the catalog: VD_2' in why, why)
    ok, why = g(run('s4', [], sources=[x for x in SOURCES if x[2] != 'J0001+0001']), [el(src)])
    check('a source lost with no member lost: REFUSED', ok is None and 'no served member lost' in why
          and 'members still in the catalog: VD_1, VD_2' in why, why)
    q = {'queue_p3s3_V.txt': ['J0001+0001_05h_2025-01-01_23MHz']}
    S_q = served_run(f'{TMP}/rc/Sq', queues=q)
    gt = SR.gate(S_q, S_q, [el(src)], LABEL, checked=E)
    try:
        gt(run('q2', [], queues={'queue_p3s3_V.txt': []}))
        why = None
    except Refusal as e:
        why = str(e)
    check('a queue entry lost while its source stays served, approved under the elevation ruling: REFUSED', why
          and "queue queue_p3s3_V.txt lost the source, which the new version still serves" in why, why)


RULING_PE = 'R-TEST-PER-ENTRY-20261222'      # a ruling of the tests whose entries each record their own cause


def test_per_entry_causes():
    """A ruling whose entries each record the cause Gregg was shown (APPROVALS_REASON_CHECKED value PER_ENTRY, a fourth
    column; R-GREGG-20261222-ELEVEN-ANSWERS-...: the 176 sources the table rule stops serving): each entry approves only
    its own cause, row by row; an unlisted loss, another rule's removal and a stale key refuse; an entry without a cause, a
    cause that is no rule, and a cause under a ruling that does not check it refuse every switch."""
    import hashlib
    S = served_run(f'{TMP}/pe/S')
    E = {RULING_EL: 'elevation', RULING_PE: SR.PER_ENTRY, **CHECKED}

    def pe(k, cause='table'):
        return ('P3SX', k, RULING_PE, cause)

    def run(name, judged, **kw):
        W = served_run(f'{TMP}/pe/{name}', **kw)
        judged_again(W, judged)
        return W

    def g(W, ent):
        try:
            return SR.gate(S, S, ent, LABEL, checked=E)(W)[1], None
        except Refusal as e:
            return None, str(e)
    gone = dict(rows=[c for c in ROWS if c not in ('VD_1', 'VD_2')], sources=[x for x in SOURCES if x[2] != 'J0001+0001'])
    src = 'V/23MHz:J0001+0001'
    W = run('table', [('VD_1', 'table'), ('VD_2', 'table')], **gone)
    ok, why = g(W, [pe(src), pe('VD_1'), pe('VD_2')])
    check('per entry: a source and its rows removed by the cause each entry records: passed', ok and why is None
          and '2 rows, 1 sources' in ok, why or ok)
    ok, why = g(W, [pe(src), pe('VD_1')])
    check('per entry: a lost row without an entry: REFUSED, naming it alone', ok is None and 'NOT approved: 1 rows, 0 sources'
          in why and 'row VD_2 (master_catalog.csv and selected_all.csv) NOT APPROVED' in why, why)
    ok, why = g(W, [pe('VD_1'), pe('VD_2')])
    check('per entry: a lost source without an entry, its rows approved: REFUSED, naming it', ok is None
          and 'NOT approved: 0 rows, 1 sources' in why and f'source {src} (identity' in why and 'NOT APPROVED' in why, why)
    W2 = run('noise', [('VD_1', 'table'), ('VD_2', 'noise')], **gone)
    ok, why = g(W2, [pe(src), pe('VD_1'), pe('VD_2', 'noise')])
    check('per entry: a listed source one of whose members another rule removed: REFUSED for the source, naming the member; '
          'the row under its own recorded cause is not named', ok is None and why.count('REASON NOT') == 1
          and f"approval {src} ({RULING_PE}) REASON NOT 'table': members removed by another rule: VD_2 noise" in why, why)
    ok, why = g(W2, [pe(src), pe('VD_1'), pe('VD_2')])
    check('per entry: a listed row another rule removed: REFUSED, naming its rule', ok is None
          and f"approval VD_2 ({RULING_PE}) REASON NOT 'table': the row's removal is noise" in why, why)
    ok, why = g(run('elev', [('VD_1', 'elevation'), ('VD_1', 'table'), ('VD_2', 'table')], **gone),
                [pe(src), pe('VD_1'), pe('VD_2')])
    check('per entry: a row the elevation floor removes before the table: REFUSED under the cause table', ok is None
          and "approval VD_1 (R-TEST-PER-ENTRY-20261222) REASON NOT 'table': the row's removal is elevation" in why, why)
    ok, why = g(W, [pe(src), pe('VD_1'), pe('VD_2'), pe('VD_99')])
    check('per entry: a key that names nothing served: REFUSED as stale', ok is None and 'approval VD_99 (' in why
          and 'STALE OR MISTYPED' in why, why)
    for what, ent, words in (
            ('no cause under a per-entry ruling', ('P3SX', 'VD_1', RULING_PE), 'records no cause'),
            ('the same, an entry of another deep run', ('P3SY', 'VD_1', RULING_PE), 'records no cause'),
            ('a cause that is no rule of the judge-again', pe('VD_1', 'tables'), "the cause 'tables' is not one of"),
            ('a cause under a ruling of one rule', ('P3SX', 'VD_1', RULING_EL, 'table'), 'its ruling does not check'),
            ('a cause under a ruling that is not reason-checked', A('VD_1') + ('table',), 'its ruling does not check'),
            # item 5 of the review of #319: only a ruling the configuration names, whatever the run and the form
            ('a ruling the configuration does not name', ('P3SX', 'VD_1', 'x'), 'does not name its ruling'),
            ('a mistyped ID of a reason-checked ruling', ('P3SX', 'VD_1', RULING_EL + '0'), 'does not name its ruling'),
            ('the same with a cause', ('P3SX', 'VD_1', RULING_PE.lower(), 'table'), 'does not name its ruling'),
            ('the same, an entry of another deep run', ('P3SY', 'VD_1', 'x'), 'does not name its ruling')):
        try:
            SR.causes([ent], LABEL, E)
            why = None
        except Refusal as e:
            why = str(e)
        check(f'per entry: {what}: refused', why and words in why and 'every switch refuses' in why, why)
        ok, why = g(W, [pe(src), pe('VD_2'), ent])
        check(f'per entry: {what}: the gate refuses', ok is None and words in why, why)
    check('causes(): the ruling\'s rule, the entry\'s own cause, nothing for an unchecked ruling or another run',
          SR.causes([('P3SX', 'VD_1', RULING_EL), pe('VD_2', 'noise'), A('VD_7'), ('P3SY', 'VD_8', RULING_PE, 'table')], LABEL, E)
          == {'VD_1': 'elevation', 'VD_2': 'noise'})
    d = f'{TMP}/pe/files'
    text = f'run,key,ruling,cause\nP3SX,{src},{RULING_PE},table\nP3SX,VD_1,{RULING_PE},table\n'
    write(f'{d}/c.csv', text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    check('an approvals file with a cause column: four strings an entry', SR.file_entries([('c.csv', sha)], base=d)
          == [pe(src), pe('VD_1')])
    write(f'{d}/c.csv', text.replace('VD_1', 'VD_2'))
    for what, body, words in (('changed without its pin', None, 'changed without its pin'),
                              ('a row without its cause', text + f'P3SX,VD_2,{RULING_PE}\n', 'ruling ID, cause)'),
                              ('a row with an empty cause', text + f'P3SX,VD_2,{RULING_PE},\n', 'ruling ID, cause)'),
                              ('a cause in a file without the column', f'run,key,ruling\nP3SX,VD_1,{RULING_PE},table\n',
                               'ruling ID)')):
        pin = sha
        if body is not None:
            write(f'{d}/c.csv', body)
            pin = hashlib.sha256(body.encode()).hexdigest()
        try:
            SR.file_entries([('c.csv', pin)], base=d)
            why = None
        except Refusal as e:
            why = str(e)
        check(f'an approvals file with a cause column, {what}: refused', why and words in why, why)


def test_regrouped_off_the_pages():
    """What the one multiples rule regroups off the pages passes by no rule (review of #336): a lost source whose detections are still
    in the catalog refuses without an entry, whatever test took them off; the report gives what a ruling needs - each detection with
    its test, how many page rows disappear and how many stay, and Gregg's real-type labels of them, also one given under an older
    name of the row. With an entry for each detection and source the same version passes, but not over a real-type label."""
    n1, n2 = '2030-01-01', '2030-01-02'
    vd = lambda k, n=n1, b='23MHz', S='V': f'{S}D_05h_{n}_{b}_{k:04d}'                                  # noqa: E731
    A1, A2, B1, B2, C1, D1, D2, E1, E2 = (vd(k, n) for k, n in enumerate((n1, n2, n1, n2, n1, n1, n2, n1, n2), 1))
    F1, F2, G1, G2 = vd(11, S='I'), vd(12, n2, S='I'), vd(13, b='27MHz'), vd(14, b='27MHz', S='I')
    every = [A1, A2, B1, B2, C1, D1, D2, E1, E2, F1, F2, G1]
    P = {k: f'J000{i}+000{i}' for i, k in enumerate('ABCDEFG', 1)}
    src = lambda k, m, sub='source_catalogs_V', b='23MHz': (sub, b, P[k], P[k], list(m), f'candidates/I/{P[k]}_05h')   # noqa: E731
    served = [src('A', (A1, A2)), src('B', (B1, B2)), src('C', (C1,)), src('D', (D1, D2)), src('E', (E1, E2)),
              src('F', (F1,), 'source_catalogs_I'), src('F', (F1, F2), 'source_catalogs_I_fsb')]    # F: on both pages of Stokes I
    page = lambda *ks, i='F': {'queue_p3s3_V.txt': [f'{P[k]}_05h_{n1}_{b}' for k, b in ks],                    # noqa: E731
                               'queue_p3s3_I.txt': [f'{P[k]}_05h_{n1}_23MHz' for k in i]}
    vq = page(*((k, '23MHz') for k in 'ABCDE'))
    SNR[B2] = -5.4                      # (below 7 sigma on the MAIN page: no exemption from naming a test)
    S = served_run(f'{TMP}/rg/S', rows=every, sources=served, queues=vq)

    def new(name, keep=(), rows=every, drop_test=(), queue=None):
        """A new version: the sources ``keep`` on its pages; the builder's records name a test for every other detection:
        A1, A2, C1 the sigma-stack test, B's source below 7 sigma, D's the size test, E, F below 7; ``drop_test``: not for these."""
        W = served_run(f'{TMP}/rg/{name}', rows=rows, sources=list(keep), queues=queue or page(*((k, '23MHz') for k in 'ABCDE')))
        judged_again(W, [])                                               # (nothing left the catalog by a rule)
        for ST in 'VI':
            shown = {c for s_ in keep for c in s_[4]}
            write(f'{W}/selected_{ST}_sb.csv', 'cand_id,lst\n' + ''.join(f'{c},05h\n' for c in rows if c[0] == ST and c not in drop_test))
            write(f'{W}/selected_{ST}_wb.csv', 'cand_id,lst\n')
            stack = [c for c in (A1, A2, C1) if c[0] == ST and c in rows and c not in shown and c not in drop_test]
            d = f'{W}/source_catalogs_{ST}_sb'
            write(f'{d}/23MHz_sigma_stack_singleton_removed.csv', 'cand_id,snr,sstack,thr\n' + ''.join(f'{c},7.10,1.2,8.4\n' for c in stack))
            mem = {'B': (B1, B2), 'D': (D1, D2), 'E': (E1, E2)} if ST == 'V' else {'F': (F1, F2)}
            write(f'{d}/23MHz_source_members.csv', 'source_id,band,cand_id\n'
                  + ''.join(f'{P[k]},23MHz,{c}\n' for k, m in mem.items() for c in m if c not in shown))
            write(f'{d}/23MHz_sources_master.csv', 'source_id,band,lst_cells,best_snr,promotion\n'
                  + ''.join(f'{P[k]},23MHz,05h,{7.5 if k == "D" else 6.2},\n' for k in mem))
            write(f'{d}/23MHz_sources_removed_gate78.csv', 'source_id,band,lst_cells,best_snr,gate_7_8\n'
                  + (f'{P["D"]},23MHz,05h,7.5,size 1.9 beams\n' if ST == 'V' else ''))
        return W
    key = lambda k, cat='V': f'{cat}/23MHz:{P[k]}'                                                       # noqa: E731
    E = {RULING_PE: SR.PER_ENTRY, **CHECKED}
    pe = lambda k, cause: ('P3SX', k, RULING_PE, cause)                                                  # noqa: E731
    test = lambda *cs: [pe(c, 'singles') for c in cs]                                                    # noqa: E731
    every_one = test(A1, A2, B1, B2, C1, D1, D2, E1, E2, F1, F2) + [pe(key(k), 'detections') for k in 'ABCDE'] + [
        pe(key('F', c), 'detections') for c in ('I', 'I_fsb')]
    W = new('all')
    ok, why, _ = gate(S, W)
    check('off the pages by a test for singles, no entry: refused, every source named with its detections and their tests, the page '
          'rows counted', ok is None and why and why.count(') NOT APPROVED') == 7
          and 'page rows of these sources: Stokes I: 1 disappear, 0 stay with fewer detections, Stokes V: 5 disappear, 0 stay' in why
          and f'not approved: {key("A")} (page row {P["A"]}): {A1} sigma-stack singleton (S/N 7.10, limit 8.4' in why
          and f'not approved: {key("B")} (page row {P["B"]}): {B1} source below 7 sigma, unpromoted (best S/N 6.2)' in why
          and f'{D1} 7-8 sigma size/axis (source): size 1.9 beams (best S/N 7.5)' in why and 'BY RULE' not in why, why)
    ok, why, lines = gate(S, W, every_one, checked=E)
    check('... each detection and source with an entry: passed, none of them called not approved', ok and why is None
          and 'not approved:' not in '\n'.join(lines) and 'Stokes V: 5 disappear' in '\n'.join(lines), (why, lines))
    for what, drop in (('a detection', f'{A1}'), ('a source', key('A')), ('a detection of a Stokes I row', F2)):
        ok, why, _ = gate(S, W, [x for x in every_one if x[1] != drop], checked=E)
        check(f'... {what} off the list: refused, named', ok is None and why and drop in why, why)
    ok, why, _ = gate(S, new('untested', drop_test=(B2,)))
    W_ = new('other_side')
    write(f'{W_}/source_catalogs_V_sb/23MHz_sigma_stack_singleton_removed.csv', 'cand_id,snr,sstack,thr\n' + ''.join(
        f'{c},{snr},1.2,8.4\n' for c, snr in ((A1, 7.1), (A2, 9.1), (C1, 7.1))))
    ok_, why_, _ = gate(S, W_, test(A1, A2, B1, B2, C1, D1, D2, E1, E2, F1, F2) + [pe(key(k), 'detections') for k in 'ABCDE'] + [
        pe(key('F', c), 'detections') for c in ('I', 'I_fsb')], checked=E)
    check('a record whose S/N is above the limit of its test: the detection is not taken as one that the test removed, refused', ok_ is None
          and why_ and f"{A2} left not by 'singles': still in the catalog, sigma-stack singleton (S/N 9.1, limit 8.4" in why_
          and 'whose values do not fail that test' in why_ and A1 not in why_.split('REASON NOT', 1)[1].split('\n', 1)[0], why_)
    check('a detection for which the builder names no test: the report says so', ok is None and why
          and f'{B2} no record of a test for singles (builder outcome: unaccounted)' in why, why)
    ok, why, _ = gate(S, new('gone', rows=[c for c in every if c != D1]))
    check('a detection that left the catalog: the report says so, its row refuses too', ok is None and why
          and f'{D1} left the catalog; {D2} 7-8 sigma' in why and f'row {D1}' in why, why)
    # the real-type labels of a page row (one identity, every band)
    j = f'{S}/judgements_V/judgements.jsonl'
    line = lambda sid, c, act='classify', **kw: json.dumps(dict(action=act, scope='source', source_id=sid, judge_confidence=c, **kw)) + '\n'   # noqa: E731
    labeled = f"REASON NOT 'detections': its page row {P['A']} is labeled "
    for what, text, page_, want in (
            ('lean-real, after FP', line(P['A'], 'fp') + line(P['A'], 'lean-real'), 'V', 'lean-real (judgements_V) and'),
            ('real on the multiples page', line(P['A'], 'real'), 'V_multi', 'real (judgements_V_multi) and'),
            ('probably-real in a false-positive sample', line(P['A'], 'probably-real'), 'fpsample_V_20261022',
             'probably-real (judgements_fpsample_V_20261022) and'),
            ('lean-real, retracted since', line(P['A'], 'lean-real') + line(P['A'], 'lean-real', 'retract'), 'V', None),
            ('lean-real, FP since', line(P['A'], 'lean-real') + line(P['A'], 'fp'), 'V', None)):
        write(f'{S}/judgements_{page_}/judgements.jsonl', text)
        ok, why, _ = gate(S, W, every_one, checked=E)
        check(f'a listed row labeled {what}: ' + ('passed' if want is None else 'would disappear - refused, the label named'),
              (ok and why is None) if want is None else ok is None and why and labeled + want in why and why.count('REASON NOT') == 1, why)
        write(f'{S}/judgements_{page_}/judgements.jsonl', '')
    # the same row under an older name: the review's case, V J1316+1326 labeled lean-real as J1316+1327. A's position 0.3 deg, 1.98 arcmin
    write(f'{S}/source_catalogs_V/23MHz_sources_survivors.csv', WHERE + ''.join(
        f'r{i},{P[k]},{P[k]},candidates/I/{P[k]}_05h,23MHz,{ra},{dec},60.0,7.5,{c}\n' for i, (k, ra, dec, c) in enumerate(
            (('A', 0.30, 0.033, A1), ('B', 0.6, 0.04, B1), ('C', 0.8, 0.05, C1), ('D', 1.1, 0.07, D1), ('E', 1.3, 0.09, E1)))))
    lists = f'{S}/TRANSIENT_LIST_P3SX_20300102T0304.csv'
    write(lists, LIST + f"J0001+0002,V,{P['A']}x,23MHz,0.301,0.0335,7.5\nJ0001+0002,V,J0001+0002,23MHz,0.301,0.0335,7.5\n")
    for what, rec in (('its position in a published list', {}), ('with its position', dict(src_ra=0.301, src_dec=0.0335))):
        write(j, line('J0001+0002', 'lean-real', **rec))
        ok, why, _ = gate(S, W, every_one, checked=E)
        check(f'a listed row labeled lean-real under an older name, {what}: refused, both names given', ok is None and why
              and labeled + 'lean-real (judgements_V, stored as J0001+0002) and would disappear' in why
              and f'page row {P["A"]} (Stokes V), labeled lean-real (judgements_V, stored as J0001+0002), disappears' in why, why)
        ok, why, _ = gate(S, W, [x for x in every_one if x[1] not in (key('A'), A1, A2)] + [pe(key('A'), 'singles')], checked=E)
        check('... approved by an entry of its own: passed', ok and why is None, why)
        write(j, line('J0001+0002', 'fp', **rec))
        ok, why, _ = gate(S, W, every_one, checked=E)
        check('... labeled FP under the older name: passed', ok and why is None, why)
        write(j, line('J0001+0002', 'fp', **rec) + line(P['A'], 'real') + line('J0001+0002', 'fp', note_correction_ts='2026-12-02', **rec))
        ok, why, _ = gate(S, W, every_one, checked=E)
        check('... labeled real under its own name since, and the older FP written again with a corrected note: refused, the label named',
              ok is None and why and labeled + 'real (judgements_V) and would disappear' in why, why)
    own = [x for x in every_one if x[1] not in (key('A'), A1, A2)] + [pe(key('A'), 'singles')]
    # a real-type label of no row: every row within one beam (23 MHz: 13.1 arcmin) that loses a detection refuses, whatever approves its
    # source: A (13.02 arcmin from dec 0.25), not B (22 arcmin); none within a beam: named
    for dec, near in ((0.25, True), (0.26, False)):
        for v in ('lean-real', 'probably-real', 'real', 'fp'):
            write(j, line('J0300+4000', v, src_ra=0.3, src_dec=dec))
            for listed_ in (every_one, own):
                ok, why, lines = gate(S, W, listed_, checked=E)
                text = '\n'.join(lines)
                if v == 'fp' or not near:
                    check(f'a label {v} of no row, {(dec - 0.033) * 60:.1f} arcmin from the nearest: passed, counted, a real-type one named',
                          ok and why is None and 'finds no page row' not in text and '  labels that belong to no served page row: 1 (0 of them '
                          f'without a known position); real, probably-real or lean-real: {int(v != "fp")}' in lines
                          and (f'    Stokes V J0300+4000, {v} (judgements_V): the nearest page row is {P["A"]}, 13.62' in text) == (v != 'fp'), (why, lines))
                    continue
                check(f'a label {v} of no row, a row within one beam disappears: refused, both named, also with an entry of its own', ok is None
                      and why and 'REASON NOT' not in why and 'that a real, probably-real or lean-real label without a page row may belong to' in why
                      and f'  Stokes V label {v} (judgements_V), stored as J0300+4000, finds no page row; {P["A"]}, 13.020 arcmin away (one beam '
                      f'at 23MHz: 13.1 arcmin), loses {A1}, {A2}\n' in why and why.count('finds no page row') == 1, why)
    # a label without a position that no list has either: it may be any row's of its Stokes
    for v, page_, passes in (('real', 'V', False), ('fp', 'V', True), ('real', 'fpsample_V_1', False)):
        write(j, '')
        write(f'{S}/judgements_{page_}/judgements.jsonl', line('J0300+4000', v))
        ok, why, lines = gate(S, W, every_one, checked=E)
        check(f'a label {v} ({page_}) without a known position: ' + ('passed, counted' if passes else 'refused, named'),
              (ok and why is None and '  labels that belong to no served page row: 1 (1 of them without a known position); real, probably-real '
               'or lean-real: 0' in lines) if passes else ok is None and why and f'  Stokes V label {v} (judgements_{page_}), stored as J0300+4000, '
              'finds no page row, and no record gives its position' in why and f'    Stokes V J0300+4000, {v} (judgements_{page_}): no record gives '
              'its position' in why, (why, lines))
        write(f'{S}/judgements_{page_}/judgements.jsonl', '')
    whole = served_run(f'{TMP}/rg/whole', rows=every, sources=served, queues=page(*((k, '23MHz') for k in 'ABCDE')))
    judged_again(whole, [])
    # two rows within one beam of it: each refuses, a third one beyond it does not
    two = '\n'.join(open(f'{S}/source_catalogs_V/23MHz_sources_survivors.csv').read().splitlines()[:1] + [
        f'r{i},{P[k]},{P[k]},x,23MHz,{ra},0.03,60.0,7.5,{c}' for i, (k, ra, c) in enumerate((('A', 0.3, A1), ('B', 0.52, B1), ('C', 0.7, C1)))]) + '\n'
    keep_ = open(f'{S}/source_catalogs_V/23MHz_sources_survivors.csv').read()
    write(f'{S}/source_catalogs_V/23MHz_sources_survivors.csv', two)
    write(j, line('J0300+4000', 'real', src_ra=0.41, src_dec=0.03))
    ok, why, _ = gate(S, W, every_one, checked=E)
    check('a real-type label of no row with two rows within one beam that disappear: refused, both named, not the third', ok is None and why
          and why.count('stored as J0300+4000, finds no page row; ') == 2 and all(f'finds no page row; {P[k]}, ' in why for k in 'AB'), why)
    write(f'{S}/source_catalogs_V/23MHz_sources_survivors.csv', keep_)
    onlyI = [x for x in every_one if x[1] in (F1, F2) or x[1].startswith('I')]
    write(j, line('J0300+4000', 'real') + line('J0301+4000', 'real', src_ra=0.3, src_dec=0.25))
    ok, why, _ = gate(S, new('V_stays', keep=[x for x in served if x[0] == 'source_catalogs_V']), onlyI, checked=E)
    check('... no row of its Stokes loses a detection: passed, also one beside a row that stays whole', ok and why is None, why)
    write(f'{S}/judgements_I/judgements.jsonl', line('J0300+4000', 'real'))
    ok, why, _ = gate(S, new('V_stays2', keep=[x for x in served if x[0] == 'source_catalogs_V']), onlyI, checked=E)
    check('... a Stokes I one, and a row of the former multiples pages alone loses its detections: refused', ok is None and why
          and 'Stokes I label real (judgements_I), stored as J0300+4000, finds no page row, and no record' in why, why)
    write(f'{S}/judgements_I/judgements.jsonl', line('J0300+4000', 'real', src_ra=1.51, src_dec=0.2))
    ok, why, _ = gate(S, new('V_stays3', keep=[x for x in served if x[0] == 'source_catalogs_V']), onlyI, checked=E)
    check('... with its position, beside that row: refused, the row named', ok is None and why
          and f'stored as J0300+4000, finds no page row; {P["F"]}, ' in why and f'loses {F1}, {F2}\n' in why, why)
    write(f'{S}/judgements_I/judgements.jsonl', '')
    write(j, line(P['A'], 'probably-real'))
    S2 = served_run(f'{TMP}/rg/S2', rows=every, sources=served + [src('A', (G1,), b='27MHz')],
                    queues=page(*([(k, '23MHz') for k in 'ABCDE'] + [('A', '27MHz')])))
    write(f'{S2}/judgements_V/judgements.jsonl', line(P['A'], 'probably-real'))
    W2 = new('band', keep=[src('A', (G1,), b='27MHz')], queue=page(*([(k, '23MHz') for k in 'ABCDE'] + [('A', '27MHz')])))
    ok, why, lines = gate(S2, W2, every_one, checked=E)
    check('a listed row that loses its source of one band and stays by another: passed, named with its label', ok and why is None
          and f'  page row {P["A"]} (Stokes V), labeled probably-real (judgements_V), stays and loses {A1}, {A2}' in lines
          and 'Stokes V: 4 disappear, 1 stay with fewer detections' in lines[0], (why, lines))
    shutil.copy(f'{S}/source_catalogs_V/23MHz_sources_survivors.csv', f'{S2}/source_catalogs_V/')
    write(f'{S2}/source_catalogs_V/27MHz_sources_survivors.csv', WHERE + f'r1,{P["A"]},{P["A"]},candidates/I/{P["A"]}_05h,27MHz,0.3,0.03,60.0,7.5,{G1}\n')
    write(f'{S2}/judgements_V/judgements.jsonl', line('J0300+4000', 'lean-real', src_ra=0.3, src_dec=0.2))
    ok, why, _ = gate(S2, W2, every_one, checked=E)
    check('... with a label of no row beside it: the row stays and loses detections - refused', ok is None and why
          and f'stored as J0300+4000, finds no page row; {P["A"]}, 10.020 arcmin away (one beam at 23MHz: 13.1 arcmin), loses {A1}, {A2}\n' in why
          and f'page row {P["A"]} (Stokes V), labeled' not in why, why)
    write(f'{S2}/judgements_V/judgements.jsonl', line(P['A'], 'probably-real'))
    ok, why, _ = gate(S2, new('band_unshown', keep=[src('A', (G1,), b='27MHz')]), every_one + [A(f'V/27MHz:{P["A"]}')], checked=E)
    check('... that other band\'s source in the catalog but not in the page\'s queue: the row disappears - refused', ok is None and why
          and labeled + 'probably-real (judgements_V) and would disappear' in why, why)
    # the former multiples chain: a member below 7 sigma needs no entry (Gregg 2026-10-27), one above it does
    for snr, passes in ((6.9, True), (-6.9, True), (7.0, False)):
        SNR.update({F1: 9.0, F2: snr})
        S3 = served_run(f'{TMP}/rg/S3{snr}', rows=every, sources=served[-2:], queues=page())
        ok, why, _ = gate(S3, new(f'below{snr}'), [x for x in every_one if x[1] in (F1, key('F', 'I'), key('F', 'I_fsb'))], checked=E)
        check(f'a detection of the former multiples chain at {snr} sigma without an entry ' + ('passes' if passes else 'refuses'),
              (ok and why is None) if passes else ok is None and why and f'{F2} has no entry of its own (singles)' in why, (ok, why))
    for c in (B2, F1, F2):
        SNR.pop(c)


LIST = '# a deep transient list, as published\n# columns:\nsource_id,stokes,identity_id,band,ra_deg,dec_deg,best_snr\n'


def test_labels_on_deep_rows():
    """tenmin_page_losses.labels of a deep run: its catalogs (journals.deep_catalogs), and the positions of the published transient
    lists for labels that store none (journals.deep_positions)."""
    from exopipe.phase3.lib.serve import journals, tenmin_page_losses as PL
    R = f'{TMP}/dl/Run_P3SX'
    n = iter(range(1, 99))

    def cat(sub, *rr, run=R):
        write(f'{run}/{sub}/23MHz_sources_survivors.csv', WHERE + ''.join(
            f'r,{name},{name},x,23MHz,{ra},{dec},60.0,8.0,VD_05h_2030-01-01_23MHz_{next(n):04d}\n' for name, ra, dec in rr))

    def labels(*rr, page_='V'):
        """{row: {label: [journal]}} and [(name, label, True with a position)] of the journal's records ``rr``"""
        shutil.rmtree(f'{R}/judgements_{page_}', ignore_errors=True)
        write(f'{R}/judgements_{page_}/judgements.jsonl', ''.join(json.dumps(dict(
            action='classify', scope='source', source_id=sid, judge_confidence=c, **k)) + '\n' for sid, c, k in rr))
        on, off = PL.labels(R, journals.deep_catalogs, journals.deep_positions)
        shutil.rmtree(f'{R}/judgements_{page_}')
        return {f'{S} {row}': v for (S, row), v in on.items()}, [(S, name, v, near['at']) for S, name, v, _j, near in off]
    cat('source_catalogs_V', ('J1000+1000', 150.0, 10.0), ('J1100+1000', 165.0, 10.0))
    cat('source_catalogs_V_fsb', ('J1200+1000', 180.0, 10.0))
    cat('source_catalogs_V_fwb', ('J1300+1000', 195.0, 10.0))
    cat('views/source_catalogs_V_multi', ('J1400+1000', 210.0, 10.0))
    cat('source_catalogs_I', ('J1500+1000', 225.0, 10.0))
    at = lambda ra, dec=10.001: dict(src_ra=str(ra), src_dec=str(dec))                                    # noqa: E731
    for name, ra, row in (('main', 150, 'J1000+1000'), ('fork, subbands', 180, 'J1200+1000'), ('fork, wide bands', 195, 'J1300+1000'),
                          ('multiples view', 210, 'J1400+1000')):
        got = labels(('J0001+0001', 'real', at(ra)))
        check(f'deep labels: one stored under an older name, at a row of the {name} catalog', got == (
            {f'V {row}': {'real': ['judgements_V, stored as J0001+0001']}}, []), got)
    got = labels(('J0001+0001', 'real', at(225)))
    check('... at a row of the other Stokes: on none', got == ({}, [('V', 'J0001+0001', 'real', True)]), got)
    # the lists: the newest that has the name in the label's Stokes, and there the band of the largest |S/N|
    write(f'{R}/TRANSIENT_LIST_P3SX_20300101T0000.csv', LIST + 'J0001+0001,V,J0001+0001,23MHz,210.0,10.0,9.0\n'
          'J0002+0002,V,J0002+0002,23MHz,165.0,10.0,9.0\nJ1000+1000,V,J1000+1000,23MHz,165.0,10.0,9.0\n')
    write(f'{R}/TRANSIENT_LIST_P3SX_20300102T0000.csv', LIST + 'J0001+0001,I,J0001+0001,23MHz,165.0,10.0,99.0\n'
          'J0001+0001,V,J0001+0001,27MHz,180.0,10.0,7.0\nJ0009+0009,V,J0001+0001,23MHz,150.0,10.0,-8.0\n'
          'J0001+0001,V,J0009+0009,23MHz,195.0,10.0,20.0\nJ0003+0003,V,,23MHz,195.0,10.0,7.0\n')
    write(f'{R}/TRANSIENT_LIST_P3SX_latest.csv', LIST + 'J0001+0001,V,J0001+0001,23MHz,165.0,10.0,9.0\n')
    got = labels(('J0001+0001', 'real', {}), ('J0002+0002', 'FP', {}), ('J0003+0003', 'lean-real', dict(src_ra='', src_dec=None)))
    check('deep labels without a position: that of their row in the newest list that names it, by its page name, its band of the largest '
          '|S/N|, else in an older list', got == ({'V J1000+1000': {'real': ['judgements_V, stored as J0001+0001']},
                                                   'V J1100+1000': {'FP': ['judgements_V, stored as J0002+0002']},
                                                   'V J1300+1000': {'lean-real': ['judgements_V, stored as J0003+0003']}}, []), got)
    recs = [json.dumps(dict(action=a, source_id=sid, **k)) for a, sid, k in (('classify', 'J1000+1000', {}), ('classify', 'J0001+0001', at(210)),
                                                                             ('retract', 'J0001+0001', {}), ('classify', 'J0001+0001', {}))]
    got = journals.deep_positions(R, 'V', recs, {'J1000+1000'})
    check('... one under its row\'s name, one with a position and a retraction are left as they are', got[:3] == recs[:3]
          and json.loads(got[3]) == dict(json.loads(recs[3]), src_ra='150.0', src_dec='10.0'), got)
    got = labels(('J0004+0004', 'real', {}), ('J0001+0001', 'FP', at(210)), ('J1000+1000', 'lean-real', {}))
    check('... in no list: on no row, without a position; a stored position stays, and so does a label under its row\'s name', got == (
        {'V J1400+1000': {'FP': ['judgements_V, stored as J0001+0001']}, 'V J1000+1000': {'lean-real': ['judgements_V']}},
        [('V', 'J0004+0004', 'real', False)]), got)
    got = labels(('J1000+1000', 'FP', {}), ('J0001+0001', 'real', {})), labels(('J0001+0001', 'real', {}), ('J1000+1000', 'FP', {}))
    check('... of two labels of one row the last given counts', [x[0] for x in got] == [
        {'V J1000+1000': {'real': ['judgements_V, stored as J0001+0001']}}, {'V J1000+1000': {'FP': ['judgements_V']}}], got)
    got = labels(('J0001+0001', 'probably-real', {}), page_='fpsample_V_20261022')
    check('... of a false-positive sample too', got == (
        {'V J1000+1000': {'probably-real': ['judgements_fpsample_V_20261022, stored as J0001+0001']}}, []), got)
    cat('source_catalogs_V', ('J1000+1000', 150.0, 10.0), ('J1000+1001', 150.0, 10.02))
    got = labels(('J0001+0001', 'real', at(150.0, 10.011)))
    check('... beside two rows: it counts for both, and says so', got == ({f'V J1000+{k}': {'real': [
        'judgements_V, stored as J0001+0001, one of several possible rows']} for k in (1000, 1001)}, []), got)
    # an earlier version of the run says on which detections it was given: the row that holds them now, far from its position
    cat('views/source_catalogs_V_multi', ('J0001+0001', 170.0, 12.0), run=f'{R}.prev_20291231T000000')
    member = 'source_id,band,cand_id,det_ra,det_dec,det_date\n{},23MHz,VD_05h_2030-01-01_23MHz_0077,{},10.0,2030-01-01\n'
    write(f'{R}.prev_20291231T000000/views/source_catalogs_V_multi/23MHz_source_members.csv', member.format('J0001+0001', 180.0))
    write(f'{R}/source_catalogs_V_fsb/23MHz_source_members.csv', member.format('J1200+1000', 180.0))
    got = labels(('J0001+0001', 'real', at(170.0, 12.0)))
    check('... given on detections that an earlier version names: the row that holds them now', got == (
        {'V J1200+1000': {'real': ['judgements_V, stored as J0001+0001']}}, []), got)


def test_off_page_causes():
    """The two causes of a list of rows shown to Gregg (served_removals.OFF_PAGE), under the one multiples rule: a detection that
    the catalog keeps and a test for single detections took off the page ('singles'), and a source whose every detection off
    the page has an entry of its own ('detections'). An entry removes nothing: what the new version still shows is a note, and
    what the list leaves out refuses when it is lost."""
    from exopipe.phase3.config import CFG
    E = {RULING_PE: SR.PER_ENTRY, **CHECKED}
    pe = lambda k, cause: ('P3SX', k, RULING_PE, cause)                                                  # noqa: E731
    vd = lambda k, S='I', n='2030-01-01', b='23MHz': f'{S}D_05h_{n}_{b}_{k:04d}'                          # noqa: E731
    F1, F2, F3, G1, G2, M1, M2, A1, A2 = [vd(k) for k in range(1, 8)] + [vd(k, 'V') for k in (8, 9)]
    every, P = [F1, F2, F3, G1, G2, M1, M2, A1, A2], dict(F='J0011+0011', G='J0012+0012', M='J0013+0013', A='J0014+0014')
    src = lambda k, m, sub='source_catalogs_I': (sub, '23MHz', P[k], P[k], list(m), f'candidates/I/{P[k]}_05h')   # noqa: E731
    page = lambda V='', I='', mI='': {f'queue_p3s3_{q}.txt': [f'{P[k]}_05h_2030-01-01_23MHz' for k in ks]       # noqa: E731,E741
                                      for q, ks in (('V', V), ('I', I), ('I_multi', mI))}
    SNR.update({F1: 9.0, F2: 8.0, F3: 6.5, G1: 8.5, G2: 7.5, M1: 9.0, M2: 8.0, A1: 7.5, A2: -7.5})
    multi = 'views/source_catalogs_I_multi'
    # F and G: rows of the multiples page alone; M: also on the main page; A: a row of the main page of Stokes V
    S = served_run(f'{TMP}/op/S', rows=every, queues=page('A', 'M', 'FGM'), sources=[
        src('F', (F1, F2, F3), multi), src('F', (F1, F2, F3), 'source_catalogs_I_fsb'), src('G', (G1, G2), multi), src('M', (M1, M2), multi),
        src('M', (M1,)), src('A', (A1, A2), 'source_catalogs_V')])

    def new(name, judged=((F1, 'table'),), keep=(), untested=()):
        """A new version: ``judged`` left the catalog by those rules, ``keep`` is on the main page, and the builder's records
        name the sigma-stack test for every other detection but ``untested``."""
        out, shown = {c for c, _ in judged}, {c for x in keep for c in x[4]}
        rows, where = [c for c in every if c not in out], {x[2]: x[0][-1] for x in keep}
        W = served_run(f'{TMP}/op/{name}', rows=rows, sources=list(keep), queues=page(*(
            [k for k in P if where.get(P[k]) == ST] for ST in 'VI')))
        os.unlink(f'{W}/source_catalogs/23MHz_pages_index_I_fsb.csv')     # no product of the retired fork
        os.unlink(f'{W}/judgements/queue_p3s3_I_multi.txt')
        judged_again(W, judged)
        for ST in 'VI':
            sel = [c for c in rows if c[0] == ST and c not in untested]
            write(f'{W}/selected_{ST}_sb.csv', 'cand_id,lst\n' + ''.join(f'{c},05h\n' for c in sel))
            write(f'{W}/selected_{ST}_wb.csv', 'cand_id,lst\n')
            write(f'{W}/source_catalogs_{ST}_sb/23MHz_sigma_stack_singleton_removed.csv', 'cand_id,snr,sstack,thr\n'
                  + ''.join(f'{c},7.10,1.2,8.4\n' for c in sel if c not in shown))
            write(f'{W}/source_catalogs_{ST}_sb/23MHz_source_members.csv', 'source_id,band,cand_id\n'
                  + ''.join(f'{x[2]},23MHz,{c}\n' for x in keep if x[0][-1] == ST for c in x[4]))
            write(f'{W}/source_catalogs_{ST}_sb/23MHz_sources_master.csv', 'source_id,band,lst_cells,best_snr,promotion\n')
            write(f'{W}/source_catalogs_{ST}_sb/23MHz_sources_removed_gate78.csv', 'source_id,band,lst_cells,best_snr,gate_7_8\n')
        return W
    key = lambda k, cat='I_multi': f'{cat}/23MHz:{P[k]}'                                                  # noqa: E731
    on = src('M', (M1, M2))                                                        # M stays whole, whatever becomes of the others
    F, G, one = [pe(key('F'), 'detections'), pe(F1, 'table'), pe(F2, 'singles')], [pe(key('G'), 'detections'), pe(G1, 'singles'),
                                                                                pe(G2, 'singles')], pe(key('A', 'V'), 'singles')
    j = f'{S}/judgements_V/judgements.jsonl'
    line = lambda k, c: json.dumps(dict(action='classify', scope='source', source_id=P[k], judge_confidence=c)) + '\n'   # noqa: E731
    write(j, line('A', 'lean-real'))
    rule = CFG.catalog_grouping.MULTIPLES_RULE
    CFG.catalog_grouping.MULTIPLES_RULE = 'one-rule'
    try:
        g = lambda W, ent: gate(S, W, ent, checked=E)                                                       # noqa: E731
        W = new('all', keep=[on])
        ok, why, lines = g(W, F + G + [one])
        text = '\n'.join(lines)
        check('listed: two rows of the multiples page with every detection named by its cause (table, a test for singles; one below 7 sigma '
              'needs none) and a row labeled lean-real approved by name: passed, no listed detection called unused', ok and why is None and 'unused' not in text
              and f'source {key("F")} (identity {P["F"]}) approved ({RULING_PE})' in text, (ok, why, lines))
        for what, ent, words in (
                ('no entry at all', (), f'source {key("F")}'),
                ('the row approved by name left out: its label keeps it', F + G, f'page row {P["A"]} (Stokes V), labeled lean-real (judgements_V), disappears'),
                ('a detection left out', F[:2] + G + [one], f"approval {key('F')} ({RULING_PE}) REASON NOT 'detections': {F2} has no entry of its own (singles)"),
                ('a table removal left out', F[::2] + G + [one], f'{F1} has no entry of its own (table)'),
                ('the source left out, its detections named', F[1:] + G + [one], f'source {key("F")} (identity {P["F"]}) NOT APPROVED'),
                ('a table removal listed as a test for singles', [F[0], pe(F1, 'singles'), F[2]] + G + [one], f"{F1} left not by 'singles': table"),
                ('a test for singles listed as a table removal', F[:2] + [pe(F2, 'table')] + G + [one], f"{F2} left not by 'table': singles"),
                ('the source key under a test for singles, one detection removed by the table', [pe(key('F'), 'singles')] + G + [one],
                 f"approval {key('F')} ({RULING_PE}) REASON NOT 'singles': {F1} left not by 'singles': table")):
            ok, why, _ = g(W, ent)
            check(f'listed: {what} - refused, naming it', ok is None and why and words in why, why)
        W = new('unnamed', keep=[on], untested=(G2,))
        ok, why, _ = g(W, F + G + [one])
        check('listed: the builder names no test for a detection off the page - refused', ok is None and why
              and f"{G2} left not by 'singles': still in the catalog, no record of a test for singles" in why, why)
        W = new('noise', judged=((F1, 'noise'),), keep=[on])
        ok, why, _ = g(W, F + G + [one])
        check('listed: a table removal that another rule made this time - refused', ok is None and why and f"{F1} left not by 'table': noise" in why, why)
        # what the new version still shows
        W = new('stays', keep=[on, src('G', (G1,))])
        ok, why, lines = g(W, F + G + [one])
        text = '\n'.join(lines)
        check('listed: one of the listed detections stays on the page - passed, its entry and its source\'s named as unused, the other '
              'detection of the row approved by its own', ok and why is None
              and all(f'note: approval {k} ({RULING_PE}) names something served that the new version still serves: unused' in text for k in (key('G'), G1))
              and f'approval {G2}' not in text and f'row {G2} ({multi}) approved ({RULING_PE})' in text, (ok, why, lines))
        ok, why, _ = g(W, F + G[2:] + [one])
        check('left out of the list because it stays: passed when it stays', ok and why is None, why)
        ok, why, _ = g(f'{TMP}/op/all', F + G[2:] + [one])
        check('... refused when it is lost all the same, its source named', ok is None and why and f'source {key("G")} (identity {P["G"]}) NOT APPROVED' in why, why)
        W = new('row_of_stay', judged=((F1, 'table'), (G2, 'table')), keep=[on, src('G', (G1,))])
        ok, why, _ = g(W, F + G[2:] + [one])
        check('... the other detection of its row lost by another cause than listed: refused', ok is None and why
              and f"approval {G2} ({RULING_PE}) REASON NOT 'singles': table" in why, why)
        # a detection that is not on the list, of a row of the main page
        W = new('main', judged=((F1, 'table'), (M1, 'table')))
        Lm = F + G + [one, pe(key('M', 'I'), 'detections'), pe(key('M'), 'detections'), pe(M1, 'table')]
        ok, why, _ = g(W, Lm)
        check('listed: a row of the main page, one more detection of it off the page by a test for singles: refused, the detection named',
              ok is None and why and f'{M2} has no entry of its own (singles)' in why, why)
        ok, why, _ = g(W, Lm + [pe(M2, 'singles')])
        check('... with its entry: passed', ok and why is None, why)
        # a real-type label given after the list was made
        write(f'{S}/judgements_I_multi/judgements.jsonl', line('F', 'real'))
        ok, why, _ = g(f'{TMP}/op/all', F + G + [one])
        check('listed: a row labeled real since would disappear - refused', ok is None and why
              and f"REASON NOT 'detections': its page row {P['F']} is labeled real (judgements_I_multi) and would disappear" in why, why)
        write(f'{S}/judgements_I_multi/judgements.jsonl', line('G', 'real'))
        ok, why, _ = g(f'{TMP}/op/stays', F + G[2:] + [one])
        check('... a row labeled real that keeps a detection on its page: passed', ok and why is None, why)
        write(f'{S}/judgements_I_multi/judgements.jsonl', '')
        W = new('main_table', judged=((F1, 'table'), (M1, 'table'), (M2, 'table')))
        ok, why, _ = g(W, Lm)
        check('listed: ... one more detection of it removed by the table: refused, the detection named', ok is None
              and why and f'{M2} has no entry of its own (table)' in why, why)
        # one row over two sources (one identity), a source that keeps a detection on the page, and one without a recorded detection
        other = ('source_catalogs_I', '23MHz', 'J0015+0015', P['F'], [M1], 'candidates/I/J0015+0015_05h')
        two = ('source_catalogs_I', '23MHz', P['G'], P['G'], [G1, G2], 'candidates/I/x')
        q = {'queue_p3s3_I.txt': [f'{sid}_05h_2030-01-01_23MHz' for sid in ('J0015+0015', P['G'])]}
        S2 = served_run(f'{TMP}/op/S2', rows=every, sources=[src('F', (F1, F2, F3), multi), other, two], queues=dict(page('', '', 'F'), **q))
        write(f'{S2}/judgements_I/judgements.jsonl', line('F', 'real'))
        W = new('kept_one', keep=[other, two[:4] + ([G1],) + two[5:]])
        write(f'{W}/judgements/queue_p3s3_I.txt', '# selection: test\n' + ''.join(f'{i}\n' for i in q['queue_p3s3_I.txt']))
        own = [pe(key('G', 'I'), 'detections'), pe(G2, 'singles')]
        ok, why, _ = gate(S2, W, F + own, checked=E)
        check('listed: a row labeled real loses one source and stays by another, and a source keeps one detection on the page, which the list '
              'does not name: passed', ok and why is None, why)
        S3 = served_run(f'{TMP}/op/S3', rows=every, sources=[src('F', ())], queues=page('', 'F'))
        ok, why, _ = gate(S3, W, [pe(key('F', 'I'), 'detections')], checked=E)
        check('listed: a source without a recorded detection: refused', ok is None and why and 'no detection of it left the page' in why, why)
    finally:
        CFG.catalog_grouping.MULTIPLES_RULE = rule
        for c in every:
            SNR.pop(c)
    try:
        SR.causes([pe(F1, 'detections')], LABEL, E)
        why = None
    except Refusal as e:
        why = str(e)
    check("the cause 'detections' on a detection: every switch refuses", why and 'is of a source key alone' in why and 'every switch refuses' in why, why)
    from exopipe.phase3.lib.serve import tenmin_removals as TR
    for cause in SR.OFF_PAGE:
        try:
            TR.causes([('SLSTB', 'I_multi/23MHz:J0001+0001', RULING_PE, cause)], checked=E)
            why = None
        except Refusal as e:
            why = str(e)
        check(f'the cause {cause!r} is not one of the 10-minute tier: refused', why and f'the cause {cause!r} is not one of' in why, why)


def test_approvals_files():
    """catalog_conform.APPROVED_SERVED_REMOVALS_FILES: committed CSV files of entries, each pinned by its sha256
    (served_removals.file_entries; entries() adds them to the config's tuple). A file that differs from its pin, is
    absent, has other columns, a malformed row or a repeated (run, key) refuses."""
    import hashlib
    d = f'{TMP}/files'
    good = 'run,key,ruling\nP3SX,VD_7,R-X\nRun_P3SY,V/23MHz:J0001+0001,R-Y\n'
    write(f'{d}/a.csv', good)
    sha = hashlib.sha256(good.encode()).hexdigest()
    check('a pinned file: its rows, in order', SR.file_entries([('a.csv', sha)], base=d)
          == [('P3SX', 'VD_7', 'R-X'), ('Run_P3SY', 'V/23MHz:J0001+0001', 'R-Y')])
    cc = type('cc', (), dict(APPROVED_SERVED_REMOVALS=(('P3SX', 'ID_4', 'R-Z'),), APPROVED_SERVED_REMOVALS_FILES=()))
    check('entries(): the config\'s tuple, then the files\'', SR.entries(cc) == (('P3SX', 'ID_4', 'R-Z'),))
    for what, files, text, words in (
            ('a file that changed without its pin', [('a.csv', '0' * 64)], good, 'changed without its pin'),
            ('an absent file', [('nope.csv', sha)], good, 'unreadable'),
            ('other columns', None, 'run,key\nP3SX,VD_7\n', 'columns'),
            ('a row with an empty key', None, 'run,key,ruling\nP3SX,,R-X\n', 'is not (deep run label'),
            ('a repeated (run, key) - Run_X = X', None, 'run,key,ruling\nP3SX,VD_7,R-X\nRun_P3SX,VD_7,R-Y\n', 'again'),
            ('an entry that is not (path, sha256)', [('a.csv',)], good, 'is not (path, sha256)'),
            ('an empty cause', None, 'run,key,ruling,item,cause\nSLSTB,V1_7,R-X,1,\n', 'ruling ID, item, cause)'),
            ('a row without the file\'s cause column', None, 'run,key,ruling,item,cause\nSLSTB,V1_7,R-X\n', 'item, cause)'),
            ('an item column without a cause', None, 'run,key,ruling,item\nSLSTB,V1_7,R-X,1\n', 'columns')):
        if files is None:
            write(f'{d}/b.csv', text)
            files = [('b.csv', hashlib.sha256(text.encode()).hexdigest())]
        try:
            SR.file_entries(files, base=d)
            why = None
        except Refusal as e:
            why = str(e)
        check(f'approvals file: {what} - refused', why and words in why, why)
    # a file with an item and a cause per entry: the cause is the entry's fourth value, the item stays in the file
    named = 'run,key,ruling,item,cause\nRun_SLSTB,V1_7,R-X,4,elevation\n'
    write(f'{d}/n.csv', named)
    both = (('a.csv', sha), ('n.csv', hashlib.sha256(named.encode()).hexdigest()))
    check('a file with item and cause: four strings an entry, the last its cause; the other files\' entries have three',
          SR.file_entries(both, base=d) == [('P3SX', 'VD_7', 'R-X'), ('Run_P3SY', 'V/23MHz:J0001+0001', 'R-Y'),
                                            ('Run_SLSTB', 'V1_7', 'R-X', 'elevation')], SR.file_entries(both, base=d))
    # a key approved twice anywhere refuses (the review of 2026-12-19): across two files, between the config's tuple and a
    # file, in the config's tuple; approvals() refuses it too (a caller handing entries of its own)
    other = 'run,key,ruling\nRun_P3SX,VD_7,R-Y\n'
    write(f'{d}/c.csv', other)
    sc = hashlib.sha256(other.encode()).hexdigest()
    for what, cc, words in (
            ('in two files (Run_P3SX = P3SX)', dict(APPROVED_SERVED_REMOVALS=(), APPROVED_SERVED_REMOVALS_FILES=(
                ('a.csv', sha), ('c.csv', sc))), 'again'),
            ('in the config\'s tuple and a file', dict(APPROVED_SERVED_REMOVALS=(('P3SX', 'VD_7', 'R-Z'),),
                                                     APPROVED_SERVED_REMOVALS_FILES=(('a.csv', sha),)), 'approved twice'),
            ('twice in the config\'s tuple', dict(APPROVED_SERVED_REMOVALS=(('P3SX', 'VD_7', 'R-Z'), ('Run_P3SX', 'VD_7',
                                                                                                      'R-Z')),
                                                  APPROVED_SERVED_REMOVALS_FILES=()), 'approved twice')):
        files = cc['APPROVED_SERVED_REMOVALS_FILES']
        saved = SR._config_dir
        SR._config_dir = lambda: d
        try:
            SR.entries(type('cc', (), cc))
            why = None
        except Refusal as e:
            why = str(e)
        finally:
            SR._config_dir = saved
        check(f'a key approved twice, {what}: entries() refuses', why and words in why, (files, why))
    try:
        SR.approvals((('P3SX', 'VD_7', 'R-Z'), ('Run_P3SX', 'VD_7', 'R-Y')), 'P3SX')
        why = None
    except Refusal as e:
        why = str(e)
    check('a key approved twice in the entries handed to approvals(): refused', why and 'approved twice' in why, why)


def multiples_file(c):
    """The checks of the approvals prepared for Gregg's answer on the deep multiples that disappear (catalog.py, the comment of
    APPROVED_SERVED_REMOVALS_FILES), as they are now: not entered, or entered, each part whole or left out. Returns the
    entries that are in force: ([those of the file], [the two rows' with a label])."""
    import csv
    import hashlib
    path = os.path.join(SR._config_dir(), MULTIPLES)
    with open(path, 'rb') as f:
        raw = f.read()
    got = SR.file_entries([(MULTIPLES, hashlib.sha256(raw).hexdigest())])
    item = {r['key']: r['item'] for r in csv.DictReader(raw.decode().splitlines())}
    keys, cause = set(item), {e[1]: e[3] for e in got}
    entered = MULTIPLES in dict(c.APPROVED_SERVED_REMOVALS_FILES)
    parts = {}
    for i in sorted(set(item.values())):
        ks = sorted(k for k in item if item[k] == i)
        parts[i] = (sum('/' not in k for k in ks), sum('/' in k for k in ks),
                    hashlib.sha256('\n'.join(f'{k},{cause[k]}' for k in ks).encode()).hexdigest())
    check('the prepared approvals: exactly the pinned detections and sources of each part, with their causes; once entered, a part whole or left out',
          (parts == MULTIPLES_PARTS or entered) and parts and all(MULTIPLES_PARTS.get(i) == v for i, v in parts.items()), parts)
    check('the prepared approvals: a source by its detections, a detection by its own cause, of the deep run',
          {e[0] for e in got} == {'P3S5'} and {v for k, v in cause.items() if '/' in k} == {SR.DETECTIONS}
          and {v for k, v in cause.items() if '/' not in k} <= {'table', 'elevation', SR.SINGLES}, sorted(set(cause.values())))
    check('the prepared approvals name neither the three detections that the pass keeps nor their sources nor those of the '
          'two rows he labeled lean-real', not keys & set(STAY + STAY_SOURCES + LABELED_DETECTIONS)
          and not [k for k in keys if 'J1842+4256' in k or 'J1316+13' in k], sorted(keys & set(STAY + STAY_SOURCES + LABELED_DETECTIONS)))
    others = {e[1] for e in tuple(c.APPROVED_SERVED_REMOVALS) + tuple(SR.file_entries(
        [f for f in c.APPROVED_SERVED_REMOVALS_FILES if f[0] != MULTIPLES]))}
    check('the prepared approvals: no key of another entry', not keys & others, sorted(keys & others)[:5])
    rulings, one = {e[2] for e in got}, [e for e in c.APPROVED_SERVED_REMOVALS if e[1] in LABELED]
    if entered:
        check('the entered approvals: one ruling, not the word that stands for a missing answer', len(rulings) == 1
              and WAITING not in rulings and c.APPROVALS_REASON_CHECKED.get(*rulings) == SR.PER_ENTRY, rulings)
    else:
        try:
            SR.causes(got, 'P3S5', SR.reason_checked())
            why = None
        except Refusal as e:
            why = str(e)
        check('the prepared approvals before his answer: no ruling, so that every switch refuses if they are entered as they are',
              rulings == {WAITING} and why and 'does not name its ruling' in why and 'every switch refuses' in why, (rulings, why))
    check('the two rows he labeled lean-real: no entry before his answer, else one each, by a test for singles', len(set(one)) == len(one)
          and all(e[0] == 'P3S5' and e[3:] == (SR.SINGLES,) and e[2] != WAITING for e in one), one)
    return got if entered else [], one


def accepted_file(c):
    """The pinned list of what Gregg accepted on 2026-12-25 (answer 1), as the page he was shown listed it: its entries."""
    import csv
    import hashlib
    files = dict(c.APPROVED_SERVED_REMOVALS_FILES)
    got = SR.file_entries([(ACCEPTED, files[ACCEPTED])])
    with open(os.path.join(SR._config_dir(), ACCEPTED), newline='') as f:
        lines = [(r['item'], f"{r['key']},{r['cause']}") for r in csv.DictReader(f)]
    parts = {}
    for i in sorted({i for i, _ in lines}):
        ks = sorted(k for j, k in lines if j == i)
        parts[i] = (sum('/' not in k for k in ks), sum('/' in k for k in ks), hashlib.sha256('\n'.join(ks).encode()).hexdigest())
    check('the accepted list: exactly the pinned detections and sources that his page of 2026-12-22 showed as going, with their causes',
          parts == ACCEPTED_PARTS, parts)
    check('the accepted list: Run_P3S5, one ruling; a detection by a test for singles, a source by its detections; neither the two rows '
          'labeled lean-real nor the detections that the pass keeps', {e[0] for e in got} == {'P3S5'} and {e[2] for e in got} == {ANSWERS}
          and all(e[3] == (SR.DETECTIONS if '/' in e[1] else SR.SINGLES) for e in got)
          and not {e[1] for e in got} & set(LABELED + LABELED_DETECTIONS + STAY + STAY_SOURCES), sorted({e[2:] for e in got}))
    return got


def test_config():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.steps import serve
    c, OPTB = CFG.catalog_conform, 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED'
    fm, one = multiples_file(c)             # the approvals prepared for the deep multiples: none before Gregg answers
    listed = tuple(e for e in c.APPROVED_SERVED_REMOVALS if e not in one)
    seven = ('VD_03h_2025-10-14_18MHz_0046', 'ID_03h_2024-12-22_18MHz_0016', 'VD_08h_2024-12-20_18MHz_0005',
             'VD_08h_2025-01-03_18MHz_0013', 'VD_08h_2025-01-07_18MHz_0026', 'ID_18h_2025-04-22_23MHz_0102',
             'ID_18h_2025-05-01_23MHz_0119')
    check('APPROVED_SERVED_REMOVALS: exactly the 7 approved rows (OPTB_CATALOG_PLAN item 4 T4), each with '
          'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED; ID_08h_2025-01-06_18MHz_0418 not approved',
          SR.approvals(listed, 'P3S5') == dict.fromkeys(seven, OPTB)
          and SR.approvals(listed, 'Run_P3S5') == dict.fromkeys(seven, OPTB)
          and len(listed) == 7 and {e[0] for e in c.APPROVED_SERVED_REMOVALS} == {'P3S5'},
          c.APPROVED_SERVED_REMOVALS)
    check('APPROVED_SERVED_REMOVALS: no entry for another deep run (the 7 are Run_P3S5\'s)',
          SR.approvals(c.APPROVED_SERVED_REMOVALS, 'P3S6') == {}, c.APPROVED_SERVED_REMOVALS)
    check('APPROVED_SERVED_REMOVALS is protected (changed only by a commit); serve declares catalog_conform and '
          'catalog_grouping (MULTIPLES_RULE, R3-2)', 'APPROVED_SERVED_REMOVALS' in c.PROTECTED_KEYS
          and 'catalog_conform' in serve.CONFIG and 'catalog_grouping' in serve.CONFIG, serve.CONFIG)
    # the exact-elevation approvals (R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED)
    EL = 'R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED'
    TB = ('R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-'
          'MEASUREMENTS')
    LV, fa = ANSWERS, accepted_file(c)
    every = SR.file_entries(c.APPROVED_SERVED_REMOVALS_FILES)     # the 10-minute files' (run SLSTB): test_tenmin_removals.py
    files = {os.path.basename(p): (p, sha) for p, sha in c.APPROVED_SERVED_REMOVALS_FILES}
    fe, fd, fv, ft = (SR.file_entries([files[x]]) for x in ('elevation_exact_20261219.csv', 'deep_table_removals_20261222.csv',
                                                            'deep_v_size_limits_20261225.csv', 'deep_table_removals_20261225.csv'))
    eight = {'V/59MHz:J1010-2311', 'V/69MHz:J1417+5737', 'V/69MHz:J2215+0756', 'V/69MHz:J2319+0555', 'V/73MHz:J1130+6023',
             'V/78MHz:J0953+1011', 'V/Blue:J2319+0553', 'V/Full:J2319+0551'}
    keys = [e[1] for e in fe]
    check('the exact-elevation approvals file: 255 deep V rows and the 8 V sources of Run_P3S5, each under the ruling; '
          'reason-checked (elevation), the 7 rows\' too (table), no other ruling named; both keys protected; entries() = the 7 '
          '+ every file\'s (the deep files: the 263 and the table removals; the others are the 10-minute run SLSTB\'s)',
          len(fe) == 263 and {e[0] for e in fe} == {'P3S5'} and {e[2] for e in fe} == {EL}
          and set(k for k in keys if '/' in k) == eight and sum(k.startswith('VD_') for k in keys) == 255
          and len(set(keys)) == 263 and SR.reason_checked() == c.APPROVALS_REASON_CHECKED
          and c.APPROVALS_REASON_CHECKED == {OPTB: 'table', EL: 'elevation', TB: SR.PER_ENTRY, LV: SR.PER_ENTRY,
                                             **{e[2]: SR.PER_ENTRY for e in fm + one}}
          and {'APPROVED_SERVED_REMOVALS_FILES', 'APPROVALS_REASON_CHECKED'} <= set(c.PROTECTED_KEYS)
          and SR.entries(c) == tuple(c.APPROVED_SERVED_REMOVALS) + tuple(every)      # the deep switch's; the 10-minute's:
          and SR.entries() == SR.entries(c) + tuple(SR.file_entries(CFG.serve.SUBLST_REMOVALS_FILES))   # the serve section's too
          and [e for e in every if SR.run_label(e[0]) != 'SLSTB'] == fe + fd + fv + ft + fa + fm, (len(fe), keys[:10]))
    kd = [e[1] for e in fd]
    by = {x: sum(k.startswith(f'{x}/') for k in kd) for x, _, _ in SR.SOURCE_DIRS}
    check('the table removals\' file (answer 8 of 2026-12-22): Run_P3S5, one ruling, each entry with its own cause '
          '(table); the 153 I and 23 V sources of the pages, their sources in the fork catalogs and the multiples view, their served rows; no '
          'key of the other entries',
          {e[0] for e in fd} == {'P3S5'} and {e[2] for e in fd} == {TB} and {e[3] for e in fd} == {'table'}
          and by == TABLE_SOURCES and sum(k.startswith('ID_') for k in kd) == TABLE_ROWS['I']
          and sum(k.startswith('VD_') for k in kd) == TABLE_ROWS['V'] and len(set(kd)) == len(kd)
          and len(kd) == sum(by.values()) + sum(TABLE_ROWS.values())
          and not set(kd) & (set(keys) | set(seven)), (len(fd), by, kd[:5]))
    kv = [e[1] for e in fv]
    byv = {x: sum(k.startswith(f'{x}/') for k in kv) for x, _, _ in SR.SOURCE_DIRS}
    check('the Stokes V size limits\' file (answer 6 of 2026-12-25): Run_P3S5, one ruling, each entry with the cause size; the '
          'served V rows over the limits and the sources they leave without a detection, no Stokes I one; no key of the '
          'other entries',
          {e[0] for e in fv} == {'P3S5'} and {e[2] for e in fv} == {LV} and {e[3] for e in fv} == {'size'}
          and byv == SIZE_SOURCES and sum(k.startswith('VD_') for k in kv) == SIZE_ROWS and len(set(kv)) == len(kv)
          and len(kv) == sum(byv.values()) + SIZE_ROWS and not set(kv) & (set(kd) | set(keys) | set(seven)), (len(fv), byv, kv[:5]))
    kt = [e[1] for e in ft]
    byt = {x: sum(k.startswith(f'{x}/') for k in kt) for x, _, _ in SR.SOURCE_DIRS}
    check('the further table removals\' file (answers 3 and 4 of 2026-12-25): Run_P3S5, one ruling, each entry with the cause table; '
          'the rows still lost and the sources they leave without a detection; no key of the other entries',
          {e[0] for e in ft} == {'P3S5'} and {e[2] for e in ft} == {LV} and {e[3] for e in ft} == {'table'}
          and byt == TABLE2_SOURCES and {S: sum(k.startswith(f'{S}D_') for k in kt) for S in 'IV'} == TABLE2_ROWS and len(set(kt)) == len(kt)
          and len(kt) == sum(byt.values()) + sum(TABLE2_ROWS.values())
          and not set(kt) & (set(kv) | set(kd) | set(keys) | set(seven)), (len(ft), byt, kt[:5]))
    import hashlib
    named = {n: hashlib.sha256('\n'.join(sorted(k for k in ks if ('/' in k) == src)).encode()).hexdigest() for n, ks, src in
             (('elevation_rows', keys, False), ('table_rows', kd, False), ('table_sources', kd, True), ('size_rows', kv, False), ('size_sources', kv, True),
              ('table2_rows', kt, False), ('table2_sources', kt, True))}
    check('the approvals files name exactly the pinned detections and sources: a swapped entry fails here even when the '
          'file\'s own sha256 is pinned again', named == KEYS_SHA256, named)
    fi5 = [f'{cat}/{x}' for cat in ('I_fsb', 'I_multi')
              for x in ('27MHz:J1049+6547', '27MHz:J1107+3617', '41MHz:J0200+8119', '46MHz:J0807+7846')]
    check('no entry for the 8 fork and multiples sources that show 5 to 7 sigma detections Gregg was not shown (FI5_*)',
          not (set(kd) | set(kt)) & set(fi5), sorted((set(kd) | set(kt)) & set(fi5)))
    check('causes() of the config\'s entries: elevation for the 263, table for the table removals\' file and the 7, size for '
          'the V size limits\' file',
          SR.causes(SR.entries(), 'P3S5', SR.reason_checked()) == {**dict.fromkeys(keys, 'elevation'),
                                                                   **dict.fromkeys(kd, 'table'),
                                                                   **dict.fromkeys(kv, 'size'),
                                                                   **dict.fromkeys(kt, 'table'),
                                                                   **{e[1]: e[3] for e in fa + fm + one},
                                                                   **dict.fromkeys(seven, 'table')})
    from exopipe.phase3.lib.serve import deep as DP
    import inspect
    src = inspect.getsource(DP)
    check('no approval by rule in the config or the gate: a loss passes by an entry alone', not hasattr(c, 'APPROVED_SINGLES_TESTS')
          and not hasattr(SR, 'with_rules') and not hasattr(SR, 'BY_RULE'))
    check('the deep switch, its dry form and the labels of the rows that leave take every entry (the config\'s and the files\'), '
          'the first two the reason check too',
          src.count('SR.entries(_C())') == 3 and 'checked=SR.reason_checked(_C())' in src
          and 'SR.causes(ent, label, SR.reason_checked(_C()))' in src
          and 'SR.reason_failures(res, approved, new, W, rules, st)' in src
          and '_C().APPROVED_SERVED_REMOVALS' not in src, 'deep.py')


def real(judged):
    """BY HAND (--real <judged>), read-only on production: the config's entries against Run_P3S5 as served, under the
    configured multiples rule 'one-rule'. ``judged``: the output of the deep conform check over the published attempts, its
    master_catalog.csv (the rows it keeps) and conform_judged_again.csv. Two new versions are written under TMP from the
    served one, as the publish leaves them: no catalog, view or raw queue of the multiples fork, the main catalogs and their
    queues without the rows lost and the sources that lose every detection, an empty multiples chain; its sources are NOT
    grouped again, so far more of the former multiples chain is refused than a real publish would lose. (a) takes the lost
    rows that have an entry, (b) every lost row. The gate refuses both; the rows, sources and queue entries it calls not approved
    are exactly those that counted() finds without lib/serve/retired.py; no key is stale and no approval fails its cause."""
    import collections
    import csv
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.serve import retired as RT
    S, label, floor = os.path.realpath(os.path.join(SR.deep_root(), 'Run_P3S5')), 'P3S5', CFG.serve.DEEP_RETIRED_SNR_FLOOR
    ent = SR.entries()
    approved = SR.approvals(ent, label)
    st = SR.served_state(S, S)
    was, src, qs = st['rows']['master_catalog.csv'], st['sources'], st['queues']
    with open(f'{judged}/master_catalog.csv', newline='') as f:
        kept = {r['cand_id'] for r in csv.DictReader(f)}
    lost = {c for name in SR.ROW_FILES for c in st['rows'][name]} - kept

    def table(path, cols, rows):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(rows)

    def version(name, gone):
        W = f'{TMP}/real/{name}'
        for fn in SR.ROW_FILES:
            table(f'{W}/{fn}', ['cand_id'], [[c] for c in sorted(st['rows'][fn] - gone)])
        shutil.copy(f'{judged}/{SR.REASON_REPORT}', f'{W}/{SR.REASON_REPORT}')
        sub, surv, mem, dropped = {c: d for c, d, _ in SR.SOURCE_DIRS}, collections.defaultdict(list), {}, set()
        for (cat, band, sid), s in src.items():
            if cat in RT.CATALOGS:
                continue
            if s['members'] and s['members'] <= gone:
                dropped.add((cat, band, sid))
                continue
            surv[(cat, band)].append([sid, s['identity'], ''])
            mem.setdefault((cat, band), []).extend([sid, c] for c in s['members'] - gone)
        for (cat, band), rows in surv.items():
            table(f'{W}/{sub[cat]}/{band}{SR.SURVIVORS}', ['source_id', 'identity_id', 'review_dir'], rows)
            table(f'{W}/{sub[cat]}/{band}{SR.MEMBERS}', ['source_id', 'cand_id'], mem.get((cat, band), []))
        os.makedirs(f'{W}/{SR.QUEUE_DIR}', exist_ok=True)
        for q, cat in SR.QUEUES:
            if q in qs:
                with open(f'{W}/{SR.QUEUE_DIR}/{q}', 'w') as f:
                    f.writelines(p + '\n' for (j, band), ps in qs[q].items()
                                 if cat not in RT.CATALOGS and (cat, band, j) not in dropped for p in ps)
        return W, dropped

    def counted(gone, dropped):
        """What must be refused, counted here on its own: (rows, source keys, queue entries' keys) without an entry."""
        page = {(ST, band, c) for (ST, band, sid), s in src.items() if ST in ('V', 'I') and (ST, band, sid) not in dropped
                and (sid, band) in qs[f'queue_p3s3_{ST}.txt'] for c in s['members'] - gone}
        fork = {}
        for (cat, band, sid), s in src.items():
            if cat in RT.CATALOGS:
                u = fork.setdefault((cat[0], band, sid), [set(), set(), set()])
                u[0].add(SR.source_key(cat, band, sid))
                u[1] |= s['members']
                u[2] |= {c for c, v in s['snr'].items() if v is None or abs(v) >= floor}
        rows, sources = set(gone & set().union(*st['rows'].values())), {SR.source_key(*k) for k in dropped}
        queues = {SR.source_key(cat, band, j) for q, cat in SR.QUEUES if cat not in RT.CATALOGS
                  for (j, band) in qs.get(q, {}) if (cat, band, j) in dropped}
        n = collections.Counter()
        for (ST, band, sid), (keys, members, high) in fork.items():
            if any((ST, band, c) in page for c in members):
                n['stays'] += 1
                rows |= {c for c in high if (ST, band, c) not in page}
            elif members and not high:
                n[f'leaves, every detection below {floor:g} sigma'] += 1
            else:
                n[f'leaves, a detection at {floor:g} sigma or more'] += 1
                if not keys & set(approved):
                    sources.add(f'{ST}_multi/{band}:{sid}' if f'{ST}_multi/{band}:{sid}' in keys else min(keys))
                    queues |= {f'{ST}_multi/{band}:{sid}'} if (sid, band) in qs[f'queue_p3s3_{ST}_multi.txt'] else set()
        return rows - set(approved), sources - set(approved), queues - set(approved), dict(n)
    for name, gone in (('a', lost & set(approved)), ('b', lost)):
        W, dropped = version(name, gone)
        g = SR.gate(S, S, ent, label)
        try:
            why = 'PASSED: ' + g(W)[1]
        except Refusal as e:
            why = str(e)
        lines = why.split('\n')[1:]
        named = {k: {ln.split()[i] for ln in lines if ln.startswith(f'  {k} ') and ' NOT APPROVED' in ln}
                 for k, i in (('row', 1), ('source', 1), ('queue', 3))}
        rows, sources, queues, n = counted(gone, dropped)
        print(f'({name})', len(gone), 'served rows gone;', next((x for x in lines if 'served catalog rows' in x), why[:300]))
        print(f'({name}) the former multiples chain:', n)
        print(f'({name}) not approved: rows', dict(collections.Counter(c.split('_')[0] for c in named['row'])), 'sources',
              dict(collections.Counter(k.split('/')[0] for k in named['source'])), 'queue entries',
              dict(collections.Counter(k.split('/')[0] for k in named['queue'])))
        diff = {k: (len(got - want), len(want - got), sorted(got ^ want)[:5]) for (k, got), want in
                zip(named.items(), (rows, sources, queues))}
        check(f'real, ({name}): refused; not approved are exactly the rows, sources and queue entries counted here',
              why[:7] != 'PASSED:' and rows and not any(x[0] or x[1] for x in diff.values()), diff)
        check(f'real, ({name}): no stale key, no approval whose cause is not the removal\'s', 'STALE OR' not in why
              and 'REASON NOT' not in why, [x for x in why.split('\n') if 'REASON NOT' in x or 'STALE OR' in x][:5])
        mine = {e[1] for e in ent if SR.run_label(e[0]) == SR.run_label(label)
                and e[2] in [r for r, x in SR.reason_checked().items() if x == SR.PER_ENTRY]}
        unused = {ln.split()[2]: ln for ln in lines if ln.startswith('  note: approval ') and ln.split()[2] in mine}
        by_ruling = [k for k, ln in unused.items() if 'leaves with the former multiples chain by the ruling' in ln]
        print(f'({name}) entries with a cause of their own:', len(mine), 'of them unused:', len(unused), '- of a source that '
              'leaves by the ruling on the multiples:', len(by_ruling))
        check(f'real, ({name}): every entry with a cause of its own names a loss, or a source that leaves by the ruling',
              mine and len(by_ruling) == len(unused), sorted(set(unused.values()))[:5])


def main():
    if sys.argv[1:2] == ['--real']:
        shutil.rmtree(TMP, ignore_errors=True)
        try:
            real(sys.argv[2])
        finally:
            shutil.rmtree(TMP, ignore_errors=True)
        print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
        return 1 if FAILS else 0
    restore = make_world()
    try:
        test_unchanged()
        test_each_removal_refuses()
        test_approved_and_added()
        test_members_only_a_source_shows()
        test_removed_before()
        test_per_run_approvals()
        test_unknown_run_label()
        test_scratch_root_guard()
        test_followed_by_detections()
        test_queues()
        test_files_and_entries()
        test_derived_views()
        test_views_round3()
        test_views_stage_prunes_in_a_snapshot()
        test_views_stage_without_a_fork()
        test_dry_form()
        test_dry_form_reason_checked()
        test_reason_checked()
        test_per_entry_causes()
        test_regrouped_off_the_pages()
        test_labels_on_deep_rows()
        test_off_page_causes()
        test_approvals_files()
        test_config()
    finally:
        restore()
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
