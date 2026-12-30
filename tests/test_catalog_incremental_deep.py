#!/usr/bin/env python3
"""Data-free tests of the per-hour deep item: `exopipe3 catalog --tier deep --incremental --run <label> --epochs <LST>_<date>`
under grouping design B (lib/catalog/incremental_deep.py; cutover row 64 steps 3-6, design
plan/designs/ROW64_DEEP_PER_HOUR_CATALOG_DESIGN_20261126.md option A, approved by Gregg 2026-11-27).

Asserts:
  (a) the per-hour chain's deep catalog line is this module's under design B (production's grouping keeps the whole-set
      replay of lib/catalog/incremental.py); its night directory is catalog_incremental.DEEP_NIGHT_DIR; the line parses;
  (b) THE GATE on the frozen all-nights state, part by part on a synthetic all-nights directory: each missing or moved part
      REFUSES with its gate's name; a refusal for a state never written names what writes it (FIRST_RUN, option B: the
      adopt stage, then the all-nights pass with the judge-again into the deep run's work directory, then the switch); a
      Master changed in content (not a
      byte-identical copy) is named per key and that key's delta refuses (D-I7); an exclusion added since refuses for the
      fitted catalog, the image table, a registered night and this night itself, registered or not (D-I8); a registry row of
      another frozen pass refuses (D-I9); a pass made under other size limits than the configured ones refuses with the order
      of the passes (D-I13);
  (c) the item: ONE item, its own stages, a night directory never inside the all-nights pass other than its _nights/; a dry
      run prints the gate's verdict and writes nothing; the gate unit records its refusal; --inc-parents must name the
      all-nights pass's own parent snapshot (D-I12); a night directory of an earlier attempt needs --resume;
  (d) the view unit: attempts neither searched under the in-search rules nor adopted refuse the hour (D-I10, naming
      the adopt stage; the same archived attempt with its adoption overlay passes the rules check); a cell
      without a parent catalog in the snapshot is a CELL refusal and the view holds the other cells (D-I11), recorded again
      when --resume reuses the view; a night the all-nights pass holds ends no-input when every image row of the view is
      among its rows and refuses a partial overlap; an attempt without a frame of the night is left out of the view and
      named in the unit's meta (again on --resume), and a night of which no attempt holds a frame ends no-input with no
      view;
  (e) the deep night view (night_view.build_deep / verify_deep): each attempt cut to the night, its refusal files too, the
      node links, and the search state naming exactly the viewed attempts; its content test finds a changed row; it refuses
      an attempt given twice, a bad layout, a node in two roots; production's p3s3_sources.py (when the cluster has it)
      names the view's attempts from the view's state; the night-pass gap (OPTB_CATALOG_PLAN 2e): in mode night an
      attempt with no row of the night of its Stokes in its image table or frame-noise record is left out and listed (a
      row in either record keeps it; a row of the other Stokes does not), its node is not linked, nothing is left out in
      mode without, a night without any frame refuses NoFrame before writing; the content test fails on each side moved
      (a left-out attempt that holds a frame now, a viewed one without, a left-out one viewed or in the tree, no list);
      refusals/COLUMNS.csv (the refusal files' column names, no night) is linked, not cut, and a copy is a defect;
  (f) the frozen pulsar evidence: the night pass gives the night's rows the verdicts the all-nights pass gives them
      (a rescue across epochs, a removal within the night's epoch), the evidence rows take no verdict (ruling (1)), and an
      evidence row of a night excluded now never joins a group (exclusion is absolute);
  (g) the delta input does not depend on the order in which nights arrive (ruling (2)); a night registered twice refuses;
      the registry up to a night never holds a later one; the items' lock waits, then refuses;
  (h) the grouping commit: I, V and the registry row placed together from the night's copy of the state; F's state moved
      meanwhile refuses; a death part-way is rolled forward by the next holder of the lock, a target that moved on refuses.
      The item (its night pass, view, grouping and builds replaced by fakes): V refusing after I leaves F's state and the
      registry byte-identical; a later night's delta holds an earlier night's delta removals (ruling (1)); a rerun of an
      earlier night stands on the registry up to it and ends skipped-valid on the same inputs, is built again when its
      delta record changed (and the later night after it); an exclusion added after the night registered refuses its rerun
      (D-I8). held_before and delta_valid on their own.
  (i) OPTB_CATALOG_PLAN 2d: the all-nights pass F of a VERSIONED deep run is its work directory, never the sealed
      version its pointer serves - by default (TRANSIENTS_ROOT/Run_<label>) and given (--deep-frozen-from the pointer or
      the work directory); the item holds the run's writer lock shared; a pointer without a work directory refuses (the
      default --out a ValueError); a night directory inside the versions root but not in the work directory refuses;
      the item on a frozen state in the work directory reads and writes there, the served version byte-identical.
The night pass, the grouping and the builds themselves are production code on real data (design section 6, step 7).

Scratch: a fresh directory under $EXOPIPE3_TEST_SCRATCH, else the system temp directory, removed at exit.
Run: python tests/test_catalog_incremental_deep.py [test names]   (exit 0 = all passed, 1 = a failure, 2 = imports missing)
"""
import argparse
import contextlib
import csv
import inspect
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

_IMPORT_ERROR = None
try:
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import exclusions, record
    from exopipe.phase3.lib.catalog import conform_check as CC
    from exopipe.phase3.lib.catalog import deep_ported as DP
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import incremental_deep as INC
    from exopipe.phase3.lib.catalog import night_view as NV
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    from exopipe.phase3.lib.search import removal_rules as RR
    from exopipe.phase3.lib.search import size_rule as SZ
except Exception as e:  # noqa: BLE001
    _IMPORT_ERROR = e
    if __name__ != '__main__':
        raise

LABEL, LST, NIGHT, OTHER = 'P3S5', '04h', '2025-10-14', '2025-10-13'
LOW = LABEL.lower()
PROD_SOURCES = '/lustre/gh/main/exopipe_ops/p3s3_sources.py'     # production's module, run (never edited) when present
TMP = None


def tmp(name):
    global TMP
    if TMP is None:
        TMP = tempfile.mkdtemp(prefix='catalog_incremental_deep_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)
    d = os.path.join(TMP, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


class Patch:
    """Set attributes for the duration of a with-block."""

    def __init__(self, *triples):
        self.triples, self.old = triples, []

    def __enter__(self):
        for obj, name, val in self.triples:
            self.old.append((obj, name, getattr(obj, name)))
            setattr(obj, name, val)
        return self

    def __exit__(self, *a):
        for obj, name, val in reversed(self.old):
            setattr(obj, name, val)


def wcsv(path, hdr, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    raise AssertionError(f'{getattr(fn, "__name__", fn)} did not raise {exc.__name__}')


class FakeExclusions:
    def __init__(self, cells=()):
        self.cells = set(cells)

    def is_excluded(self, lst, band, date):
        return (lst, band, date) in self.cells


def excluded(*cells):
    """exclusions.for_tier patched to a list of (lst, band, night) excluded now."""
    return Patch((exclusions, 'for_tier', lambda tier, fresh=False, path=None, _c=cells: FakeExclusions(_c)))


def write_rec(out, unit, status='done', **meta):
    p = record.record_path(out, 'catalog', unit)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        json.dump(dict(unit=unit, status=status, meta=meta), f)


CAT_HDR = ['cand_id', 'lst', 'band', 'stokes', 'date', 'ra', 'dec', 'snr']
BEAM_HDR = ['stokes', 'lst', 'band', 'date', 'bmaj_deg']


def size_rule(**k):
    """The merge record's size limits of a pass made under the configured ones, each Stokes its own; ``k`` changes fields of
    Stokes V's."""
    return dict(SZ.configured_record('deep', stokes='I'), V=dict(SZ.configured_record('deep', stokes='V'), **k))


def all_nights(F, night_rows=0):
    """A synthetic all-nights deep pass under design B: the records of a finished pass, its fitted catalog, image table,
    grouping tables and state, the selection and frozen record of one key (V_sb; the others select nothing), a Master, the
    parent snapshot and the pulsar evidence. Returns F."""
    os.makedirs(F, exist_ok=True)
    cat = os.path.join(F, '_copies', 'master_catalog.csv')
    wcsv(cat, CAT_HDR, [[f'VD_{LST}_{OTHER}_46MHz_0000', LST, '46MHz', 'V', OTHER, '60.0', '40.0', '9.0']])
    wcsv(os.path.join(F, DB.IMAGES), ['lst', 'band', 'stokes', 'date'],
         [[LST, '46MHz', 'V', OTHER]] + [[LST, '46MHz', 'V', NIGHT]] * night_rows)
    sha = {}
    for S in ('I', 'V'):
        t = os.path.join(F, f'grouping_{S}', 'detections.csv')
        wcsv(t, ['cand_id', 'identity'], [[f'{S}D_{LST}_{OTHER}_46MHz_0000', f'X{S}']])
        sha[S] = GS.table_digest(t)
        write_rec(F, f'{LABEL}.group.{S}', grouping_table=t, grouping_table_sha1=sha[S])
    os.makedirs(os.path.join(F, CFG.catalog_grouping.STATE_SUBDIR), exist_ok=True)
    par = os.path.join(F, '_parents')
    os.makedirs(par, exist_ok=True)
    meta = dict(preflight=dict(parent_dir=par), fitpos=dict(copies={'master_catalog.csv': cat}),
                multiples=dict(copies={'master_catalog.csv': cat}), merge=dict(size_rule=size_rule()))
    for s in INC.NIGHT_STAGES:
        write_rec(F, f'{LABEL}.{s}', **meta.get(s, {}))
    for K in CFG.catalog.DEEP_ASSOC_KEYS:
        write_rec(F, f'{LABEL}.associate.{K}')
    wcsv(os.path.join(F, DB.SELECTED.format(key='V_sb')), CAT_HDR, [list(r) for r in csv.reader(open(cat))][1:])
    master = os.path.join(F, '_masters', f'{LST}_46MHz.fits')
    os.makedirs(os.path.dirname(master), exist_ok=True)
    open(master, 'wb').write(b'M' * 2880)
    st = os.stat(master)
    fr = dict(version=BG.FROZEN_VERSION, tier='deep', grouping_table=dict(sha1=sha['V']),
              builder_normalized_sha1=[x for x in CFG.catalog_grouping.FROZEN_BUILDER_SHA1 if x][0], area={'46MHz': 1.0},
              footprint_inputs=dict(masters={'46MHz': [[LST, master, st.st_size, st.st_mtime_ns, BG._sha1_file(master)]]}))
    p = os.path.join(F, 'source_catalogs_V_sb', DB.FROZEN_RECORD)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(fr, open(p, 'w'))
    wcsv(os.path.join(F, CC.PULSAR_EVIDENCE), CC.EVIDENCE_COLS, [])
    wcsv(os.path.join(F, 'frame_beam_bmaj.csv'), BEAM_HDR, [['V', LST, '46MHz', OTHER, '0.5']])
    return F


def gate(F, out):
    return INC.frozen_state(LST, NIGHT, LABEL, F, out, CFG)


def parsed(step, argv):
    """argparse Namespace of `exopipe3 <step> <argv>` (the step's own and the common arguments, as cli.main builds them)."""
    import importlib
    from exopipe.phase3 import cli
    mod = importlib.import_module(f'exopipe.phase3.steps.{step}')
    sp = argparse.ArgumentParser(prog=f'exopipe3 {step}')
    mod.add_arguments(sp)
    cli._common(sp, mod)
    return sp.parse_args(argv)


def chain_line():
    from exopipe.phase3.core import runner
    lines = [a for a in runner.chain_steps('epoch') if a[:1] == ['catalog'] and '--incremental' in a and '--tier' in a
             and a[a.index('--tier') + 1] == 'deep']
    assert len(lines) == 1, lines
    return [x.replace('{item}', f'{LST}_{NIGHT}') for x in runner._subst_vars(lines[0])]


# ---------------------------------------------------------------------------------------------------------------------
# (a) the chain line
# ---------------------------------------------------------------------------------------------------------------------

def test_the_chain_line_is_this_module_under_design_b():
    from exopipe.phase3.steps import catalog as step
    line = chain_line()
    assert '--resume' in line and line[line.index('--inc-parents') + 1] == CFG.catalog.PARENT_FROM_PASS, line
    a = parsed('catalog', line[1:] + ['--dry-run'])
    assert CFG.catalog_grouping.GROUPING == 'design-b' and INC.wants(a)
    with Patch((CFG.paths, 'TRANSIENTS_ROOT', tmp('troot'))):   # a legacy run (not a pointer): F is the run itself
        F = INC.frozen_dir(a, CFG)
        assert F == f'{CFG.paths.TRANSIENTS_ROOT}/Run_{a.run_label}', F
        assert step.default_out(a) == CFG.catalog_incremental.DEEP_NIGHT_DIR.format(frozen=F, lst=LST, night=NIGHT)
    b = parsed('catalog', line[1:] + ['--deep-frozen-from', '/x/Run_TEST'])
    assert step.default_out(b) == f'/x/Run_TEST/_nights/{LST}/{NIGHT}', step.default_out(b)
    with Patch((CFG.catalog_grouping, 'GROUPING', 'production'), (CFG.catalog_grouping, 'MULTIPLES_RULE', 'production')):
        assert not INC.wants(a)                          # production's grouping: the whole-set replay (incremental.py)
    for tier in ('sublst', 'snapshot'):
        assert not INC.wants(parsed('catalog', ['--tier', tier, '--incremental', '--epochs', f'{LST}_{NIGHT}']))


# ---------------------------------------------------------------------------------------------------------------------
# (b) the gate
# ---------------------------------------------------------------------------------------------------------------------

def test_the_gate_names_the_research_and_the_first_pass_when_nothing_is_frozen():
    out = tmp('g0_out')
    msg = raises(record.Refusal, gate, os.path.join(tmp('g0'), 'Run_P3S5'), out)
    assert msg.startswith('D-I2 no all-nights deep pass') and INC.FIRST_RUN in msg, msg
    from exopipe.phase3.lib.search import deep_step as DS
    for words in ('the adopt stage', DS.ADOPT_STAGE, 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED', 'judge-again',
                  "into the deep run's work directory", '--group-new-state', 'builder_frozen.json',
                  'pulsar_evidence.csv', 'the switch, `exopipe3 serve --tier deep --run <label>`',
                  '`exopipe3 serve --tier deep --run <label> --stages convert`', 'then the content test',
                  '`exopipe3 serve --tier deep --run <label> --dry-run`', 'catalog_conform.APPROVED_SERVED_REMOVALS',
                  'served_removals_approved', 'an approved rule of the pipeline', "a page row labeled \"real\" that would disappear without Gregg's ruling"):
        assert words in INC.FIRST_RUN, words
    order = [INC.FIRST_RUN.index(w) for w in ('the adopt stage', '--stages convert',
                                              "into the deep run's work directory", '--group-new-state',
                                              'then the content test', 'then the dry form of the served-removals gate', '--dry-run',
                                              'then the switch', 'APPROVED_SERVED_REMOVALS')]
    assert order == sorted(order), ('FIRST_RUN order: adopt, convert, the pass, the content test, the dry form of the '
                                    'served-removals gate, the switch', order)
    for words in ('re-search', '912 attempts', 'step 2', 'search:deep / archive:search_deep allowance'):
        assert words not in INC.FIRST_RUN, words        # option B: no re-search of the archived attempts
    F = all_nights(os.path.join(tmp('g0b'), 'Run_P3S5'))
    with excluded():
        for patch in ((CFG.catalog_grouping, 'GROUPING', 'production'), (CFG.catalog_conform, 'MODE', 'remove')):
            extra = ((CFG.catalog_grouping, 'MULTIPLES_RULE', 'production'),) if patch[1] == 'GROUPING' else ()
            with Patch(patch, *extra):
                assert raises(record.Refusal, gate, F, out).startswith('D-I1'), patch


def test_the_gate_checks_each_part_of_the_frozen_state():
    out = tmp('g1_out')

    def fresh(name, **k):
        return all_nights(os.path.join(tmp(name), 'Run_P3S5'), **k)

    with excluded():
        F = fresh('g1')
        st = gate(F, out)
        assert set(st['frozen_records']) == {'V_sb'} and st['evidence']['rows'] == 0 and not st['grouped'], st
        assert st['parent_dir'] == os.path.join(F, '_parents') and st['size_rule'] == size_rule()
        # a night of the all-nights pass: the gate names its image rows (the view unit ends no-input when the view holds no
        # other row, and refuses a partial overlap: test_the_view_...)
        assert gate(fresh('g1n', night_rows=1), out)['in_frozen'] == [[LST, '46MHz', 'V', NIGHT]]
        # D-I2: the stage `multiples` as the configuration has it: done with the multiples' own tables, no-input without
        g = CFG.catalog_grouping
        F = fresh('g1m')
        write_rec(F, f'{LABEL}.multiples', status='no-input')
        assert f'{LABEL}.multiples no-input' in raises(record.Refusal, gate, F, out)
        with Patch((g, 'MULTIPLES_TABLES', ())):
            gate(F, out)
            assert f'{LABEL}.multiples done' in raises(record.Refusal, gate, fresh('g1n'), out)
        # ... the grouping's input: the catalog of `multiples`, not that of fitpos
        F = fresh('g1c')
        more = os.path.join(F, '_copies', 'with_the_multiples.csv')
        wcsv(more, CAT_HDR, [[f'VD_{LST}_{OTHER}_46MHz_0000', LST, '46MHz', 'V', OTHER, '60.0', '40.0', '9.0'],
                             [f'VT_{LST}_{OTHER}_46MHz_00030004', LST, '46MHz', 'V', OTHER, '61.0', '40.0', '6.0']])
        write_rec(F, f'{LABEL}.multiples', copies={'master_catalog.csv': more})
        assert gate(F, out)['selection'] == more
        # D-I2: a unit of the pass not done
        F = fresh('g2')
        write_rec(F, f'{LABEL}.conform', status='refused')
        msg = raises(record.Refusal, gate, F, out)
        assert msg.startswith('D-I2') and f'{LABEL}.conform refused' in msg and INC.FIRST_RUN in msg, msg
        F = fresh('g2b')
        write_rec(F, f'{LABEL}.associate.I_wb', status='no-input')             # associate may be no-input
        gate(F, out)
        # D-I3: a grouping table changed since its group record / no grouping state
        F = fresh('g3')
        with open(os.path.join(F, 'grouping_V', 'detections.csv'), 'a') as f:
            f.write('VD_x,Y\n')
        assert raises(record.Refusal, gate, F, out).startswith('D-I3 the all-nights grouping table of Stokes V')
        F = fresh('g3b')
        os.rmdir(os.path.join(F, CFG.catalog_grouping.STATE_SUBDIR))
        assert raises(record.Refusal, gate, F, out).startswith('D-I3')
        # D-I13: a pass made under other size limits than the configured ones, in either Stokes, or that recorded none: the
        # all-nights pass comes first. Attempts judged again by the present Stokes V limits are no other limits
        old = CFG.search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN[0][1]
        F = fresh('g13')
        write_rec(F, f'{LABEL}.merge', size_rule=size_rule(judged_again={old: 456}))
        gate(F, out)
        for what, rule, words in (('V', size_rule(md5=old), f'under the Stokes V size limits {old}'),
                                  ('one', SZ.configured_record('deep', stokes='I'), f'under the Stokes V size limits {old}'),
                                  ('I', dict(size_rule(), md5='0' * 32), f'under the Stokes I size limits {"0" * 32}'),
                                  ('none', None, 'under the Stokes I size limits (none recorded)')):
            F = fresh(f'g13_{what}')
            write_rec(F, f'{LABEL}.merge', size_rule=rule)
            msg = raises(record.Refusal, gate, F, out)
            assert msg.startswith('D-I13') and words in msg and INC.FIRST_RUN in msg and (
                'the all-nights deep pass under the present limits comes before any single-night build' in msg), (what, msg)
        # D-I4 / D-I5: the frozen record missing, at another version or tier, of another table, of an unpinned builder
        p_rec = os.path.join('source_catalogs_V_sb', DB.FROZEN_RECORD)
        for what, change, words in (('missing', None, 'FileNotFoundError'),
                                    ('version', dict(version=BG.FROZEN_VERSION - 1), 'record version'),
                                    ('tier', dict(tier='sublst'), "tier 'sublst'"),
                                    ('table', dict(grouping_table=dict(sha1='0' * 40)), 'another grouping table'),
                                    ('builder', dict(builder_normalized_sha1='f' * 40), 'D-I5 builder')):
            F = fresh(f'g4_{what}')
            p = os.path.join(F, p_rec)
            if change is None:
                os.remove(p)
            else:
                r = json.load(open(p))
                r.update(change)
                json.dump(r, open(p, 'w'))
            msg = raises(record.Refusal, gate, F, out)
            assert msg.startswith('D-I4') and words in msg and INC.FIRST_RUN in msg, (what, msg)
        # D-I7: a Master the footprint stands on changed - named per key (the key's delta refuses, the other keys go on); a
        # byte-identical copy (another modification time, the recorded sha1) is no change, a change of content at the same
        # size is one
        F = fresh('g7')
        m = os.path.join(F, '_masters', f'{LST}_46MHz.fits')
        os.utime(m, ns=(os.stat(m).st_atime_ns, os.stat(m).st_mtime_ns + 10 ** 9))
        st = gate(F, out)
        assert st['masters_changed'] == {}, st['masters_changed']
        with open(m, 'r+b') as f:
            f.write(b'X')
        st = gate(F, out)
        assert st['masters_changed'] == {'V_sb': [f'{LST} 46MHz {m}']}, st['masters_changed']
        o7 = tmp('g7_out')
        r = record.Run('catalog', ['exopipe3', 'catalog'], o7, CFG)
        u, _cat, _c = INC._delta(r, None, st, o7, LABEL, 'V_sb', *[st['grouping']['V'][k] for k in ('path', 'sha1')], [], [])
        assert u.status == 'refused' and u.reason.startswith('D-I7 V_sb: 1 Master image(s)') and m in u.reason, u.reason
        # D-I6: the evidence missing, or recorded under other removal rules
        F = fresh('g6')
        os.remove(os.path.join(F, CC.PULSAR_EVIDENCE))
        assert raises(record.Refusal, gate, F, out).startswith('D-I6 the frozen pulsar evidence: ')
        F = fresh('g6b')
        wcsv(os.path.join(F, CC.PULSAR_EVIDENCE), CC.EVIDENCE_COLS,
             [['VD_e', LST, '46MHz', 'V', OTHER, '60', '40', '9', '2.0', '', '30.0', '', 'b02-old']])
        assert 'removal rules version' in raises(record.Refusal, gate, F, out)
    # D-I8: a cell-night of the fitted catalog excluded now; of the image table only; then a night appended since
    F = fresh('g8')
    with excluded((LST, '46MHz', OTHER)):
        msg = raises(record.Refusal, gate, F, out)
        assert msg.startswith('D-I8 1 cell-night(s)') and 'exclusion is absolute' in msg, msg
    F = fresh('g8i', night_rows=1)
    with excluded((LST, '46MHz', NIGHT)):
        assert raises(record.Refusal, gate, F, out).startswith('D-I8 1 cell-night(s)')

    def night_cat(nd, night, band='50MHz'):
        ncat = os.path.join(nd, '_copies', 'master_catalog.csv')
        wcsv(ncat, CAT_HDR, [[f'VD_{LST}_{night}_{band}_0000', LST, band, 'V', night, '61', '41', '8']])
        write_rec(nd, f'{LABEL}.fitpos', copies={'master_catalog.csv': ncat})
    F = fresh('g8b')
    nd = os.path.join(F, '_nights', LST, '2025-10-15')
    night_cat(nd, '2025-10-15')
    INC.register_night(F, LST, '2025-10-15', nd, INC.frozen_tie(F, LABEL))
    with excluded():
        assert gate(F, out)['nights_before'] == [[LST, '2025-10-15', os.path.realpath(nd)]]
        assert (gate(F, out)['left_out'], gate(F, out)['regroup_from']) == ({}, 1)
    with excluded((LST, '50MHz', '2025-10-15')):                 # another registered night: its cell is left out, from its own grouping on
        st = gate(F, out)
        assert (st['left_out'], st['regroup_from']) == ({os.path.realpath(nd): [[LST, '50MHz', '2025-10-15']]}, 0), st
    # ... this night itself: its own directory before it is registered, and a rerun after (an exclusion added since)
    F = fresh('g8c')
    nd = INC.night_dir(F, LST, NIGHT)
    night_cat(nd, NIGHT)
    with excluded((LST, '50MHz', NIGHT)):
        assert raises(record.Refusal, gate, F, nd).startswith('D-I8 1 cell-night(s)')
    INC.register_night(F, LST, NIGHT, nd, INC.frozen_tie(F, LABEL))
    with excluded():
        assert gate(F, nd)['grouped'] is True
    with excluded((LST, '50MHz', NIGHT)):
        assert raises(record.Refusal, gate, F, nd).startswith('D-I8 1 cell-night(s)')
    # D-I9: the night appended from another directory; a registry row of another frozen pass
    with excluded():
        F = fresh('g9')
        INC.register_night(F, LST, NIGHT, tmp('g9_elsewhere'), INC.frozen_tie(F, LABEL))
        assert raises(record.Refusal, gate, F, out).startswith('D-I9')
        assert gate(F, tmp('g9_elsewhere'))['grouped'] is True
        F = fresh('g9b')
        INC.register_night(F, LST, OTHER, tmp('g9b_other'), 'I:0;V:0')
        assert gate(F, out)['nights_before'] == []               # all of another pass: counts as empty
        reg = os.path.join(F, INC.PER_HOUR, INC.NIGHTS)
        with open(reg, 'a') as f:
            f.write(f'{LST},2025-10-15,/x,{INC.frozen_tie(F, LABEL)}\n')
        assert 'appended to another frozen pass' in raises(record.Refusal, gate, F, out)


# ---------------------------------------------------------------------------------------------------------------------
# (c) the item
# ---------------------------------------------------------------------------------------------------------------------

def _run(out, argv, dry=False):
    from exopipe.phase3.core import cells
    a = parsed('catalog', argv + ['--out', out])
    r = record.Run('catalog', ['exopipe3', 'catalog'] + argv, out, CFG, dry_run=dry, resume=a.resume)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = INC.run(a, r, cells.expand_epochs(a.epochs))
    return a, r, rc, buf.getvalue()


def test_the_item_refuses_before_any_unit_and_records_the_gate():
    F = os.path.join(tmp('item'), 'Run_P3S5')
    base = ['--tier', 'deep', '--incremental', '--run', LABEL, '--deep-frozen-from', F]
    out = INC.night_dir(F, LST, NIGHT)
    msg = raises(record.Refusal, _run, out, base + ['--epochs', f'{LST}_{NIGHT},{LST}_{OTHER}'])
    assert 'ONE item' in msg, msg
    for extra in (['--stages', 'merge'], ['--group-new-state'], ['--cells', f'{LST}_46MHz']):
        msg = raises(record.Refusal, _run, out, base + ['--epochs', f'{LST}_{NIGHT}'] + extra)
        assert 'runs its own stages and grouping' in msg and extra[0] in msg, (extra, msg)
    msg = raises(record.Refusal, _run, os.path.join(F, 'source_catalogs_V_sb'), base + ['--epochs', f'{LST}_{NIGHT}'])
    assert 'never the all-nights pass' in msg, msg
    argv = base + ['--epochs', f'{LST}_{NIGHT}']
    _a, r, rc, txt = _run(out, argv, dry=True)                    # dry run: the gate's verdict, nothing written
    assert rc == record.EXIT_REFUSED and 'REFUSES: D-I2' in txt and not r.units, txt
    assert not os.path.exists(out)
    _a, r, rc, txt = _run(out, argv)                              # the gate unit records the refusal, nothing runs after it
    assert rc is None and [u.name for u in r.units] == [f'{LABEL}.{INC.STAGE_GATE}'], [u.name for u in r.units]
    assert r.exit_code() == record.EXIT_REFUSED and r.units[0].reason.startswith('D-I2')
    with open(record.record_path(out, 'catalog', r.units[0].name)) as f:
        assert INC.FIRST_RUN in json.load(f)['reason']
    assert not os.path.exists(os.path.join(out, INC.GATE_RECORD))
    shutil.rmtree(out)
    all_nights(F)
    with excluded(), Patch((INC, 'hour_attempts', lambda label, lst, cfg=None: [])):
        _a, r, rc, txt = _run(out, argv + ['--inc-parents', tmp('other_parents')])
        assert [(u.name, u.status) for u in r.units] == [(f'{LABEL}.{INC.STAGE_GATE}', 'refused')], txt
        assert r.units[0].reason.startswith('D-I12'), r.units[0].reason
        shutil.rmtree(out)
        _a, r, rc, txt = _run(out, argv + ['--inc-parents', os.path.join(F, '_parents')])
        assert [u.status for u in r.units] == ['done', 'no-input'] and rc == record.EXIT_NO_INPUT, \
            [(u.name, u.status, u.reason) for u in r.units]
        st = json.load(open(os.path.join(out, INC.GATE_RECORD)))
        assert st['frozen_records'] == {'V_sb': os.path.join(F, 'source_catalogs_V_sb', DB.FROZEN_RECORD)}, st
        write_rec(out, f'{LABEL}.preflight')                     # an earlier attempt's done unit: --resume or a new directory
        _a, r, rc, txt = _run(out, argv)
        assert r.units[0].status == 'refused' and '--resume' in r.units[0].reason, r.units[0].reason
        _a, r, rc, txt = _run(out, argv + ['--resume'])
        assert [u.status for u in r.units] == ['done', 'no-input'], [(u.name, u.status, u.reason) for u in r.units]


def test_the_all_nights_pass_refuses_a_deep_run_that_is_not_converted():
    """OPTB_CATALOG_PLAN 2c, the review's R3a: the option B all-nights pass (catalog_conform.MODE 'check', the
    --group-new-state route of FIRST_RUN) on a deep run serve converts but has not converted (a run in the deep
    served-run root, no pointer) REFUSES before any unit, naming the convert (deep_chain.unconverted_refusal); its dry
    form says so. Not refused: its work directory, a night pass, MODE 'remove' (production's in-place pass), a run no
    serve converts (a test or parity --out). Review of #278, R3-1: ANY path to a run of the root refuses alike - the
    real directory a root entry links to (Run_P3S5 -> /fast/gh/main/phase3/Run_P3S5), another link to a root run, the
    root reached through a link - and takes the same writer lock."""
    from exopipe.phase3.lib.catalog import deep_chain as DC
    from exopipe.phase3.lib.serve import deep as SD
    from exopipe.phase3.lib.serve import versions
    root = tmp('unconverted')
    U = os.path.join(root, f'Run_{LABEL}')
    os.makedirs(U)
    want = (f"the all-nights deep pass (catalog_conform.MODE 'check', option B) writes {U}, a deep run that is not "
            f"converted - convert first: exopipe3 serve --tier deep --run {LABEL} --stages convert; without it the "
            f"pass rewrites the served run in place")
    assert SD.CONVERT_FIRST.format(label=LABEL) in want
    W = os.path.join(root, f'Run_{LABEL}{versions._suffix()}', versions.WORK, f'Run_{LABEL}')
    os.makedirs(W)
    assert versions.work_root(W) and not versions.convertible(W)   # no versions root or writer lock lies beside it
    other = os.path.join(tmp('unconverted_scratch'), f'Run_{LABEL}')
    os.makedirs(other)
    with Patch((CFG.paths, 'TRANSIENTS_ROOT', root), (CFG.catalog_conform, 'MODE', 'check')):
        assert DC.unconverted_refusal(U, LABEL) == want, DC.unconverted_refusal(U, LABEL)
        assert DC.unconverted_refusal(U, LABEL, night=NIGHT) is None
        assert DC.unconverted_refusal(W, LABEL) is None                         # the work directory: the pass's place
        assert DC.unconverted_refusal(other, LABEL) is None                     # no serve converts it
        with Patch((CFG.catalog_conform, 'MODE', 'remove')):
            assert DC.unconverted_refusal(U, LABEL) is None
        # R3-1: a second path to a run of the root. L2: the root entry links to a real directory outside the root (as
        # Run_P3S5); L3: a real directory in the root, reached through a link elsewhere and through a link to the root
        real2 = os.path.join(tmp('unconverted_real'), 'Run_L2')
        os.makedirs(real2)
        os.symlink(real2, os.path.join(root, 'Run_L2'))
        os.makedirs(os.path.join(root, 'Run_L3'))
        alias = os.path.join(tmp('unconverted_alias'), 'Run_L3')
        os.symlink(os.path.join(root, 'Run_L3'), alias)
        rlink = tmp('unconverted_rootlink') + '_root'
        os.symlink(root, rlink)
        for lab, out, via in (('L2', real2, os.path.join(root, 'Run_L2')), ('L3', alias, os.path.join(root, 'Run_L3')),
                              ('L3', os.path.join(rlink, 'Run_L3'), os.path.join(root, 'Run_L3'))):
            got = DC.unconverted_refusal(out, lab)
            assert got and got.startswith(f"the all-nights deep pass (catalog_conform.MODE 'check', option B) writes "
                                          f"{out}, a deep run that is not converted - convert first: exopipe3 serve "
                                          f"--tier deep --run {lab} --stages convert"), (out, got)
            assert DC.unconverted_refusal(via, lab), via
            assert versions.writer_lock_of(out) == versions.writer_lock_of(via) is not None, (out, via)
        assert DC.unconverted_refusal(other, LABEL) is None and versions.writer_lock_of(other) is None
        argv = ['--tier', 'deep', '--run', LABEL, '--group-new-state']
        a = parsed('catalog', argv + ['--out', U])
        r = record.Run('catalog', ['exopipe3', 'catalog'] + argv, U, CFG)
        msg = raises(record.Refusal, DC.DeepRun(a, r, ['preflight', 'harvest']).execute)
        assert msg == want + ' - nothing done', msg
        assert not r.units and not os.listdir(U), (r.units, os.listdir(U))
        buf = io.StringIO()
        r = record.Run('catalog', ['exopipe3', 'catalog'] + argv, U, CFG, dry_run=True)
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                DC.run(a, r, ['preflight', 'harvest'])
        except Exception as e:                      # noqa: BLE001 - its later reads need a world; its head is read
            buf.write(f'\n(plan raised {type(e).__name__})')
        assert f'  WOULD REFUSE: {want}' in buf.getvalue(), buf.getvalue()[-2000:]
        assert not os.listdir(U), os.listdir(U)
        ran = []
        stand_in = (lambda self: ran.append(self.U) or argparse.Namespace(status='done', name='preflight', reason=None))
        with Patch((DC.DeepRun, 'take_lock', lambda self: None), (DC.DeepRun, 'release_lock', lambda self: None),
                   (DC.DeepRun, 'skip_if_valid', lambda self, *a: False), (DC.DeepRun, 'st_preflight', stand_in)):
            for out in (W, other):
                a = parsed('catalog', argv + ['--out', out])
                DC.DeepRun(a, record.Run('catalog', ['exopipe3', 'catalog'] + argv, out, CFG), ['preflight']).execute()
            with Patch((CFG.catalog_conform, 'MODE', 'remove')):
                DC.DeepRun(parsed('catalog', argv + ['--out', U]),
                           record.Run('catalog', ['exopipe3', 'catalog'] + argv, U, CFG), ['preflight']).execute()
        assert ran == [W, other, U], ran        # the work directory, a scratch run, MODE 'remove': the stages run


# ---------------------------------------------------------------------------------------------------------------------
# (d) the view unit and (e) the deep night view
# ---------------------------------------------------------------------------------------------------------------------

class _Refused(Exception):
    pass


class _Unit:
    def __init__(self):
        self.meta, self.notes, self.items, self.checks = {}, [], [], []

    def refuse(self, why):
        raise _Refused(why)

    def refuse_item(self, path, reason, gate=None):
        self.items.append((path, reason, gate))

    def note(self, m):
        self.notes.append(m)

    def check(self, *a, **k):
        self.checks.append((a, k))

    def add_input(self, *a, **k):
        pass

    def add_output(self, *a, **k):
        pass


class _RunR:
    resume = False


LED_HDR = ['lst', 'band', 'stokes', 'date', 'pix_x', 'pix_y', 'final']


def attempt(root, node, cell, st, att, nights=(OTHER, NIGHT), rules='once-in-search'):
    """A published deep attempt <root>/<low>_collect_<node>/attempts/<cell>_<S>_<att> with the run directory's records (one
    row per night), a refusal file, two candidate directories and (unless rules is None) its rules record."""
    lst, band = cell.split('_', 1)
    d = os.path.join(root, f'{LOW}_collect_{node}', 'attempts', f'{cell}_{st}_{att}')
    rd = NV.run_dir(d, LABEL)
    os.makedirs(rd)
    wcsv(os.path.join(rd, 'v_deep_ledger.csv'), LED_HDR, [[lst, band, st, n, 10, 10, 1] for n in nights])
    wcsv(os.path.join(rd, 'master_catalog.csv'), CAT_HDR,
         [[f'{st}D_{lst}_{n}_{band}_0000', lst, band, st, n, '60.0', '40.0', '9.0'] for n in nights])
    wcsv(os.path.join(rd, 'v_deep_images.csv'), ['lst', 'band', 'stokes', 'date'], [[lst, band, st, n] for n in nights])
    wcsv(os.path.join(rd, 'frame_noise.csv'), ['lst', 'band', 'stokes', 'date', 'noise'], [[lst, band, st, n, 0.01] for n in nights])
    os.makedirs(os.path.join(rd, 'refusals'))
    with open(os.path.join(rd, 'refusals', f'{cell}.csv'), 'w') as f:
        f.writelines(f'{lst},{band},{n},daytime\n' for n in nights)
    with open(os.path.join(rd, 'refusals', 'COLUMNS.csv'), 'w') as f:      # deep_search._refusal_columns: no night
        f.write('file_suffix,columns\n_daytime_excluded.csv,"lst,scope,date,stokes,reason,attempt"\n')
    for n in nights:
        os.makedirs(os.path.join(rd, 'candidates', f'{st}D_{lst}_{n}_{band}_0'))
    os.makedirs(os.path.join(d, f'Run_{LABEL}', 'vresid'))           # the searched frames (linked by the view)
    for e in DP_LINKS:
        os.makedirs(os.path.join(root, f'{LOW}_collect_{node}', e), exist_ok=True)
    if rules:
        RR.write_attempt_rules(d, rules)
    return dict(cell=cell, stokes=st, node=node, att=att, dir=d)


DP_LINKS = ('v110_products', 'parent_catalogs')


def test_the_view_refuses_attempts_outside_the_in_search_rules_and_refuses_cells_without_parents():
    root = tmp('view_unit')
    st = dict(lst=LST, night=NIGHT, label=LABEL, parent_dir=os.path.join(root, 'parents'))
    atts = [attempt(root, 'nodeA', f'{LST}_46MHz', 'V', '20261201T000000', rules=None),
            attempt(root, 'nodeA', f'{LST}_50MHz', 'V', '20261201T000000')]
    from exopipe.phase3.lib.search import deep_step as DS
    adopt_root = tmp('adopt')                # search_run.ADOPT_ROOT (never production's)
    with Patch((INC, 'hour_attempts', lambda label, lst, cfg=None: atts),
               (DP, 'parents_missing', lambda par, coadd, why=None: ([], [])),
               (CFG.search_run, 'ADOPT_ROOT', adopt_root)):
        out = tmp('view_out1')
        msg = raises(_Refused, INC._view, _RunR(), _Unit(), st, out, CFG)
        assert msg.startswith('D-I10 1 of the 2 published attempts') and DS.ADOPT_STAGE in msg, msg
        assert INC.FIRST_RUN not in msg, msg     # option B: the adopt stage named alone, not FIRST_RUN
        assert not os.path.exists(os.path.join(out, INC.VIEW_DIR))
        # option B: the same archived attempt with its adoption overlay passes D-I10 (conform_check.rules_findings)
        ov = os.path.join(adopt_root, os.path.basename(atts[0]['dir']))
        os.makedirs(ov)
        held = CC._overlay_paths_held(atts[0]['dir'])   # the records the adopt stage writes in the overlay, not
        for rel in held:                                 # in the archived attempt (one holding them refuses)
            os.makedirs(os.path.dirname(os.path.join(ov, rel)), exist_ok=True)
            shutil.move(os.path.join(atts[0]['dir'], rel), os.path.join(ov, rel))
        with open(os.path.join(ov, RR.RULES_RECORD), 'w') as f:
            json.dump({'rules': 'adopted', 'version': RR.ADOPTED_VERSION}, f)
        with open(os.path.join(ov, RR.ADOPTION_RECORD), 'w') as f:
            json.dump(dict(archived_attempt=atts[0]['dir'],
                           archived_sha1={k: RR.file_sha1(p) for k, p in RR.archived_records(atts[0]['dir']).items()},
                           overlay=ov, overlay_sha1={k: RR.file_sha1(os.path.join(ov, k)) for k in RR.overlay_files(ov)
                                                     if k != RR.ADOPTION_RECORD},
                           adopted_nights={'V': [OTHER, NIGHT]}, code_commit='0123abcd', reproduction={}), f)
        assert held and CC.rules_findings(atts) == [], (held, CC.rules_findings(atts))
        for rel in held:
            shutil.move(os.path.join(ov, rel), os.path.join(atts[0]['dir'], rel))
        shutil.rmtree(ov)
    RR.write_attempt_rules(atts[0]['dir'], 'once-in-search')

    def missing(par, coadd, why=None):
        if why is not None:
            why[f'{LST}_46MHz'] = 'no catalogue on the current master'
        return [f'{LST}_46MHz', f'{LST}_50MHz'], [f'{LST}_46MHz']
    with Patch((INC, 'hour_attempts', lambda label, lst, cfg=None: atts), (DP, 'parents_missing', missing)):
        out, u = tmp('view_out2'), _Unit()
        view = INC._view(_RunR(), u, st, out, CFG)
        assert [(it[2], it[1].split(':')[0]) for it in u.items] == [('D-I11', f'D-I11 {LST}_46MHz')], u.items
        man = json.load(open(os.path.join(view, NV.MANIFEST)))
        assert sorted(man['attempts']) == [f'{LST}_50MHz_V'] and u.meta['cells_refused'] == [f'{LST}_46MHz'], man
        assert u.meta['night_rows'] == dict(detections=1, images=1), u.meta
        u2 = _Unit()
        msg = raises(_Refused, INC._view, _RunR(), u2, st, out, CFG)          # a view is built once (or reused with --resume)
        assert 'a view is built once' in msg, msg
        rr = _RunR()
        rr.resume = True
        assert INC._view(rr, u2, st, out, CFG) == view and u2.notes and 'reused' in u2.notes[0]
        assert u2.items == u.items and u2.meta['cells_refused'] == [f'{LST}_46MHz'], (u2.items, u2.meta)   # D-I11 again
        # the all-nights pass holds the night already: every image row of the view among its rows - no input; some - refuses
        F_ = dict(st, frozen_from='/F')
        both = [[LST, '50MHz', 'V', NIGHT], [LST, '46MHz', 'V', NIGHT]]
        assert 'never appended a second time' in raises(record.NoInput, INC._view, rr, _Unit(), dict(F_, in_frozen=both), out,
                                                        CFG)
        msg = raises(_Refused, INC._view, rr, _Unit(), dict(F_, in_frozen=both[1:]), out, CFG)
        assert 'partly in the all-nights pass' in msg and f"('{LST}', '50MHz', 'V', '{NIGHT}')" in msg, msg
        os.remove(os.path.join(out, INC.VIEW_REFUSED))                    # a view without its refusal record is not reused
        assert 'holds no record of its refused cells' in raises(_Refused, INC._view, rr, _Unit(), st, out, CFG)


def test_the_harvest_names_the_attempts_of_the_view():
    """The harvest compares the attempts production's p3s3_sources.py names (cell, Stokes, node and time; the module prints no
    directory) with the night view's: under the view, also while the collect root holds the attempt of the same name."""
    from exopipe.phase3.lib.catalog import deep_chain as DC
    root = tmp('hv')
    atts = [attempt(root, 'nodeA', f'{LST}_46MHz', 'V', '20261201T000000')]
    view = os.path.join(tmp('hv_out'), 'view')
    NV.build_deep(atts, view, LABEL, NIGHT)
    envs = []

    def sources(script, argv, env=None, log=None, **k):
        envs.append(env['P3S3_COLLECT_ROOTS'])
        with open(log, 'w') as f:
            f.write(f'{LST}_46MHz V nodeA 20261201T000000 harvested\n')
        return argparse.Namespace(rc=0, tail='')
    with Patch((CFG.catalog, 'COLLECT_ROOTS', (root,)), (DC.legacy, 'run', sources),
               (DC.DeepRun, 'script', lambda self, n: n)):
        for night, want in ((NIGHT, NV.deep_attempt_view(view, LOW, atts[0])), (None, atts[0]['dir'])):
            d = object.__new__(DC.DeepRun)
            d.cfg, d.label, d.U, d.night, d.view_root = CFG, LABEL, root, night, view if night else None
            got = [a['dir'] for a in d.attempts(root)]
            assert [os.path.realpath(x) for x in got] == [os.path.realpath(want)], (night, got)
    assert envs == [view, root], envs


def test_the_deep_view_cuts_each_attempt_to_the_night_and_names_them_in_its_state():
    root = tmp('dv')
    atts = [attempt(root, 'nodeA', f'{LST}_46MHz', 'V', '20261201T000000'),
            attempt(root, 'nodeA', f'{LST}_46MHz', 'I', '20261201T000001'),
            attempt(root, 'nodeB', f'{LST}_50MHz', 'V', '20261202T000000')]
    part = os.path.join(NV.run_dir(atts[0]['dir'], LABEL), 'refusals', 'COLUMNS.csv.part12345')
    with open(part, 'w') as f:                # a crashed deep_search._refusal_columns: its temporary file
        f.write('file_suffix,columns\n')
    view = os.path.join(tmp('dv_out'), 'view')
    rec = NV.build_deep(atts, view, LABEL, NIGHT)
    assert rec['kind'] == 'deep' and rec['rows']['master_catalog.csv'] == [6, 3], rec['rows']
    ok, n, detail = NV.verify_deep(view)
    assert ok, detail
    a = atts[0]
    v = NV.deep_attempt_view(view, LOW, a)
    assert not os.path.lexists(os.path.join(NV.run_dir(v, LABEL), 'refusals', os.path.basename(part)))   # left out
    rows = list(csv.DictReader(open(os.path.join(NV.run_dir(v, LABEL), 'master_catalog.csv'))))
    assert [r['date'] for r in rows] == [NIGHT], rows
    assert open(os.path.join(NV.run_dir(v, LABEL), 'refusals', f'{a["cell"]}.csv')).read() == f'{LST},46MHz,{NIGHT},daytime\n'
    assert sorted(os.listdir(os.path.join(NV.run_dir(v, LABEL), 'candidates'))) == [f'VD_{LST}_{NIGHT}_46MHz_0']
    cols_v, cols_s = (os.path.join(NV.run_dir(x, LABEL), 'refusals', 'COLUMNS.csv') for x in (v, a['dir']))
    assert os.path.islink(cols_v) and os.readlink(cols_v) == cols_s      # the refusal column names: linked, not cut
    assert os.path.islink(os.path.join(v, f'Run_{LABEL}')) and os.path.islink(os.path.join(v, RR.RULES_RECORD))
    for node in ('nodeA', 'nodeB'):
        for e in DP_LINKS:
            assert os.path.realpath(os.path.join(view, f'{LOW}_collect_{node}', e)) == \
                os.path.realpath(os.path.join(root, f'{LOW}_collect_{node}', e))
    assert open(os.path.join(view, NV.STATE, 'published_V.csv')).read() == \
        f'{LST}_46MHz,nodeA,20261201T000000\n{LST}_50MHz,nodeB,20261202T000000\n'
    # production's p3s3_sources.py names exactly the view's attempts from the view's state (the merge's read)
    if os.path.exists(PROD_SOURCES):
        env = dict(os.environ, P3S_LABEL=LABEL, P3S3_STATE_DIR=os.path.join(view, NV.STATE), P3S3_COLLECT_ROOTS=view)
        r = subprocess.run([sys.executable, PROD_SOURCES, 'V', 'I'], env=env, capture_output=True, text=True, check=True)
        got = {(x['cell'], x['stokes']): os.path.realpath(x['dir']) for x in DP.parse_sources_output(r.stdout, LABEL, [view])}
        assert got == {(x['cell'], x['stokes']): os.path.realpath(NV.deep_attempt_view(view, LOW, x)) for x in atts}, got
    os.remove(cols_v)                                                     # ... and a copy in its place is a defect
    shutil.copyfile(cols_s, cols_v)
    ok, _n, detail = NV.verify_deep(view)
    assert not ok and 'refusals/COLUMNS.csv: not a link' in detail, detail
    os.remove(cols_v)
    os.symlink(cols_s, cols_v)
    assert NV.verify_deep(view)[0]
    # its content test finds a changed row
    p = os.path.join(NV.run_dir(v, LABEL), 'frame_noise.csv')
    open(p, 'a').write(f'{LST},46MHz,V,{OTHER},0.01\n')
    ok, _n, detail = NV.verify_deep(view)
    assert not ok and 'frame_noise.csv' in detail, detail
    # refusals: an attempt twice, a bad layout, a node in two roots, an existing view
    root2 = tmp('dv2')
    b = attempt(root2, 'nodeA', f'{LST}_59MHz', 'V', '20261203T000000')
    for bad, words in (([atts[0], dict(atts[0])], 'given twice'), ([dict(atts[0], node='nodeC')], 'is not <root>'),
                       ([atts[0], b], 'two collect roots'), (atts, 'exists')):
        dst = view if words == 'exists' else os.path.join(tmp('dv_bad'), 'view')
        msg = raises(NV.ViewRefusal, NV.build_deep, bad, dst, LABEL, NIGHT)
        assert words in msg, (words, msg)
        assert words == 'exists' or not os.path.exists(dst)


def _strip_night(path, night):
    """Remove the rows of ``night`` from a record file (header kept)."""
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    wcsv(path, rows[0], [r for r in rows[1:] if r[rows[0].index('date')][:10] != night])


def test_the_night_view_leaves_out_attempts_without_a_frame_of_the_night():
    root = tmp('gap')
    keep = attempt(root, 'nodeA', f'{LST}_46MHz', 'V', '20261201T000000')            # frames of both nights
    arch = attempt(root, 'nodeA', f'{LST}_46MHz', 'I', '20261201T000001', nights=(OTHER,))   # never appended the night
    fno = attempt(root, 'nodeB', f'{LST}_50MHz', 'V', '20261202T000000')            # a frame-noise row of the night
    _strip_night(os.path.join(NV.run_dir(fno['dir'], LABEL), 'v_deep_images.csv'), NIGHT)
    lone = attempt(root, 'nodeC', f'{LST}_59MHz', 'I', '20261203T000000', nights=(OTHER,))   # its node holds no frame
    other = attempt(root, 'nodeB', f'{LST}_59MHz', 'V', '20261203T000001')          # rows of the night of Stokes I only
    for e in NV.DEEP_FRAME_RECORDS:
        p = os.path.join(NV.run_dir(other['dir'], LABEL), e)
        rows = list(csv.reader(open(p, newline='')))
        wcsv(p, rows[0], [r[:2] + ['I'] + r[3:] if r[3] == NIGHT else r for r in rows[1:]])
    atts = [keep, arch, fno, lone, other]
    assert {k: NV.has_frame(a['dir'], LABEL, NIGHT, a['stokes']) for k, a in zip('kafl', atts)} == \
        dict(k=True, a=False, f=True, l=False), 'fixtures'
    view = os.path.join(tmp('gap_out'), 'view')
    rec = NV.build_deep(atts, view, LABEL, NIGHT)
    left = {f'{LST}_46MHz_I', f'{LST}_59MHz_I', f'{LST}_59MHz_V'}
    assert set(rec['left_out']) == left and set(rec['attempts']) == {f'{LST}_46MHz_V', f'{LST}_50MHz_V'}, rec
    assert all(v['why'] == NV.NO_FRAME and v['dir'] == os.path.abspath(a['dir'])
               for a in atts for k, v in rec['left_out'].items() if k == f'{a["cell"]}_{a["stokes"]}')
    assert open(os.path.join(view, NV.STATE, 'published_I.csv')).read() == ''
    assert open(os.path.join(view, NV.STATE, 'published_V.csv')).read() == \
        f'{LST}_46MHz,nodeA,20261201T000000\n{LST}_50MHz,nodeB,20261202T000000\n'
    assert not any(os.path.lexists(NV.deep_attempt_view(view, LOW, a)) for a in (arch, lone, other))
    assert not os.path.lexists(os.path.join(view, f'{LOW}_collect_nodeC'))      # no viewed attempt there: no links
    assert rec['rows']['v_deep_images.csv'][1] == 1 and rec['rows']['frame_noise.csv'][1] == 2, rec['rows']
    ok, _n, detail = NV.verify_deep(view)
    assert ok and f'3 left out ({NV.NO_FRAME})' in detail, detail
    man_p = os.path.join(view, NV.MANIFEST)
    man = json.load(open(man_p))

    def fails(m, words):
        json.dump(m, open(man_p, 'w'))
        ok, _n, detail = NV.verify_deep(view)
        json.dump(man, open(man_p, 'w'))
        assert not ok and words in detail, (words, detail)
    fails({k: v for k, v in man.items() if k != 'left_out'}, 'no readable deep')
    fails(dict(man, left_out=[]), 'left_out is not an object')
    fails(dict(man, left_out=sorted(man['left_out'])), 'left_out is not an object')
    fails(dict(man, left_out=dict(man['left_out'], **{f'{LST}_46MHz_V': dict(man['left_out'][f'{LST}_46MHz_I'],
                                                                             cell=f'{LST}_46MHz', stokes='V')})),
          'viewed or misnamed')
    fails(dict(man, left_out={k: dict(v, why='other') for k, v in man['left_out'].items()}), 'viewed or misnamed')
    fails(dict(man, mode='without'), 'left out in mode without')
    assert NV.verify_deep(view)[0]
    # a left-out attempt in the view's tree
    os.makedirs(NV.deep_attempt_view(view, LOW, arch))
    ok, _n, detail = NV.verify_deep(view)
    assert not ok and "in the view's tree" in detail, detail
    os.rmdir(NV.deep_attempt_view(view, LOW, arch))
    # a left-out attempt that holds a frame of the night now (read again from its own directory)
    p = os.path.join(NV.run_dir(arch['dir'], LABEL), 'v_deep_images.csv')
    before = open(p, newline='').read()
    open(p, 'a', newline='').write(f'{LST},46MHz,I,{NIGHT}\r\n')
    ok, _n, detail = NV.verify_deep(view)
    assert not ok and 'holds a frame of the night now' in detail, detail
    open(p, 'w', newline='').write(before)
    # a viewed attempt whose job and view no longer hold a frame of the night (the job's cut still matches)
    assert NV.verify_deep(view)[0]
    for e in NV.DEEP_FRAME_RECORDS:
        for d in (fno['dir'], NV.deep_attempt_view(view, LOW, fno)):
            _strip_night(os.path.join(NV.run_dir(d, LABEL), e), NIGHT)
    ok, _n, detail = NV.verify_deep(view)
    assert not ok and 'viewed without a frame of the night' in detail and '; 1 defects' in detail, detail
    # mode without: nothing left out
    v2 = os.path.join(tmp('gap_out2'), 'view')
    rec2 = NV.build_deep(atts, v2, LABEL, NIGHT, mode='without')
    assert rec2['left_out'] == {} and len(rec2['attempts']) == 5 and NV.verify_deep(v2)[0], rec2['left_out']
    # no attempt with a frame of the night: NoFrame, nothing written
    v3 = os.path.join(tmp('gap_out3'), 'view')
    try:
        NV.build_deep([arch, lone], v3, LABEL, NIGHT)
        raise AssertionError('no NoFrame')
    except NV.NoFrame as e:
        assert set(e.left_out) == {f'{LST}_46MHz_I', f'{LST}_59MHz_I'} and NV.NO_FRAME in str(e), (e.left_out, str(e))
    assert not os.path.lexists(v3)
    # a frame record without a stokes column refuses
    p = os.path.join(NV.run_dir(lone['dir'], LABEL), 'frame_noise.csv')
    wcsv(p, ['lst', 'band', 'date', 'noise'], [[LST, '59MHz', NIGHT, 0.01]])
    assert 'no `stokes` column' in raises(NV.ViewRefusal, NV.frame_stokes, lone['dir'], LABEL, NIGHT)
    assert 'no `stokes` column' in raises(NV.ViewRefusal, NV.build_deep, [keep, lone], os.path.join(tmp('gap4'), 'v'),
                                          LABEL, NIGHT)


def test_the_view_unit_leaves_out_attempts_without_a_frame_and_ends_no_input_without_any():
    root = tmp('gap_unit')
    st = dict(lst=LST, night=NIGHT, label=LABEL, parent_dir=os.path.join(root, 'parents'))
    atts = [attempt(root, 'nodeA', f'{LST}_50MHz', 'V', '20261201T000000'),
            attempt(root, 'nodeA', f'{LST}_59MHz', 'I', '20261201T000001', nights=(OTHER,))]
    with Patch((INC, 'hour_attempts', lambda label, lst, cfg=None: atts),
               (DP, 'parents_missing', lambda par, coadd, why=None: ([], []))):
        out, u = tmp('gap_unit_out'), _Unit()
        view = INC._view(_RunR(), u, st, out, CFG)
        man = json.load(open(os.path.join(view, NV.MANIFEST)))
        assert sorted(man['attempts']) == [f'{LST}_50MHz_V'] and sorted(man['left_out']) == [f'{LST}_59MHz_I'], man
        assert u.meta['no_frame_of_night'] == [f'{LST}_59MHz_I'], u.meta
        assert u.meta['night_rows'] == dict(detections=1, images=1), u.meta
        assert any(NV.NO_FRAME in n and f'{LST}_59MHz_I' in n for n in u.notes), u.notes
        assert [a[1] for a, _k in u.checks if a[0] == 'night-view.content'] == [True], u.checks
        rr = _RunR()
        rr.resume = True
        u2 = _Unit()
        assert INC._view(rr, u2, st, out, CFG) == view and u2.meta['no_frame_of_night'] == [f'{LST}_59MHz_I'], u2.meta
        # --resume resolves the hour again: a new 59MHz_I attempt holding the night, published after the view was
        # built, refuses the reuse (the view left the old one out: its rows would be lost); so does a cell published
        # since and an attempt gone; the same attempts again: reused
        old = atts[1]
        atts[1] = attempt(root, 'nodeA', f'{LST}_59MHz', 'I', '20261201T000003')
        assert NV.has_frame(atts[1]['dir'], LABEL, NIGHT, 'I')
        msg = raises(_Refused, INC._view, rr, _Unit(), st, out, CFG)
        assert msg.startswith(f'--resume: 1 (cell, Stokes) of {LST} resolve now to attempts other than') \
            and '20261201T000001' in msg and '20261201T000003' in msg, msg
        atts[1] = old
        atts.append(attempt(root, 'nodeB', f'{LST}_64MHz', 'V', '20261201T000004'))
        assert f"{LST}_64MHz" in raises(_Refused, INC._view, rr, _Unit(), st, out, CFG)
        del atts[1:]
        assert f"{LST}_59MHz" in raises(_Refused, INC._view, rr, _Unit(), st, out, CFG)
        atts.append(old)
        assert INC._view(rr, _Unit(), st, out, CFG) == view
        # a view that refused a cell (D-I11, no parent catalog): --resume over the same hour reuses it, the refused
        # cell's attempt apart, and records the refusal again
        atts.append(attempt(root, 'nodeB', f'{LST}_73MHz', 'V', '20261201T000006'))
        out2 = tmp('gap_unit_out2')
        with Patch((DP, 'parents_missing', lambda par, coadd, why=None: ([], [f'{LST}_73MHz']))):
            view2 = INC._view(_RunR(), _Unit(), st, out2, CFG)
        u4 = _Unit()
        assert INC._view(rr, u4, st, out2, CFG) == view2 and u4.meta['cells_refused'] == [f'{LST}_73MHz'] \
            and [it[2] for it in u4.items] == ['D-I11'], (u4.meta, u4.items)
        del atts[2:]
        # no attempt with a frame of the night: no-input, no view, the attempts named, a cell without a parent catalog
        # refused (D-I11) and recorded
        atts[0] = attempt(root, 'nodeA', f'{LST}_46MHz', 'V', '20261201T000002', nights=(OTHER,))
        atts.append(attempt(root, 'nodeB', f'{LST}_73MHz', 'V', '20261201T000005'))
        out3, u3 = tmp('gap_unit_out3'), _Unit()
        with Patch((DP, 'parents_missing', lambda par, coadd, why=None: ([], [f'{LST}_73MHz']))):
            msg = raises(record.NoInput, INC._view, _RunR(), u3, st, out3, CFG)
        assert NV.NO_FRAME in msg and f'the night {NIGHT} of {LST}' in msg, msg
        assert u3.meta['no_frame_of_night'] == [f'{LST}_46MHz_V', f'{LST}_59MHz_I'], u3.meta
        assert u3.meta['cells_refused'] == [f'{LST}_73MHz'] and [it[2] for it in u3.items] == ['D-I11'], \
            (u3.meta, u3.items)
        assert not os.path.lexists(os.path.join(out3, INC.VIEW_DIR))


# ---------------------------------------------------------------------------------------------------------------------
# (f) the frozen pulsar evidence
# ---------------------------------------------------------------------------------------------------------------------

PSR = 'PSR JTEST+4000'


class FakeG:
    @staticmethod
    def deep_target_beam(lst, band, date, stokes):
        return 2.0


class FakeLOC:
    """The localization's estimator as the pulsar rule reads it: inverse-variance mean, its error, the reduced chi-square."""
    class _SP:
        @staticmethod
        def active():
            return False

    SYS_SCALE = {}

    class A:
        @staticmethod
        def band_class(b):
            return 'mid'

        @staticmethod
        def sys_arcmin(b, el):
            return 0.5

    @staticmethod
    def elev(lst, ra, dec):
        return 60.0

    @staticmethod
    def beam_as(b):
        return 1200.0

    @staticmethod
    def combine(dl, frame=False):
        w = [1.0 / d['sig'] ** 2 for d in dl]
        W = sum(w)
        return (sum(x * d['ra'] for x, d in zip(w, dl)) / W, sum(x * d['dec'] for x, d in zip(w, dl)) / W, W ** -0.5, len(dl))

    @staticmethod
    def consistency(dl, ra, dec, frame=False):
        c = sum((((d['ra'] - ra) * math.cos(math.radians(dec))) ** 2 + (d['dec'] - dec) ** 2) * 3600 ** 2 / d['sig'] ** 2
                for d in dl)
        return c / max(1, 2 * len(dl) - 2)


EXEMPT = f'[el50-90] table-exempt: ATNF pulsar {PSR} is the parent'
CUT = f'[el50-90] table: ATNF pulsar {PSR} within 1 beam NOT exempting'


def det(i, night, st, cut, dra=0.0):
    r = dict(cand_id=f'{st}D_{LST}_{night}_46MHz_{i:04d}', lst=LST, band='46MHz', stokes=st, date=night,
             ra=repr(60.0 + dra), dec='40.0', snr='20.0')
    return r, (cut, CUT if cut else EXEMPT)


def both_passes(rows, psr, excl=()):
    """(the night's rows' table decisions after the all-nights pass over every row, the same after the night pass over the
    night's rows with the evidence the all-nights pass recorded of the other nights, the night pass's groups)."""
    raw = [r for r, _c in rows]
    cut = {i: c for i, (_r, c) in enumerate(rows)}
    day = {(r['stokes'], r['lst'], r['band'], r['date']): '' for r in raw}
    xf = (lambda r: r['date'][:10] in excl)
    full = dict(cut)
    RR.pulsar_consistency(raw, full, day, xf, FakeG, FakeLOC, psr)
    ev = [e for e in CC.evidence_rows(raw, cut, day, FakeG, FakeLOC, psr) if e['date'] != NIGHT]
    p = os.path.join(tmp('evidence'), CC.PULSAR_EVIDENCE)
    wcsv(p, CC.EVIDENCE_COLS, [[e[c] for c in CC.EVIDENCE_COLS] for e in ev])
    evidence = CC.read_evidence(p)
    mine = [i for i, r in enumerate(raw) if r['date'] == NIGHT]
    nraw = [raw[i] for i in mine]
    ncut = {k: cut[i] for k, i in enumerate(mine)}
    groups = []
    RR.pulsar_consistency(nraw, ncut, day, xf, FakeG, FakeLOC, psr, groups_out=groups, evidence=evidence)
    return [full[i] for i in mine], [ncut[k] for k in range(len(mine))], groups, len(nraw), evidence


def test_the_night_pass_with_frozen_evidence_gives_the_nights_rows_the_all_nights_verdicts():
    psr_on = {PSR: (60.0, 40.0)}
    # a rescue across epochs: the night's table-cut detection joins two other nights' exempted ones on the pulsar
    rows = [det(0, NIGHT, 'V', True, 0.001), det(1, OTHER, 'V', False), det(2, '2025-10-12', 'V', False, -0.001)]
    full, night, groups, n0, ev = both_passes(rows, psr_on)
    assert len(ev) == 2 and full == night and night[0][0] is False and 'pulsar-consistent' in night[0][1], (full, night)
    assert any(any(i >= n0 for i in g[1]) for g in groups), groups           # the evidence joined a group ...
    assert all(i < n0 or i - n0 < len(ev) for g in groups for i in g[1])     # ... and takes no verdict (not in the cut map)
    # exclusion is absolute: the other nights excluded now - neither pass groups them, the cut stands in both
    full, night, groups, _n0, _ev = both_passes(rows, psr_on, excl=(OTHER, '2025-10-12'))
    assert full == night and night[0][0] is True and not groups, (full, night, groups)
    # a removal within the night's epoch: two exempted detections of the night (V and I), the pulsar 1 degree away
    rows = [det(0, NIGHT, 'V', False), det(1, NIGHT, 'I', False, 0.0001), det(2, OTHER, 'V', False)]
    full, night, groups, n0, _ev = both_passes(rows, {PSR: (60.0, 41.0)})
    assert full == night and all(c is True and 'inconsistent' in t for c, t in night), (full, night)
    # without a detection of the night near a pulsar, the evidence alone forms no group
    rows = [det(0, NIGHT, 'V', False, 3.0), det(1, OTHER, 'V', False), det(2, '2025-10-12', 'V', False)]
    _full, night, groups, _n0, _ev = both_passes(rows, psr_on)
    assert not groups and night == [(False, EXEMPT)], (groups, night)


# ---------------------------------------------------------------------------------------------------------------------
# (g) the order of nights, the registry and the lock
# ---------------------------------------------------------------------------------------------------------------------

def test_the_delta_input_does_not_depend_on_the_order_nights_arrive():
    d = tmp('order')
    base = os.path.join(d, 'F.csv')
    wcsv(base, CAT_HDR, [[f'VD_{LST}_{OTHER}_46MHz_0001', LST, '46MHz', 'V', OTHER, '60', '40', '9'],
                         [f'VD_{LST}_{OTHER}_46MHz_0000', LST, '46MHz', 'V', OTHER, '61', '40', '9']])
    n1, n2 = os.path.join(d, 'n1.csv'), os.path.join(d, 'n2.csv')
    wcsv(n1, CAT_HDR, [[f'VD_{LST}_2025-10-15_46MHz_0000', LST, '46MHz', 'V', '2025-10-15', '60', '40', '9']])
    wcsv(n2, CAT_HDR, [['VD_05h_2025-10-14_46MHz_0000', '05h', '46MHz', 'V', '2025-10-14', '60', '40', '9']])
    DB.merge(base, [n1, n2], os.path.join(d, 'a.csv'), 't')
    DB.merge(base, [n2, n1], os.path.join(d, 'b.csv'), 't')
    a, b = open(os.path.join(d, 'a.csv'), 'rb').read(), open(os.path.join(d, 'b.csv'), 'rb').read()
    assert a == b and a.startswith(open(base, 'rb').read()), (a, b)


def test_a_night_is_registered_once_and_the_items_lock_waits_then_refuses():
    F = tmp('reg')
    tie = 'I:' + 'a' * 40 + ';V:' + 'b' * 40
    INC.register_night(F, LST, NIGHT, os.path.join(F, '_nights', LST, NIGHT), tie)
    assert raises(record.Refusal, INC.register_night, F, LST, NIGHT, '/elsewhere', tie).startswith('D-I9')
    row = (LST, NIGHT, os.path.realpath(os.path.join(F, '_nights', LST, NIGHT)))
    assert INC.nights_registered(F, tie) == [row]
    INC.register_night(F, LST, '2025-10-15', os.path.join(F, '_nights', LST, '2025-10-15'), tie)
    assert INC.registry_through(INC.nights_registered(F, tie), LST, NIGHT) == ([], [row[2]])    # never a later night
    assert raises(record.Refusal, INC.registry_through, [row], LST, OTHER).startswith('D-I9')
    # the registry is the frozen pass's: all rows of another pass (its grouping tables' sha1) count as none, and the first night
    # of this one renames it aside, never over another; rows of both, or an older layout, refuse
    p = os.path.join(F, INC.PER_HOUR, INC.NIGHTS)
    was = open(p).read()
    for k, t in enumerate(('I:c;V:d', 'I:e;V:f')):
        assert INC.nights_registered(F, t) == []
        INC.register_night(F, LST, OTHER, '/x', t)
        assert [r[1] for r in INC.nights_registered(F, t)] == [OTHER]
        shutil.copyfile(p, f'{p}.{k}')
        with open(p, 'w') as f:
            f.write(was)                                     # the first pass's registry once more
    aside = f'{p}.of_I-{"a" * 12}_V-{"b" * 12}'
    assert open(aside).read() == open(f'{aside}.2').read() == was, sorted(os.listdir(os.path.dirname(p)))
    with open(p, 'a') as f:
        f.write(f'{LST},{OTHER},/x,I:c;V:d\n')
    msg = raises(record.Refusal, INC.nights_registered, F, tie)
    assert msg.startswith('D-I9 1 of the 3 rows') and 'I-c_V-d' in msg and f'I-{"a" * 12}_V-{"b" * 12}' in msg, msg
    wcsv(p, ['lst', 'night', 'dir'], [list(row)])
    assert 'is not the registry layout' in raises(record.Refusal, INC.nights_registered, F, tie)
    with INC.nights_lock(F, 0, 'first'):
        msg = raises(Exception, lambda: INC.nights_lock(F, 0, 'second').__enter__())
        assert 'first' in msg or 'lock' in msg, msg


# ---------------------------------------------------------------------------------------------------------------------
# (h) the grouping commit, the earlier deltas' removals, a rerun
# ---------------------------------------------------------------------------------------------------------------------

def _files(d):
    """{name: bytes} of the files of a directory (none: {}), its lock files (.<name>.lock) aside."""
    if not os.path.isdir(d):
        return {}
    return {n: open(os.path.join(d, n), 'rb').read() for n in sorted(os.listdir(d))
            if os.path.isfile(os.path.join(d, n)) and not n.startswith('.')}


def _state_files(F, text):
    """F's deep grouping state (both Stokes' state and event log) written with ``text``."""
    state = os.path.join(F, CFG.catalog_grouping.STATE_SUBDIR)
    for S in ('I', 'V'):
        with open(GS.state_path(state, 'deep', S), 'w') as f:
            json.dump(dict(stokes=S, text=text), f)
        with open(GS.history_path(state, 'deep', S), 'w') as f:
            f.write(json.dumps(dict(event='run', run=text)) + '\n')
    return state


def test_the_grouping_commit_places_both_stokes_and_the_registry_row_together_or_rolls_forward():
    from exopipe.phase3.core import placement
    F = all_nights(os.path.join(tmp('commit'), 'Run_P3S5'))
    state = _state_files(F, 'frozen')
    out = INC.night_dir(F, LST, NIGHT)
    copy_, before = INC.copy_state(state, out)
    assert _files(copy_) == _files(state) and sorted(before) == sorted(INC.state_names()) and all(before.values())
    for name in INC.state_names():                        # the night's grouping advanced its copy
        with open(os.path.join(copy_, name), 'a') as f:
            f.write(f'{NIGHT}\n')
    tie, F0, reg = INC.frozen_tie(F, LABEL), _files(state), os.path.join(F, INC.PER_HOUR, INC.NIGHTS)
    # F's state changed while the night was grouped on its copy: REFUSES, F as it was
    hp = GS.history_path(state, 'deep', 'V')
    keep = open(hp, 'rb').read()
    open(hp, 'ab').write(b'another item\n')
    msg = raises(record.Refusal, INC.commit_grouping, F, state, copy_, before, LST, NIGHT, out, tie)
    assert 'changed while the night' in msg and not os.path.exists(reg), msg
    open(hp, 'wb').write(keep)
    # a death part-way (the second placement fails): the commit record stays; the next holder of the lock rolls it forward
    real, n = placement.copy, [0]

    def flaky(src, dst, *a, **k):
        n[0] += 1
        if n[0] == 2:
            raise OSError('the test: the item died part-way')
        return real(src, dst, *a, **k)
    with Patch((placement, 'copy', flaky)):
        raises(OSError, INC.commit_grouping, F, state, copy_, before, LST, NIGHT, out, tie)
    now = _files(state)
    assert os.path.exists(os.path.join(F, INC.PER_HOUR, INC.PENDING)) and not os.path.exists(reg)
    assert sum(now[k] != F0[k] for k in F0) == 1, [k for k in F0 if now[k] != F0[k]]   # one file placed, three not
    assert 'not finished' in raises(record.Refusal, INC.commit_grouping, F, state, copy_, before, LST, NIGHT, out, tie)
    assert INC.recover_pending(F) == f'{LST}_{NIGHT}' and INC.recover_pending(F) is None
    assert _files(state) == _files(copy_) and INC.nights_registered(F, tie) == [(LST, NIGHT, os.path.realpath(out))]
    # a commit record whose file moved on since (neither the old nor the new state): REFUSES, the record kept
    F = all_nights(os.path.join(tmp('commit2'), 'Run_P3S5'))
    state = _state_files(F, 'frozen')
    copy_, before = INC.copy_state(state, INC.night_dir(F, LST, NIGHT))
    for name in INC.state_names():
        open(os.path.join(copy_, name), 'a').write('new\n')
    with Patch((placement, 'copy', lambda *a, **k: (_ for _ in ()).throw(OSError('the test')))):
        raises(OSError, INC.commit_grouping, F, state, copy_, before, LST, NIGHT, INC.night_dir(F, LST, NIGHT),
               INC.frozen_tie(F, LABEL))
    open(GS.history_path(state, 'deep', 'I'), 'a').write('a third writer\n')
    msg = raises(record.Refusal, INC.recover_pending, F)
    assert 'is neither the state the night was grouped on' in msg and os.path.exists(os.path.join(F, INC.PER_HOUR, INC.PENDING))


class _FakeNight:
    """The night pass of the item test (DeepRun): its stages' records, the fitted catalog of the night's rows and its beams."""

    def __init__(self, run, out, rows):
        self.run, self.out, self.rows, self.ran = run, out, rows, 0
        self.stages = tuple(s for s in INC.NIGHT_STAGES if s not in INC.LOCKED_STAGES)
        self.args, self.refuse = argparse.Namespace(), None
        self.chain = type('C', (), {'reload': lambda self_: None})()

    def execute(self):
        self.ran += self.stages != INC.LOCKED_STAGES
        cat = os.path.join(self.out, '_copies', 'master_catalog.csv')
        wcsv(cat, CAT_HDR, self.rows)
        wcsv(os.path.join(self.out, 'frame_beam_bmaj.csv'), BEAM_HDR, sorted({('V', r[1], r[2], r[4], '0.5') for r in self.rows}))
        for s in self.stages:
            with self.run.unit(f'{LABEL}.{s}') as u:
                if s == self.refuse:
                    u.refuse(f'{s} refused (the test)')
                if s in ('fitpos', 'multiples'):
                    u.meta['copies'] = {'master_catalog.csv': cat}
                u.add_output(cat, 'night_catalog', test=False)


class _Item:
    """The per-hour item with its night pass, view, grouping and delta builds replaced by fakes (the gate, the copy of the
    state, the commit, the registry, the held set and the delta record are the module's; the grouping table's content test is
    off for the fake table): run(out, night, rows) -> Run.
    fail: the Stokes whose grouping refuses. deltas: [(night, nights, before)] of every delta build of V_sb."""

    def __init__(self, F):
        self.F, self.fail, self.deltas, self.removed, self.refuse = F, (), [], {}, None

    def group(self, det, tier, S, out, state, label, inputs, group_mode=None, new_state=False, check=None,
              reserved_names=None):
        assert group_mode == 'incremental' and not new_state and state != os.path.join(self.F, CFG.catalog_grouping.STATE_SUBDIR)
        with open(GS.history_path(state, tier, S), 'a') as f:                  # I's state advances before V refuses
            f.write(json.dumps(dict(event='run', run=label)) + '\n')
        if S in self.fail:
            raise GS.StageRefusal(f'Stokes {S} refused (the test)')
        with open(GS.state_path(state, tier, S), 'w') as f:
            f.write(open(inputs['master_catalog']).read())
        t = os.path.join(out, f'grouping_{S}', 'detections.csv')
        os.makedirs(os.path.dirname(t), exist_ok=True)
        shutil.copyfile(inputs['master_catalog'], t)
        return dict(detections=t, detections_sha1=GS.table_digest(t)), dict(counts=dict(identities=1), known_sources=self.KNOWN), None

    # the record of the known-source test (lib/catalog/known_source_windows.py), with a split window that is only counted
    KNOWN = dict(level='multiples', mode='incremental', listed=16, lst_hours=24, windows=3, windows_added=1, by_source={'J0409+4640': 3},
                 split=[dict(source='J0409+4640', lst='06h', date='2024-12-23', window='', added=True, refuses=False)])

    def delta(self, run, d, st, out, label, K, table, sha, nights, before):
        cat = os.path.join(out, f'source_catalogs_{K}')
        with run.unit(f'{label}.{INC.STAGE_DELTA}.{K}') as u:
            if K != 'V_sb':
                raise record.NoInput('no selected row (the test)')
            held, _read, _without, _newest = INC.held_before(K, before, label)
            self.deltas.append((st['night'], list(nights), [list(x) for x in before], sorted(held)))
            os.makedirs(cat, exist_ok=True)
            p = os.path.join(cat, DB.DELTA_RECORD)
            with open(p, 'w') as f:
                json.dump(dict(builder_removed=self.removed.get(st['night'], {}), held=held, build=len(self.deltas)), f)
            u.add_output(p, 'builder_delta_record', test=False)
        return u, cat, {}

    def view(self, run, u, st, out, cfg):
        p = os.path.join(out, INC.VIEW_DIR, NV.MANIFEST)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, 'w').write('{}')
        u.add_output(p, 'night_view_manifest', test=False)

    def run(self, out, night, rows, resume=False, excl=()):
        argv = ['--tier', 'deep', '--incremental', '--run', LABEL, '--deep-frozen-from', self.F, '--epochs', f'{LST}_{night}']
        self.night = None

        def night_run(args, run, st, view):
            self.night = _FakeNight(run, out, rows)
            self.night.refuse = self.refuse
            return self.night
        from exopipe.phase3.core import validate
        real = validate.run

        def tests(cls, path, **ctx):            # the fake grouping table is no grouping table (tests_grouping's test)
            return [] if cls == 'grouping_table' else real(cls, path, **ctx)
        with excluded(*excl), Patch((INC, '_view', self.view), (INC, 'night_run', night_run), (INC, '_delta', self.delta),
                                    (GS, 'load_det', lambda tier, S, mc, side: dict(stokes=S)),
                                    (GS, 'run_group', self.group), (validate, 'run', tests)):
            _a, r, rc, txt = _run(out, argv + (['--resume'] if resume else []))
        return r


def _units(r):
    return [(u.name.split('.', 1)[1], u.status) for u in r.units]


def test_the_item_commits_both_stokes_with_the_registry_row_holds_earlier_removals_and_reruns_up_to_its_night():
    F = all_nights(os.path.join(tmp('item2'), 'Run_P3S5'))
    state = _state_files(F, 'frozen')
    it, N, N1 = _Item(F), NIGHT, '2025-10-15'
    o, o1 = INC.night_dir(F, LST, N), INC.night_dir(F, LST, N1)
    rows = {N: [[f'VD_{LST}_{N}_50MHz_0000', LST, '50MHz', 'V', N, '61', '41', '8']],
            N1: [[f'VD_{LST}_{N1}_50MHz_0000', LST, '50MHz', 'V', N1, '61.0001', '41', '8.5']]}
    tie = INC.frozen_tie(F, LABEL)
    # night N: grouped on a copy, I, V and the registry row committed together; its delta holds the nights up to N
    it.removed = {N: {f'VD_{LST}_{N}_50MHz_0000': 'sigma-stack singleton'}}
    r = it.run(o, N, rows[N])
    want = ([('night.frozen-state', 'done'), ('night.view', 'done')] + [(s, 'done') for s in INC.NIGHT_STAGES]
            + [('night.group.I', 'done'), ('night.group.V', 'done'), ('night.delta.V_sb', 'done')])
    assert [x for x in _units(r) if not x[0].startswith('night.delta.') or x[0] == 'night.delta.V_sb'][:len(want)] == want
    assert _units(r)[-1] == ('night.record', 'done') and r.exit_code() == 0, _units(r)
    for u in r.units:                                       # a split window that did not refuse is named in the unit's own record
        assert '.group.' not in u.name or any('known sources: 3 windows' in x and 'J0409+4640 06h 2024-12-23 (two places in one image)' in x
                                              for x in u.notes), (u.name, u.notes)
    assert _files(state) == _files(os.path.join(o, INC.STATE_COPY)) and not os.path.exists(
        os.path.join(F, INC.PER_HOUR, INC.PENDING))
    assert INC.nights_registered(F, tie) == [(LST, N, os.path.realpath(o))]
    assert it.deltas == [(N, [os.path.realpath(o)], [], [])], it.deltas
    S0, R0 = _files(state), open(os.path.join(F, INC.PER_HOUR, INC.NIGHTS), 'rb').read()
    # the stage `multiples` looks for the repeat among the all-nights pass's detections and those of the nights appended before,
    # under the items' lock; refused, nothing is grouped
    cat_of = lambda d: INC.stage_catalog(d, LABEL)                                                          # noqa: E731
    beam_of = lambda d: os.path.join(d, 'frame_beam_bmaj.csv')                                              # noqa: E731
    assert it.night.args.deep_earlier == [(cat_of(F), beam_of(F))] and cat_of(F) == INC.selection_catalog(F, LABEL)
    it.refuse = 'multiples'
    r = it.run(o1, N1, rows[N1])
    assert it.night.args.deep_earlier == [(cat_of(F), beam_of(F)), (cat_of(os.path.realpath(o)), beam_of(os.path.realpath(o)))]
    assert ('multiples', 'refused') in _units(r) and not [x for x in _units(r) if x[0].startswith('night.group')] \
        and r.exit_code() == 2 and _files(state) == S0, _units(r)
    it.refuse = None
    shutil.rmtree(o1)
    # night N+1, its grouping of V refusing after I's succeeded: F's state and the registry byte-identical to before
    it.fail = ('V',)
    r = it.run(o1, N1, rows[N1])
    assert ('night.group.I', 'done') in _units(r) and _units(r)[-1] == ('night.group.V', 'refused') and r.exit_code() == 2
    assert _files(state) == S0 and open(os.path.join(F, INC.PER_HOUR, INC.NIGHTS), 'rb').read() == R0
    assert _files(os.path.join(o1, INC.STATE_COPY)) != S0                   # (the night's copy holds I's advance)
    # ... again with --resume: committed; its delta holds N's removal (ruling (1)) and the nights N, N+1
    it.fail = ()
    r = it.run(o1, N1, rows[N1], resume=True)
    assert _units(r)[-1] == ('night.record', 'done') and r.exit_code() == 0, _units(r)
    assert INC.nights_registered(F, tie) == [(LST, N, os.path.realpath(o)), (LST, N1, os.path.realpath(o1))]
    assert it.deltas[-1] == (N1, [os.path.realpath(o), os.path.realpath(o1)], [[LST, N, os.path.realpath(o)]],
                             [f'VD_{LST}_{N}_50MHz_0000']), it.deltas[-1]
    # a rerun of N: the registry up to and including N (never N+1); the same inputs - skipped-valid, nothing built
    n0 = len(it.deltas)
    r = it.run(o, N, rows[N], resume=True)
    assert _units(r) == [('night.frozen-state', 'done'), ('night.record', 'skipped-valid')] and r.exit_code() == 0, _units(r)
    assert len(it.deltas) == n0 and it.night.ran == 0
    # ... its delta record changed: built again, from N alone; then N+1 (its earlier delta's sha1 changed) is built again
    q = os.path.join(o, 'source_catalogs_V_sb', DB.DELTA_RECORD)
    open(q, 'a').write(' ')
    r = it.run(o, N, rows[N], resume=True)
    assert _units(r)[-1] == ('night.record', 'done') and it.deltas[-1][:3] == (N, [os.path.realpath(o)], []), it.deltas[-1]
    r = it.run(o1, N1, rows[N1], resume=True)
    assert _units(r)[-1] == ('night.record', 'done') and it.deltas[-1][0] == N1, _units(r)
    r = it.run(o1, N1, rows[N1], resume=True)
    assert _units(r)[-1] == ('night.record', 'skipped-valid'), _units(r)
    # D-I8 on a rerun: an exclusion added after N was registered - the rerun of N REFUSES at its gate
    r = it.run(o, N, rows[N], resume=True, excl=((LST, '50MHz', N),))
    assert _units(r) == [('night.frozen-state', 'refused')] and r.units[0].reason.startswith('D-I8'), _units(r)


def test_a_night_that_died_in_its_grouping_commit_goes_on_and_a_refusal_before_the_grouping_keeps_its_records():
    F = all_nights(os.path.join(tmp('item3'), 'Run_P3S5'))
    it, N, o = _Item(F), NIGHT, INC.night_dir(F, LST, NIGHT)
    rows = [[f'VD_{LST}_{N}_50MHz_0000', LST, '50MHz', 'V', N, '61', '41', '8']]
    reg = [(LST, N, os.path.realpath(o))]
    tie = INC.frozen_tie(F, LABEL)

    def died(*a, **k):
        raise OSError('the test: the item died before the registry row')
    with Patch((INC, 'register_night', died)):
        r = it.run(o, N, rows)
    assert _units(r)[-1] == ('night.group.commit', 'refused') and not INC.nights_registered(F, tie), _units(r)
    r = it.run(o, N, rows, resume=True)                 # rolled forward: the night is grouped, its deltas are owed
    assert _units(r)[-1] == ('night.record', 'done') and r.exit_code() == 0, _units(r)
    assert INC.nights_registered(F, tie) == reg and len(it.deltas) == 1, it.deltas
    r = it.run(o, N, rows, resume=True)
    assert _units(r)[-1] == ('night.record', 'skipped-valid'), _units(r)
    # another hour's item holds the lock longer than this one waits: refused, and the next run goes on
    with Patch((CFG.catalog_incremental, 'DEEP_NIGHT_LOCK_WAIT_S', 0)), INC.nights_lock(F, 0, 'another hour'):
        r = it.run(o, N, rows, resume=True)
    assert _units(r)[-1] == ('night.group.before', 'refused') and 'is held by another' in r.units[-1].reason, (_units(r), r.units[-1].reason)
    r = it.run(o, N, rows, resume=True)
    assert _units(r)[-1] == ('night.record', 'skipped-valid') and r.exit_code() == 0, _units(r)


def test_earlier_deltas_removals_are_held_and_the_delta_record_is_valid_only_for_its_inputs():
    d = tmp('held')

    def night(n, removed, keys=True):
        nd = os.path.join(d, n)
        cat = os.path.join(nd, 'source_catalogs_V_sb')
        os.makedirs(cat)
        q = os.path.join(cat, DB.DELTA_RECORD)
        json.dump(dict(builder_removed=removed), open(q, 'w'))
        if keys is not None:
            json.dump(dict(keys={'V_sb': dict(delta_record=q, delta_record_sha1=INC._sha1(q))} if keys else {}),
                      open(os.path.join(nd, INC.DELTA), 'w'))
        return (LST, n, nd), q
    (a, qa), (b, qb) = night('2025-10-11', {'VD_x': 'sigma-stack singleton'}), night('2025-10-12', {'VD_x': 'f', 'VD_y': 'f'})
    (c, _qc), (e, _qe) = night('2025-10-13', {}, keys=False), night('2025-10-16', {}, keys=None)
    held, read, without, newest = INC.held_before('V_sb', [a, b, c, e], LABEL)
    assert newest == dict(path=qb, sha1=INC._sha1(qb)) and INC.held_before('V_sb', [c, e], LABEL)[3] is None, newest
    assert held == {'VD_x': ['sigma-stack singleton', f'per-hour delta of {LST} 2025-10-11'],
                    'VD_y': ['f', f'per-hour delta of {LST} 2025-10-12']}, held     # the first night that removed it
    assert read == [f'{LST}_2025-10-11', f'{LST}_2025-10-12'] and without == [f'{LST}_2025-10-13', f'{LST}_2025-10-16']
    json.dump(dict(other=1), open(qa, 'w'))
    assert 'is not the delta record' in raises(record.Refusal, INC.held_before, 'V_sb', [a], LABEL)
    json.dump(dict(keys={'V_sb': dict(delta_record=qa, delta_record_sha1=INC._sha1(qa))}), open(os.path.join(a[2], INC.DELTA), 'w'))
    assert 'holds no builder_removed' in raises(record.Refusal, INC.held_before, 'V_sb', [a], LABEL)
    # delta_valid: '' only for the same inputs, no key refused, every key's delta record the file named
    p, q = os.path.join(b[2], INC.DELTA), os.path.join(b[2], 'source_catalogs_V_sb', DB.DELTA_RECORD)
    inputs = dict(nights=[b[2]], frozen_records={}, grouping={}, earlier_deltas={})
    doc = dict(version=INC.DELTA_VERSION, inputs=inputs, keys={'V_sb': dict(delta_record=q, delta_record_sha1=INC._sha1(q))},
               keys_refused={})
    json.dump(doc, open(p, 'w'))
    assert INC.delta_valid(p, inputs) == ''
    assert INC.delta_valid(p, dict(inputs, nights=[a[2], b[2]])) == 'made from other inputs'
    assert INC.delta_valid(os.path.join(d, 'none.json'), inputs).startswith('no record')
    json.dump(dict(doc, keys_refused={'I_sb': 'D-I7'}), open(p, 'w'))
    assert INC.delta_valid(p, inputs).startswith('keys refused before')
    json.dump(doc, open(p, 'w'))
    open(q, 'a').write(' ')
    assert 'is not the delta record named' in INC.delta_valid(p, inputs)


# ---------------------------------------------------------------------------------------------------------------------
# (i) a versioned deep run: the all-nights pass is its work directory
# ---------------------------------------------------------------------------------------------------------------------

def _versioned(root):
    """A versioned deep run Run_<LABEL> under ``root``: its versions root R, a sealed version R/<vid>/Run_<LABEL> the
    pointer root/Run_<LABEL> names (holding an all-nights pass of its own), and the work directory R/work/Run_<LABEL>.
    Returns (pointer, R, version run, work)."""
    from exopipe.phase3.lib.serve import versions as V
    R = os.path.join(root, f'Run_{LABEL}{V._suffix()}')
    vrun = os.path.join(R, '20301231T000000Z', f'Run_{LABEL}')
    work = os.path.join(R, V.WORK, f'Run_{LABEL}')
    os.makedirs(work)
    all_nights(vrun)
    P = os.path.join(root, f'Run_{LABEL}')
    os.symlink(os.path.relpath(vrun, root), P)
    assert V.served(P).run == os.path.realpath(vrun)
    return P, os.path.realpath(R), vrun, work


def _tree(d):
    """{relative path: bytes} of every file under ``d``."""
    out = {}
    for base, _dirs, files in os.walk(d):
        for f in files:
            p = os.path.join(base, f)
            out[os.path.relpath(p, d)] = open(p, 'rb').read()
    return out


def _lock_taken_by_another(path):
    """True when another process cannot take ``path`` EXCLUSIVE now (this process holds it shared)."""
    code = ('import fcntl, os, sys\nfd = os.open(sys.argv[1], os.O_RDWR)\ntry:\n    fcntl.flock(fd, fcntl.LOCK_EX | '
            'fcntl.LOCK_NB)\n    print("free")\nexcept OSError:\n    print("held")')
    return subprocess.run([sys.executable, '-c', code, path], capture_output=True, text=True).stdout.strip() == 'held'


def test_a_versioned_all_nights_pass_is_read_and_written_through_its_work_directory():
    from exopipe.phase3.lib.serve import versions as V
    from exopipe.phase3.steps import catalog as step
    root = tmp('versioned')
    P, R, vrun, work = _versioned(root)
    before = _tree(vrun)
    line = chain_line()
    a = parsed('catalog', line[1:] + ['--dry-run'])
    lockf = V.writer_lock_file(R)
    held = V._WRITER.pop(R, None)
    assert held is None, 'the writer lock of this test run held before the test'
    try:
        with Patch((CFG.paths, 'TRANSIENTS_ROOT', root)):
            assert INC.frozen_dir(a, CFG) == work, INC.frozen_dir(a, CFG)          # the default: the pointer's
            want = CFG.catalog_incremental.DEEP_NIGHT_DIR.format(frozen=work, lst=LST, night=NIGHT)
            assert step.default_out(a) == want, step.default_out(a)
            for given in (P, work):                                               # given: the pointer, the work dir
                b = parsed('catalog', line[1:] + ['--deep-frozen-from', given])
                assert INC.frozen_dir(b, CFG) == work, (given, INC.frozen_dir(b, CFG))
            assert not os.path.exists(lockf) or not _lock_taken_by_another(lockf)
            assert INC.frozen_dir(a, CFG, lock=True) == work and R in V._WRITER and _lock_taken_by_another(lockf), \
                'the writer lock is not held shared after frozen_dir(lock=True)'
            os.close(V._WRITER.pop(R))
            # a pointer without its work directory: refused (the default --out: a ValueError cli reports)
            P2, R2, vrun2, work2 = _versioned(tmp('versioned_nowork'))
            os.rmdir(work2)
            c = parsed('catalog', line[1:] + ['--deep-frozen-from', P2])
            assert 'without a work directory' in raises(record.Refusal, INC.frozen_dir, c, CFG)
            assert 'without a work directory' in raises(ValueError, step.default_out, c)
            # the item: a night directory in the sealed version refused; the item on a frozen state in the work
            # directory reads and writes there only, the served version byte-identical
            argv = ['--tier', 'deep', '--incremental', '--run', LABEL, '--epochs', f'{LST}_{NIGHT}']
            _a, r, rc, txt = _run(INC.night_dir(work, LST, NIGHT), argv, dry=True)
            assert rc == record.EXIT_REFUSED and f'all-nights pass {work}' in txt and R not in V._WRITER, \
                (rc, txt[-400:])                       # a dry run: the work directory, no lock taken
            sealed_out = INC.night_dir(P, LST, NIGHT)
            msg = raises(record.Refusal, _run, sealed_out, argv)
            assert 'never written into a sealed version' in msg and work in msg and R not in V._WRITER, msg
            all_nights(work)
            out = INC.night_dir(work, LST, NIGHT)
            with excluded(), Patch((INC, 'hour_attempts', lambda label, lst, cfg=None: [])):
                _a, r, rc, txt = _run(out, argv + ['--inc-parents', os.path.join(work, '_parents')])
            assert [u.status for u in r.units] == ['done', 'no-input'], [(u.name, u.status, u.reason) for u in r.units]
            assert R not in V._WRITER and not _lock_taken_by_another(lockf), 'the item holds the writer lock before the items\' lock'
            st = json.load(open(os.path.join(out, INC.GATE_RECORD)))
            assert st['frozen_from'] == os.path.realpath(work) and st['frozen_records'] == {
                'V_sb': os.path.join(work, 'source_catalogs_V_sb', DB.FROZEN_RECORD)}, st
            assert f'all-nights pass {work}' in txt, txt[-600:]
            assert _tree(vrun) == before, 'the item wrote into the sealed version'
    finally:
        fd = V._WRITER.pop(R, None)
        if fd is not None:
            os.close(fd)


def _cli(argv, step='catalog'):
    """cli.main([step] + argv) with its stderr: (rc, text)."""
    from exopipe.phase3 import cli
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(err):
        rc = cli.main([step] + argv + ['--cores', 'none'])
    return rc, err.getvalue()


def test_an_out_or_frozen_state_inside_a_version_refuses_before_any_write():
    """Review of #275: M1, an --out whose real path lies inside a versions root but outside its work directory refuses
    in cli.main before the run is made (its run summary never lands in the version), for every writer step, and a
    conversion that lands after that check writes no summary there either; S4, --deep-frozen-from given as a sealed
    version's real path refuses (no lock taken, nothing read). Review of #278 round 4, S1: cli takes no writer lock for
    such an --out, so none is made inside the version (<R>/<vid>/ holds what it held)."""
    from exopipe.phase3.lib.serve import versions as V
    root = tmp('sealed_out')
    P, R, vrun, work = _versioned(root)
    all_nights(work)
    before = _tree(vrun)
    vdir_before = sorted(os.listdir(os.path.dirname(vrun)))
    argv = ['--tier', 'deep', '--incremental', '--run', LABEL, '--epochs', f'{LST}_{NIGHT}']
    try:
        with Patch((CFG.paths, 'TRANSIENTS_ROOT', root)):
            assert V.sealed_out(work) is None and V.sealed_out(INC.night_dir(work, LST, NIGHT)) is None
            assert V.sealed_out(root) is None and V.sealed_out(os.path.join(root, 'elsewhere')) is None
            for out in (INC.night_dir(P, LST, NIGHT), INC.night_dir(vrun, LST, NIGHT), vrun, R,
                        os.path.join(R, V.WORK)):
                assert V.sealed_out(out) and 'lies inside the versions root' in V.sealed_out(out), out
            # M1: the night directory through the pointer (the sealed version), the version itself, the root's own files
            for out, extra, st in ((INC.night_dir(P, LST, NIGHT), argv, 'catalog'),
                                   (INC.night_dir(vrun, LST, NIGHT), argv, 'catalog'),
                                   (vrun, ['--tier', 'deep', '--run', LABEL], 'catalog'),
                                   (os.path.join(R, 'x'), ['--tier', 'deep', '--run', LABEL, '--dry-run'], 'catalog'),
                                   (vrun, ['--tier', 'deep', '--run', LABEL], 'forced')):     # every writer step
                rc, txt = _cli(extra + ['--out', out], st)
                assert rc == record.EXIT_REFUSED and 'lies inside the versions root' in txt \
                    and 'nothing written' in txt and 'record ' not in txt, (out, rc, txt[-600:])
                assert _tree(vrun) == before and not os.path.exists(os.path.join(R, 'x')), \
                    f'{out}: the refusal wrote into the version'
                assert sorted(os.listdir(os.path.dirname(vrun))) == vdir_before, \
                    f'{out}: a writer lock was made inside the version: {os.listdir(os.path.dirname(vrun))}'
                fd = V._WRITER.pop(R, None)
                if fd is not None:
                    os.close(fd)
            # a conversion after cli's check (simulated: the check sees the night directory outside a version once):
            # the item refuses under its lock, and no run summary is written into the version
            real, seen = V.sealed_out, []
            out = INC.night_dir(P, LST, NIGHT)

            def once(o):
                if o == out and not seen:
                    seen.append(o)
                    return None
                return real(o)
            with Patch((V, 'sealed_out', once)):
                rc, txt = _cli(argv + ['--out', out])
            assert seen and rc == record.EXIT_REFUSED and 'never written into a sealed version' in txt \
                and 'its run summary is not written' in txt and 'record ' not in txt, (rc, txt[-600:])
            assert _tree(vrun) == before, 'the late refusal wrote its run summary into the version'
            seen.clear()                    # a step that ended done there: refused, no summary
            with Patch((V, 'sealed_out', once), (INC, 'run', lambda args, run, epochs: record.EXIT_DONE)):
                rc, txt = _cli(argv + ['--out', out])
            assert seen and rc == record.EXIT_REFUSED and 'its run summary is not written' in txt \
                and 'record ' not in txt and _tree(vrun) == before, (rc, txt[-600:])
            fd = V._WRITER.pop(R, None)
            if fd is not None:
                os.close(fd)
            # S4: the frozen state given as the sealed version's real path
            for given in (vrun, os.path.join(R, '20301231T000000Z', f'Run_{LABEL}')):
                b = parsed('catalog', argv + ['--deep-frozen-from', given])
                msg = raises(record.Refusal, INC.frozen_dir, b, CFG, lock=True)
                assert 'lies inside the versions root' in msg and R not in V._WRITER, msg
                assert 'lies inside the versions root' in raises(ValueError, step_default_out, b)
                msg = raises(record.Refusal, _run, tmp('s4_out'), argv + ['--deep-frozen-from', given])
                assert 'lies inside the versions root' in msg and R not in V._WRITER, msg
            assert _tree(vrun) == before
    finally:
        fd = V._WRITER.pop(R, None)
        if fd is not None:
            os.close(fd)


def step_default_out(a):
    from exopipe.phase3.steps import catalog as step
    return step.default_out(a)


def test_a_convertible_legacy_run_is_locked_before_the_convert():
    """Review of #275, S5: the all-nights pass as a LEGACY run directly in the deep served-run root (today's Run_P3S5,
    before `serve --stages convert`) is written in place, under its writer lock held shared (the convert, holding it
    exclusive, never lands while the item writes); a legacy run elsewhere takes no lock."""
    from exopipe.phase3.lib.serve import versions as V
    root = tmp('legacy_convertible')
    F = all_nights(os.path.join(root, f'Run_{LABEL}'))
    R = os.path.realpath(V.root_of(F))
    lockf = V.writer_lock_file(R)
    argv = ['--tier', 'deep', '--incremental', '--run', LABEL, '--epochs', f'{LST}_{NIGHT}']
    assert V._WRITER.pop(R, None) is None
    try:
        with Patch((CFG.paths, 'TRANSIENTS_ROOT', root)):
            a = parsed('catalog', argv)
            assert V.convertible(F) and not V.is_pointer(F) and not os.path.isdir(R)
            assert INC.frozen_dir(a, CFG) == F and R not in V._WRITER
            assert INC.frozen_dir(a, CFG, lock=True) == F and R in V._WRITER and _lock_taken_by_another(lockf), \
                'a convertible legacy run: frozen_dir(lock=True) does not hold its writer lock'
            os.close(V._WRITER.pop(R))
            out = INC.night_dir(F, LST, NIGHT)
            with excluded(), Patch((INC, 'hour_attempts', lambda label, lst, cfg=None: [])):
                _a, r, rc, txt = _run(out, argv + ['--inc-parents', os.path.join(F, '_parents')])
            assert [u.status for u in r.units] == ['done', 'no-input'], [(u.name, u.status, u.reason) for u in r.units]
            assert R in V._WRITER and _lock_taken_by_another(lockf), \
                'the item on a convertible legacy run holds no lock'
            assert not os.path.isdir(R), 'the item made a versions root'
            os.close(V._WRITER.pop(R))
        other = tmp('legacy_elsewhere')
        G = all_nights(os.path.join(other, f'Run_{LABEL}'))
        RG = os.path.realpath(V.root_of(G))
        with Patch((CFG.paths, 'TRANSIENTS_ROOT', root)):
            b = parsed('catalog', argv + ['--deep-frozen-from', G])
            assert not V.convertible(G) and INC.frozen_dir(b, CFG, lock=True) == G and RG not in V._WRITER
    finally:
        for k in (R,):
            fd = V._WRITER.pop(k, None)
            if fd is not None:
                os.close(fd)


def main(argv):
    if _IMPORT_ERROR is not None:
        print(f'imports missing: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}')
        return 2
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda kv: inspect.getsourcelines(kv[1])[1]
                                       if callable(kv[1]) and kv[0].startswith('test_') else 0)
             if callable(f) and n.startswith('test_') and (not argv or n in argv)]
    failed = 0
    try:
        for n, f in tests:
            try:
                f()
                print(f'PASS {n}')
            except (Exception, SystemExit) as e:  # noqa: BLE001  (conform_check's refusal is a SystemExit)
                failed += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL {n}: {type(e).__name__}: {str(e)[:600]}')
    finally:
        if TMP:
            shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(tests) - failed} of {len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
