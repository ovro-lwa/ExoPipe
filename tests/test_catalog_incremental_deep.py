#!/usr/bin/env python3
"""Data-free tests of the per-hour deep item: `exopipe3 catalog --tier deep --incremental --run <label> --epochs <LST>_<date>`
under grouping design B (lib/catalog/incremental_deep.py; cutover row 64 steps 3-6, design
plan/designs/ROW64_DEEP_PER_HOUR_CATALOG_DESIGN_20261126.md option A, approved by Gregg 2026-11-27).

Asserts:
  (a) the per-hour chain's deep catalog line is this module's under design B (production's grouping keeps the whole-set
      replay of lib/catalog/incremental.py); its night directory is catalog_incremental.DEEP_NIGHT_DIR; the line parses;
  (b) THE GATE on the frozen all-nights state, part by part on a synthetic all-nights directory: each missing or moved part
      REFUSES with its gate's name; a refusal for a state never written names what writes it (FIRST_RUN: the re-search under
      the in-search rules, step 2, then the first all-nights design-B pass, step 3); a night the all-nights pass already
      holds ends no-input;
  (c) the item: ONE item, its own stages, a night directory never inside the all-nights pass other than its _nights/; a dry
      run prints the gate's verdict and writes nothing; the gate unit records its refusal; --inc-parents must name the
      all-nights pass's own parent snapshot (D-I12); a night directory of an earlier attempt needs --resume;
  (d) the view unit: attempts not searched under the in-search rules refuse the hour (D-I10, naming step 2); a cell
      without a parent catalog in the snapshot is a CELL refusal and the view holds the other cells (D-I11);
  (e) the deep night view (night_view.build_deep / verify_deep): each attempt cut to the night, its refusal files too, the
      node links, and the search state naming exactly the viewed attempts; its content test finds a changed row; it refuses
      an attempt given twice, a bad layout, a node in two roots; production's p3s3_sources.py (when the cluster has it)
      names the view's attempts from the view's state;
  (f) the frozen pulsar evidence: the night pass gives the night's rows the verdicts the all-nights pass gives them
      (a rescue across epochs, a removal within the night's epoch), the evidence rows take no verdict (ruling (1)), and an
      evidence row of a night excluded now never joins a group (exclusion is absolute);
  (g) the delta input does not depend on the order in which nights arrive (ruling (2)); a night registered twice refuses;
      the items' lock waits, then refuses.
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
                merge=dict(size_rule=dict(rule='size-axis')))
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
              footprint_inputs=dict(masters={'46MHz': [[LST, master, st.st_size, st.st_mtime_ns]]}))
    p = os.path.join(F, 'source_catalogs_V_sb', DB.FROZEN_RECORD)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(fr, open(p, 'w'))
    wcsv(os.path.join(F, CC.PULSAR_EVIDENCE), CC.EVIDENCE_COLS, [])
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
    for words in ('step 2', '912 attempts', 'search:deep / archive:search_deep allowance', 'step 3', '--group-new-state',
                  'builder_frozen.json', 'pulsar_evidence.csv'):
        assert words in INC.FIRST_RUN, words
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
        assert st['parent_dir'] == os.path.join(F, '_parents') and st['size_rule'] == dict(rule='size-axis')
        # a night of the all-nights pass: no-input, never appended a second time
        msg = raises(record.NoInput, gate, fresh('g1n', night_rows=1), out)
        assert 'never appended a second time' in msg, msg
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
        # D-I7: a Master the footprint stands on changed - the whole item
        F = fresh('g7')
        m = os.path.join(F, '_masters', f'{LST}_46MHz.fits')
        os.utime(m, ns=(os.stat(m).st_atime_ns, os.stat(m).st_mtime_ns + 10 ** 9))
        msg = raises(record.Refusal, gate, F, out)
        assert msg.startswith('D-I7 1 Master image(s)') and m in msg, msg
        # D-I6: the evidence missing, or recorded under other removal rules
        F = fresh('g6')
        os.remove(os.path.join(F, CC.PULSAR_EVIDENCE))
        assert raises(record.Refusal, gate, F, out).startswith('D-I6 the frozen pulsar evidence: ')
        F = fresh('g6b')
        wcsv(os.path.join(F, CC.PULSAR_EVIDENCE), CC.EVIDENCE_COLS,
             [['VD_e', LST, '46MHz', 'V', OTHER, '60', '40', '9', '2.0', '', '30.0', '', 'b02-old']])
        assert 'removal rules version' in raises(record.Refusal, gate, F, out)
    # D-I8: a cell-night of the fitted catalog excluded now; then a night appended since excluded now
    F = fresh('g8')
    with excluded((LST, '46MHz', OTHER)):
        msg = raises(record.Refusal, gate, F, out)
        assert msg.startswith('D-I8 1 cell-night(s)') and 'exclusion is absolute' in msg, msg
    F = fresh('g8b')
    nd = os.path.join(F, '_nights', LST, '2025-10-15')
    ncat = os.path.join(nd, '_copies', 'master_catalog.csv')
    wcsv(ncat, CAT_HDR, [[f'VD_{LST}_2025-10-15_50MHz_0000', LST, '50MHz', 'V', '2025-10-15', '61', '41', '8']])
    write_rec(nd, f'{LABEL}.fitpos', copies={'master_catalog.csv': ncat})
    INC.register_night(F, LST, '2025-10-15', nd)
    with excluded():
        assert gate(F, out)['nights_before'] == [[LST, '2025-10-15', os.path.realpath(nd)]]
    with excluded((LST, '50MHz', '2025-10-15')):
        assert raises(record.Refusal, gate, F, out).startswith('D-I8')
    # D-I9: the night appended from another directory
    with excluded():
        F = fresh('g9')
        INC.register_night(F, LST, NIGHT, tmp('g9_elsewhere'))
        assert raises(record.Refusal, gate, F, out).startswith('D-I9')
        assert gate(F, tmp('g9_elsewhere'))['grouped'] is True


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
    with Patch((INC, 'hour_attempts', lambda label, lst, cfg=None: atts),
               (DP, 'parents_missing', lambda par, coadd, why=None: ([], []))):
        out = tmp('view_out1')
        msg = raises(_Refused, INC._view, _RunR(), _Unit(), st, out, CFG)
        assert msg.startswith('D-I10 1 of the 2 published attempts') and INC.FIRST_RUN in msg, msg
        assert not os.path.exists(os.path.join(out, INC.VIEW_DIR))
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


def test_the_deep_view_cuts_each_attempt_to_the_night_and_names_them_in_its_state():
    root = tmp('dv')
    atts = [attempt(root, 'nodeA', f'{LST}_46MHz', 'V', '20261201T000000'),
            attempt(root, 'nodeA', f'{LST}_46MHz', 'I', '20261201T000001'),
            attempt(root, 'nodeB', f'{LST}_50MHz', 'V', '20261202T000000')]
    view = os.path.join(tmp('dv_out'), 'view')
    rec = NV.build_deep(atts, view, LABEL, NIGHT)
    assert rec['kind'] == 'deep' and rec['rows']['master_catalog.csv'] == [6, 3], rec['rows']
    ok, n, detail = NV.verify_deep(view)
    assert ok, detail
    a = atts[0]
    v = NV.deep_attempt_view(view, LOW, a)
    rows = list(csv.DictReader(open(os.path.join(NV.run_dir(v, LABEL), 'master_catalog.csv'))))
    assert [r['date'] for r in rows] == [NIGHT], rows
    assert open(os.path.join(NV.run_dir(v, LABEL), 'refusals', f'{a["cell"]}.csv')).read() == f'{LST},46MHz,{NIGHT},daytime\n'
    assert sorted(os.listdir(os.path.join(NV.run_dir(v, LABEL), 'candidates'))) == [f'VD_{LST}_{NIGHT}_46MHz_0']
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
    INC.register_night(F, LST, NIGHT, os.path.join(F, '_nights', LST, NIGHT))
    assert raises(record.Refusal, INC.register_night, F, LST, NIGHT, '/elsewhere').startswith('D-I9')
    assert INC.nights_registered(F) == [(LST, NIGHT, os.path.realpath(os.path.join(F, '_nights', LST, NIGHT)))]
    with INC.nights_lock(F, 0, 'first'):
        msg = raises(Exception, lambda: INC.nights_lock(F, 0, 'second').__enter__())
        assert 'first' in msg or 'lock' in msg, msg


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
