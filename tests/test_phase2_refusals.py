"""A subband that Phase 2 refused is admitted nowhere in Phase 3 (approved by Gregg 2026-12-27: no dewarping, wideband images,
photometry or search for that subband).

  1. the reader, exopipe/common/phase2_refusals.py: Phase 2's own file, the newest complete run, no file, a file that is not as
     Phase 2 writes it; Phase 3's way to it (core/inputs.phase2_refused) and the test the steps ask (core/exclusions.Admission):
     the subband itself, a band with a refused member (18 MHz keeps no band out), beside data_decisions.csv and apart from it;
  2. every place that admits a subband of an hour leaves the refused one out and takes the others: the co-adds, a night added to
     an installed cell, the 10-minute stacks and residuals, the deep, the 10-minute and the snapshot searches, their frames and
     flows, the widebands, the light curves, the photometry, the follow-up and the status tables;
  3. the snapshot engine of this tree refuses it too, and a wideband with it; the group search in place without the reader is told;
  4. what is archived already stays: the readers that judge results see data_decisions.csv alone;
  5. on the cluster only: production's snapshot engine (clv15) - whether it has the reader yet is printed, not tested.

Data-free but for 5. The hour of the examples: 14h 2025-01-10, of which Phase 2 refused 82, 18 and 13 MHz.
Run: python tests/test_phase2_refusals.py"""
import ast
import contextlib
import csv
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import textwrap
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

for _m in ('bdsf', 'h5py'):    # the data-free runner: phase2.cascade_dewarp (through followup.snapshots) imports them at load;
    try:                       # nothing here uses either
        __import__(_m)
    except ImportError:
        sys.modules[_m] = types.ModuleType(_m)
from exopipe.common import phase2_refusals as PR                                     # noqa: E402
from exopipe.phase3.config import CFG                                                # noqa: E402
from exopipe.phase3.core import exclusions as EX, inputs                             # noqa: E402
from exopipe.phase3.core.record import NoInput, Refusal                              # noqa: E402

LST, DAY, OTHER = '14h', '2025-01-10', '2025-01-11'          # (OTHER: a night of which Phase 2 refused nothing)
BUILT = '2025-01-09'                                         # a night of the Masters that Phase 2, run again, refused
CELL = f'{LST}_{DAY}'
FLUX = 'flux-scale test: 0.050 of the flux of the Master is outside 0.7-1.6, of 12 sources'
RMS = 'dirty-rms gate: 3.1x the median'
ROWS = {'82MHz': FLUX, '18MHz': RMS, '13MHz': 'Phase 1 refused', '73MHz': PR.LISTED}
ENGINE = os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'snapshot_engine')
CLV15 = '/lustre/gh/main/clv15'
# the functions that admit a subband of an hour, or say which are admitted: each asks core/exclusions.Admission (twice: named twice)
ASKS = {
    'followup/snapshots.py': 'snap_refusal',
    'lib/curves/plan.py': 'plan_cell',
    'lib/flow/steps_snapshot.py': '_resumable flow_subband plan',
    'lib/flow/steps_sublst.py': 'excluded_stacks',
    'lib/forced/wide_search.py': 'search_band',
    'lib/frames/deep_step.py': '_residuals_unit _residuals_unit print_plan',
    'lib/frames/tier_sublst.py': 'exclusions',
    'lib/install/steps_enqueue.py': 'rerun_nights',
    'lib/masters/admit.py': 'nights_to_admit refused_by_phase2',
    'lib/masters/coadd.py': 'discover_dates',
    'lib/masters/sublst_nonmember.py': '_exclusion_gate list_assess member_unless_excluded',
    'lib/masters/tier_sublst.py': '_loo_unit _stack_unit admit_plan stack_gates_now stage_admit',
    'lib/photometry/campaign.py': 'enumerate_units',
    'lib/photometry/fluxscale.py': 'generation_job members_read',
    'lib/photometry/hour_account.py': '_unlisted',
    'lib/photometry/steps_cutouts.py': 'cutout_admitted snapshot_unit stage_snapshot_cutouts',
    'lib/search/deep_step.py': 'preflight',
    'lib/search/tier_snapshot.py': 'preflight',
    'lib/search/tier_sublst.py': 'preflight',
    'lib/status/steps_coverage.py': 'deep_coverage',
    'lib/status/steps_rebuild.py': 'cell_row',
    'lib/status/tests.py': 'coverage_rows rebuild_due_rule',
}
N, FAILS = [0], []


def check(name, ok, detail=''):
    N[0] += 1
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({str(detail)[:900]})' if not ok else ''))
    if not ok:
        FAILS.append(name)


def raises(what, fn, *a, **k):
    try:
        fn(*a, **k)
    except what as e:
        return str(e) or repr(e)
    return ''


@contextlib.contextmanager
def setting(obj, **new):
    old = {k: getattr(obj, k) for k in new}
    try:
        for k, v in new.items():
            setattr(obj, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


@contextlib.contextmanager
def added(module, **new):
    """Names put before the built-in ones in a module."""
    vars(module).update(new)
    try:
        yield
    finally:
        for k in new:
            delattr(module, k)


def record(root, lst, night, rows, run='Science_20261227_120000', header=PR.HEADER):
    """A Phase 2 run of an hour with its excluded_subbands.csv, written as Phase 2 writes it (rows None: no file)."""
    d = os.path.join(root, lst, night, run)
    os.makedirs(d, exist_ok=True)
    if rows is not None:
        with open(os.path.join(d, PR.FILE), 'w') as f:
            f.write(header + '\n' + ''.join(f'{sb},{why}\n' for sb, why in rows.items()))
    return d


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def block(path, first, last, ns):
    """Run the lines of a source file from the one that holds ``first`` up to the one that holds ``last`` with the names ``ns``."""
    with open(path) as f:
        src = f.read()
    a = src.rindex('\n', 0, src.index(first)) + 1
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(textwrap.dedent(src[a:src.rindex('\n', 0, src.index(last, a)) + 1]), ns)
    return out.getvalue()


def test_reader(root):
    # the file's name, its columns and the words for data_decisions.csv are the writer's
    with open(os.path.join(REPO, 'exopipe', 'phase2', 'phase2_controller.py')) as f:
        writer = f.read()
    from exopipe.phase2 import flux_window
    check("the reader's names are the writer's", "'excluded_subbands.csv'" in writer and f"'{PR.HEADER}\\n'" in writer
          and f"'{PR.LISTED}'" in writer and "'flux_scale_test.csv'" in writer
          and all(v in open(flux_window.__file__).read() for v in PR.FLUX_REFUSED))
    want = {sb: why for sb, why in ROWS.items() if sb != '73MHz'}
    check('what Phase 2 refused, with the whole reason, without the subbands that data_decisions.csv excluded', inputs.phase2_refused(LST, DAY) == want
          and ', of 12 sources' in inputs.phase2_refused(LST, DAY)['82MHz'], inputs.phase2_refused(LST, DAY))
    check('... and with them when they are asked for', inputs.phase2_refused(LST, DAY, listed=True) == ROWS)
    check('no file, no run, no night: nothing refused', all(inputs.phase2_refused(*k) == {} for k in ((LST, OTHER), (LST, '2025-01-12'), ('03h', DAY))))
    t = os.path.join(root, 'runs')
    record(t, LST, DAY, {'41MHz': RMS}, 'Science_20250111_000000')
    record(t, LST, DAY, None, 'Science_20250112_000000')
    record(t, LST, DAY, {'46MHz': RMS}, '.copyout_Science_20250113_000000')
    check('the newest complete run decides: not an older one, not one in the copy-out', inputs.phase2_refused(LST, DAY, t) == {})
    record(t, LST, '2025-02-08', {'46MHz': RMS}, '.copyout_Science_20250113_000000')
    check('... an hour whose only run is still in the copy-out has none', inputs.phase2_refused(LST, '2025-02-08', t) == {})
    record(t, LST, DAY, {'50MHz': RMS}, 'Science_20250114_000000')
    check('... a later run that refuses', inputs.phase2_refused(LST, DAY, t) == {'50MHz': RMS})
    bad = {'another header': ({'82MHz': RMS}, 'band,why'), 'no subband': ({}, PR.HEADER), 'a line that names none': ({'Red': RMS}, PR.HEADER)}
    for i, (what, (rows, header)) in enumerate(bad.items()):
        record(t, LST, f'2025-02-0{i + 1}', rows, header=header)
        why = raises(Refusal, inputs.phase2_refused, LST, f'2025-02-0{i + 1}', t)
        check(f'a file with {what} refuses: it is never taken for one without refusals', 'cannot be read' in why, why)
    d = record(t, LST, '2025-02-09', None)
    with open(os.path.join(d, PR.FLUX_FILE), 'w') as f:
        f.write('subband,verdict,out\n46MHz,inside,0.0\n50MHz,outside,0.05\n')
    why = raises(Refusal, inputs.phase2_refused, LST, '2025-02-09', t)
    check('a flux-scale test that refuses a subband the file does not name refuses', 'refuses 50MHz' in why, why)
    record(t, LST, '2025-02-09', {'50MHz': FLUX})
    check('... and passes when it does', inputs.phase2_refused(LST, '2025-02-09', t) == {'50MHz': FLUX})
    def denied(*a):
        raise PermissionError(13, 'Permission denied', *a)
    with setting(os, listdir=denied):
        why = raises(Refusal, inputs.phase2_refused, LST, DAY)
    check('an archive that cannot be listed refuses: it is never taken for an hour without runs', 'cannot be read' in why, why)
    with added(PR, open=denied):
        why = raises(Refusal, inputs.phase2_refused, LST, DAY)
    check('... nor a file that cannot be opened for one that is not there', 'cannot be read' in why, why)
    r = subprocess.run([sys.executable, '-I', '-S', os.path.join(REPO, 'exopipe', 'common', 'phase2_refusals.py')], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    check('it loads by its path with the standard library alone', r.returncode == 0, r.stdout)


def test_admission():
    A = EX.admission('snapshot')
    got = {s: A.is_excluded(LST, s, DAY) for s in ('82MHz', '82', '18MHz', '78MHz', 'Blue', 'Full', 'Red', 'Green', '41MHz')}
    check('a refused subband, and every band with it as a member; 18 MHz keeps no band out', got == {
        '82MHz': True, '82': True, '18MHz': True, '78MHz': False, 'Blue': True, 'Full': True, 'Red': False, 'Green': True, '41MHz': False}, got)
    check('... in words: the member and its reason; the list by its name', A.why(LST, 'Blue', DAY) == f'Phase 2 refused 82MHz ({FLUX})'
          and A.why(LST, 'Green', DAY) == 'excluded in data_decisions.csv' and A.why(LST, 'Red', DAY) == '', (A.why(LST, 'Blue', DAY), A.why(LST, 'Green', DAY)))
    check('another night, and a 10-minute window of the night', not A.is_excluded(LST, 'Blue', OTHER) and A.is_excluded(LST, '82MHz', DAY + 'T03'))
    check('the lists of nights', A.admitted(LST, '82MHz', [OTHER, DAY]) == [OTHER] and A.excluded_constituents(LST, '82MHz', [OTHER, DAY]) == [DAY])
    check("the list beside it stays the list's own", A.listed.is_excluded(LST, '55MHz', DAY) and not A.listed.is_excluded(LST, '82MHz', DAY)
          and A.path == CFG.paths.DATA_DECISIONS and EX.Admission(A).listed is A.listed)
    check('4. what judges archived results does not see it', not EX.for_tier('snapshot').is_excluded(LST, '82MHz', DAY)
          and not EX.load().is_excluded(LST, 'Blue', DAY) and not EX.for_tier('sublst').is_excluded(LST, 'Full', OTHER))


def test_every_place_asks():
    lost = []
    for f, names in ASKS.items():
        with open(os.path.join(REPO, 'exopipe', 'phase3', f)) as g:
            found = {n.name: sum(isinstance(c, ast.Call) and getattr(c.func, 'attr', getattr(c.func, 'id', '')) in ('admission', 'Admission')
                                 for c in ast.walk(n)) for n in ast.walk(ast.parse(g.read())) if isinstance(n, ast.FunctionDef)}
        lost += [f'{f}:{n}' for n in set(names.split()) if found.get(n, 0) < names.split().count(n)]
    check("every place that admits asks for Phase 2's refusals beside the list", not lost, lost)


def test_masters(root):
    from exopipe.phase3.lib.masters import admit, coadd, membership, sublst_nonmember as NM, tier_sublst as TS
    find = dict(find_latest_science_dir=lambda lst, d: d, find_subband_alignment_image=lambda sd, f: f'{sd}.fits',
                find_wideband_alignment_image=lambda sd, f, lst, d: f'{sd}.fits')
    out = io.StringIO()
    with setting(coadd, PHASE2_ROOT=CFG.paths.PHASE2_ROOT, **find), contextlib.redirect_stdout(out):
        got = {f: [d for d, _, _ in coadd.discover_dates(LST, f)] for f in ('82', '78', '18', 'Blue', 'Red', 'Full')}
    check('co-adds: the night is not one of a refused subband, nor of a band with it', got == {
        '82': [OTHER], '78': [DAY, OTHER], '18': [OTHER], 'Blue': [OTHER], 'Red': [DAY, OTHER], 'Full': [OTHER]}, got)
    check('... and it is said', f'{LST} 82 {DAY}: not taken - Phase 2 refused 82MHz ({FLUX})' in out.getvalue(), out.getvalue())
    from astropy.io import fits
    image = os.path.join(root, 'image.fits')                            # an image that exists, of a dark hour
    fits.PrimaryHDU(header=fits.Header([('DATE-OBS', '2025-01-15T06:00:00'), ('DATE-END', '2025-01-15T07:00:00')])).writeto(image)
    entries = [(d, f'/x/{d}', image) for d in (DAY, OTHER)]
    from exopipe.phase3.lib.masters import deep_stages
    co = types.SimpleNamespace(find_subband_alignment_image=lambda sd, f: None, find_wideband_alignment_image=lambda *a: None,
                               wideband_admission_findings=lambda *a: [])
    with setting(admit, build_record=lambda c: None, build_time=lambda c: ('w', 0.0), seen_nights=lambda c: {}, admitted_nights=lambda c: set(),
                 science_dirs_before=lambda *a, **k: []), setting(deep_stages, _freq=lambda s: s):
        take, why = admit.nights_to_admit(LST, '82MHz', '/x', entries, EX.load(), co)
    check('a night added to an installed cell: not the refused one', why.get(DAY) == f'Phase 2 refused 82MHz ({FLUX})' and OTHER not in why
          and [t[0] for t in take] == [OTHER], (take, why))
    record(CFG.paths.PHASE2_ROOT, LST, BUILT, {'82MHz': FLUX})
    cell = os.path.join(root, f'{LST}_82MHz')
    os.makedirs(os.path.join(cell, 'coadd_final'))
    with open(os.path.join(cell, 'coadd_final', 'weights.csv'), 'w') as f:
        f.write(f'date,in_master,qa3_scale,qa3_guard,sci_dir\n{BUILT},1,1.0,,x\n')
    os.makedirs(os.path.join(cell, 'subtracted'))                       # both nights left a residual, the record holds neither
    for d in (DAY, OTHER):
        open(os.path.join(cell, 'subtracted', f'{d}_I_sub_82MHz.fits'), 'w').close()
    with setting(membership, stage2_record=lambda c: dict(outlier={BUILT: False}, source='', disagree=[], problem=None),
                 solar_quarantined=lambda *a: False, named_out_of_master=lambda *a: ''), \
            setting(coadd, wideband_admission_findings=lambda *a: [], PHASE2_ROOT=CFG.paths.PHASE2_ROOT, **find):
        got, rep = admit.verify(cell, exclusions=set())
        other = [f'{LST} 82MHz {DAY}: EXCLUDED in data_decisions.csv but in the master']
        check('... any other finding about such a night stays one', admit.refused_by_phase2(other) == (other, []))
    with open(coadd.__file__) as f:
        body = next(n for n in ast.parse(f.read()).body if isinstance(n, ast.FunctionDef) and n.name == 'run_final_lst_freq')
    calls = [getattr(n.func, 'attr', getattr(n.func, 'id', '')) for n in ast.walk(body) if isinstance(n, ast.Call)]
    check('... the final stage asks it the same way', calls.count('refused_by_phase2') == calls.count('verify') == 1, calls)
    check('... and what is left out is reported with its reason', len(rep) == 1 and rep[0].startswith(f'{LST} 82MHz {DAY}: ') and FLUX in rep[0], rep)
    check("a Master's content test: the refused night is rightly not in its record, the other one is named, and a member that Phase 2 "
          'refused since stays', [x.split(':')[0] for x in got] == [f'{LST} 82MHz {OTHER}'] and 'ABSENT' in got[0], got)
    p = os.path.join(root, 'there')
    open(p, 'w').close()
    stack = {(sb, d): TS.stack_gates_now(LST, sb, d, [p], p, p, [p])[0] for sb in ('82MHz', '78MHz') for d in (DAY, OTHER)}
    check('10-minute stacks: the refused subband of the night is not stacked, the others are', [k for k, v in stack.items() if v] == [('82MHz', DAY)]
          and FLUX in stack['82MHz', DAY], stack)
    from exopipe.phase3.core import env
    weights = os.path.join(root, 'weights.csv')
    with open(weights, 'w') as f:
        f.write(f'date,qa3_scale\n{DAY},1.0\n{OTHER},1.0\n')
    clv15 = dict(phase3_snapshot_cube={}, phase3_tier_rules=dict(flux_scale_failed=lambda *a: ''),
                 phase3_snapshot_search=dict(night_verdict=lambda *a: '', frames_from_gpu=lambda *a: False))
    old = {k: sys.modules.get(k) for k in clv15}
    sys.modules.update({k: types.SimpleNamespace(**v) for k, v in clv15.items()})
    try:
        with setting(env, legacy=lambda: None), setting(coadd, load_exclusions=lambda **k: {(LST, '55', DAY)}), setting(TS, cube_root=lambda: root, deepflow_root=lambda: root, frozen_weights=lambda *a: weights,
                                                        nonmember_nights=lambda lst: {}):
            jobs, deep, drop = TS.admit_plan(LST, [CELL, f'{LST}_{OTHER}'], ['82MHz', '78MHz', '55MHz'])
    finally:
        for k, m in old.items():
            sys.modules.pop(k) if m is None else sys.modules.update({k: m})
    check('... nor planned, and the plan says why', {j.rsplit(' ', 1)[0] for j in jobs + deep} == {f'{CELL} 78MHz', f'{LST}_{OTHER} 82MHz', f'{LST}_{OTHER} 78MHz',
          f'{LST}_{OTHER} 55MHz'} and drop == [f'{CELL} 82MHz (Phase 2 refused 82MHz ({FLUX}))', f'{CELL} 55MHz (data_decisions)'], (jobs, deep, drop))
    with setting(TS, exclusion_readers_agree=lambda *a: (EX.for_tier('sublst'), None)):
        got = {(sb, d): NM._exclusion_gate(LST, sb, d)[1] for sb in ('82MHz', '78MHz') for d in (DAY, OTHER)}
    check('... and gets no residual as a night outside the Masters', [k for k, v in got.items() if v] == [('82MHz', DAY)], got)
    stacks = [f'/s/{LST}_{d}/82MHz/I/x_{d}.fits' for d in (DAY, OTHER)]

    def loo(found):
        block(TS.__file__, 'p2 = {n: why for n in sorted({p.split(os.sep)[-4]', 'for p in inputs:', dict(
            os=os, lst=LST, sb='82MHz', ex=EX.admission('sublst'), stacks=found, u=types.SimpleNamespace(refuse=lambda why: (_ for _ in ()).throw(Refusal(why)))))
    check('... and a stack of the refused night made earlier refuses the window Masters', FLUX in raises(Refusal, loo, stacks) and OTHER not in raises(Refusal, loo, stacks)
          and raises(Refusal, loo, stacks[1:]) == '')
    from exopipe.phase3.lib.flow import steps_sublst as FS
    model = dict(stacks={0: {DAY: 1, OTHER: 1}, 1: {DAY: 1}})
    check('... nor a flow', FS.excluded_stacks(model, LST, '82MHz')[1] == [DAY] and FS.excluded_stacks(model, LST, '78MHz')[1] == [])


def test_searches(root):
    from exopipe.phase3.lib.frames import tier_sublst as FT
    from exopipe.phase3.lib.search import deep_search, tests as ST, tier_snapshot as SN, tier_sublst as SS
    ref = os.path.join(root, 'refusals')
    os.makedirs(ref)

    def deep(scope, included=None, cadence_dates=(DAY, OTHER)):
        ns = dict(lst=LST, scope=scope, dates=list(cadence_dates), included_dates=included, _kd=lambda d: d, _refdir=ref, _attempt='t', csv=csv)
        said = block(deep_search.__file__, '# (0-p2) a subband that Phase 2 refused', "if _b02:      ", ns)
        return ns['dates'], said
    got = {s: deep(s)[0] for s in ('82MHz', '78MHz', 'Blue', 'Red', 'Full')}
    check('deep and 10-minute search: the refused night leaves the subband and the bands with it', got == {
        '82MHz': [OTHER], '78MHz': [DAY, OTHER], 'Blue': [OTHER], 'Red': [DAY, OTHER], 'Full': [OTHER]}, got)
    p = os.path.join(ref, f'{LST}_82MHz_phase2_excluded.csv')
    rows = list(csv.reader(open(p)))
    cols = next(c for s, c in deep_search.REFUSAL_COLUMNS if s == '_phase2_excluded.csv').split(',')
    check('... with a row of its own under the names the search gives its columns', rows == [[LST, '82MHz', DAY, f'Phase 2 refused 82MHz ({FLUX})', 't']]
          and len(cols) == len(rows[0]) == ST.REFUSAL_KINDS['phase2'][0] == SS.REFUSAL_COLUMNS['phase2'], rows)
    check('an append judges its own nights: an earlier one stays as it was searched', deep('Blue', included={OTHER})[0] == [DAY, OTHER]
          and deep('Blue', included={DAY})[0] == [OTHER])
    check('10-minute frames and widebands ask the same', FT.exclusions().is_excluded(LST, 'Blue', DAY) and not FT.exclusions().is_excluded(LST, 'Red', DAY))
    args = types.SimpleNamespace(snap_stage_root=os.path.join(root, 'nostage'), scopes=None, work=None)
    run = types.SimpleNamespace(dry_run=True, out_root=root)
    plan = SN.preflight(args, run, CELL)
    check('snapshot search: the refused subbands are not searched, the others are', '82MHz' not in plan['subbands'] and '18MHz' not in plan['subbands']
          and {'78MHz', '73MHz', '41MHz'} <= set(plan['subbands']) and plan['phase2_refused']['82MHz'] == f'Phase 2 refused 82MHz ({FLUX})', plan['subbands'])
    check('... and no band is formed with one', set(plan['phase2_groups']) == {'Blue'} and set(plan['excluded_groups']) == {'Blue', 'Green'}, plan['phase2_groups'])
    alone = SN.preflight(args, run, CELL, only_sb='82MHz')
    check('... a search of the refused subband alone is refused, and nothing is touched', alone['untouched'] and FLUX in alone['refuse'], alone['refuse'])
    out = os.path.join(root, 'groups')
    os.makedirs(out)
    import json
    for st in 'VI':
        with open(os.path.join(out, f'wideband_outcome_{st}.json'), 'w') as f:
            json.dump(dict(groups=dict(Red='searched', Green='searched', Blue='searched', Full='excluded')), f)
        for g in ('Red', 'Green', 'Blue'):
            open(os.path.join(out, f'runinfo_{g}_{st}_{CFG.search_snapshot.MODE}.json'), 'w').write('{}')
    seen = {}
    u = types.SimpleNamespace(check=lambda name, ok, **k: seen.setdefault(name, (ok, k)), note=lambda *a: None, meta={}, add_output=lambda *a, **k: None)
    why = raises(Exception, SN.wideband_completeness, u, plan, out)
    check('... a wideband searched with a refused member is no complete result', 'Blue_V:searched' in str(seen) + why and 'Red_V' not in str(seen) + why, (seen, why))
    with open(os.path.join(root, 'phase3_snapshot_group_search.py'), 'w') as f:
        f.write('x = 1\n')
    with setting(SN, engine_dir=lambda: root):
        old = SN.group_search_reads_refusals()
    with setting(SN, engine_dir=lambda: ENGINE):
        new = SN.group_search_reads_refusals()
    check('... and a group search in place that does not know them is told from one that does', (old, new) == (False, True))

    def ask(reads, **p):
        ns = dict(vars(SN), stages=['widebands'], cell=CELL, plan=dict(plan, refuse='', **p), group_search_reads_refusals=lambda: reads, engine_dir=lambda: 'the engine')
        block(SN.__file__, "if 'widebands' in stages and plan['phase2_groups']", '    if run.dry_run:', ns)
        return ns['plan']['refuse']
    check('... the first is not run on an hour with a band to leave out, and is on any other', FLUX in ask(False) and 'Blue' in ask(False)
          and ask(True) == '' == ask(False, phase2_groups=[]), ask(False))


def test_frames_and_flow():
    from exopipe.phase3.lib.flow import steps_snapshot as FL
    from exopipe.phase3.lib.frames import tier_snapshot as FR
    ended = []

    class Unit:
        meta = {}

        def __init__(self, name):
            self.name = name

        def __enter__(self):
            return self

        def __exit__(self, kind, e, tb):
            ended.append((self.name, kind, str(e)))
            return kind is NoInput

        def set_admitted(self, nights):
            self.nights = nights
    ctx = types.SimpleNamespace(dry=False, phase2_out={}, run=types.SimpleNamespace(upstream_refused=lambda *a, **k: False, unit=lambda name, **k: Unit(name)))
    with contextlib.redirect_stdout(io.StringIO()):
        left = FR.without_refused(ctx, CELL, LST, DAY, ['78MHz', '82MHz'], ['stage', 'cube'])
        check('snapshot frames: the refused subband is not staged, the other one is', left == ['78MHz'] and list(ctx.phase2_out) == ['82MHz'] and not ended, left)
        left = FR.without_refused(ctx, CELL, LST, DAY, ['82MHz'], ['stage', 'cube'])
        check('... with none left every stage ends without input, by the reason', left == [] and [(n, k) for n, k, _ in ended] == [
            (f'{CELL}_stage', NoInput), (f'{CELL}_cube', NoInput)] and all(FLUX in e for _, _, e in ended), ended)
        left = FR.without_refused(ctx, f'{LST}_{OTHER}', LST, OTHER, ['82MHz'], ['stage'])
        check('... another night keeps it', left == ['82MHz'] and ctx.phase2_out == {})
    check('snapshot flow: the identity of a refused subband admits no night', EX.admission('snapshot').is_excluded(LST, '82MHz', DAY))
    ns = dict(exclusions=EX, lst=LST, date=DAY, sb='82MHz', NoInput=NoInput,
              u=types.SimpleNamespace(add_input=lambda *a, **k: None, set_admitted=lambda n: None))
    text = ("E = exclusions.admission('snapshot')\n    u.add_input(E.path, extra={'role': 'data_decisions'})", 'if E.is_excluded(lst, sb, date):\n        if c.flow_snapshot')
    why = raises(NoInput, block, FL.__file__, *text, ns)
    check('... and it is not flowed', why == f'{LST} 82MHz {DAY} is not flowed: Phase 2 refused 82MHz ({FLUX})', why)
    check('... the others are', raises(NoInput, block, FL.__file__, *text, dict(ns, sb='78MHz')) == '')


def test_photometry(root):
    from exopipe.phase3.lib.photometry import fluxscale as FX, hour_account as HA, steps_cutouts as SC
    cubes = os.path.join(root, 'cubes')
    with setting(FX, cube_path=lambda cell, sb, S, cube_root=None: os.path.join(cubes, f'{sb}_{S}')):
        os.makedirs(cubes)
        for sb in CFG.instrument.SUBBAND_BANDS['Blue']:
            for S in 'IV':
                open(os.path.join(cubes, f'{sb}_{S}'), 'w').close()
        got = FX.members_read(CELL, 'Blue')
        check('photometry: the members a wideband is cut from, without the refused one', '82MHz' not in got and '78MHz' in got, got)
        rec = {os.path.normpath(os.path.join(cubes, f'{sb}_{S}')): 1 for sb in ('82MHz', '78MHz') for S in 'IV'}
        with setting(FX, _manifest_complete=lambda *a: True):
            check('... no cutout of the refused subband is made', (FX.generation_job(CELL, '82MHz', rec), FX.generation_job(CELL, '78MHz', rec)) == (False, True))
    check('... the resume identity of its cutouts is empty, and of the bands with it', SC.cutout_admitted(CELL, '82MHz') == [] == SC.cutout_admitted(CELL, 'Blue')
          and SC.cutout_admitted(CELL, '78MHz') == [f'{CELL}:78MHz'])
    me = types.SimpleNamespace(run=types.SimpleNamespace(out_root=root, step='photometry'), frames_rec={}, up={}, dirs={}, _own_refusal=lambda *a: None)
    got = HA.Facts._unlisted(me, f'{LST}_82MHz', 'I', DAY)
    check('... the account of an hour names it', got[0] == HA.NIGHT_REFUSED and got[1] == 'phase2' and FLUX in got[2], got)


def test_other_steps(root):
    from exopipe.phase3.core import driver
    from exopipe.phase3.followup import snapshots
    from exopipe.phase3.lib.curves import plan as CP
    from exopipe.phase3.lib.install import steps_enqueue
    fleet = os.path.join(root, 'fleet')
    os.makedirs(os.path.join(fleet, CELL))
    for sb in CFG.instrument.ALL_SUBBANDS:                                       # searched before Phase 2 refused it
        open(os.path.join(fleet, CELL, f'admission_{sb}.csv'), 'w').close()
    with setting(CFG.paths, SNAPSHOT_FLEET_OUT=fleet):
        pl = CP.plan_cell(CELL, None, ('I', 'V'), EX.for_tier('snapshot'), CFG.curves, CFG.instrument.ALL_SUBBANDS)
    check('light curves: the refused subbands are left out with their reason, as the excluded one', {sb for sb, i in pl['subbands'].items() if i['status'] == 'excluded'}
          == {'18MHz', '55MHz', '82MHz'} and FLUX in pl['subbands']['82MHz']['reason']
          and 'data_decisions.csv' in pl['subbands']['55MHz']['reason'], {sb: i['status'] for sb, i in pl['subbands'].items()})
    got = [snapshots.snap_refusal(LST, d, sb) for sb, d in (('82MHz', DAY), ('82MHz', OTHER), ('78MHz', DAY), ('55MHz', DAY))]
    check('follow-up: no 10-second frame of it is read', FLUX in (got[0] or '') and got[1] is None and got[2] is None and 'excluded' in got[3], got)
    cell = os.path.join(root, 'rerun')
    os.makedirs(os.path.join(cell, 'coadd_final'))
    with open(os.path.join(cell, 'coadd_final', 'weights.csv'), 'w') as f:
        f.write(f'date\n{DAY}\n{OTHER}\n')
    check('a search again of the cell\'s nights leaves the refused one out', steps_enqueue.rerun_nights(cell, LST, '82MHz', 'all') == [OTHER]
          and steps_enqueue.rerun_nights(cell, LST, '78MHz', 'all') == [DAY, OTHER])
    front, got = dict(outcome='done', stages={'p1.13MHz': 'done'}), []
    for d in (DAY, OTHER):
        done = os.path.join(CFG.paths.PHASE2_ROOT, LST, d, 'Science_20261227_120000')
        for S in 'IV':
            os.makedirs(os.path.join(done, '13MHz', S, 'deep'))
            with open(os.path.join(done, '13MHz', S, 'deep', f'13MHz-{S}-x.fits'), 'w') as f:
                f.write('x')
        got.append(driver.imaged_only_done(dict(phase2_run=done, front=front)))
    check('the retention test: 13 MHz is no evidence where Phase 2 refused it', got == [(), ('13MHz',)], got)


def engine(root, name):
    """A module of this tree's snapshot engine, with the test's Phase 2 archive and exclusion list."""
    sys.path.insert(0, ENGINE)
    try:
        import phase3_snapshot_search as SS
        SS.PHASE2_ROOT = CFG.paths.PHASE2_ROOT
        return SS if name == SS.__name__ else __import__(name)
    finally:
        sys.path.remove(ENGINE)


def test_engine(root):
    SS = engine(root, 'phase3_snapshot_search')
    check("4. the engine's exclusion list stays the list", SS.excluded_subbands(LST, DAY, CFG.paths.DATA_DECISIONS) == {'55MHz'})
    check('the engine reads the same refusals', SS.phase2_refused(LST, DAY) == inputs.phase2_refused(LST, DAY) and SS.phase2_refused(LST, OTHER) == {})

    def search(sb):
        argv, called = ['x', '--lst', LST, '--date', DAY, '--subband', sb, '--stokes', 'I', '--out', root, '--cutouts-from-cubes'], []
        out = io.StringIO()
        with setting(sys, argv=argv), setting(SS, regen_cutouts=lambda *a: called.append(a), excluded_subbands=lambda *a: set()), contextlib.redirect_stdout(out):
            try:
                SS.main()
            except SystemExit as e:
                return e.code, out.getvalue(), called
        return 0, out.getvalue(), called
    code, said, called = search('82MHz')
    check('... its search refuses the subband as an excluded one (exit 3), before it reads anything', code == 3 and FLUX in said and not called, (code, said))
    check('... and runs for another', search('78MHz')[0] == 0 and len(search('78MHz')[2]) == 1)
    GS = engine(root, 'phase3_snapshot_group_search')
    p2 = SS.phase2_refused(LST, DAY)
    check('... no wideband is formed with it; 18 MHz only leaves its band', {g: GS.phase2_refused_members(g, p2) for g in ('Red', 'Green', 'Blue', 'Full')}
          == dict(Red=[], Green=[], Blue=['82MHz'], Full=['82MHz']))
    # production's exclusion reader, which the engine takes from /lustre/gh/main/exopipe: a stand-in that excludes nothing
    CP = types.ModuleType('exopipe.phase3.coadd_full_pipeline')
    CP.load_exclusions, CP.is_excluded = lambda **k: set(), lambda *a: False
    out, outcome = os.path.join(root, 'wide'), dict.fromkeys(('Red', 'Green', 'Blue', 'Full'), 'pending')
    os.makedirs(out)

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop
    path, env = list(sys.path), dict(os.environ)
    sys.modules[CP.__name__] = CP
    os.environ.update(P3_SNAP_CUTOUTS='0', P3_SNAP_CUTOUT_ROOT=root)
    with setting(GS, excluded_subbands=stop):
        raises(Stop, GS._run_group_search, LST, DAY, 'I', out, 5.0, None, 1, 100, outcome)
        check('... the group search leaves Blue and Full unformed, by a file each, and goes on with Red and Green', outcome == dict(
            Red='pending', Green='pending', Blue='excluded', Full='excluded') and sorted(os.listdir(out)) == [
            'wideband_Blue_I_REFUSED.txt', 'wideband_Full_I_REFUSED.txt'] and FLUX in open(os.path.join(out, 'wideband_Blue_I_REFUSED.txt')).read(), outcome)
    with setting(GS, excluded_subbands=lambda *a: set(), FLOW_MODE=True):
        got = GS.regen_group_cutouts(LST, DAY, 'Blue', 'I', out)
    del sys.modules[CP.__name__]
    sys.path[:] = path
    os.environ.clear()
    os.environ.update(env)
    check('... and cuts nothing from such a band', got == 'excluded', got)
    C = module(os.path.join(ENGINE, 'cell.py'), 'snapshot_cell_of_the_test')
    said = []
    me = types.SimpleNamespace(lst=LST, date=DAY, cell=CELL, subbands=['18MHz', '78MHz', '82MHz'], log=said.append)
    text = ('# what Phase 2 refused of the hour is neither staged', 'self.cores_budget = a.cores_budget')
    ns = dict(self=me, _phase2_refusals=C._phase2_refusals, PHASE2_ROOT=CFG.paths.PHASE2_ROOT)
    block(C.__file__, *text, ns)
    check('... the cell driver neither stages nor searches it', me.subbands == ['78MHz'] and len(said) == 2 and FLUX in said[1], (me.subbands, said))
    me.subbands = ['82MHz']
    why = raises(SystemExit, block, C.__file__, *text, ns)
    check('... and refuses a cell of which nothing is left', 'every subband asked for' in why, why)
    if not os.path.isdir(CLV15):
        print("SKIP  production's snapshot engine is not on this machine")
        return
    with open(os.path.join(CLV15, 'phase3_snapshot_group_search.py')) as f:
        has = 'phase2_refused(' in f.read()
    print(f"NOTE  production's snapshot engine ({CLV15}) " + ('has the reader' if has else 'does not have the reader yet: v2 refuses a cell whose widebands need it'))


def main():
    with tempfile.TemporaryDirectory(prefix='p2ref_') as tmp:
        root = os.path.join(tmp, 'phase2')
        record(root, LST, DAY, {'41MHz': RMS}, 'Science_20260101_000000')               # an older run, which refused another one
        record(root, LST, DAY, ROWS)
        record(root, LST, OTHER, None)
        dd = os.path.join(tmp, 'data_decisions.csv')
        with open(dd, 'w') as f:
            f.write(f'lst,subband,date,verdict,reason\n{LST},55MHz,{DAY},exclude,made here\n')
        gpu = os.path.join(tmp, 'gpu_cells.txt')
        open(gpu, 'w').close()
        work = lambda n: (os.makedirs(os.path.join(tmp, n)), os.path.join(tmp, n))[1]     # noqa: E731
        with setting(CFG.paths, PHASE2_ROOT=root, DATA_DECISIONS=dd, SNAPSHOT_GPU_FRAME_CELLS=gpu):
            for fn, own in ((test_reader, True), (test_admission, False), (test_every_place_asks, False), (test_masters, True), (test_searches, True), (test_frames_and_flow, False),
                            (test_photometry, True), (test_other_steps, True), (test_engine, True)):
                try:
                    fn(*([work(fn.__name__)] if own else []))
                except Exception as e:                                                # noqa: BLE001 - one failure hides no other test
                    import traceback
                    traceback.print_exc()
                    check(f'{fn.__name__} runs to its end', False, repr(e))
    print(f'{N[0]} checks, {len(FAILS)} failed' + (': ' + '; '.join(FAILS) if FAILS else ''))
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
