#!/usr/bin/env python3
"""process_subband --mode hour: one subband-hour of v2 Phase 1 in ONE job (the per-hour driver's front end,
exopipe/phase3/core/front.py), nothing submitted.

1. Setup runs as the setup stage does (its archive ATTEMPT.json, its peel list) but submits no Peel array and no Image job;
   then every staged set is peeled as its array task (SLURM_ARRAY_TASK_ID, logs/Peel_<i>.log), at most 4 at a time (the
   array's '%4'), then the image stage runs (logs/Image.log) and its exit is the hour's; the program's directory is first on
   PYTHONPATH, as the sbatch wraps export it.
2. A failed peel task: no image stage (the Image job's afterok), exit 1, and this node's /fast work directory of the
   subband-hour removed (a completed hour keeps it for the image stage's own cleanup).
3. Neither --peel_sky nor --peel_rfi: no peel task (such a task does nothing); the image stage's refusal (exit 3) is the
   hour's exit, the work directory removed.
4. A setup refusal (the bad-antenna lookup) exits 3 with REFUSED.json in the archive directory; nothing else runs; the work
   directory is removed.
4b. The RFI peel gets PEELING_PARAMS['rfi_ld_library_path'] first on LD_LIBRARY_PATH (production's subband_tasks.py:590-593);
   without the key its environment is unchanged.
5. The hour from --lst_label and --hour_date (hour_utc_range: pipeline_controller's own segmentation); neither given with
   no --start_time: exit 1; a segmentation that is not one segment of that label and date is refused.
6. The front end's roots (exopipe/common/phase_roots): apply() puts EXOPIPE_PHASE1_ROOT on pipeline_config.LUSTRE_ARCHIVE_DIR
   and phase2_config.CELERY_IMAGE_ROOT, EXOPIPE_PHASE2_WORK_ROOT on phase2_config.PHASE2_WORKING_DIR and PHASE2_ARCHIVE_DIR,
   EXOPIPE_JUPITER_ROOT on jupiter_flag_qa.JOVIAN_ROOT (the Jovian copies follow it), EXOPIPE_PHASE1_SETTINGS' names on
   pipeline_config (an unknown name: ValueError), and raw_root() is EXOPIPE_RAW_ROOT (the raw finder reads it); unset,
   nothing changes; process_subband, post_process_science and phase2_controller call apply() before anything else in their
   main; the two config modules keep production's text (dewarp gate G-D0b pins them).
7. With the refactor window's roots set (core/front.roots without the key front:epoch), nothing the three programs write
   lands under a production root (core/front.production_roots: paths.PHASE1_ROOT, PHASE2_ROOT, front.PHASE2_WORK_ROOT,
   paths.PRODUCTION_ROOTS): every write location they read resolves outside them, and every absolute path written in the
   Phase 1 / Phase 2 / common / tools modules they import or start that lies under one is one of the four apply() replaces.
7b. The Phase 3 library they reach (a static call graph through their imports and the scripts they start): no reached
   writer names a production path; every '.py' literal in reached code is a program or a known started script.
8. post_process_science --defer_email (R-GREGG-20261112-ONE-EMAIL-AT-END-OF-PHASE3): no SMTP connection is opened, on the
   normal report and on the every-subband-refused exit, on a first and on a resubmitted attempt; the report is written to
   QA/wideband_email_deferred.json.
Data-free (the stubs and the stubbed setup of tests/test_subband_refusal_record.py); processes are faked.
"""
import ast
import os
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
from test_subband_refusal_record import EX, _exit, _setup_env  # noqa: E402


class _Procs:
    """A fake subprocess.Popen for the peel and image processes: each ends at its second poll (or at wait) with the exit
    the test gives ((mode, task) -> rc, default 0); it records the order, the peak number running and the logs."""

    def __init__(self, rcs=None):
        self.rcs, self.started, self.running, self.peak = dict(rcs or {}), [], 0, 0

    def __call__(self, argv, stdout=None, stderr=None, stdin=None, env=None, cwd=None):
        outer = self
        mode = argv[argv.index('--mode') + 1]
        task = env.get('SLURM_ARRAY_TASK_ID') if mode == 'peel' else None
        self.started.append((mode, task, os.path.basename(stdout.name), env['PYTHONPATH'].split(os.pathsep)[0],
                             argv[argv.index('--work_dir') + 1]))
        self.running += 1
        self.peak = max(self.peak, self.running)

        class P:
            polls, ended = 0, False
            rc = outer.rcs.get((mode, task), 0)

            def _end(self):
                if not self.ended:
                    self.ended = True
                    outer.running -= 1
                return self.rc

            def poll(self):
                self.polls += 1
                return self._end() if self.polls >= 2 else None

            def wait(self):
                return self._end()
        return P()


def _hour_env(monkeypatch, tmp_path, rcs=None, peel=True, **kw):
    PS, args, work, archive, sbatch = _setup_env(monkeypatch, tmp_path, **kw)
    procs = _Procs(rcs)
    sp = PS.subprocess
    monkeypatch.setattr(PS, 'subprocess', types.SimpleNamespace(run=sp.run, CalledProcessError=sp.CalledProcessError,
                                                                Popen=procs, DEVNULL=-3, STDOUT=-2))
    monkeypatch.setattr(PS.time, 'sleep', lambda s: None)
    args.mode, args.hour_date, args.peel_sky, args.peel_rfi = 'hour', None, peel, False
    return PS, args, work, archive, sbatch, procs


def test_hour_mode_peels_four_at_a_time_then_images(tmp_path, monkeypatch):
    PS, args, work, archive, sbatch, procs = _hour_env(monkeypatch, tmp_path, found=6)
    assert _exit(lambda: PS.run_stage_hour(args)) == 0
    assert sbatch == [], sbatch                                          # nothing submitted
    assert os.path.isfile(os.path.join(archive, EX.ATTEMPT_RECORD))      # setup began the attempt
    peels = [s for s in procs.started if s[0] == 'peel']
    assert [s[1] for s in peels] == [str(i) for i in range(6)] and [s[2] for s in peels] == [f'Peel_{i}.log' for i in range(6)]
    assert procs.started[-1][:3] == ('image', None, 'Image.log') and len(procs.started) == 7, procs.started
    assert procs.peak == PS.PEEL_CONCURRENCY == 4, procs.peak
    script_dir = os.path.dirname(os.path.abspath(PS.__file__))
    assert all(s[3] == script_dir and s[4] == work for s in procs.started), procs.started
    assert os.path.isdir(os.path.join(archive, 'logs'))


def test_a_failed_peel_stops_the_hour_before_imaging(tmp_path, monkeypatch):
    PS, args, work, archive, sbatch, procs = _hour_env(monkeypatch, tmp_path, rcs={('peel', '1'): 1}, found=3)
    assert _exit(lambda: PS.run_stage_hour(args)) == 1
    assert [s[0] for s in procs.started] == ['peel'] * 3, procs.started
    assert not os.path.exists(work) and os.path.isdir(os.path.dirname(work)), work      # only the subband's directory
    assert os.path.isfile(os.path.join(archive, EX.ATTEMPT_RECORD))                    # the archive keeps its records
    (tmp_path / 'ok').mkdir()
    PS2, args2, work2, *_ = _hour_env(monkeypatch, tmp_path / 'ok', found=2)
    assert _exit(lambda: PS2.run_stage_hour(args2)) == 0 and os.path.isdir(work2)      # a completed hour: kept


def test_no_peel_flags_no_peel_tasks_and_the_image_exit_is_the_hours(tmp_path, monkeypatch):
    PS, args, work, archive, sbatch, procs = _hour_env(monkeypatch, tmp_path, rcs={('image', None): 3}, peel=False)
    assert _exit(lambda: PS.run_stage_hour(args)) == 3
    assert [s[0] for s in procs.started] == ['image'], procs.started
    assert not os.path.exists(work), work


def test_a_setup_refusal_ends_the_hour(tmp_path, monkeypatch):
    PS, args, work, archive, sbatch, procs = _hour_env(monkeypatch, tmp_path, lookup_error='the MNC helper exited with '
                                                                                         'status 1')
    assert _exit(lambda: PS.run_stage_hour(args)) == EX.REFUSED_EXIT_CODE
    assert os.path.isfile(os.path.join(archive, EX.REFUSAL_RECORD)) and procs.started == [] and sbatch == []
    assert not os.path.exists(work), work


def test_remove_hour_work_dir_removes_only_the_subband_hour(tmp_path, monkeypatch):
    from exopipe.phase1 import process_subband as PS
    monkeypatch.setattr(PS, 'NVME_WORK_ROOT', str(tmp_path / 'nvme'))
    a = types.SimpleNamespace(lst_label='05h', start_time='2025-11-01:10:09:18', run_label='Run_x', subband='46MHz')
    d = tmp_path / 'nvme' / '05h' / '2025-11-01' / 'Run_x' / '46MHz'
    (d / 'x.ms').mkdir(parents=True)
    (tmp_path / 'nvme' / '05h' / '2025-11-01' / 'Run_x' / '55MHz').mkdir()
    assert PS.remove_hour_work_dir(a) == str(d) and not d.exists() and (d.parent / '55MHz').is_dir()
    assert PS.remove_hour_work_dir(a) is None                                            # none there
    for bad in (dict(subband='..'), dict(run_label='../..', subband='05h'), dict(subband='')):
        assert PS.remove_hour_work_dir(types.SimpleNamespace(**dict(vars(a), **bad))) is None, bad
    assert (tmp_path / 'nvme' / '05h').is_dir()


def test_the_rfi_peel_gets_the_library_path(tmp_path, monkeypatch):
    from exopipe.phase1 import process_subband as PS
    (tmp_path / 'peel_list.txt').write_text('/w/a.ms\n')
    monkeypatch.setattr(PS, 'load_state', lambda d: types.SimpleNamespace(peel_sky=True, peel_rfi=True))
    monkeypatch.setattr(PS.utils, 'redirect_casa_log', lambda *a: None)
    seen = []
    monkeypatch.setattr(PS, 'subprocess', types.SimpleNamespace(run=lambda cmd, **k: seen.append((cmd, k['env']))))
    monkeypatch.setenv('LD_LIBRARY_PATH', '/usr/x')
    monkeypatch.delenv('SLURM_ARRAY_TASK_ID', raising=False)
    monkeypatch.chdir(tmp_path)
    params = dict(PS.config.PEELING_PARAMS)
    params.pop('rfi_ld_library_path', None)
    monkeypatch.setattr(PS.config, 'PEELING_PARAMS', params)
    PS.run_stage_peel(types.SimpleNamespace(work_dir=str(tmp_path)))
    assert [e['LD_LIBRARY_PATH'] for _, e in seen] == ['/usr/x', '/usr/x'], seen                 # no key: unchanged
    seen.clear()
    monkeypatch.setattr(PS.config, 'PEELING_PARAMS', dict(params, rfi_ld_library_path='/opt/lib'))
    PS.run_stage_peel(types.SimpleNamespace(work_dir=str(tmp_path)))
    assert [e['LD_LIBRARY_PATH'] for _, e in seen] == ['/usr/x', '/opt/lib:/usr/x'], seen         # sky peel unchanged
    assert params['rfi_env'] in seen[1][0] and params['sky_env'] in seen[0][0]


def test_the_hour_from_its_lst_label_and_date(tmp_path, monkeypatch):
    PS, args, work, archive, sbatch, procs = _hour_env(monkeypatch, tmp_path)
    seen = []

    def rng(lst, date):
        seen.append((lst, date))
        return '2025-11-01:10:09:18', '2025-11-01:11:09:08'
    monkeypatch.setattr(PS, 'hour_utc_range', rng)
    args.start_time = args.end_time = None
    args.hour_date = '2025-11-01'
    assert _exit(lambda: PS.run_stage_hour(args)) == 0
    assert seen == [('05h', '2025-11-01')] and args.start_time == '2025-11-01:10:09:18', (seen, args.start_time)
    args.start_time = args.end_time = args.hour_date = None
    assert _exit(lambda: PS.run_stage_hour(args)) == 1


def test_hour_utc_range_refuses_a_segmentation_that_is_not_the_hour(monkeypatch):
    from exopipe.phase1 import pipeline_controller as PC
    from exopipe.phase1 import process_subband as PS

    def T(isot):
        return types.SimpleNamespace(isot=isot)

    class Sched:
        jobs = []

        def parse_range(self, rng, date):
            assert rng == '05h-06h' and date == '2025-11-01', (rng, date)
            return 'a', 'b'

        def generate_jobs(self, a, b):
            return list(Sched.jobs)
    monkeypatch.setattr(PC, 'LSTScheduler', Sched)
    Sched.jobs = [{'start': T('2025-11-01T10:09:18.000'), 'end': T('2025-11-01T11:09:08.000'), 'lst_label': '05h'}]
    assert PS.hour_utc_range('05h', '2025-11-01') == ('2025-11-01:10:09:18.000', '2025-11-01:11:09:08.000')
    for jobs in ([], Sched.jobs * 2, [dict(Sched.jobs[0], lst_label='06h')],
                 [dict(Sched.jobs[0], start=T('2025-11-02T00:09:18.000'))]):
        Sched.jobs = jobs
        with pytest.raises(ValueError):
            PS.hour_utc_range('05h', '2025-11-01')



def _keep(monkeypatch, m, a):
    """m.a restored after the test (removed again when m had no a: PEEL_SOLUTION_STAGES is production's, not v2's)."""
    if hasattr(m, a):
        monkeypatch.setattr(m, a, getattr(m, a))
    else:
        monkeypatch.setattr(m, a, None, raising=False)
        monkeypatch.delattr(m, a)


def test_phase_roots_apply_sets_the_config_roots(monkeypatch):
    from exopipe.common import phase2_config as P2
    from exopipe.common import phase_roots as PR
    from exopipe.common import pipeline_config as PC
    from exopipe.phase1 import jupiter_flag_qa as JQ
    attrs = ((PC, 'LUSTRE_ARCHIVE_DIR'), (P2, 'CELERY_IMAGE_ROOT'), (P2, 'PHASE2_WORKING_DIR'), (P2, 'PHASE2_ARCHIVE_DIR'),
             (JQ, 'JOVIAN_ROOT'))
    before = [getattr(m, a) for m, a in attrs]
    for m, a in attrs + ((PC, 'PEELING_PARAMS'), (PC, 'PEEL_SOLUTION_STAGES')):
        _keep(monkeypatch, m, a)                                         # restored after the test
    for v in (PR.PHASE1_ROOT_ENV, PR.PHASE2_ROOT_ENV, PR.PHASE2_WORK_ROOT_ENV, PR.JUPITER_ROOT_ENV, PR.RAW_ROOT_ENV,
              PR.SETTINGS_ENV):
        monkeypatch.delenv(v, raising=False)
    assert PR.apply() == {} and [getattr(m, a) for m, a in attrs] == before
    assert PR.raw_root() == PR.DEFAULT_RAW_ROOT == '/lustre/pipeline/night-time/averaged/'
    monkeypatch.setenv(PR.PHASE1_ROOT_ENV, '/t/p1')
    monkeypatch.setenv(PR.PHASE2_ROOT_ENV, '/t/p2')                     # the copy-out's: no Phase 2 attribute
    monkeypatch.setenv(PR.PHASE2_WORK_ROOT_ENV, '/t/p2work')
    monkeypatch.setenv(PR.JUPITER_ROOT_ENV, '/t/p1/_jupiter')
    monkeypatch.setenv(PR.RAW_ROOT_ENV, '/t/raw')
    monkeypatch.setenv(PR.SETTINGS_ENV, '{"PEELING_PARAMS": {"rfi_ld_library_path": "/opt/lib"}, "PEEL_SOLUTION_STAGES": '
                                        '["sky"]}')
    got = PR.apply()
    assert [getattr(m, a) for m, a in attrs] == ['/t/p1', '/t/p1', '/t/p2work', '/t/p2work', '/t/p1/_jupiter'], got
    assert len(got) == 7 and PR.raw_root() == '/t/raw' and got['pipeline_config.LUSTRE_ARCHIVE_DIR'] == '/t/p1', got
    assert PC.PEELING_PARAMS == {'rfi_ld_library_path': '/opt/lib'} and PC.PEEL_SOLUTION_STAGES == ('sky',)
    assert JQ.dest_dir_for('05h', '2025-11-01', 'Run_x', '46MHz') == '/t/p1/_jupiter/05h/2025-11-01/Run_x/46MHz'
    monkeypatch.setenv(PR.SETTINGS_ENV, '{"LUSTRE_ARCHIVE_DIR": "/elsewhere"}')
    with pytest.raises(ValueError):
        PR.apply()
    assert PC.LUSTRE_ARCHIVE_DIR == '/t/p1'
    from exopipe.phase3.config import CFG
    assert set(CFG.front.PHASE1_SETTINGS) <= set(PR.SETTINGS_KEYS)


def test_the_jovian_copy_goes_where_apply_points_it(tmp_path, monkeypatch):
    from exopipe.common import phase_roots as PR
    from exopipe.phase1 import jupiter_flag_qa as JQ
    monkeypatch.setattr(JQ, 'JOVIAN_ROOT', JQ.JOVIAN_ROOT)
    monkeypatch.setenv(PR.JUPITER_ROOT_ENV, str(tmp_path / 'jov'))
    PR.apply()
    seen = []
    monkeypatch.setattr(JQ, 'read_record', lambda rec: [{'row': 1}])
    monkeypatch.setattr(JQ, 'copy_jupiter_rows', lambda rows, src, dest, **k: seen.append(dest))
    base = tmp_path / 'arch'
    (base / 'QA').mkdir(parents=True)
    (base / 'QA' / JQ.RECORD_NAME.format(subband='46MHz')).write_text('x')
    JQ.copy_from_archive(str(base), '05h', '2025-11-01', 'Run_x', '46MHz')
    assert seen == [str(tmp_path / 'jov' / '05h' / '2025-11-01' / 'Run_x' / '46MHz')], seen


def _window_env(monkeypatch):
    """The environment the front end gives every program of a window hour (core/front._env of front.roots() with the
    default configuration), set; returns (roots, the production roots)."""
    from exopipe.common import phase_roots as PR
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import front
    assert not CFG.paths.PRODUCTION_WRITES
    monkeypatch.setattr(CFG.paths, 'PRODUCTION_WRITES_ALLOWED', {k: v for k, v in CFG.paths.PRODUCTION_WRITES_ALLOWED.items()
                                                                 if k != front.ALLOW_KEY})     # without its key: the test roots
    rts = front.roots()
    assert front.root_refusal(rts) is None, front.root_refusal(rts)
    for var, name in ((PR.PHASE1_ROOT_ENV, 'phase1'), (PR.PHASE2_ROOT_ENV, 'phase2'), (PR.PHASE2_WORK_ROOT_ENV, 'phase2_work'),
                      (PR.JUPITER_ROOT_ENV, 'jupiter')):
        monkeypatch.setenv(var, rts[name])
    monkeypatch.setenv(PR.RAW_ROOT_ENV, CFG.paths.RAW_ROOT)              # the hour's own (new_hours.raw_root)
    import json
    monkeypatch.setenv(PR.SETTINGS_ENV, json.dumps(CFG.front.PHASE1_SETTINGS))
    return rts, [os.path.normpath(p) for p in front.production_roots()]


def _under_any(path, roots):
    p = os.path.normpath(os.path.abspath(path))
    return [r for r in roots if p == r or p.startswith(r.rstrip('/') + '/')]


# the absolute paths under a production root written in the Phase 1 / Phase 2 / common modules of the three programs, each
# replaced by phase_roots.apply() before the program does anything (module, its line's text, the attribute apply sets)
REPLACED = {('exopipe/common/phase2_config.py', 'CELERY_IMAGE_ROOT'), ('exopipe/common/phase2_config.py', 'PHASE2_WORKING_DIR'),
            ('exopipe/common/phase2_config.py', 'PHASE2_ARCHIVE_DIR'), ('exopipe/phase1/jupiter_flag_qa.py', 'JOVIAN_ROOT')}


PROGRAMS = ('exopipe/phase1/process_subband.py', 'exopipe/phase1/post_process_science.py',
            'exopipe/phase2/phase2_controller.py')
# The scripts the programs' code starts by path: every '.py' literal in the code they reach names a program or one of
# these (test 7b checks it), and their code is reached too (each one's definitions and __main__ block).
SUBPROCESS_SCRIPTS = {
    'exopipe/common/pipeline_config.py': 'sun_limits.site (loaded by its path, exopipe/common/)',
    'exopipe/phase2/align_images.py': 'phase2_controller and phase3/lib/search/search_i (exopipe/phase2/)',
    'exopipe/phase2/flow_cascade_dewarp.py': 'cascade_dewarp (conda run, the flow environment)',
    'exopipe/phase3/lib/search/search_v.py': 'phase2_controller (<package>/phase3/lib/search/)',
    'tools/get_bad_antennas_mnc.py': 'pipeline_utils (<repository>/tools/)',
}
# calls that write a file or a directory (beside open() for writing and os.replace)
WRITE_CALLS = {'makedirs', 'mkdir', 'copy', 'copy2', 'copyfile', 'copytree', 'move', 'rmtree', 'rename', 'remove', 'unlink',
               'symlink', 'link', 'to_csv', 'to_parquet', 'to_json', 'writeto', 'savefig', 'save', 'savez',
               'savez_compressed', 'dump', 'write', 'write_text', 'write_bytes', 'atomic_write_json', 'checked_copy',
               'touch'}


def _modpath(name):
    p = os.path.join(REPO, *name.split('.'))
    for c in (p + '.py', os.path.join(p, '__init__.py')):
        if os.path.isfile(c):
            return os.path.relpath(c, REPO)


def _main_block(n):
    t = n.test if isinstance(n, ast.If) else None
    return (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == '__name__'
            and any(isinstance(c, ast.Constant) and c.value == '__main__' for c in t.comparators))


def _docstrings(tree):
    """ids of the docstring constants of a module and of its functions and classes"""
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body \
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            out.add(id(n.body[0].value))
    return out


class _Mod:
    """One repository module: its top-level definitions (functions, classes, and module-level names as definitions of
    their own), the names it imports from the repository (relative imports resolved), its star imports."""

    def __init__(self, f):
        self.f = f
        self.tree = ast.parse(open(os.path.join(REPO, f)).read())
        self.docs = _docstrings(self.tree)
        self.defs, self.alias, self.imports, self.star = {}, {}, set(), []
        for n in self.tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.defs[n.name] = n
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            self.defs.setdefault(x.id, n)
        pkg = f[:-3].split('/')[:-1]
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    m = _modpath(a.name) if a.name.startswith('exopipe') else None
                    if m:
                        self.imports.add(m)
                        if a.asname:
                            self.alias[a.asname] = ('mod', m)
            elif isinstance(n, ast.ImportFrom):
                mod = '.'.join(pkg[:len(pkg) - n.level + 1] + ([n.module] if n.module else [])) if n.level \
                    else n.module or ''
                if not mod.startswith('exopipe'):
                    continue
                m = _modpath(mod)
                if m:
                    self.imports.add(m)
                for a in n.names:
                    if a.name == '*':
                        self.star += [m] if m else []
                        continue
                    sub = _modpath(f'{mod}.{a.name}')
                    if sub:
                        self.imports.add(sub)
                        self.alias[a.asname or a.name] = ('mod', sub)
                    elif m:
                        self.alias[a.asname or a.name] = ('obj', m, a.name)

    def refs(self, node, calls_only=False):
        """the (module, name) definitions a piece of code names"""
        out = set()
        for x in ast.walk(node):
            if calls_only:
                if not isinstance(x, ast.Call):
                    continue
                x = x.func
            if isinstance(x, ast.Name):
                if x.id in self.defs:
                    out.add((self.f, x.id))
                a = self.alias.get(x.id)
                if a and a[0] == 'obj':
                    out.add((a[1], a[2]))
            elif isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name):
                a = self.alias.get(x.value.id)
                if a and a[0] == 'mod':
                    out.add((a[1], x.attr))
        return out

    def import_time(self):
        """[(code, its calls only)] that runs when the module is imported: decorators (what they name), default values and
        module-level assignments (what they call), and the other top-level statements but the __main__ block (what they
        call)"""
        out = []
        for n in self.tree.body:
            if _main_block(n):
                continue
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out += [(d, False) for d in n.decorator_list]
                if not isinstance(n, ast.ClassDef):
                    out += [(d, True) for d in n.args.defaults + n.args.kw_defaults if d is not None]
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                out += [(n.value, True)] if n.value is not None else []
            else:
                out.append((n, True))
        return out


class _Reach:
    """A static call graph of the three programs. Modules: what they import from the repository (relative and star imports
    resolved) and the scripts they start (SUBPROCESS_SCRIPTS), transitively. Reached: every definition of a Phase 1 /
    Phase 2 / common / tools module and of a started script, the code that runs when any module is imported, a program's
    or a started script's __main__ block, and every top-level function, class (taken whole) or module-level name such
    code names, followed through the modules it is imported from. A reached function or class WRITES when it opens a file
    for writing or calls os.replace or one of WRITE_CALLS; the production paths it names: a literal, a module-level name
    built from literals (os.path.join, +, f-strings of such parts), here or where it is imported from, or a configuration
    value <x>.<section>.<KEY> of exopipe.phase3.config.CFG."""

    def __init__(self, prod):
        from collections import deque
        self.prod = prod
        self.mods, todo = {}, list(PROGRAMS) + list(SUBPROCESS_SCRIPTS)
        while todo:
            f = todo.pop()
            if f not in self.mods:
                self.mods[f] = _Mod(f)
                todo += sorted(self.mods[f].imports)
        starts = set(PROGRAMS) | set(SUBPROCESS_SCRIPTS)
        q = deque()
        for f, m in self.mods.items():
            for n, calls in m.import_time():
                q += [(k, (f, '<import>')) for k in m.refs(n, calls_only=calls)]
            if not f.startswith('exopipe/phase3/') or f in starts:
                q += [((f, k), None) for k in m.defs]
            if f in starts:
                q += [(k, (f, '<main>')) for n in m.tree.body if _main_block(n) for k in m.refs(n)]
        self.pred = {}
        while q:
            k, p = q.popleft()
            m = self.mods.get(k[0])
            if m is None or k in self.pred:
                continue
            node = m.defs.get(k[1])
            if node is None:
                a = m.alias.get(k[1])
                if a and a[0] == 'obj':
                    q.append(((a[1], a[2]), p))
                elif not a:
                    q += [((s, k[1]), p) for s in m.star]
                continue
            self.pred[k] = p
            q += [(r, k) for r in m.refs(node)]
        from exopipe.phase3.config import CFG, _Section
        self.cfg = CFG
        self.sections = {n for n in dir(CFG) if isinstance(getattr(CFG, n, None), type)
                         and issubclass(getattr(CFG, n), _Section)}

    def under(self, s):
        return isinstance(s, str) and s.startswith('/') and bool(_under_any(s, self.prod))

    def chain(self, k):
        out = []
        while k:
            out.append(f'{k[0]}:{k[1]}')
            k = self.pred.get(k)
        return ' <- '.join(out)

    def const_value(self, f, name, depth=0):
        """the string a module-level name of module f is assigned when it is built from constants only; else None"""
        m = self.mods.get(f)
        node = m.defs.get(name) if m else None
        if depth > 5:
            return None
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            a = m.alias.get(name) if m else None
            return self.const_value(a[1], a[2], depth + 1) if a and a[0] == 'obj' else None

        def ev(v):
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                return v.value
            if isinstance(v, ast.Name):
                return self.const_value(f, v.id, depth + 1)
            if isinstance(v, ast.BinOp) and isinstance(v.op, ast.Add):
                a, b = ev(v.left), ev(v.right)
                return a + b if a is not None and b is not None else None
            if isinstance(v, ast.JoinedStr):
                parts = [ev(p.value if isinstance(p, ast.FormattedValue) else p) for p in v.values]
                return ''.join(parts) if all(p is not None for p in parts) else None
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == 'join' and v.args:
                parts = [ev(a) for a in v.args]
                return os.path.join(*parts) if all(p is not None for p in parts) else None
            return None
        return ev(node.value)

    @staticmethod
    def writes(node):
        for n in ast.walk(node):
            if not isinstance(n, ast.Call):
                continue
            fn = n.func
            if isinstance(fn, ast.Name) and fn.id == 'open':
                mode = n.args[1] if len(n.args) > 1 else next((k.value for k in n.keywords if k.arg == 'mode'), None)
                if isinstance(mode, ast.Constant) and isinstance(mode.value, str) and any(c in mode.value for c in 'wax+'):
                    return True
                continue
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if name == 'replace' and isinstance(fn.value, ast.Name) and fn.value.id == 'os' or name in WRITE_CALLS:
                return True
        return False

    def production_paths(self, f, node):
        """[(line, what, the path)] of the production paths a piece of code of module f names"""
        m, out = self.mods[f], []
        for x in ast.walk(node):
            if isinstance(x, ast.Constant):
                if self.under(x.value):
                    out.append((x.lineno, 'literal', x.value))
                continue
            tgt = None
            if isinstance(x, ast.Name):
                if isinstance(m.defs.get(x.id), (ast.Assign, ast.AnnAssign)):
                    tgt = (f, x.id)
                elif m.alias.get(x.id, ('',))[0] == 'obj':
                    tgt = m.alias[x.id][1:]
            elif isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) \
                    and m.alias.get(x.value.id, ('',))[0] == 'mod':
                tgt = (m.alias[x.value.id][1], x.attr)
            elif isinstance(x, ast.Attribute) and isinstance(x.value, ast.Attribute) and x.value.attr in self.sections:
                v = getattr(getattr(self.cfg, x.value.attr), x.attr, None)
                vals = [v] if isinstance(v, str) else list(v.values()) if isinstance(v, dict) \
                    else list(v) if isinstance(v, (list, tuple, set)) else []
                out += [(x.lineno, f'config {x.value.attr}.{x.attr}', s) for s in vals if self.under(s)]
                continue
            if tgt:
                v = self.const_value(*tgt)
                if self.under(v):
                    out.append((x.lineno, tgt, v))
        return out

    def writers(self):
        """{(module, name): [production paths]} of every reached function or class that writes"""
        return {k: self.production_paths(k[0], self.mods[k[0]].defs[k[1]]) for k in sorted(self.pred)
                if not isinstance(self.mods[k[0]].defs[k[1]], (ast.Assign, ast.AnnAssign))
                and self.writes(self.mods[k[0]].defs[k[1]])}

    def script_literals(self):
        """[(module, where, line, literal)] of the '.py' literals (not docstrings, not a bare '.py' suffix) in reached code"""
        out = []
        starts = set(PROGRAMS) | set(SUBPROCESS_SCRIPTS)
        for f, m in sorted(self.mods.items()):
            code = [(name, m.defs[name]) for (g, name) in self.pred if g == f] + \
                [('<import>', n) for n, _ in m.import_time() if isinstance(n, ast.stmt)] + \
                [('<main>', n) for n in m.tree.body if _main_block(n) and f in starts]
            for where, node in code:
                for x in ast.walk(node):
                    if isinstance(x, ast.Constant) and isinstance(x.value, str) and id(x) not in m.docs \
                            and x.value.strip().endswith('.py') and x.value.strip() != '.py':
                        out.append((f, where, x.lineno, x.value))
        return sorted(set(out))


_REACH = []


def _reach():
    if not _REACH:
        from exopipe.phase3.core import front
        _REACH.append(_Reach([os.path.normpath(p) for p in front.production_roots()]))
    return _REACH[0]


def test_window_roots_keep_every_write_off_the_production_roots(monkeypatch):
    import ast
    from exopipe.common import phase2_config as P2
    from exopipe.common import phase_roots as PR
    from exopipe.common import pipeline_config as PC
    from exopipe.phase1 import jupiter_flag_qa as JQ
    from exopipe.phase1 import post_process_science as PPS
    from exopipe.phase1 import process_subband as PS
    for m, a in ((PC, 'LUSTRE_ARCHIVE_DIR'), (P2, 'CELERY_IMAGE_ROOT'), (P2, 'PHASE2_WORKING_DIR'),
                 (P2, 'PHASE2_ARCHIVE_DIR'), (JQ, 'JOVIAN_ROOT')) + tuple((PC, k) for k in PR.SETTINGS_KEYS):
        _keep(monkeypatch, m, a)
    rts, prod = _window_env(monkeypatch)
    PR.apply()
    # every write location of the three programs, as they read it when they run
    writes = {'pipeline_config.LUSTRE_ARCHIVE_DIR (Phase 1 archive, wideband run)': PC.LUSTRE_ARCHIVE_DIR,
              'post_process_science._lustre_archive_dir()': PPS._lustre_archive_dir(),
              'post_process_science.OUTPUT_CAT_DIR (created only)': PPS.OUTPUT_CAT_DIR,
              'phase2_config.PHASE2_WORKING_DIR': P2.PHASE2_WORKING_DIR,
              'phase2_config.PHASE2_ARCHIVE_DIR': P2.PHASE2_ARCHIVE_DIR,
              'jupiter_flag_qa.dest_dir_for (Jovian copies)': JQ.dest_dir_for('05h', '2025-11-01', 'Run_x', '46MHz'),
              'process_subband.NVME_WORK_ROOT/<lst>': os.path.join(PS.NVME_WORK_ROOT, '05h'),
              'pipeline_config.PARENT_OUTPUT_DIR/<lst>': os.path.join(PC.PARENT_OUTPUT_DIR, '05h')}
    bad = {k: (v, _under_any(v, prod)) for k, v in writes.items() if _under_any(v, prod)}
    assert not bad, bad
    assert PC.LUSTRE_ARCHIVE_DIR == rts['phase1'] and P2.PHASE2_WORKING_DIR == rts['phase2_work'], (PC.LUSTRE_ARCHIVE_DIR,)
    # every absolute path under a production root written in the Phase 1 / Phase 2 / common / tools modules the programs
    # import or start is one apply() replaces (the Phase 3 library they reach: test 7b)
    mine = sorted(f for f in _reach().mods if f.startswith(('exopipe/phase1/', 'exopipe/phase2/', 'exopipe/common/',
                                                             'tools/')))
    assert len(mine) > 20 and 'exopipe/phase2/align_images.py' in mine, mine
    found = set()
    for f in mine:
        tree = ast.parse(open(os.path.join(REPO, f)).read())
        named = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                named.add(id(n.value))
                if n.value.value.startswith('/') and _under_any(n.value.value, prod):
                    found |= {(f, t.id) for t in n.targets if isinstance(t, ast.Name)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in named \
                    and n.value.startswith('/') and _under_any(n.value, prod):
                found.add((f, f'<a literal on line {n.lineno}>'))
    assert found == REPLACED, (found ^ REPLACED)
    targets = {(m.replace('.', '/') + '.py', a) for _, m, a in PR.TARGETS}
    assert REPLACED <= targets, REPLACED - targets


def test_phase3_library_the_programs_reach_writes_no_production_path():
    """7b. The Phase 3 library the three programs reach (_Reach: a static call graph through their imports and the scripts
    they start): no reached function or class of exopipe/phase3/ that writes names a production path (a literal, a
    module-level name built from literals here or where imported from, a config value <x>.<section>.<KEY>); a reached
    writer of Phase 1 / Phase 2 / common / tools names only paths apply() replaces (REPLACED); every '.py' literal in
    reached code names a program or a SUBPROCESS_SCRIPTS entry, so no started script is left out of the graph. Not covered
    (static): paths computed at run time (environment, arguments, return values, a local alias of a config section such
    as `fr = cfg.front`), calls through getattr, importlib or a variable, programs named without a '.py' literal (shell
    commands, other interpreters), methods of a reached class taken as a whole, and writes by calls outside WRITE_CALLS."""
    R = _reach()
    # the detector finds what it is meant to find (a control on a made-up writer of a reached Phase 3 module)
    ctl = ast.parse("def w(cfg):\n    open(cfg.paths.PHASE1_ROOT + '/x', 'w')\n    os.makedirs('/lustre/gh/main/phase3/y')\n")
    got = R.production_paths('exopipe/phase3/core/record.py', ctl)
    assert R.writes(ctl) and sorted(x[1] for x in got) == ['config paths.PHASE1_ROOT', 'literal'], got
    for s in SUBPROCESS_SCRIPTS:
        assert os.path.isfile(os.path.join(REPO, s)), s
    known = {os.path.basename(s) for s in PROGRAMS + tuple(SUBPROCESS_SCRIPTS)}
    unknown = [x for x in R.script_literals() if os.path.basename(x[3].strip()) not in known]
    assert not unknown, unknown
    p3 = sorted({k[0] for k in R.pred if k[0].startswith('exopipe/phase3/')})
    assert 'exopipe/phase3/lib/search/search_v.py' in p3 and 'exopipe/phase3/core/record.py' in p3 and len(p3) > 15, p3
    w = R.writers()
    assert any(k[0].startswith('exopipe/phase3/') for k in w), 'no reached Phase 3 writer: the graph is broken'
    bad = {R.chain(k): v for k, v in w.items() if v and k[0].startswith('exopipe/phase3/')}
    assert not bad, bad
    bad = {R.chain(k): v for k, v in w.items() if not k[0].startswith('exopipe/phase3/')
           and any(what not in REPLACED for _, what, _ in v)}
    assert not bad, bad
    print(f'7b: {len(R.mods)} modules; {len(p3)} Phase 3 modules reached, {sum(1 for k in R.pred if k[0] in p3)} of their '
          f'definitions, {sum(1 for k in w if k[0] in p3)} of them writers; production paths in reached writers: '
          f'{sorted({(k, x[1], x[2]) for k, v in w.items() for x in v})}')


def _defer_env(monkeypatch, tmp_path):
    from exopipe.phase1 import post_process_science as PPS

    def no_smtp(*a, **k):
        raise AssertionError(f'an SMTP connection was opened: {a}')
    monkeypatch.setattr(PPS.smtplib, 'SMTP', no_smtp)
    monkeypatch.setattr(PPS.smtplib, 'SMTP_SSL', no_smtp, raising=False)
    monkeypatch.setattr(PPS, 'SECRETS_FILE', str(tmp_path / 'no_secrets.json'))
    monkeypatch.setattr(PPS, 'DEFER_EMAIL', True)
    run = tmp_path / '05h' / '2025-11-01' / 'Run_x'
    (run / 'QA').mkdir(parents=True)
    return PPS, str(run)


def test_defer_email_opens_no_smtp_connection(tmp_path, monkeypatch):
    PPS, run = _defer_env(monkeypatch, tmp_path)
    rec = os.path.join(run, 'QA', PPS.DEFERRED_EMAIL_FILE)
    for attempt in (1, 2):                                             # a first and a resubmitted attempt
        PPS.send_email_report(run)
        import json
        got = json.load(open(rec))
        assert got['subject'].endswith('Run_x') and got['pid'] == os.getpid() and 'html' in got, got
        os.remove(rec)
    # the every-subband-refused exit (post_process_science.py: stop_if_every_subband_refused calls send_email_report)
    for sb in PPS.phase1_exclusions.wideband_members('Full'):
        os.makedirs(os.path.join(run, sb))
    monkeypatch.setattr(PPS, 'record_superseded_not_formed', lambda d: None)
    refused = {sb: 'refused (test)' for sb in PPS.phase1_exclusions.wideband_members('Full')}
    for attempt in (1, 2):
        assert _exit(lambda: PPS.stop_if_every_subband_refused(run, refused)) == PPS.phase1_exclusions.REFUSED_EXIT_CODE
        assert os.path.isfile(rec)
        os.remove(rec)
    from exopipe.phase3.core import front
    assert PPS.DEFERRED_EMAIL_FILE in front.WIDEBAND_RECORDS


def test_the_wideband_main_sets_defer_email_before_any_report():
    import ast
    tree = ast.parse(open(os.path.join(REPO, 'exopipe/phase1/post_process_science.py')).read())
    body = next(n for n in tree.body if isinstance(n, ast.If) and 'main' in ast.dump(n.test)).body
    src = [ast.dump(n) for n in body]
    i_set = next(i for i, t in enumerate(src) if "id='DEFER_EMAIL'" in t and 'defer_email' in t)
    i_parse = next(i for i, t in enumerate(src) if "attr='parse_args'" in t)
    calls = [i for i, t in enumerate(src) if 'send_email_report' in t or 'stop_if_every_subband_refused' in t
             or "id='main'" in t]
    assert i_parse < i_set and all(i > i_set for i in calls), (i_parse, i_set, calls)


def test_raw_finder_reads_the_raw_root(tmp_path, monkeypatch):
    import datetime as dt
    import logging
    from exopipe.common import phase_roots as PR
    from exopipe.phase2 import pipeline_utils as PU
    d = tmp_path / '55MHz' / '2025-01-10' / '14'
    d.mkdir(parents=True)
    (d / '20250110_143200_55MHz.ms.tar').write_text('')
    monkeypatch.setenv(PR.RAW_ROOT_ENV, str(tmp_path))
    got = PU.find_archive_files_for_subband(dt.datetime(2025, 1, 10, 14, 31, 39), dt.datetime(2025, 1, 10, 15, 31, 29),
                                            '55MHz', logging.getLogger('t'))
    assert [os.path.dirname(f) for f in got] == [str(d)], got


def _first_call_is_apply(body, where):
    import ast
    assert len(body) >= 2, where
    imp, call = body[0], body[1]
    ok = (isinstance(imp, ast.ImportFrom) and imp.module == 'exopipe.common' and [a.name for a in imp.names] == ['phase_roots']
          and isinstance(call, ast.Expr) and isinstance(call.value, ast.Call)
          and ast.dump(call.value.func) == ast.dump(ast.Attribute(value=ast.Name(id='phase_roots', ctx=ast.Load()),
                                                                  attr='apply', ctx=ast.Load())))
    assert ok, f'{where}: the first statements are not `from exopipe.common import phase_roots; phase_roots.apply()`'


def test_each_front_program_applies_the_roots_first():
    import ast
    for rel, fn in (('exopipe/phase1/process_subband.py', None), ('exopipe/phase1/post_process_science.py', None),
                    ('exopipe/phase2/phase2_controller.py', 'main')):
        tree = ast.parse(open(os.path.join(REPO, rel)).read())
        if fn:
            body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn).body
        else:
            body = next(n for n in tree.body if isinstance(n, ast.If) and 'main' in ast.dump(n.test)).body
        _first_call_is_apply(body, f'{rel} {fn or "__main__ block"}')
    for rel in ('exopipe/common/pipeline_config.py', 'exopipe/common/phase2_config.py'):
        assert 'phase_roots' not in open(os.path.join(REPO, rel)).read() and 'EXOPIPE_' not in open(os.path.join(REPO, rel)).read(), rel


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
