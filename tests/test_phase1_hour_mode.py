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
7. With the refactor window's roots set (core/front.roots of the default configuration), nothing the three programs write
   lands under a production root (core/front.production_roots: paths.PHASE1_ROOT, PHASE2_ROOT, front.PHASE2_WORK_ROOT,
   paths.PRODUCTION_ROOTS): every write location they read resolves outside them, and every absolute path written in the
   Phase 1 / Phase 2 / common modules they import that lies under one is one of the four apply() replaces.
8. post_process_science --defer_email (R-GREGG-20261112-ONE-EMAIL-AT-END-OF-PHASE3): no SMTP connection is opened, on the
   normal report and on the every-subband-refused exit, on a first and on a resubmitted attempt; the report is written to
   QA/wideband_email_deferred.json.
Data-free (the stubs and the stubbed setup of tests/test_subband_refusal_record.py); processes are faked.
"""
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
    rts = front.roots()
    assert front.root_refusal(rts) is None, front.root_refusal(rts)
    for var, name in ((PR.PHASE1_ROOT_ENV, 'phase1'), (PR.PHASE2_ROOT_ENV, 'phase2'), (PR.PHASE2_WORK_ROOT_ENV, 'phase2_work'),
                      (PR.JUPITER_ROOT_ENV, 'jupiter'), (PR.RAW_ROOT_ENV, 'raw')):
        monkeypatch.setenv(var, rts[name])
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


def _import_graph(rels):
    import ast

    def modpath(name):
        p = os.path.join(REPO, *name.split('.'))
        for c in (p + '.py', os.path.join(p, '__init__.py')):
            if os.path.isfile(c):
                return os.path.relpath(c, REPO)
    seen, todo = set(), list(rels)
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for n in ast.walk(ast.parse(open(os.path.join(REPO, f)).read())):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                names = [n.module] + [f'{n.module}.{a.name}' for a in n.names]
            todo += [m for m in (modpath(x) for x in names if x.startswith('exopipe')) if m]
    return seen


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
    # every absolute path under a production root written in the Phase 1 / Phase 2 / common modules the programs import is
    # one apply() replaces (the Phase 3 library they import holds its own: not run by Phase 1 / Phase 2 as configured here,
    # see the pull request)
    graph = _import_graph(['exopipe/phase1/process_subband.py', 'exopipe/phase1/post_process_science.py',
                           'exopipe/phase2/phase2_controller.py'])
    mine = sorted(f for f in graph if f.startswith(('exopipe/phase1/', 'exopipe/phase2/', 'exopipe/common/')))
    assert len(mine) > 20, mine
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
