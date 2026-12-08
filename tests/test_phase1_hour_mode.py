#!/usr/bin/env python3
"""process_subband --mode hour: one subband-hour of v2 Phase 1 in ONE job (the per-hour driver's front end,
exopipe/phase3/core/front.py), nothing submitted.

1. Setup runs as the setup stage does (its archive ATTEMPT.json, its peel list) but submits no Peel array and no Image job;
   then every staged set is peeled as its array task (SLURM_ARRAY_TASK_ID, logs/Peel_<i>.log), at most 4 at a time (the
   array's '%4'), then the image stage runs (logs/Image.log) and its exit is the hour's; the program's directory is first on
   PYTHONPATH, as the sbatch wraps export it.
2. A failed peel task: no image stage (the Image job's afterok), exit 1.
3. Neither --peel_sky nor --peel_rfi: no peel task (such a task does nothing); the image stage's refusal (exit 3) is the
   hour's exit.
4. A setup refusal (the bad-antenna lookup) exits 3 with REFUSED.json in the archive directory; nothing else runs.
5. The hour from --lst_label and --hour_date (hour_utc_range: pipeline_controller's own segmentation); neither given with
   no --start_time: exit 1; a segmentation that is not one segment of that label and date is refused.
6. The front end's roots (exopipe/common/phase_roots): with EXOPIPE_PHASE1_ROOT / EXOPIPE_PHASE2_ROOT set, apply() puts them on
   pipeline_config.LUSTRE_ARCHIVE_DIR and phase2_config.CELERY_IMAGE_ROOT, PHASE2_WORKING_DIR, PHASE2_ARCHIVE_DIR, and
   raw_root() is EXOPIPE_RAW_ROOT (the raw finder reads it); unset, nothing changes; process_subband, post_process_science
   and phase2_controller call apply() before anything else in their main; the two config modules keep production's text
   (dewarp gate G-D0b pins them).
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


def test_no_peel_flags_no_peel_tasks_and_the_image_exit_is_the_hours(tmp_path, monkeypatch):
    PS, args, work, archive, sbatch, procs = _hour_env(monkeypatch, tmp_path, rcs={('image', None): 3}, peel=False)
    assert _exit(lambda: PS.run_stage_hour(args)) == 3
    assert [s[0] for s in procs.started] == ['image'], procs.started


def test_a_setup_refusal_ends_the_hour(tmp_path, monkeypatch):
    PS, args, work, archive, sbatch, procs = _hour_env(monkeypatch, tmp_path, lookup_error='the MNC helper exited with '
                                                                                         'status 1')
    assert _exit(lambda: PS.run_stage_hour(args)) == EX.REFUSED_EXIT_CODE
    assert os.path.isfile(os.path.join(archive, EX.REFUSAL_RECORD)) and procs.started == [] and sbatch == []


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



def test_phase_roots_apply_sets_the_config_roots(monkeypatch):
    from exopipe.common import phase2_config as P2
    from exopipe.common import phase_roots as PR
    from exopipe.common import pipeline_config as PC
    attrs = ((PC, 'LUSTRE_ARCHIVE_DIR'), (P2, 'CELERY_IMAGE_ROOT'), (P2, 'PHASE2_WORKING_DIR'), (P2, 'PHASE2_ARCHIVE_DIR'))
    before = [getattr(m, a) for m, a in attrs]
    for m, a in attrs:
        monkeypatch.setattr(m, a, getattr(m, a))                         # restored after the test
    for v in (PR.PHASE1_ROOT_ENV, PR.PHASE2_ROOT_ENV, PR.RAW_ROOT_ENV):
        monkeypatch.delenv(v, raising=False)
    assert PR.apply() == {} and [getattr(m, a) for m, a in attrs] == before
    assert PR.raw_root() == PR.DEFAULT_RAW_ROOT == '/lustre/pipeline/night-time/averaged/'
    monkeypatch.setenv(PR.PHASE1_ROOT_ENV, '/t/p1')
    monkeypatch.setenv(PR.PHASE2_ROOT_ENV, '/t/p2')
    monkeypatch.setenv(PR.RAW_ROOT_ENV, '/t/raw')
    got = PR.apply()
    assert [getattr(m, a) for m, a in attrs] == ['/t/p1', '/t/p1', '/t/p2', '/t/p2'], got
    assert len(got) == 4 and PR.raw_root() == '/t/raw'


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
