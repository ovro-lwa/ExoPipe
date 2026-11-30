#!/usr/bin/env python3
"""A subband Phase 1 refused is recorded and never used beside its refusal: the refusal-record rule of closed PR #157 (branch
rf/v2-hotbl-flag, 20247c2), ported to v2 on 2026-11-30 (FINDING-20261130-V2-NO-SUBBAND-REFUSAL-RECORD-PHASE2-USES-EARLIER-
ATTEMPT, FINDING-20261130-V2-SCIENCE-AGGREGATION-AFTERANY-HIDES-REFUSED-SUBBAND). Adapted from #157's
tests/test_hot_baseline_flags.py (its refusal, Phase 2 and stacker tests).

1. The judge (common/exclusions.phase1_refusal): a subband directory whose REFUSED.json is newer than all of its images (or
   that has no image) is refused, with the gate, its reason and the record's time, no comma; one re-imaged after the record,
   or never refused, is not. The record is written atomically into each directory; one that cannot be written is reported.
2. Every Phase 1 gate raises exclusions.SubbandRefusal (a RuntimeError) naming its step: the AOFlagger check and record, the
   hot-baseline step, the hour V frame, sign and mean steps, the concatenation, the bad-antenna lookup.
3. process_subband's setup stage: no input data, a failed bad-antenna lookup, a set that cannot be staged, and no set left
   after calibration each write REFUSED.json (step, reason, UTC time, run label, staging record) into the work AND archive
   directories and exit 3; a new attempt's setup clears the work directory's record and keeps the archive's.
4. process_subband's image stage: the AOFlagger check, the AOFlagger record of a resumed MS, a refused concatenation, the
   hot-baseline step and the hour V input-frame check each write the record into both directories and exit 3 before
   imaging; a crash is not a refusal (exit 1, no record); a new attempt removes the work directory's record at its start and
   the archive's only at its archive step (after every gate), and never archives a refusal record as a loose file; a
   science-only rerun of a refused hour is refused.
5. Phase 2's collector (phase2_controller.main): a refused subband is excluded with its reason (excluded_subbands.csv; never
   copied; its band and Full not formed); one refused while Phase 2 waits for Phase 1 is excluded the same way.
6. Phase 1's science aggregation (post_process_science): the night record QA/refused_subbands.csv names every refused
   subband (the header always); the flux check, the wideband stack (its band and Full not formed), the dewarp summary and the
   detections never read a refused subband; when every subband was refused it exits 3 after the record and the email. (A
   band formed only from every member, and the record of missing members: tests/test_wideband_every_member.py.)
Data-free: casacore, casatasks and bdsf stubbed where absent; everything under pytest's tmp_path.
"""
import io
import json
import logging
import os
import subprocess
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')


def _stub_missing():
    """The data-free runner has no casacore, casatasks or bdsf: stub the names pipeline_utils and process_subband import."""
    try:
        import casacore.tables  # noqa: F401
    except ImportError:
        casacore = types.ModuleType('casacore')
        tables = types.ModuleType('casacore.tables')
        tables.table = None
        casacore.tables = tables
        sys.modules['casacore'], sys.modules['casacore.tables'] = casacore, tables
    try:
        import casatasks  # noqa: F401
    except ImportError:
        casatasks = types.ModuleType('casatasks')
        casatasks.casalog, casatasks.concat, casatasks.flagdata = None, None, None
        sys.modules['casatasks'] = casatasks
    for name in ('bdsf', 'h5py'):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)


_stub_missing()
from exopipe.common import exclusions as EX                          # noqa: E402
from exopipe.phase1 import aoflagger_step as AOF                     # noqa: E402
from exopipe.phase1 import hot_baseline_step as HBS                  # noqa: E402
from exopipe.phase1 import hour_v_step as HV                         # noqa: E402
from exopipe.phase2 import pipeline_utils as U                       # noqa: E402

LOG = logging.getLogger('test_subband_refusal_record')
START, END = '2025-11-01:10:09:18', '2025-11-01:11:09:08'


def _touch(path, t, text=''):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write(text)
    os.utime(path, (t, t))


def _image(sb_dir, sb, t, d='I/deep'):
    _touch(os.path.join(sb_dir, d, f'{sb}-I-Deep-Taper-Robust-0.75-image.fits'), t)


def _refused(sb_dir, t, step='hot-baseline step', reason='46MHz: the hot-baseline step failed: a, b'):
    _touch(os.path.join(sb_dir, EX.REFUSAL_RECORD), t,
           json.dumps(dict(status='refused', step=step, reason=reason, time_utc='2025-11-01T12:00:00Z')))


# 1. the judge and the record -----------------------------------------------------------------------------------------------
def test_the_judge_refuses_only_a_record_newer_than_every_image(tmp_path):
    dirs = {sb: str(tmp_path / sb) for sb in ('41MHz', '46MHz', '50MHz', '55MHz', '59MHz', '64MHz')}
    for d in dirs.values():
        os.makedirs(d)
    _image(dirs['41MHz'], '41MHz', 1000)
    _image(dirs['41MHz'], '41MHz', 1500, 'V/10min')
    _refused(dirs['41MHz'], 2000)                                   # stale images beside a newer refusal: refused
    _refused(dirs['46MHz'], 2000)                                   # refused, no image: refused
    _refused(dirs['50MHz'], 1000)
    _image(dirs['50MHz'], '50MHz', 2000)                            # re-imaged after the refusal: used
    _image(dirs['55MHz'], '55MHz', 1000)                            # never refused: used
    _touch(os.path.join(dirs['59MHz'], EX.REFUSAL_RECORD), 2000, '{not json')   # unreadable record: still refused
    _image(dirs['64MHz'], '64MHz', 1000)
    _image(dirs['64MHz'], '64MHz', 3000, 'V/deep')                  # any one image newer than the record: used
    _refused(dirs['64MHz'], 2000)
    out = EX.phase1_refused_subbands(dirs)
    assert set(out) == {'41MHz', '46MHz', '59MHz'}, out
    assert out['41MHz'].startswith('Phase 1 refused it (hot-baseline step: 46MHz: the hot-baseline step failed: a; b;'
                                   ' recorded 2025-11-01T12:00:00Z)'), out
    assert 'REFUSED.json is newer than all 2 of its images' in out['41MHz'], out
    assert out['46MHz'].endswith('; it has no image') and 'unreadable (JSONDecodeError)' in out['59MHz'], out
    assert not any(',' in r or '\n' in r for r in out.values()), out
    assert EX.phase1_refusal(str(tmp_path / 'absent')) is None


def test_the_record_is_written_atomically_and_removed(tmp_path):
    a, b = str(tmp_path / 'a' / 'deep'), str(tmp_path / 'b')
    _touch(str(tmp_path / 'blocker'), 1000)
    bad = str(tmp_path / 'blocker' / 'sub')                          # under a file: cannot be made
    written, failed = EX.write_refusal_record([a, b, bad], {'step': 's', 'reason': 'r'})
    assert sorted(written) == [a, b] and list(failed) == [bad] and 'Error' in failed[bad], (written, failed)
    for d in (a, b):
        assert json.load(open(os.path.join(d, EX.REFUSAL_RECORD))) == {'step': 's', 'reason': 'r'}
        assert sorted(os.listdir(d)) == [EX.REFUSAL_RECORD]          # no .part left
    assert EX.remove_refusal_record(a) == os.path.join(a, EX.REFUSAL_RECORD) and not os.listdir(a)
    assert EX.remove_refusal_record(a) is None


# 2. every gate raises a typed refusal --------------------------------------------------------------------------------------
class _Ran:
    def __init__(self, out='AOFlagger 3.2 (2022-05-19)\n', rc=0):
        self.out, self.rc = out, rc

    def __call__(self, cmd, **k):
        return types.SimpleNamespace(returncode=self.rc, stdout=self.out, stderr='')


def _raises(fn, step, want):
    with pytest.raises(EX.SubbandRefusal) as e:
        fn()
    assert isinstance(e.value, RuntimeError) and e.value.step == step and want in str(e.value), (e.value.step, e.value)
    return e.value


def test_every_gate_raises_a_typed_refusal(monkeypatch):
    _raises(lambda: AOF.check(_Ran('AOFlagger 3.4.0 (2023-10-11)\n')), AOF.CHECK_STEP, 'not the tested')
    _raises(lambda: AOF.check(_Ran('', 1)), AOF.CHECK_STEP, '--version failed (exit code 1)')

    def no_binary(cmd, **k):
        raise FileNotFoundError(2, 'No such file or directory', cmd[0])   # the binary's name: only the step names it
    _raises(lambda: AOF.check(no_binary), AOF.CHECK_STEP, 'FileNotFoundError')
    _raises(lambda: AOF.decide(None, True, AOF.AOFLAGGER_VERSION), AOF.RECORD_STEP, 'has no AOFLAGGER_FLAGS record')
    _raises(lambda: HBS.run_step(True, None, 'x.ms', '.', '46MHz', LOG), HBS.STEP, 'could not be imported')

    class Worker:
        @staticmethod
        def run_diagnostics(a, lg):
            raise ValueError('every cross-correlation visibility is flagged')
    _raises(lambda: HBS.run_step(True, Worker, 'x.ms', '.', '46MHz', LOG), HBS.STEP, 'every cross-correlation')

    def no_table(*a, **k):
        raise OSError('cannot open the MS')
    monkeypatch.setattr(HV, 'HOUR_V_OWN_MEAN_SUBTRACT', True)
    _raises(lambda: HV.record_input_frame(no_table, 'x.ms', False, '46MHz', LOG), HV.FRAME_STEP, 'input-frame check failed')
    _raises(lambda: HV.measure_chgcentre_sign(no_table, 'x.ms', '46MHz', LOG), HV.SIGN_STEP, 'sign measurement failed')
    _raises(lambda: HV.run_step(True, no_table, 'x.ms', None, '46MHz', LOG), HV.MEAN_STEP, 'own-hour mean step failed')
    assert issubclass(U.MncLookupFailed, EX.SubbandRefusal) and U.MncLookupFailed('m').step == 'bad-antenna lookup'
    c = U.ConcatRefused('concat of 46MHz refused at attempt 0: disk', 0, ['disk'])
    assert c.step == 'concatenation' and c.attempt == 0 and str(c) == 'concat of 46MHz refused at attempt 0: disk'
    assert EX.SubbandRefusal('r').step == 'a Phase 1 gate' and EX.SubbandRefusal('r', step='s').step == 's'


# 3. the setup stage --------------------------------------------------------------------------------------------------------
def _setup_env(monkeypatch, tmp_path, found=2, copy_error=None, lookup_error=None, calibrated=True):
    """process_subband.run_stage_setup with the archive, staging, lookup, calibration and Slurm stubbed; returns
    (process_subband, args, work directory, archive directory, sbatch commands)."""
    from exopipe.phase1 import process_subband as PS
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(PS, 'NVME_WORK_ROOT', str(tmp_path / 'nvme'))
    monkeypatch.setattr(PS.config, 'LUSTRE_ARCHIVE_DIR', str(tmp_path / 'lustre'))
    monkeypatch.setattr(PS.utils, 'redirect_casa_log', lambda *a: None)
    monkeypatch.setattr(PS.utils, 'valid_datetime', lambda s: s)
    names = [f'/arch/20251101_10%02d00_46MHz.ms' % (10 + i) for i in range(found)]
    monkeypatch.setattr(PS.utils, 'find_archive_files_for_subband', lambda *a, **k: list(names))

    def copy(files, work_dir, sb, lg, attempts=None):
        if copy_error:
            raise copy_error
        out = [os.path.join(work_dir, os.path.basename(f)) for f in files]
        for p in out:
            os.makedirs(p)
        return out
    monkeypatch.setattr(PS.utils, 'copy_and_prepare_files', copy)
    monkeypatch.setattr(PS.aoflagger_step, 'flag_exact_zeros', lambda table, ms: (0, 0))

    def lookup(ms, *a):
        if lookup_error:
            raise U.MncLookupFailed(lookup_error)
        return {'ms': os.path.basename(ms), 'bad_correlator_numbers': []}
    monkeypatch.setattr(PS.utils, 'run_antenna_flagging', lookup)
    monkeypatch.setattr(PS.utils, 'apply_calibration', lambda *a: calibrated)
    sbatch = []

    def run(cmd, **k):
        sbatch.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout=f'Submitted batch job {100 + len(sbatch)}\n', stderr='')
    monkeypatch.setattr(PS, 'subprocess', types.SimpleNamespace(run=run, CalledProcessError=subprocess.CalledProcessError))
    args = types.SimpleNamespace(mode='setup', subband='46MHz', start_time=START, end_time=END, run_label='Run_test',
                                 lst_label='05h', bp_table='bp', xy_table='xy', input_dir=None, hot_baselines=True,
                                 skip_cleanup=False)
    work = str(tmp_path / 'nvme' / '05h' / '2025-11-01' / 'Run_test' / '46MHz')
    archive = str(tmp_path / 'lustre' / '05h' / '2025-11-01' / 'Run_test' / '46MHz')
    return PS, args, work, archive, sbatch


def _exit(fn):
    with pytest.raises(SystemExit) as e:
        fn()
    return e.value.code


def _records(work, archive):
    return [json.load(open(os.path.join(d, EX.REFUSAL_RECORD))) for d in (work, archive)]


@pytest.mark.parametrize('case,step,want', [
    ('no input', 'input data', 'no archived data sets found for 46MHz between 2025-11-01:10:09:18 and 2025-11-01:11:09:08'),
    ('lookup', 'bad-antenna lookup', 'the MNC helper exited with status 1'),
    ('copy', 'staging', 'OSError: no complete copy in 3 attempts'),
    ('calibration', 'calibration', 'none of the 2 archived sets found survived'),
])
def test_setup_refusals_are_recorded_in_both_directories(tmp_path, monkeypatch, case, step, want):
    PS, args, work, archive, sbatch = _setup_env(
        monkeypatch, tmp_path, found=0 if case == 'no input' else 2,
        copy_error=OSError('no complete copy in 3 attempts') if case == 'copy' else None,
        lookup_error='20251101_101000_46MHz.ms: the MNC helper exited with status 1 (etcd)' if case == 'lookup' else None,
        calibrated=case != 'calibration')
    monkeypatch.setenv('SLURM_JOB_ID', '4242')
    assert _exit(lambda: PS.run_stage_setup(args)) == EX.REFUSED_EXIT_CODE == 3
    assert sbatch == [], 'a refused subband was submitted'
    w, a = _records(work, archive)
    assert w == a, (w, a)
    assert w['status'] == 'refused' and w['step'] == step and want in w['reason'], w
    assert w['run_label'] == 'Run_test' and w['lst'] == '05h' and w['obs_date'] == '2025-11-01' and w['stage'] == 'setup'
    assert w['subband'] == '46MHz' and w['work_dir'] == work and w['archive_dir'] == archive and w['exit_code'] == 3
    assert w['slurm_job_id'] == '4242' and w['time_utc'].endswith('Z') and w['time_utc'][:4] >= '2026', w
    if case == 'lookup':
        assert 'exited with status 1' in w['staging_record']['antenna_lookup_refused'], w
    if case == 'copy':
        assert 'no complete copy' in w['staging_record']['staging_refused'], w
    if case == 'calibration':
        assert w['staging_record']['removed_at_calibration'] == ['20251101_101000_46MHz.ms', '20251101_101100_46MHz.ms']
    assert EX.phase1_refusal(archive).startswith(f'Phase 1 refused it ({step}: '), EX.phase1_refusal(archive)


def test_a_new_setup_clears_the_work_record_and_keeps_the_archive_record(tmp_path, monkeypatch):
    PS, args, work, archive, sbatch = _setup_env(monkeypatch, tmp_path)
    _refused(work, 1000)
    _refused(archive, 1000)
    PS.run_stage_setup(args)                                        # staged and submitted
    assert len(sbatch) == 2 and sbatch[0][1] == '--job-name=Peel_46MHz', sbatch
    assert not os.path.exists(os.path.join(work, EX.REFUSAL_RECORD)), 'the earlier attempt\'s work record was kept'
    assert os.path.exists(os.path.join(archive, EX.REFUSAL_RECORD)), 'the archive record went before the archive step'


# 4. the image stage --------------------------------------------------------------------------------------------------------
class _Table:
    """casacore's table as the image stage's steps use it: an MS is a dict of keywords; no rows"""
    store = {}

    def __init__(self, name, ack=False, readonly=True, **_k):
        self.kw = _Table.store.setdefault(name, {})

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def keywordnames(self):
        return list(self.kw)

    def getkeyword(self, k):
        return self.kw[k]

    def putkeyword(self, k, v):
        self.kw[k] = v

    def nrows(self):
        return 0

    def getcol(self, col, *a, **k):
        raise RuntimeError(f'{col}: no rows in the test MS')

    def close(self):
        pass


class _StopAtImaging(Exception):
    pass


def _image_env(monkeypatch, tmp_path, resumed=True, record=True, run_to_end=False):
    """process_subband.run_stage_image of a resumed (or new) concatenation, no CASA and no wsclean: commands are recorded,
    not run, and the first science imaging call stops the stage (a crash, exit 1) unless run_to_end, when every imaging
    call is a no-op and the stage goes on to its archive step. Returns (process_subband, args, work, archive, commands)."""
    from exopipe.phase1 import process_subband as PS
    monkeypatch.chdir(tmp_path)
    work = str(tmp_path / 'nvme' / '05h' / '2025-11-01' / 'Run_test' / '46MHz')
    archive = str(tmp_path / 'lustre' / '05h' / '2025-11-01' / 'Run_test' / '46MHz')
    os.makedirs(os.path.join(work, 'QA'))
    concat = os.path.join(work, '46MHz_concat.ms')
    os.makedirs(concat)
    _Table.store = {concat: {AOF.RECORD_KEYWORD: AOF.record(AOF.AOFLAGGER_VERSION, (0, 0))} if record else {}}
    org = types.SimpleNamespace(subband='46MHz', hot_baselines=False, lst_label='05h', run_label='Run_test',
                                start_time=START, end_time=END, skip_cleanup=True, targets=None, catalog=None)
    PS.save_state(work, org)
    args = types.SimpleNamespace(mode='image', work_dir=work, resume_ms=concat if resumed else None, resume_science=False,
                                 science_out_dir=None, subband=None, run_label=None, lst_label='14h', start_time=None,
                                 end_time=None, hot_baselines=False, targets=None, catalog=None)
    cmds = []

    def run_subprocess(cmd, description):
        cmds.append(description)
        if description.startswith('Imaging') and not run_to_end:
            raise _StopAtImaging(description)
    monkeypatch.setattr(PS, 'run_subprocess', run_subprocess)
    monkeypatch.setattr(PS, 'table', _Table)
    monkeypatch.setattr(PS.config, 'LUSTRE_ARCHIVE_DIR', str(tmp_path / 'lustre'))
    monkeypatch.setattr(PS.aoflagger_step, 'aoflagger_version', lambda run=None: AOF.AOFLAGGER_VERSION)
    for k in ('fix_field_id', 'add_timestamps_to_images', 'plot_snapshot_diagnostics', 'flag_bad_integrations',
              'redirect_casa_log'):
        monkeypatch.setattr(PS.utils, k, lambda *a, **kw: None)
    monkeypatch.setattr(PS.utils, 'analyze_snapshot_quality', lambda *a, **k: ([], []))
    monkeypatch.setattr(PS.utils, 'find_deep_image', lambda *a, **k: None)
    for k in ('cutout', 'solar_system_cutout', 'trans_tools', 'apply_pb_correction', 'generate_warp_screens', 'apply_warp',
              'load_ref_catalog'):
        monkeypatch.setattr(PS, k, None, raising=False)
    monkeypatch.setattr(PS, 'generate_local_movies', lambda *a, **k: None)
    return PS, args, work, archive, cmds


def _image_refused(PS, args, work, archive, cmds, step, want):
    assert _exit(lambda: PS.run_stage_image(args)) == 3
    assert not any(c.startswith('Imaging') or c == 'Pilot Snapshot Imaging' for c in cmds), cmds
    w, a = _records(work, archive)
    assert w == a and w['step'] == step and want in w['reason'] and w['stage'] == 'image', w
    assert w['run_label'] == 'Run_test' and w['lst'] == '05h' and w['obs_date'] == '2025-11-01', w
    return w


def test_image_stage_control_reaches_imaging_without_a_record(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path)
    assert _exit(lambda: PS.run_stage_image(args)) == 1             # stopped at imaging: a crash, not a refusal
    assert cmds[:2] == ['Phase Center Change', 'Pilot Snapshot Imaging'] and cmds[2].startswith('Imaging'), cmds
    assert not os.path.exists(os.path.join(work, EX.REFUSAL_RECORD)) and not os.path.exists(archive)


def test_image_stage_aoflagger_check_refuses(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path)
    monkeypatch.setattr(PS.aoflagger_step, 'aoflagger_version', lambda run=None: 'AOFlagger 3.4.0 (2023-10-11)')
    _image_refused(PS, args, work, archive, cmds, AOF.CHECK_STEP, 'not the tested')
    assert cmds == [], 'work was done before the AOFlagger check'


def test_image_stage_aoflagger_record_refuses_a_resumed_ms(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, record=False)
    _image_refused(PS, args, work, archive, cmds, AOF.RECORD_STEP, 'has no AOFLAGGER_FLAGS record')


@pytest.mark.parametrize('how', ['refused', 'irrecoverable'])
def test_image_stage_concatenation_refuses(tmp_path, monkeypatch, how):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, resumed=False)
    with open(os.path.join(work, 'peel_list.txt'), 'w') as fh:
        fh.write(os.path.join(work, 'a.ms') + '\n')

    def concat(ms_files, work_dir, subband, logger, pruned=None):
        if how == 'refused':
            raise U.ConcatRefused(f'concat of {subband} refused at attempt 0: not enough free disk space', 0, ['disk'])
        return None
    monkeypatch.setattr(PS.utils, 'concatenate_with_auto_heal', concat)
    want = 'not enough free disk space' if how == 'refused' else 'Concatenation failed irrecoverably for 46MHz'
    _image_refused(PS, args, work, archive, cmds, 'concatenation', want)


@pytest.mark.parametrize('how', ['missing', 'fails'])
def test_image_stage_hot_baseline_step_refuses(tmp_path, monkeypatch, how):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path)
    org = PS.load_state(work)
    org.hot_baselines = True
    PS.save_state(work, org)

    class Worker:
        @staticmethod
        def run_diagnostics(a, lg):
            raise ValueError('every cross-correlation visibility is flagged')
    monkeypatch.setattr(PS, 'hot_baseline_worker', None if how == 'missing' else Worker)
    want = 'could not be imported' if how == 'missing' else 'every cross-correlation visibility is flagged'
    assert _exit(lambda: PS.run_stage_image(args)) == 3
    assert not any(c.startswith('Imaging') for c in cmds), cmds
    w, a = _records(work, archive)
    assert w == a and w['step'] == HBS.STEP and want in w['reason'], w


def test_image_stage_hour_v_frame_refuses(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path)
    monkeypatch.setattr(HV, 'HOUR_V_OWN_MEAN_SUBTRACT', True)
    _image_refused(PS, args, work, archive, cmds, HV.FRAME_STEP, 'refused the hour')
    assert cmds == [], 'chgcentre ran on a refused hour'


def test_a_new_image_attempt_removes_the_work_record_and_keeps_the_archive_record_until_archiving(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path)
    _refused(work, 1000)
    _refused(archive, 1000)
    _image(archive, '46MHz', 500)                                   # an earlier attempt's image
    assert _exit(lambda: PS.run_stage_image(args)) == 1             # this attempt crashed at imaging
    assert not os.path.exists(os.path.join(work, EX.REFUSAL_RECORD)), 'the work record was kept'
    assert EX.phase1_refusal(archive), 'a crashed attempt re-admitted the earlier attempt\'s image'


def test_an_attempt_that_passes_every_gate_replaces_the_archive_record(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, run_to_end=True)
    _refused(archive, 1000)
    _image(archive, '46MHz', 500)
    PS.run_stage_image(args)                                        # imaging is a no-op; the stage archives
    assert any(c.startswith('Imaging') for c in cmds), cmds
    assert not os.path.exists(os.path.join(archive, EX.REFUSAL_RECORD)), 'the archive record outlived a passing attempt'
    assert os.path.isdir(os.path.join(archive, 'QA')) and EX.phase1_refusal(archive) is None


def test_a_refusal_record_is_never_archived_as_a_loose_file(tmp_path, monkeypatch):
    """a science-only rerun of a work directory re-imaged after an earlier refusal: the old record stays in the work
    directory (older than its images); the archive step must not copy it (a fresh time would refuse the new images)"""
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, run_to_end=True)
    _refused(work, 1000)
    _image(work, '46MHz', 2000)
    args.resume_science, args.resume_ms = True, None
    PS.run_stage_image(args)
    assert os.path.isfile(os.path.join(archive, 'pipeline_args.pkl')), sorted(os.listdir(archive))
    assert not os.path.exists(os.path.join(archive, EX.REFUSAL_RECORD)) and EX.phase1_refusal(archive) is None


def test_a_science_only_rerun_of_a_refused_hour_is_refused(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, run_to_end=True)
    _image(work, '46MHz', 1000)
    _refused(work, 2000)
    args.resume_science, args.resume_ms = True, None
    assert _exit(lambda: PS.run_stage_image(args)) == 3
    w, a = _records(work, archive)
    assert w == a and w['step'] == 'science-only rerun' and 'Phase 1 refused it (hot-baseline step' in w['reason'], w
    assert not os.path.exists(os.path.join(archive, 'I')), 'a refused hour\'s images were archived'


# 5. Phase 2's collector ----------------------------------------------------------------------------------------------------
def _run_phase2(monkeypatch, tmp_path, make, late=None):
    """phase2_controller.main on a synthetic Phase 1 tree up to its copy step (stopped there). make(sb, sb_dir) builds each
    subband directory; late = (subband, builder) builds one only after Phase 2 starts waiting. Returns (exit status, or the
    subband map handed to the copy; log text; Phase 2 work directory)."""
    from exopipe.phase2 import phase2_controller as PC
    root = str(tmp_path / 'phase1')
    runs = os.path.join(root, '05h', '2025-11-01', 'Run_20251101_120000')
    for sb in [sb for sb in PC.cfg.ALL_SUBBANDS if sb not in PC.cfg.SKIP_SUBBANDS]:
        if not late or sb != late[0]:
            make(sb, os.path.join(runs, sb))
    monkeypatch.setattr(PC.cfg, 'CELERY_IMAGE_ROOT', root)
    monkeypatch.setattr(PC.cfg, 'PHASE2_WORKING_DIR', str(tmp_path / 'phase2'))
    got = {}

    def copy(sm, wd):
        got['map'] = dict(sm)
        raise _StopAtImaging('copy')
    real_discover, n_disc = PC.discover_subbands, [0]

    def discover(*a, **k):
        n_disc[0] += 1
        if late and n_disc[0] == 2:
            late[1](late[0], os.path.join(runs, late[0]))
        return real_discover(*a, **k)
    monkeypatch.setattr(PC, 'copy_to_nvme', copy)
    monkeypatch.setattr(PC, 'validate_subband', lambda *a, **k: [])
    monkeypatch.setattr(PC, 'discover_subbands', discover)
    monkeypatch.setattr(EX, 'excluded_subbands_for_night', lambda *a, **k: set())
    monkeypatch.setattr(EX, 'dirty_gated_subbands', lambda *a, **k: {})
    monkeypatch.setattr(sys, 'argv', ['phase2_controller', '--lst', '05h', '--date', '2025-11-01', '--run_label',
                                      'Science_test', '--phase1_wait_max', '5' if late else '0', '--phase1_poll', '0'])
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    PC.logger.addHandler(h)
    try:
        try:
            PC.main()
            status = 0
        except SystemExit as e:
            status = e.code
        except _StopAtImaging:
            status = got['map']
    finally:
        PC.logger.removeHandler(h)
        for hh in list(PC.logger.handlers):
            if isinstance(hh, logging.FileHandler) and hh.baseFilename.startswith(str(tmp_path)):
                PC.logger.removeHandler(hh)
                hh.close()
    return status, buf.getvalue(), str(tmp_path / 'phase2' / '05h' / '2025-11-01' / 'Science_test')


def _sb_dir(sb, path, image_t=None, refused_t=None):
    os.makedirs(os.path.join(path, 'I', 'deep'))
    if image_t is not None:
        _image(path, sb, image_t)
    if refused_t is not None:
        _refused(path, refused_t, reason=f'{sb}: the hot-baseline step failed: test')


def _csv(path):
    import csv
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def test_phase2_excludes_a_refused_subband(tmp_path, monkeypatch):
    status, log, work = _run_phase2(monkeypatch, tmp_path,
                                    lambda sb, p: _sb_dir(sb, p, 1000, 2000 if sb == '46MHz' else None))
    assert isinstance(status, dict) and '46MHz' not in status and '41MHz' in status, (status, log)
    rows = _csv(os.path.join(work, 'excluded_subbands.csv'))
    assert [r['subband'] for r in rows] == ['46MHz'] and rows[0]['reason'].startswith(
        'Phase 1 refused it (hot-baseline step: 46MHz: the hot-baseline step failed: test;'), rows
    assert "Wideband bands NOT FORMED (excluded constituent): ['Full', 'Green']" in log, log


def test_phase2_uses_a_subband_re_imaged_after_its_refusal(tmp_path, monkeypatch):
    status, log, work = _run_phase2(monkeypatch, tmp_path,
                                    lambda sb, p: _sb_dir(sb, p, 2000, 1000 if sb == '46MHz' else None))
    assert isinstance(status, dict) and '46MHz' in status, (status, log)
    assert not os.path.exists(os.path.join(work, 'excluded_subbands.csv')), log


def test_phase2_excludes_a_subband_refused_while_it_waited(tmp_path, monkeypatch):
    status, log, work = _run_phase2(monkeypatch, tmp_path, lambda sb, p: _sb_dir(sb, p, 1000),
                                    late=('50MHz', lambda sb, p: _sb_dir(sb, p, refused_t=2000)))
    assert isinstance(status, dict) and '50MHz' not in status and '46MHz' in status, (status, log)
    assert 'Subband 50MHz refused by Phase 1 during the wait' in log, log
    rows = _csv(os.path.join(work, 'excluded_subbands.csv'))
    assert [r['subband'] for r in rows] == ['50MHz'] and 'it has no image' in rows[0]['reason'], rows
    assert "Wideband bands NOT FORMED (excluded constituent): ['Full', 'Green']" in log, log
    assert 'Incomplete subband set' not in log, 'an excluded subband was counted as missing'


# 6. Phase 1's science aggregation ------------------------------------------------------------------------------------------
ALL = ('18MHz', '23MHz', '27MHz', '32MHz', '36MHz', '41MHz', '46MHz', '50MHz', '55MHz', '59MHz', '64MHz', '69MHz', '73MHz',
       '78MHz', '82MHz')     # every wideband member (a band forms only from all of its members)


def _run_dir(tmp_path, refused=('46MHz',)):
    run_dir = str(tmp_path / 'lustre' / '05h' / '2025-11-01' / 'Run_test')
    for sb in ALL:
        d = os.path.join(run_dir, sb)
        for sub in ('V/deep', 'I/deep'):
            _touch(os.path.join(d, sub, f'{sb}-{sub[0]}-Taper-Deep-Robust-0-image_dewarped.fits'), 1000)
        _touch(os.path.join(d, 'detections', 'J1_photometry.csv'), 1000, 'Target,Detection\nJ1,True\n')
        if sb in refused:
            _refused(d, 2000, reason=f'{sb}: test refusal')
    return run_dir


def test_the_night_record_names_every_refused_subband(tmp_path):
    from exopipe.phase1 import post_process_science as PPS
    run_dir = _run_dir(tmp_path, refused=('46MHz', '69MHz'))
    out = PPS.record_refused_subbands(run_dir)
    assert sorted(out) == ['46MHz', '69MHz'] and PPS.REFUSED_SUBBANDS == out
    rows = _csv(os.path.join(run_dir, 'QA', 'refused_subbands.csv'))
    assert [(r['subband'], r['bands_not_formed']) for r in rows] == [('46MHz', 'Full;Green'), ('69MHz', 'Blue;Full')], rows
    assert 'Phase 1 refused it (hot-baseline step: 46MHz: test refusal;' in rows[0]['reason'], rows
    run2 = _run_dir(tmp_path / 'b', refused=())
    assert PPS.record_refused_subbands(run2) == {} and _csv(os.path.join(run2, 'QA', 'refused_subbands.csv')) == []
    assert open(os.path.join(run2, 'QA', 'refused_subbands.csv')).read().strip() == 'subband,reason,bands_not_formed'


def test_the_aggregation_never_reads_a_refused_subband(tmp_path, monkeypatch, caplog):
    from exopipe.phase1 import post_process_science as PPS
    run_dir = _run_dir(tmp_path)
    read, stacked = [], []
    monkeypatch.setattr(PPS, 'get_inner_rms', lambda p: read.append(p) or 0.01)

    def stack(img_list, weights, out_path, history, center_freq_hz=None):
        stacked.append((os.path.basename(out_path), list(img_list)))
        return False
    monkeypatch.setattr(PPS, '_stack_images', stack)
    monkeypatch.setattr(PPS, 'trans_tools', None)
    refused = PPS.refused_subbands(run_dir)
    assert list(refused) == ['46MHz']
    PPS.run_wideband_stacking(run_dir, None, refused)
    assert read and not any('/46MHz/' in p for p in read), read
    assert not any('/46MHz/' in p for _, imgs in stacked for p in imgs), stacked
    names = {n for n, _ in stacked}
    assert any(n.startswith('Wideband_Red_') for n in names) and any(n.startswith('Wideband_Blue_') for n in names), names
    assert not any(n.startswith('Wideband_Green_') or n.startswith('Wideband_Full_') for n in names), names
    noise = _csv(os.path.join(run_dir, 'Wideband', 'thermal_noise.csv'))
    assert sorted(float(r['freq']) for r in noise) == sorted(float(sb[:-3]) for sb in ALL if sb != '46MHz'), noise
    seen = []
    monkeypatch.setattr(PPS.flux_check_cutout, 'run_flux_check', lambda rd, exclude_subbands=(): seen.append(exclude_subbands))
    PPS.run_flux_check(run_dir, refused)
    assert seen == [refused]
    PPS.EMAIL_REPORT_LINES.clear()
    PPS.gather_detections(run_dir, refused)
    rows = _csv(os.path.join(run_dir, 'all_detections.csv'))
    assert sorted(r['type'] for r in rows) == ['J1'] * 14, rows                    # every subband but 46 MHz
    # the dewarp summary: three subbands' warp statistics, one refused, leave two (it needs three to go on)
    for sb in ('23MHz', '46MHz', '50MHz'):
        _touch(os.path.join(run_dir, sb, 'Dewarp_Diagnostics', f'warp_stats_{sb}.json'), 1000, '{}')
    with caplog.at_level(logging.INFO):
        PPS._generate_dewarp_summary(run_dir, os.path.join(run_dir, 'QA'), refused)
    assert 'Only 2 warp stats files' in caplog.text, caplog.text


def test_the_flux_check_leaves_out_excluded_subbands(tmp_path, monkeypatch):
    from exopipe.phase3.lib.photometry import flux_check_cutout as FC
    run_dir = str(tmp_path / 'run')
    for sb in ('46MHz', '50MHz'):
        _touch(os.path.join(run_dir, sb, 'I', 'deep', f'{sb}-I-Deep-Taper-Robust-0.75-image.fits'), 1000)
    monkeypatch.setattr(FC, 'CASA_TASKS_AVAILABLE', True)
    said = []

    class Stop(Exception):
        pass

    def say(*a, **k):
        said.append(' '.join(str(x) for x in a))
        if said[-1].startswith('Processing'):
            raise Stop()
    monkeypatch.setattr(FC, 'print', say, raising=False)
    for exclude, n in (({'46MHz': 'refused'}, 1), ((), 2)):
        with pytest.raises(Stop):
            FC.run_flux_check(run_dir, exclude_subbands=exclude)
        assert said[-1] == f'Processing {n} bands...', said


def test_every_subband_refused_exits_3_after_the_record_and_the_email(tmp_path, monkeypatch):
    from exopipe.phase1 import post_process_science as PPS
    sent = []
    monkeypatch.setattr(PPS, 'send_email_report', lambda rd: sent.append(dict(PPS.REFUSED_SUBBANDS)))
    run_dir = _run_dir(tmp_path / 'some', refused=('46MHz',))
    PPS.stop_if_every_subband_refused(run_dir, PPS.record_refused_subbands(run_dir))     # goes on: nothing sent
    run_dir = _run_dir(tmp_path / 'all', refused=ALL)
    refused = PPS.record_refused_subbands(run_dir)
    assert _exit(lambda: PPS.stop_if_every_subband_refused(run_dir, refused)) == 3
    assert sent == [refused] and sorted(refused) == list(ALL), sent
    rows = _csv(os.path.join(run_dir, 'QA', 'refused_subbands.csv'))
    assert [r['subband'] for r in rows] == list(ALL), rows


def test_the_aggregation_records_refusals_before_any_step():
    """read from the syntax tree of post_process_science's __main__ block: the night record, then the stop when every
    subband was refused, then the steps, each given the refused subbands"""
    import ast
    src = open(os.path.join(REPO, 'exopipe', 'phase1', 'post_process_science.py'), encoding='utf-8').read()
    main = [n for n in ast.parse(src).body if isinstance(n, ast.If) and 'name' in ast.dump(n.test)][-1]
    calls = [ast.dump(s.value) for s in main.body if isinstance(s, (ast.Expr, ast.Assign)) and isinstance(s.value, ast.Call)]
    want = ['record_refused_subbands(args.run_dir)', 'stop_if_every_subband_refused(args.run_dir, refused)',
            'record_missing_subbands(args.run_dir, refused)', 'run_flux_check(args.run_dir, refused)',
            'run_wideband_stacking(args.run_dir, args.catalog, refused, missing)', 'gather_detections(args.run_dir, refused)']
    pos = [calls.index(ast.dump(ast.parse(w, mode='eval').body)) for w in want]
    assert pos == sorted(pos), want


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
