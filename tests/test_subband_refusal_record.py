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
   copied; its band and Full not formed); one refused while Phase 2 waits for Phase 1 is excluded the same way. The
   dirty-rms test never passes a subband silently: one it cannot judge is excluded (a missing or blank dirty image of v2's
   own Phase 1) or used and named in dirty_test_not_made.csv.
6. Phase 1's science aggregation (post_process_science): the night record QA/refused_subbands.csv names every refused
   subband (the header always); the flux check, the wideband stack (its band and Full not formed), the dewarp summary and the
   detections never read a refused subband; when every subband was refused it exits 3 after the record and the email. (A
   band formed only from every member, and the record of missing members: tests/test_wideband_every_member.py.)
Data-free: casacore, casatasks and bdsf stubbed where absent; everything under pytest's tmp_path.
"""
import glob
import io
import json
import logging
import os
import pickle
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
from exopipe.common.phase2_config import ALL_SUBBANDS                # noqa: E402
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
def _setup_env(monkeypatch, tmp_path, found=2, copy_error=None, lookup_error=None, flag_error=None, calibrated=True):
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
    monkeypatch.setattr(PS.line_channel_flag, 'flag_line_channels', lambda table, ms, raw: {'flagged_channels': []})
    monkeypatch.setattr(PS.known_bad_flag, 'flag_known_bad', lambda table, ms, kb: {'rows_flagged': 0})

    def flag(ms, *a):
        if flag_error:
            raise U.MncLookupFailed(flag_error)

    def hour(start, end, name, logger, input_dir=None, scratch=None):
        assert (start, end, name) == (START, END, '05h 2025-11-01') and scratch.endswith('46MHz') and input_dir == args.input_dir
        if lookup_error:
            raise U.MncLookupFailed(lookup_error)
        return {'bad_correlator_numbers': [3]}
    monkeypatch.setattr(PS.utils, 'run_antenna_flagging', flag)
    monkeypatch.setattr(PS.antenna_check, 'hour_antennas', hour)
    monkeypatch.setattr(PS.utils, 'apply_calibration', lambda *a: calibrated)
    sbatch = []

    def run(cmd, **k):
        sbatch.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout=f'Submitted batch job {100 + len(sbatch)}\n', stderr='')
    monkeypatch.setattr(PS, 'subprocess', types.SimpleNamespace(run=run, CalledProcessError=subprocess.CalledProcessError))
    args = types.SimpleNamespace(mode='setup', subband='46MHz', start_time=START, end_time=END, run_label='Run_test',
                                 lst_label='05h', bp_table='bp', xy_table='xy', input_dir='/in', hot_baselines=True,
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
    ('flags', 'bad-antenna lookup', 'flagging the bad antennas 3 failed'),
    ('copy', 'staging', 'OSError: no complete copy in 3 attempts'),
    ('calibration', 'calibration', 'none of the 2 archived sets found survived'),
])
def test_setup_refusals_are_recorded_in_both_directories(tmp_path, monkeypatch, case, step, want):
    PS, args, work, archive, sbatch = _setup_env(
        monkeypatch, tmp_path, found=0 if case == 'no input' else 2,
        copy_error=OSError('no complete copy in 3 attempts') if case == 'copy' else None,
        lookup_error='05h 2025-11-01: the MNC helper exited with status 1 (etcd)' if case == 'lookup' else None,
        flag_error='20251101_101000_46MHz.ms: flagging the bad antennas 3 failed: table is locked' if case == 'flags' else None,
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
        assert w.get('staging_record') is None and not [n for n in os.listdir(work) if '.ms' in n], w      # nothing was staged
    if case == 'flags':
        assert 'table is locked' in w['staging_record']['antenna_flag_refused'], w
    if case == 'copy':
        assert 'no complete copy' in w['staging_record']['staging_refused'], w
    if case == 'calibration':
        assert w['staging_record']['removed_at_calibration'] == ['20251101_101000_46MHz.ms', '20251101_101100_46MHz.ms']
    assert EX.phase1_refusal(archive).startswith(f'Phase 1 refused it ({step}: '), EX.phase1_refusal(archive)
    # a gate's decision is kind 'gate'; an unexpected exception (the copy's OSError) is kind 'error' with its traceback
    assert w['kind'] == ('error' if case == 'copy' else 'gate'), w
    assert ('traceback' in w) == (case == 'copy'), w
    if case == 'copy':
        assert w['traceback'].startswith('Traceback') and 'OSError: no complete copy in 3 attempts' in w['traceback'], w
    attempt = json.load(open(os.path.join(archive, EX.ATTEMPT_RECORD)))       # the attempt started before any work
    assert attempt['stage'] == 'setup' and attempt['slurm_job_id'] == '4242' and attempt['run_label'] == 'Run_test', attempt
    assert w['previous'] is None, w


@pytest.mark.parametrize('case', ['list', 'axis'])
def test_line_flag_refusals_remove_the_staged_sets_and_are_recorded(tmp_path, monkeypatch, case):
    """A missing or changed line list refuses before anything is staged; a set whose channel axis is off the raw grid
    refuses the subband after an earlier set's FLAG write failed: every staged set is gone, the refusal is a gate's, and
    the record lists each set once (removed at the line flag, or removed at the refusal)."""
    PS, args, work, archive, sbatch = _setup_env(monkeypatch, tmp_path, found=3)
    copied = []
    real_copy = PS.utils.copy_and_prepare_files
    monkeypatch.setattr(PS.utils, 'copy_and_prepare_files', lambda *a, **k: copied.append(1) or real_copy(*a, **k))
    if case == 'list':
        def load_list():
            raise EX.SubbandRefusal('line-channel list /x/l.csv is missing', step=PS.line_channel_flag.STEP)
        monkeypatch.setattr(PS.line_channel_flag, 'load_list', load_list)
    else:
        def flag(table, ms, raw):
            n = os.path.basename(ms)
            if n == '20251101_101100_46MHz.ms':
                raise OSError('FLAG write failed')
            if n == '20251101_101200_46MHz.ms':
                raise EX.SubbandRefusal('line-channel flag: channel 3 at 1 Hz is 9000 Hz off the raw channel grid',
                                        step=PS.line_channel_flag.STEP)
            return {'flagged_channels': [5]}
        monkeypatch.setattr(PS.line_channel_flag, 'flag_line_channels', flag)
    assert _exit(lambda: PS.run_stage_setup(args)) == EX.REFUSED_EXIT_CODE == 3
    assert sbatch == [], 'a refused subband was submitted'
    w, a = _records(work, archive)
    assert w == a and w['step'] == 'line_channel_flag' and w['kind'] == 'gate', w
    rec = w['staging_record']
    left = [d for d in os.listdir(work) if d.endswith('.ms')]
    assert left == [], left
    if case == 'list':
        assert copied == [], 'sets were staged before the list was checked'
        assert 'is missing' in w['reason'] and 'is missing' in rec['line_flag_refused'], w
        assert 'staged' not in rec, rec
    else:
        assert copied == [1]
        assert 'off the raw channel grid' in rec['line_flag_refused'], rec
        assert [r['name'] for r in rec['removed_at_line_flag']] == ['20251101_101100_46MHz.ms'], rec
        assert 'FLAG write failed' in rec['removed_at_line_flag'][0]['error'], rec
        assert rec['removed_at_refusal'] == ['20251101_101000_46MHz.ms', '20251101_101200_46MHz.ms'], rec
        assert rec['line_flags']['20251101_101000_46MHz.ms'] == {'flagged_channels': [5]}, rec
        assert rec['line_flags']['list']['list_file'] == PS.line_channel_flag.LIST_FILE, rec


@pytest.mark.parametrize('case', ['list', 'antenna'])
def test_known_bad_flag_refusals_remove_the_staged_sets_and_are_recorded(tmp_path, monkeypatch, case):
    """A known-bad list the loader refuses (a pair listed twice) refuses before anything is staged; a set whose ANTENNA
    table does not name a listed antenna refuses the subband after an earlier set's FLAG write failed: every staged set is
    gone, the refusal is a gate's (step known_bad_flag), and the record lists each set once (removed at the known-bad flag,
    or removed at the refusal)."""
    PS, args, work, archive, sbatch = _setup_env(monkeypatch, tmp_path, found=3)
    copied = []
    real_copy = PS.utils.copy_and_prepare_files
    monkeypatch.setattr(PS.utils, 'copy_and_prepare_files', lambda *a, **k: copied.append(1) or real_copy(*a, **k))
    if case == 'list':
        dup = {'list_version': 9, 'ruling': 'R', 'date': '2026-12-16', 'baselines': [
            {'antennas': ['LWA128', 'LWA160'], 'reason': 'r', 'evidence': 'e'},
            {'antennas': ['LWA-160', 'LWA128'], 'reason': 'r', 'evidence': 'e'}]}
        path = str(tmp_path / 'dup.json')
        with open(path, 'w') as fh:
            json.dump(dup, fh)
        monkeypatch.setattr(PS.known_bad_flag.hot_baseline_step, 'KNOWN_BAD_PATH', path)
    else:
        def flag(table, ms, kb):
            n = os.path.basename(ms)
            if n == '20251101_101100_46MHz.ms':
                raise OSError('FLAG write failed')
            if n == '20251101_101200_46MHz.ms':
                raise EX.SubbandRefusal(f'known-bad baseline flag: {n}: the MS has no antenna LWA160',
                                        step=PS.known_bad_flag.STEP)
            return {'rows_flagged': 2}
        monkeypatch.setattr(PS.known_bad_flag, 'flag_known_bad', flag)
    assert _exit(lambda: PS.run_stage_setup(args)) == EX.REFUSED_EXIT_CODE == 3
    assert sbatch == [], 'a refused subband was submitted'
    w, a = _records(work, archive)
    assert w == a and w['step'] == 'known_bad_flag' and w['kind'] == 'gate', w
    rec = w['staging_record']
    left = [d for d in os.listdir(work) if d.endswith('.ms')]
    assert left == [], left
    if case == 'list':
        assert copied == [], 'sets were staged before the known-bad list was checked'
        assert 'repeats entry 0' in w['reason'] and 'repeats entry 0' in rec['known_bad_flag_refused'], w
        assert 'staged' not in rec, rec
    else:
        assert copied == [1]
        assert 'has no antenna LWA160' in rec['known_bad_flag_refused'], rec
        assert [r['name'] for r in rec['removed_at_known_bad_flag']] == ['20251101_101100_46MHz.ms'], rec
        assert 'FLAG write failed' in rec['removed_at_known_bad_flag'][0]['error'], rec
        assert rec['removed_at_refusal'] == ['20251101_101000_46MHz.ms', '20251101_101200_46MHz.ms'], rec
        assert rec['known_bad_flags']['20251101_101000_46MHz.ms'] == {'rows_flagged': 2}, rec
        assert rec['known_bad_flags']['list']['list_version'] == 2, rec
        assert rec['line_flags']['20251101_101100_46MHz.ms'] == {'flagged_channels': []}, rec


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
    assert not os.path.exists(os.path.join(work, EX.REFUSAL_RECORD))
    # the resumed MS started an attempt in the archive directory; the crash left it incomplete: no refusal, never used
    assert sorted(os.listdir(archive)) == [EX.ATTEMPT_RECORD], os.listdir(archive)
    attempt = json.load(open(os.path.join(archive, EX.ATTEMPT_RECORD)))
    assert attempt['stage'] == 'image' and attempt['run_label'] == 'Run_test' and attempt['time_utc'].endswith('Z'), attempt
    assert EX.phase1_incomplete_attempt(archive) == EX.INCOMPLETE_REASON.format(attempt=attempt['attempt_id'])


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


@pytest.mark.parametrize('how', ['missing', 'not importable', 'fails'])
def test_image_stage_hot_baseline_step_refuses(tmp_path, monkeypatch, how):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path)
    org = PS.load_state(work)
    org.hot_baselines = True
    PS.save_state(work, org)

    class Worker:
        @staticmethod
        def run_diagnostics(a, lg):
            raise ValueError('every cross-correlation visibility is flagged')
    monkeypatch.setattr(PS, 'hot_baseline_worker', Worker if how == 'fails' else None)
    # 'not importable': the module-level import failed with this error; 'missing': no error kept (the fallback cause)
    monkeypatch.setattr(PS, 'HOT_BASELINE_IMPORT_ERROR',
                        ImportError("No module named 'hot_baseline_dep'") if how == 'not importable' else None)
    want = 'every cross-correlation visibility is flagged' if how == 'fails' else 'could not be imported'
    assert _exit(lambda: PS.run_stage_image(args)) == 3
    assert not any(c.startswith('Imaging') for c in cmds), cmds
    w, a = _records(work, archive)
    assert w == a and w['step'] == HBS.STEP and want in w['reason'], w
    # the step's failure (a ValueError under the refusal) and the worker's failed import are both kind 'error', each with
    # its traceback
    assert w['kind'] == 'error', w
    assert {'fails': 'ValueError: every cross-correlation visibility is flagged',
            'not importable': "ImportError: No module named 'hot_baseline_dep'",
            'missing': 'ImportError: exopipe.phase1.hot_baseline_worker could not be imported'}[how] in w['traceback'], w


def test_image_stage_hour_v_frame_refuses(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path)
    monkeypatch.setattr(HV, 'HOUR_V_OWN_MEAN_SUBTRACT', True)
    _image_refused(PS, args, work, archive, cmds, HV.FRAME_STEP, 'refused the hour')
    assert cmds == [], 'chgcentre ran on a refused hour'


@pytest.mark.parametrize('refusal', ['FrequencyRefused', 'BeamCorrectionRefused'])
def test_image_stage_primary_beam_refusal_refuses(tmp_path, monkeypatch, refusal):
    """pb_correct.FrequencyRefused (an image whose header names no usable frequency, 2026-12-10) and BeamCorrectionRefused (an
    image whose name holds no middle time, 2026-12-27) refuse the subband through refuse_subband (both records, exit 3); any other PB failure is still printed and the stage goes on."""
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, run_to_end=True)
    import numpy as np
    from astropy.io import fits

    def run_subprocess(cmd, description):                           # imaging writes one image per call, as wsclean
        cmds.append(description)
        if description.startswith('Imaging'):
            fits.writeto(cmd[cmd.index('-name') + 1] + '-image.fits', np.zeros((2, 2), dtype=np.float32), overwrite=True)
    monkeypatch.setattr(PS, 'run_subprocess', run_subprocess)

    class Refused(ValueError):
        pass
    monkeypatch.setattr(PS, 'FrequencyRefused', type('FrequencyRefused', (Refused,), {}))
    monkeypatch.setattr(PS, 'BeamCorrectionRefused', type('BeamCorrectionRefused', (Refused,), {}))
    calls = []

    def apply_pb_correction(img):
        calls.append(img)
        raise getattr(PS, refusal)(f'[PB-Correct] {img}: no frequency in the header: refused')
    monkeypatch.setattr(PS, 'apply_pb_correction', apply_pb_correction)
    assert _exit(lambda: PS.run_stage_image(args)) == 3
    assert len(calls) == 1 and sum(c.startswith('Imaging') for c in cmds) == 1, (calls, cmds)
    w, a = _records(work, archive)
    assert w == a and w['step'] == 'primary beam correction' and 'no frequency in the header' in w['reason'], w
    assert w['stage'] == 'image' and w['kind'] == 'gate' and not w.get('traceback'), w

    # any other failure of the PB step: printed, the stage goes on to its archive step (no record)
    (tmp_path / 'other').mkdir()
    PS2, args2, work2, archive2, cmds2 = _image_env(monkeypatch, tmp_path / 'other', run_to_end=True)
    monkeypatch.setattr(PS2, 'run_subprocess', run_subprocess)
    monkeypatch.setattr(PS2, 'apply_pb_correction', lambda img: calls.append(img) or 1 / 0)
    PS2.run_stage_image(args2)
    assert len(calls) > 1 and not os.path.exists(os.path.join(work2, EX.REFUSAL_RECORD)), calls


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


@pytest.mark.parametrize('skip', [False, True])
def test_skip_science_ends_phase_1_after_imaging_the_movies_and_the_archive(tmp_path, monkeypatch, skip):
    """--skip_science: no beam-corrected copy, dewarping, cutout, solar-system photometry or transient search; the images, the
    movies and the archive as without it. The flag of the setup stage (its saved arguments) holds for the image stage."""
    import numpy as np
    from astropy.io import fits
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, run_to_end=True)
    with open(os.path.join(work, 'pipeline_args.pkl'), 'rb') as fh:
        org = pickle.load(fh)
    targets = tmp_path / 'targets.csv'
    targets.write_text('name,ra,dec\n')
    org.targets, org.catalog, org.skip_science = [str(targets)], 'c.csv', skip
    PS.save_state(work, org)

    def run_subprocess(cmd, description):                           # imaging writes one image per call, as wsclean
        cmds.append(description)
        if description.startswith('Imaging'):
            fits.writeto(cmd[cmd.index('-name') + 1] + '-image.fits', np.zeros((2, 2), dtype=np.float32), overwrite=True)
    monkeypatch.setattr(PS, 'run_subprocess', run_subprocess)
    science, movies = set(), []

    class Module:
        def __init__(self, name):
            self.name = name

        def __getattr__(self, attr):
            science.add(self.name)
            raise RuntimeError(f'{self.name}.{attr}: a stand-in')

    def ran(name):
        return lambda *a, **k: science.add(name)
    monkeypatch.setattr(PS, 'apply_pb_correction', ran('beam'))
    monkeypatch.setattr(PS, 'load_ref_catalog', ran('dewarp'))
    monkeypatch.setattr(PS, 'generate_warp_screens', ran('dewarp'))
    for k in ('cutout', 'solar_system_cutout', 'trans_tools'):
        monkeypatch.setattr(PS, k, Module(k))
    monkeypatch.setattr(PS.utils, 'find_deep_image', lambda *a, **k: ran('transient images')())
    monkeypatch.setattr(PS, 'generate_local_movies', lambda *a, **k: movies.append(a))
    PS.run_stage_image(args)
    want = set() if skip else {'beam', 'dewarp', 'cutout', 'solar_system_cutout', 'trans_tools', 'transient images'}
    assert science == want, science
    assert len(movies) == 1 and any(c.startswith('Imaging') for c in cmds), (movies, cmds)
    images = glob.glob(os.path.join(archive, '*', '*', '*-image*.fits'))
    assert images and EX.phase1_refusal(archive) is None and EX.phase1_incomplete_attempt(archive) is None, images


def test_skip_science_with_a_science_only_rerun_is_an_error(tmp_path, monkeypatch, caplog):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, run_to_end=True)
    _image(work, '46MHz', 2000)
    args.resume_science, args.resume_ms, args.skip_science = True, None, True
    assert _exit(lambda: PS.run_stage_image(args)) == 1
    assert 'give one' in caplog.text and not cmds, (caplog.text, cmds)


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
    _touch(os.path.join(work, EX.REFUSAL_RECORD), 2000, json.dumps(dict(
        status='refused', stage='image', step='hot-baseline step', kind='error', reason='46MHz: the hot-baseline step failed',
        time_utc='2025-11-01T12:00:00Z', run_label='Run_test', host='lwacalim05', slurm_job_id='777')))
    args.resume_science, args.resume_ms = True, None
    assert _exit(lambda: PS.run_stage_image(args)) == 3
    w, a = _records(work, archive)
    assert w == a and w['step'] == 'science-only rerun' and 'Phase 1 refused it (hot-baseline step' in w['reason'], w
    # the original refusal's step, host and job id stay in 'previous'
    assert w['previous'] == dict(status='refused', stage='image', step='hot-baseline step', kind='error',
                                 reason='46MHz: the hot-baseline step failed', time_utc='2025-11-01T12:00:00Z',
                                 run_label='Run_test', host='lwacalim05', slurm_job_id='777'), w['previous']
    assert w['kind'] == 'gate' and EX.phase1_refusal(work), w
    # the rerun's attempt started before its refusal check
    attempt = json.load(open(os.path.join(archive, EX.ATTEMPT_RECORD)))
    assert attempt['stage'] == 'image' and attempt['run_label'] == 'Run_test', attempt
    assert not os.path.exists(os.path.join(archive, 'I')), 'a refused hour\'s images were archived'


# 5. Phase 2's collector ----------------------------------------------------------------------------------------------------
def _run_phase2(monkeypatch, tmp_path, make, late=None, dd=(), dirty=None, argv=(), formation=False, flux=None):
    """phase2_controller.main on a synthetic Phase 1 tree up to its copy step (stopped there). make(sb, sb_dir) builds each
    subband directory; late = (subband, builder) builds one only after Phase 2 starts waiting; dd: the subbands
    data_decisions excludes; dirty: {subband: (rms, baseline)} the dirty-rms gate refuses; flux: stands in for the flux-scale
    test (flux_window.refused_subbands; none: it refuses nothing); argv: more arguments. Returns
    (exit status, or the subband map handed to the copy; log text; Phase 2 work directory). formation: the copy goes on and
    main runs (header correction and dewarping skipped) to its wideband formation, stopped there: the status is then the
    set of bands it was told to skip; with --skip_wideband in argv it runs to the photometry (step 6), stopped there: the
    status is then the band directories the photometry would read. formation='dewarp': the dewarping is not skipped; stopped at
    the beam step. Either way the beam step must be given the work directory and exactly the subbands copied."""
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
        if not formation:
            raise _StopAtImaging('copy')
        got['copied'] = (wd, sorted(sm))
        for sb in sm:
            os.makedirs(os.path.join(wd, sb), exist_ok=True)

    def photometry(wd, sbl, a, lg):
        got['map'] = sorted(b for b in ('Red', 'Green', 'Blue', 'Full') if os.path.isdir(os.path.join(wd, b)))
        raise _StopAtImaging('photometry')
    monkeypatch.setattr(PC, 'run_all_photometry', photometry)

    def formation_step(wd, lg, skip_wideband=False):
        got['map'] = set(skip_wideband or ())
        raise _StopAtImaging('formation')
    from exopipe.phase2 import phase2_science_agg as PA
    monkeypatch.setattr(PA, 'run_flux_check', lambda wd: None)
    monkeypatch.setattr(PC, 'run_wideband_formation', formation_step)
    real_discover, n_disc = PC.discover_subbands, [0]

    def discover(*a, **k):
        n_disc[0] += 1
        if late and n_disc[0] == 2:
            late[1](late[0], os.path.join(runs, late[0]))
        return real_discover(*a, **k)
    monkeypatch.setattr(PC, 'copy_to_nvme', copy)
    monkeypatch.setattr(PC, 'validate_subband', lambda *a, **k: [])
    from exopipe.phase2 import pb_correct

    def beam_step(wd, sbs, *a, **k):                                           # this tree holds no images
        got['beam'] = (wd, sorted(sbs))
        if formation == 'dewarp':
            raise _StopAtImaging('beam step')
    monkeypatch.setattr(pb_correct, 'check_beam_times', beam_step)
    monkeypatch.setattr(pb_correct, 'correct_hour_at_middle', beam_step)
    from exopipe.phase2 import v_leakage
    monkeypatch.setattr(v_leakage, 'correct_hour', lambda wd, sbs, *a, **k: got.update(leakage=(wd, sorted(sbs))))
    monkeypatch.setattr(PC, 'discover_subbands', discover)
    monkeypatch.setattr(EX, 'excluded_subbands_for_night', lambda lst, date, sbs: {sb for sb in sbs if sb in dd})
    if dirty != 'real':
        monkeypatch.setattr(EX, 'dirty_gated_subbands',
                            lambda lst, dirs, untested=None: {sb: v for sb, v in (dirty or {}).items() if sb in dirs})
    from exopipe.phase2 import flux_window
    monkeypatch.setattr(flux_window, 'refused_subbands', flux or (lambda lst, dirs, rows=None: {}))
    monkeypatch.setattr(sys, 'argv', ['phase2_controller', '--lst', '05h', '--date', '2025-11-01', '--run_label',
                                      'Science_test', '--phase1_wait_max', '5' if late else '0', '--phase1_poll', '0']
                        + (['--skip_header_correction'] if formation else []) + (['--skip_dewarp'] if formation is True else []) + list(argv))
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
    if 'copied' in got:
        assert got['beam'] == got['copied'] and got['beam'][1], (got.get('beam'), got['copied'])
        # the Stokes I to V leakage step before it: the same subbands without those that are only imaged; not with --skip_dewarp
        want = None if formation not in ('dewarp', 'cascade') else (got['beam'][0], [sb for sb in got['beam'][1] if sb not in argv])
        assert got.get('leakage') == want, (got.get('leakage'), want)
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


def test_phase2_takes_no_band_folder_of_the_wideband_step_for_a_subband(tmp_path, monkeypatch):
    """the wideband step puts 18_41MHz, 41_64MHz, 64_85MHz and 18_85MHz beside the subbands; int('18_41') is a number"""
    def make(sb, p):
        _sb_dir(sb, p, image_t=1000)
        for band in ('18_41MHz', '41_64MHz', '64_85MHz', '18_85MHz'):
            os.makedirs(os.path.join(os.path.dirname(p), band), exist_ok=True)
    got, _, _ = _run_phase2(monkeypatch, tmp_path, make)
    from exopipe.phase2 import phase2_controller as PC
    assert sorted(got) == sorted(sb for sb in PC.cfg.ALL_SUBBANDS if sb not in PC.cfg.SKIP_SUBBANDS), got


# The entries of two real runs, listed 2026-12-27: the archived /lustre/pipeline/exopipe/phase1/07h/2024-12-28/
# Run_20260322_061536 (none of the 1,101 archived runs has band folders: production's wideband step makes none), and the run
# that v2's own wideband step left for LST 07h 2026-12-26 in the whole-hour check of the front end
RUN_SUBBANDS = ('18MHz 23MHz 27MHz 32MHz 36MHz 41MHz 46MHz 50MHz 55MHz 59MHz 64MHz 69MHz 73MHz 78MHz 82MHz').split()
RUN_ENTRIES = {'archived': RUN_SUBBANDS + ['Wideband'],
               'v2': RUN_SUBBANDS + ['18_41MHz', '18_85MHz', '41_64MHz', '64_85MHz', 'QA', 'Wideband', 'detections', 'samples']}


@pytest.mark.parametrize('which', sorted(RUN_ENTRIES))
def test_phase2_finds_every_subband_of_a_real_run(tmp_path, monkeypatch, which):
    from exopipe.phase2 import phase2_controller as PC
    run = tmp_path / '07h' / '2024-12-28' / 'Run_20260322_061536'
    for name in RUN_ENTRIES[which]:
        (run / name).mkdir(parents=True)
    monkeypatch.setattr(PC.cfg, 'CELERY_IMAGE_ROOT', str(tmp_path))
    found = PC.discover_subbands('07h', '2024-12-28')
    assert found == {sb: str(run / sb) for sb in RUN_SUBBANDS}, found


def test_phase2_uses_a_subband_re_imaged_after_its_refusal(tmp_path, monkeypatch):
    status, log, work = _run_phase2(monkeypatch, tmp_path,
                                    lambda sb, p: _sb_dir(sb, p, 2000, 1000 if sb == '46MHz' else None))
    assert isinstance(status, dict) and '46MHz' in status, (status, log)
    assert not os.path.exists(os.path.join(work, 'excluded_subbands.csv')), log


def test_phase2_excludes_a_subband_refused_while_it_waited(tmp_path, monkeypatch):
    status, log, work = _run_phase2(monkeypatch, tmp_path, lambda sb, p: _sb_dir(sb, p, 1000),
                                    late=('50MHz', lambda sb, p: _sb_dir(sb, p, refused_t=2000)))
    assert isinstance(status, dict) and '50MHz' not in status and '46MHz' in status, (status, log)
    assert 'Subband 50MHz excluded at the discovery after the wait: Phase 1 refused it' in log, log
    rows = _csv(os.path.join(work, 'excluded_subbands.csv'))
    assert [r['subband'] for r in rows] == ['50MHz'] and 'it has no image' in rows[0]['reason'], rows
    assert "Wideband bands NOT FORMED (excluded constituent): ['Full', 'Green']" in log, log
    assert 'Incomplete subband set' not in log, 'an excluded subband was counted as missing'


@pytest.mark.parametrize('gate', ['data_decisions', 'dirty'])
def test_phase2_excludes_a_subband_that_appears_during_the_wait(tmp_path, monkeypatch, gate):
    """50 MHz appears only after Phase 2 starts waiting; data_decisions excludes it, or its dirty image is corrupt: it is
    excluded on the discovery after the wait, as at the first discovery (exclusion is absolute)"""
    status, log, work = _run_phase2(monkeypatch, tmp_path, lambda sb, p: _sb_dir(sb, p, 1000),
                                    late=('50MHz', lambda sb, p: _sb_dir(sb, p, 1000)),
                                    dd=('50MHz',) if gate == 'data_decisions' else (),
                                    dirty={'50MHz': (900.0, 100.0)} if gate == 'dirty' else None)
    assert isinstance(status, dict) and '50MHz' not in status and '46MHz' in status, (status, log)
    rows = _csv(os.path.join(work, 'excluded_subbands.csv'))
    want = 'data_decisions exclude' if gate == 'data_decisions' else 'dirty-rms gate: 900 mJy > 5 x baseline 100 mJy'
    assert [(r['subband'], r['reason']) for r in rows] == [('50MHz', want)], rows
    assert f'Subband 50MHz excluded at the discovery after the wait: {want}' in log, log
    assert "Wideband bands NOT FORMED (excluded constituent): ['Full', 'Green']" in log, log
    assert 'Incomplete subband set' not in log, log


def _dirty_image(sb, sb_dir, rms_mjy):
    """A 40 x 40 pixel dirty image of the given rms (None: blank) under Phase 1's name"""
    import numpy as np
    from astropy.io import fits
    data = np.full((40, 40), np.nan) if rms_mjy is None else np.random.RandomState(1).normal(0, rms_mjy / 1e3, (40, 40))
    fits.writeto(os.path.join(sb_dir, 'I', 'deep', f'{sb}-I-Deep-Taper-Robust-0.75-dirty-20251101_103913.fits'), data)


def test_phase2_never_passes_over_the_dirty_test_silently(tmp_path, monkeypatch):
    """The dirty-rms test on real files at 05h. Subbands of v2's own Phase 1 (an attempt record): 41 MHz without a dirty
    image and 46 MHz with a blank one are excluded, 50 MHz healthy is used, 55 MHz corrupt is excluded, 59 MHz without a
    healthy value in the table, and 78 MHz with a nan there, are used and recorded. From before attempt tracking (the archive), 64 MHz without a dirty image
    and 69 MHz with a blank one are used as before, and recorded; the others are healthy. 73 MHz, excluded by
    data_decisions, is not in the record although it has no dirty image."""
    base = EX.dirty_rms_baseline()
    del base[('05h', '59MHz')]
    base[('05h', '78MHz')] = float('nan')
    monkeypatch.setattr(EX, 'dirty_rms_baseline', lambda: base)

    def make(sb, p):
        _sb_dir(sb, p, 1000)
        if sb in ('41MHz', '46MHz', '50MHz', '55MHz', '59MHz'):
            _attempt(p, 'A', completed='A')
        if sb not in ('41MHz', '64MHz', '73MHz'):
            _dirty_image(sb, p, {'46MHz': None, '69MHz': None, '59MHz': 100.0}.get(
                sb, base[('05h', '55MHz')] * (20 if sb == '55MHz' else 0.1)))
    status, log, work = _run_phase2(monkeypatch, tmp_path, make, dd=('73MHz',), dirty='real')
    out = {r['subband']: r['reason'] for r in _csv(os.path.join(work, 'excluded_subbands.csv'))}
    assert sorted(out) == ['41MHz', '46MHz', '55MHz', '73MHz'], (out, log)
    assert out['41MHz'] == 'dirty-rms gate: no archived dirty image' and out['73MHz'] == 'data_decisions exclude', out
    assert out['46MHz'] == 'dirty-rms gate: the rms of its dirty image is not a number', out
    assert out['55MHz'].startswith('dirty-rms gate: ') and ' x baseline ' in out['55MHz'], out
    assert isinstance(status, dict) and set(status) == {sb for sb in ALL_SUBBANDS if sb not in out}, (status, log)
    assert [(r['subband'], r['reason']) for r in _csv(os.path.join(work, 'dirty_test_not_made.csv'))] == [
        ('59MHz', 'no healthy value for this LST and subband'), ('64MHz', 'no archived dirty image'),
        ('69MHz', 'the rms of its dirty image is not a number'),
        ('78MHz', 'no healthy value for this LST and subband')], log
    assert log.count('used WITHOUT the dirty-rms test') == 4, log


def test_every_processed_subband_has_a_healthy_dirty_value():
    """until 2026-12-27 seven of the 360 values were nan: no rms is above 5 x nan, so nothing was ever refused there"""
    base = EX.dirty_rms_baseline()
    assert [(h, sb) for h in range(24) for sb in ALL_SUBBANDS if not base.get((f'{h:02d}h', sb), 0) > 0] == []


@pytest.mark.parametrize('how,skipped', [('18MHz excluded', set()), ('18MHz refused', set()),
                                         ('23MHz excluded', {'Red', 'Full'})])
def test_phase2_controller_schedules_red_and_full_without_18mhz(tmp_path, monkeypatch, how, skipped):
    """main runs to its wideband formation: with 18 MHz excluded by data_decisions, or refused by Phase 1, no band is
    skipped (Red forms from the other 4 members, Full from the other 14: the carve-out); 23 MHz excluded skips Red and Full"""
    sb_out, why = how.split()
    status, log, work = _run_phase2(
        monkeypatch, tmp_path, lambda sb, p: _sb_dir(sb, p, 1000, 2000 if (why == 'refused' and sb == sb_out) else None),
        dd=(sb_out,) if why == 'excluded' else (), formation=True)
    assert status == skipped, (status, log)
    assert [r['subband'] for r in _csv(os.path.join(work, 'excluded_subbands.csv'))] == [sb_out]
    assert os.path.isdir(os.path.join(work, f'{sb_out}.excluded')) or not os.path.isdir(os.path.join(work, sb_out))


def _attempt(sb_dir, attempt, completed=None):
    _touch(os.path.join(sb_dir, EX.ATTEMPT_RECORD), 3000, json.dumps({'attempt_id': attempt}))
    if completed:
        _touch(os.path.join(sb_dir, EX.COMPLETED_RECORD), 3000, json.dumps({'attempt_id': completed}))


def test_phase2_holds_a_subband_whose_latest_attempt_did_not_complete(tmp_path, monkeypatch):
    """46 MHz: images of an earlier attempt (A), latest attempt B not completed; 50 MHz: attempt C completed; the rest from
    before attempt tracking (neither file): present as before"""
    def make(sb, p):
        _sb_dir(sb, p, 1000)
        if sb == '46MHz':
            _attempt(p, 'B', completed='A')
        if sb == '50MHz':
            _attempt(p, 'C', completed='C')
    status, log, work = _run_phase2(monkeypatch, tmp_path / 'a', make)
    want = "46MHz missing: latest attempt B did not complete; earlier attempt's images not used"
    assert status == 1 and "missing ['46MHz']; " + want in log, (status, log)
    status, log, work = _run_phase2(monkeypatch, tmp_path / 'b', make, argv=('--allow_incomplete',))
    assert isinstance(status, dict) and '46MHz' not in status and '50MHz' in status and '41MHz' in status, (status, log)
    assert "Wideband bands to SKIP (incomplete): ['Full', 'Green']" in log, log
    # an earlier Phase 2 run under the same label left a copy of 46 MHz in the work dir: it is moved aside before the
    # cascade and the stacker (which find subbands in the work dir), and Green and Full are not formed
    earlier = str(tmp_path / 'c' / 'phase2' / '05h' / '2025-11-01' / 'Science_test')
    _touch(os.path.join(earlier, '46MHz', 'I', 'deep', '46MHz-I-Taper-Robust-0-image.fits'), 500)
    status, log, work = _run_phase2(monkeypatch, tmp_path / 'c', make, argv=('--allow_incomplete',), formation=True)
    assert work == earlier
    assert status == {'Green', 'Full'}, (status, log)
    held = [d for d in os.listdir(work) if d.startswith('46MHz')]
    assert len(held) == 1 and held[0].startswith('46MHz.incomplete_attempt_'), held
    assert "Subband 46MHz not present (missing: latest attempt B did not complete" in log, log


def test_the_beam_step_gets_exactly_the_admitted_subbands(tmp_path, monkeypatch):
    """The dewarping route: the leakage and primary-beam steps before it are given the subbands copied (46 MHz refused: not among them).
    The route with --skip_dewarp is compared by _run_phase2 in every test that goes on after the copy."""
    status, log, work = _run_phase2(
        monkeypatch, tmp_path, lambda sb, p: _sb_dir(sb, p, None if sb == '46MHz' else 1000, 2000 if sb == '46MHz' else None),
        argv=('--allow_incomplete',), formation='dewarp')
    assert '46MHz' not in status and len(status) >= 10, (status, log)


def _band_product(path, constituents):
    """an earlier Phase 2 band product: a FITS image naming its constituents as the stacker does"""
    import numpy as np
    from astropy.io import fits
    hdu = fits.PrimaryHDU(np.zeros((2, 2), dtype=np.float32))
    for c in constituents:
        hdu.header['HISTORY'] = f'  constituent: {c}/I/deep/{c}-I-Taper-Deep-Robust-0-image_dewarped.fits'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdu.writeto(path)


P2_MEMBERS = {'Red': ('18MHz', '23MHz', '27MHz', '32MHz', '36MHz'), 'Green': ('41MHz', '46MHz', '50MHz', '55MHz', '59MHz'),
              'Blue': ('64MHz', '69MHz', '73MHz', '78MHz', '82MHz')}


@pytest.mark.parametrize('case,kept', [
    ('50MHz excluded', ['Blue', 'Red']),
    ('18MHz excluded, Red stacked with it', ['Blue', 'Green']),
    ('18MHz excluded, Red stacked without it', ['Blue', 'Full', 'Green', 'Red']),
    ('Green stacked without 46MHz', ['Blue', 'Red']),
    ('every member admitted', ['Blue', 'Full', 'Green', 'Red'])])
def test_skip_wideband_keeps_an_earlier_band_only_through_this_runs_member_gate(tmp_path, monkeypatch, case, kept):
    """--skip_wideband with a reused run label: the earlier run's band products are what the photometry and the searches
    read. Each band passes this run's member gate first (exclusions, the carve-out, every constituent admitted, every
    required member stacked; Full only with all three bands kept), or is moved aside before step 6 and recorded"""
    import hashlib
    work = str(tmp_path / 'phase2' / '05h' / '2025-11-01' / 'Science_test')
    members = {b: list(m) for b, m in P2_MEMBERS.items()}
    if case == '18MHz excluded, Red stacked without it':
        members['Red'].remove('18MHz')
    if case == 'Green stacked without 46MHz':
        members['Green'].remove('46MHz')
    for b, m in members.items():
        for name in (f'I/deep/{b}_I_deep_Taper_Robust-0.fits', f'I/10min/{b}_I_10min_Taper_Robust-0_t0002.fits'):
            _band_product(os.path.join(work, b, name), m)
    _band_product(os.path.join(work, 'Full', 'I', 'deep', 'Full_I_deep_Taper_Robust-0.fits'), ['Red', 'Green', 'Blue'])
    before = {os.path.relpath(os.path.join(r, f), work): hashlib.sha256(open(os.path.join(r, f), 'rb').read()).hexdigest()
              for r, _, fs in os.walk(work) for f in fs}
    status, log, work = _run_phase2(monkeypatch, tmp_path, lambda sb, p: _sb_dir(sb, p, 1000),
                                    dd=(case.split()[0],) if 'excluded' in case else (), argv=('--skip_wideband',),
                                    formation=True)
    assert status == kept, (status, log)
    moved = sorted({'Red', 'Green', 'Blue', 'Full'} - set(kept))
    quarantine = [d for d in os.listdir(work) if d.startswith('superseded_')]
    record = os.path.join(work, 'QA', '2025-11-01_05h_wideband_not_formed.csv')
    if not moved:
        assert not quarantine and not os.path.exists(record), (quarantine, log)
        return
    assert len(quarantine) == 1, os.listdir(work)
    manifest = [m for m in _csv(os.path.join(work, quarantine[0], EX.SUPERSEDED_MANIFEST)) if m['status'] == 'moved']
    assert sorted({os.path.relpath(m['path'], work).split(os.sep)[0] for m in manifest}) == moved, manifest
    assert all(before[os.path.relpath(m['path'], work)] == m['sha256'] for m in manifest), manifest
    rows = _csv(record)
    assert sorted({r['band'] for r in rows}) == moved and all('--skip_wideband' in r['reason'] for r in rows), rows
    why = {r['band']: r['reason'] for r in rows}
    if case == '50MHz excluded':
        assert 'member(s) not admitted by this run: 50MHz data_decisions exclude' in why['Green'], why
    if case == '18MHz excluded, Red stacked with it':
        assert 'stacked from subband(s) not admitted by this run: 18MHz data_decisions exclude' in why['Red'], why
    if case == 'Green stacked without 46MHz':
        assert 'stacked without member(s) 46MHz' in why['Green'], why
    if case == '50MHz excluded':                           # Full's own member gate: a Green member is not admitted
        assert 'member(s) not admitted by this run: 50MHz data_decisions exclude' in why['Full'], why
    else:                                                  # Full's members admitted (carve-out), one of its bands not kept
        lost = [b for b in ('Red', 'Green') if b in moved]
        assert f"its band(s) {' '.join(lost)} not kept" in why['Full'], why


# 4b. attempt tracking ------------------------------------------------------------------------------------------------------
def test_the_setup_stage_starts_an_attempt_and_passes_its_id_to_the_image_stage(tmp_path, monkeypatch):
    PS, args, work, archive, sbatch = _setup_env(monkeypatch, tmp_path)
    monkeypatch.setenv('SLURM_JOB_ID', '5151')
    PS.run_stage_setup(args)
    attempt = json.load(open(os.path.join(archive, EX.ATTEMPT_RECORD)))
    assert PS.load_state(work).attempt_id == attempt['attempt_id'], attempt
    assert attempt['stage'] == 'setup' and attempt['slurm_job_id'] == '5151' and attempt['host'], attempt
    assert EX.phase1_incomplete_attempt(archive) == EX.INCOMPLETE_REASON.format(attempt=attempt['attempt_id'])


def test_the_archive_step_completes_the_setup_stage_attempt(tmp_path, monkeypatch):
    """the normal chain: the image stage continues the attempt the setup stage started and completes it"""
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, resumed=False, run_to_end=True)
    org = PS.load_state(work)
    org.attempt_id = '20261201T000000Z-0setup00'
    PS.save_state(work, org)
    _attempt(archive, org.attempt_id)
    with open(os.path.join(work, 'peel_list.txt'), 'w') as fh:
        fh.write(os.path.join(work, 'a.ms') + '\n')
    monkeypatch.setattr(PS.utils, 'concatenate_with_auto_heal',
                        lambda ms, wd, sb, lg, pruned=None: os.path.join(work, '46MHz_concat.ms'))
    PS.run_stage_image(args)
    assert json.load(open(os.path.join(archive, EX.ATTEMPT_RECORD)))['attempt_id'] == org.attempt_id
    assert json.load(open(os.path.join(archive, EX.COMPLETED_RECORD)))['attempt_id'] == org.attempt_id
    assert EX.phase1_incomplete_attempt(archive) is None


def test_a_resumed_ms_starts_its_own_attempt_and_completes_it(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path, run_to_end=True)
    _attempt(archive, 'earlier', completed='earlier')
    PS.run_stage_image(args)
    a = json.load(open(os.path.join(archive, EX.ATTEMPT_RECORD)))
    assert a['attempt_id'] != 'earlier' and a['stage'] == 'image', a
    assert json.load(open(os.path.join(archive, EX.COMPLETED_RECORD)))['attempt_id'] == a['attempt_id']
    assert EX.phase1_incomplete_attempt(archive) is None


def test_a_rerun_that_fails_without_a_refusal_leaves_its_subband_missing(tmp_path, monkeypatch):
    """an earlier attempt completed and archived its image; the rerun's setup submitted its peel and image jobs, then a peel
    task failed, so the image job never ran: no refusal record, and the earlier attempt's image is not used"""
    from exopipe.phase1 import post_process_science as PPS
    PS, args, work, archive, sbatch = _setup_env(monkeypatch, tmp_path)
    _image(archive, '46MHz', 500)
    _attempt(archive, 'earlier', completed='earlier')
    PS.run_stage_setup(args)
    new = json.load(open(os.path.join(archive, EX.ATTEMPT_RECORD)))['attempt_id']
    want = f"missing: latest attempt {new} did not complete; earlier attempt's images not used"
    assert EX.phase1_refusal(archive) is None and EX.phase1_incomplete_attempt(archive) == want
    assert PPS.missing_subbands(os.path.dirname(archive), {})['46MHz'] == want


def test_a_refusal_whose_record_cannot_be_written_never_lets_the_subband_be_used(tmp_path, monkeypatch):
    """the archive directory takes no REFUSED.json (its write fails): the subband is still never used, because its attempt
    never completes (attempt tracking)"""
    from exopipe.phase1 import post_process_science as PPS
    PS, args, work, archive, sbatch = _setup_env(monkeypatch, tmp_path, calibrated=False)
    _image(archive, '46MHz', 500)
    _attempt(archive, 'earlier', completed='earlier')
    real = EX.write_refusal_record

    def write(dirs, record, name=None):
        if name is None and archive in dirs:
            written, failed = real([d for d in dirs if d != archive], record)
            failed[archive] = 'OSError: [Errno 30] Read-only file system'
            return written, failed
        return real(dirs, record, name)
    monkeypatch.setattr(EX, 'write_refusal_record', write)
    assert _exit(lambda: PS.run_stage_setup(args)) == 3
    assert os.path.exists(os.path.join(work, EX.REFUSAL_RECORD))
    assert not os.path.exists(os.path.join(archive, EX.REFUSAL_RECORD)) and EX.phase1_refusal(archive) is None
    why = EX.phase1_incomplete_attempt(archive)
    assert why and why.startswith('missing: latest attempt ') and PPS.missing_subbands(os.path.dirname(archive), {})['46MHz'] == why


def test_the_image_job_is_cancelled_when_a_peel_task_fails(tmp_path, monkeypatch):
    """the Image job waits afterok on the Peel array and is cancelled by Slurm when that can no longer be satisfied (a
    failed Peel task), instead of pending forever: the night's afterany aggregation then runs, this subband missing"""
    PS, args, work, archive, sbatch = _setup_env(monkeypatch, tmp_path)
    PS.run_stage_setup(args)
    peel = [c for c in sbatch if '--job-name=Peel_46MHz' in c or any(a.startswith('--array=') for a in c)]
    image = [c for c in sbatch if '--job-name=Image_46MHz' in c]
    assert len(peel) == 1 and len(image) == 1, sbatch
    assert '--dependency=afterok:101' in image[0] and '--kill-on-invalid-dep=yes' in image[0], image[0]
    assert image[0].index('--kill-on-invalid-dep=yes') < image[0].index('--wrap'), image[0]


def test_a_setup_that_fails_while_clearing_its_work_directory_leaves_the_subband_missing(tmp_path, monkeypatch):
    """an earlier attempt completed; the new setup fails while removing the earlier work directory: its attempt had
    started, so the earlier attempt's images are not used"""
    from exopipe.phase1 import post_process_science as PPS
    PS, args, work, archive, sbatch = _setup_env(monkeypatch, tmp_path)
    _image(archive, '46MHz', 500)
    _attempt(archive, 'earlier', completed='earlier')
    os.makedirs(work)
    real = PS.shutil.rmtree

    def rmtree(path, *a, **k):
        if os.path.abspath(path) == os.path.abspath(work):
            raise OSError(16, 'Device or resource busy', path)
        return real(path, *a, **k)
    monkeypatch.setattr(PS.shutil, 'rmtree', rmtree)
    with pytest.raises(OSError):
        PS.run_stage_setup(args)
    new = json.load(open(os.path.join(archive, EX.ATTEMPT_RECORD)))['attempt_id']
    assert new != 'earlier' and PPS.missing_subbands(os.path.dirname(archive), {})['46MHz'] == \
        EX.INCOMPLETE_REASON.format(attempt=new)


def test_a_resumed_ms_that_is_gone_leaves_the_subband_missing(tmp_path, monkeypatch):
    PS, args, work, archive, cmds = _image_env(monkeypatch, tmp_path)
    _attempt(archive, 'earlier', completed='earlier')
    args.resume_ms = os.path.join(work, 'gone_concat.ms')
    assert _exit(lambda: PS.run_stage_image(args)) == 1
    new = json.load(open(os.path.join(archive, EX.ATTEMPT_RECORD)))['attempt_id']
    assert new != 'earlier' and EX.phase1_incomplete_attempt(archive) == EX.INCOMPLETE_REASON.format(attempt=new)


def test_a_directory_from_before_attempt_tracking_is_judged_by_its_images(tmp_path):
    from exopipe.phase1 import post_process_science as PPS
    run_dir = _run_dir(tmp_path, refused=())
    assert all(EX.phase1_incomplete_attempt(os.path.join(run_dir, sb)) is None for sb in ALL)
    assert PPS.missing_subbands(run_dir, {}) == {}


# 7. the night's aggregation job --------------------------------------------------------------------------------------------
def _controller(monkeypatch, tmp_path, resume):
    """phase1 pipeline_controller.main with the scheduler, the worker submission and Slurm stubbed: the sbatch commands"""
    from astropy.time import Time
    from exopipe.phase1 import pipeline_controller as PCT
    ids = iter(range(101, 200))
    cmds = []

    class Scheduler:
        def parse_range(self, rng, date):
            return None, None

        def generate_jobs(self, a, b, override=False):
            return [{'start': Time('2025-11-01T10:09:18'), 'end': Time('2025-11-01T11:09:08'), 'lst_label': '05h'}]
    monkeypatch.setattr(PCT, 'LSTScheduler', Scheduler)
    monkeypatch.setattr(PCT, 'pre_flight_audit', lambda a: None)
    monkeypatch.setattr(PCT, 'submit_worker_job', lambda *a, **k: str(next(ids)))
    monkeypatch.setattr(PCT.time, 'sleep', lambda s: None)
    monkeypatch.setattr(PCT.subprocess, 'run', lambda cmd, **k: cmds.append(cmd))
    monkeypatch.setattr(PCT.config, 'LUSTRE_ARCHIVE_DIR', str(tmp_path / 'lustre'))
    monkeypatch.setattr(sys, 'argv', ['pipeline_controller', '--range', '05h-06h', '--date', '2025-11-01',
                                      '--run_label', 'Run_test'] + (['--resume_science'] if resume else []))
    PCT.main()
    return [str(next(ids) - 1)], cmds


@pytest.mark.parametrize('resume', [True, False])
def test_the_aggregation_waits_for_every_worker_however_it_ends(tmp_path, monkeypatch, resume):
    """the night's aggregation (or its collector) depends on the workers with afterany in both modes: a refused worker
    (exit 3) never blocks it; the aggregation's own gates leave the refused subband out"""
    from exopipe.phase1 import pipeline_controller as PCT
    last, cmds = _controller(monkeypatch, tmp_path, resume)
    n = len(PCT.config.NODE_SUBBAND_MAP)
    want = '--dependency=afterany:' + ':'.join(str(i) for i in range(101, 101 + n))
    job = [c for c in cmds if ('--job-name=Science_Agg' if resume else '--job-name=SciAgg_Collector') in c]
    assert len(job) == 1 and want in job[0], cmds
    assert not any(isinstance(a, str) and 'afterok' in a for c in cmds for a in c), cmds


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


def test_every_member_refused_exits_3_beside_the_archive_band_directories(tmp_path, monkeypatch):
    """the 15 members refused, and an earlier aggregation's archive band directories (18_41MHz, 41_64MHz, 64_85MHz,
    18_85MHz, not subbands) present: every subband was refused, the job exits 3, every band is named not formed and the
    earlier aggregation's archived products are quarantined into a quarantine Run beside the run (<lst>/<date>/
    Quarantine_superseded_<UTC>/Run_test/<band folder>/, one sha256 manifest at its top level) and named"""
    import hashlib
    from exopipe.common import pipeline_config
    from exopipe.phase1 import post_process_science as PPS
    monkeypatch.setattr(PPS, 'send_email_report', lambda rd: None)
    monkeypatch.setattr(pipeline_config, 'LUSTRE_ARCHIVE_DIR', str(tmp_path / 'lustre'))
    run_dir = _run_dir(tmp_path, refused=ALL)
    for freq in ('18_41MHz', '41_64MHz', '64_85MHz', '18_85MHz'):
        _touch(os.path.join(run_dir, freq, f'Wideband_{"Green" if freq == "41_64MHz" else "x"}_I_deep_Taper_Robust-0.fits'),
               1000, 'an earlier aggregation')
    PPS.supersede_earlier_aggregation(run_dir)
    refused = PPS.record_refused_subbands(run_dir)
    assert _exit(lambda: PPS.stop_if_every_subband_refused(run_dir, refused)) == 3
    rows = [(r['band'], r['product'], r['reason']) for r in _csv(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv'))]
    assert [r[:2] for r in rows[:4]] == [('Red', 'every product'), ('Green', 'every product'), ('Blue', 'every product'),
                                         ('Full', 'every product')], rows
    orig = os.path.join(run_dir, '41_64MHz', 'Wideband_Green_I_deep_Taper_Robust-0.fits')
    assert len(rows) == 5 and rows[4][:2] == ('Green', orig) and 'quarantined to ' in rows[4][2], rows
    assert not os.path.exists(orig)
    moved = rows[4][2].split('quarantined to ')[1].split(' (sha256')[0]
    assert open(moved).read() == 'an earlier aggregation'
    qruns = [d for d in os.listdir(os.path.dirname(run_dir)) if d != 'Run_test']
    assert len(qruns) == 1 and qruns[0].startswith('Quarantine_superseded_'), qruns
    qrun = os.path.join(os.path.dirname(run_dir), qruns[0])
    assert moved == os.path.join(qrun, 'Run_test', '41_64MHz', os.path.basename(orig)), moved
    every = _csv(os.path.join(qrun, EX.SUPERSEDED_MANIFEST))
    manifest = [m for m in every if m['status'] == 'moved']
    for m in manifest:                            # each file's 'moving' row (hash and all) was appended before its rename
        assert every.index(dict(m, status='moving', time_utc=[e['time_utc'] for e in every if e['status'] == 'moving'
                                                               and e['path'] == m['path']][0])) < every.index(m), every
    assert sorted(m['status'] for m in every) == ['moved'] * 4 + ['moving'] * 4, every
    sha = hashlib.sha256(b'an earlier aggregation').hexdigest()
    assert sorted((m['path'], m['moved_to'], m['sha256']) for m in manifest) == sorted(
        (os.path.join(run_dir, f, n), os.path.join(qrun, 'Run_test', f, n), sha)
        for f, n in (('18_41MHz', 'Wideband_x_I_deep_Taper_Robust-0.fits'), ('41_64MHz', os.path.basename(orig)),
                     ('64_85MHz', 'Wideband_x_I_deep_Taper_Robust-0.fits'),
                     ('18_85MHz', 'Wideband_x_I_deep_Taper_Robust-0.fits'))), manifest


def test_the_aggregation_records_refusals_before_any_step():
    """read from the syntax tree of post_process_science's __main__ block: the night record, then the stop when every
    subband was refused, then the steps, each given the refused subbands"""
    import ast
    src = open(os.path.join(REPO, 'exopipe', 'phase1', 'post_process_science.py'), encoding='utf-8').read()
    main = [n for n in ast.parse(src).body if isinstance(n, ast.If) and 'name' in ast.dump(n.test)][-1]
    no_skip = ast.dump(ast.parse('not args.skip_science', mode='eval').body)         # the steps --skip_science leaves out
    steps = [t for s in main.body for t in (s.body if isinstance(s, ast.If) and ast.dump(s.test) == no_skip else [s])]
    calls = [ast.dump(s.value) for s in steps if isinstance(s, (ast.Expr, ast.Assign)) and isinstance(s.value, ast.Call)]
    want = ['supersede_earlier_aggregation(args.run_dir)', 'record_refused_subbands(args.run_dir)',
            'stop_if_every_subband_refused(args.run_dir, refused)', 'record_missing_subbands(args.run_dir, refused)',
            'run_flux_check(args.run_dir, not_used)',
            'run_wideband_stacking(args.run_dir, None if args.skip_science else args.catalog, refused, missing)',
            'archive_wideband_products(args.run_dir)', 'record_superseded_not_formed(args.run_dir)',
            'gather_detections(args.run_dir, not_used)']
    pos = [calls.index(ast.dump(ast.parse(w, mode='eval').body)) for w in want]
    assert pos == sorted(pos), want


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
