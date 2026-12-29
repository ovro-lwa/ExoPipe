#!/usr/bin/env python3
"""The Phase 1 bad-antenna lookup (pipeline_utils.lookup_bad_antennas), the flags (run_antenna_flagging) and their place in staging
(process_subband.stage_and_calibrate), 2026-11-30; once per hour since 2026-12-29 (phase1/antenna_check.py, tests/test_antenna_check.py).

1. The time of the hour (MJD, days) is passed at full precision.
2. A helper that exits with an error (the etcd failure of 2026-11-30), prints no JSON, prints JSON without the record's keys,
   a list that is not a list, a correlator that is not an integer ("3", 3.7, true, null: never coerced) or a matched MJD that
   is not a finite number (NaN, Infinity, a string, true); a missing helper, a helper that cannot be run or runs past
   MNC_HELPER_TIMEOUT_S (passed to the run): each raises MncLookupFailed naming the hour and the cause.
3. A valid record returns its bad correlators (sorted, unique), the requested and matched MJDs and their gap; an empty list is a
   success only from a valid record.
4. stage_and_calibrate flags the hour's list in every set and puts the hour's record into the staging record ('bad_antennas'); a
   failed flag write records the refusal ('antenna_flag_refused'), removes the subband's staged sets ('removed_at_refusal', as a
   staging refusal does), raises, and no set is calibrated; a later successful setup starts the record anew.
5. tools/get_bad_antennas_mnc.py (stub mnc and lwa_antpos modules): a bad antenna name that cannot be mapped to a correlator
   fails the helper (exit 1, the name on its last stderr line, no record printed) instead of being dropped from a successful
   record; mapped names give sorted unique correlators.
6. The helper runs under the interpreter the site file names, PYTHON['mnc'], called by its path. Before: `conda run -n
   development`, an environment that cannot reach the antenna-health store. A site file that cannot be loaded or does not name
   the interpreter, and an interpreter that is not an executable file, each raise MncLookupFailed naming it; nothing is run.
Data-free: casacore, casatasks and bdsf stubbed where absent; everything under pytest's tmp_path.
"""
import json
import logging
import os
import sys
import types

import numpy as np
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
from exopipe.phase2 import pipeline_utils as U                       # noqa: E402
from exopipe.phase3.config import CFG                                # noqa: E402

LOG = logging.getLogger('test_mnc_antenna_lookup')
MJD = 58809.31607913455                                             # 2019-11-22T07:35:09.237 UTC
ETCD_FAIL = (1, '', 'Traceback (most recent call last):\n  ...\netcd3.exceptions.ConnectionFailedError')


def _mnc_env(monkeypatch, result, flagdata_fails=False):
    """The lookup's externals replaced: the site file's interpreter (this one), the helper run (result:
    (status, stdout, stderr)) and flagdata. Returns the calls."""
    calls = {'cmd': [], 'kw': [], 'flagdata': []}

    def run(cmd, **k):
        calls['cmd'].append(cmd)
        calls['kw'].append(k)
        if isinstance(result, BaseException):
            raise result
        st, out, err = result
        return types.SimpleNamespace(returncode=st, stdout=out, stderr=err)

    def flagdata(**k):
        calls['flagdata'].append(k)
        if flagdata_fails:
            raise RuntimeError('flagdata: table is locked (test)')
    monkeypatch.setattr(CFG.site, 'PYTHON', {'mnc': sys.executable})
    monkeypatch.setattr(U, 'subprocess', types.SimpleNamespace(run=run))
    monkeypatch.setattr(U, 'flagdata', flagdata)
    return calls


def _good(m, bad=(7, 3, 7), lag=0.25):
    return json.dumps(dict(requested_mjd=m, data_timestamp_mjd=m - lag, bad_correlator_numbers=list(bad)))


@pytest.mark.parametrize('label,result,want', [
    ('helper exits 1', ETCD_FAIL, 'exited with status 1 for MJD 58809.316079: Traceback'),
    ('no JSON', (0, 'connecting...\ndone\n', ''), 'printed no valid record'),
    ('JSON without the keys', (0, json.dumps({'bad_correlator_numbers': []}), ''), 'printed no valid record'),
    ('list is not a list', (0, json.dumps(dict(requested_mjd=1, data_timestamp_mjd=1, bad_correlator_numbers=None)), ''),
     'printed no valid record'),
] + [('correlator %r' % (x,), (0, json.dumps(dict(requested_mjd=1, data_timestamp_mjd=1.0, bad_correlator_numbers=[2, x])), ''),
      'holds a value that is not an integer') for x in ('3', 3.7, True, None)]
  + [('matched MJD %r' % (t,), (0, json.dumps(dict(requested_mjd=1, data_timestamp_mjd=t, bad_correlator_numbers=[2])), ''),
      'is not a finite number') for t in (float('nan'), float('inf'), '60665.0', True)])
def test_failed_lookup_refuses(monkeypatch, label, result, want):
    calls = _mnc_env(monkeypatch, result)
    with pytest.raises(U.MncLookupFailed) as e:
        U.lookup_bad_antennas(MJD, '01h 2019-11-22', LOG)
    assert want in str(e.value) and str(e.value).startswith('01h 2019-11-22: '), (label, str(e.value))
    assert calls['flagdata'] == [], label
    assert float(calls['cmd'][0][-1]) == MJD, calls['cmd']        # MJD in days, at full precision


def test_missing_helper_refuses(monkeypatch):
    calls = _mnc_env(monkeypatch, (0, _good(MJD), ''))
    real = os.path.exists
    monkeypatch.setattr(U.os.path, 'exists', lambda p: False if p.endswith('get_bad_antennas_mnc.py') else real(p))
    with pytest.raises(U.MncLookupFailed) as e:
        U.lookup_bad_antennas(MJD, '01h 2019-11-22', LOG)
    assert 'get_bad_antennas_mnc.py not found' in str(e.value) and calls['cmd'] == [] and calls['flagdata'] == []


@pytest.mark.parametrize('exc', [PermissionError(13, 'Permission denied (test)'),
                                 __import__('subprocess').TimeoutExpired(['python'], 600)])
def test_helper_cannot_run_or_times_out_refuses(monkeypatch, exc):
    calls = _mnc_env(monkeypatch, exc)
    with pytest.raises(U.MncLookupFailed) as e:
        U.lookup_bad_antennas(MJD, '01h 2019-11-22', LOG)
    assert 'the MNC helper could not be run: ' + type(exc).__name__ in str(e.value) and calls['flagdata'] == [], str(e.value)
    assert calls['kw'][0].get('timeout') == U.MNC_HELPER_TIMEOUT_S, calls['kw']


def test_the_helper_runs_under_the_site_files_interpreter(monkeypatch, tmp_path):
    calls = _mnc_env(monkeypatch, (0, _good(MJD), ''))
    python = tmp_path / 'python'
    python.write_text('#!/bin/sh\n')
    python.chmod(0o755)
    monkeypatch.setattr(CFG.site, 'PYTHON', {'default': '/other/python', 'mnc': str(python)})
    U.lookup_bad_antennas(MJD, '01h 2019-11-22', LOG)
    assert calls['cmd'] == [[str(python), os.path.join(REPO, 'tools', 'get_bad_antennas_mnc.py'), repr(MJD)]], calls['cmd']


@pytest.mark.parametrize('case', ['no key', 'no file', 'not executable', 'a directory', 'no site file'])
def test_no_interpreter_refuses(monkeypatch, tmp_path, case):
    calls = _mnc_env(monkeypatch, (0, _good(MJD), ''))
    plain, site = tmp_path / 'python', str(tmp_path / 'site.py')          # site.py is not written
    plain.write_text('#!/bin/sh\n')
    plain.chmod(0o644)
    monkeypatch.setenv('EXOPIPE3_SITE', site)
    pythons, want = {
        'no key': ({'default': sys.executable, 'py36': sys.executable}, "PYTHON['mnc'] is not set"),
        'no file': ({'mnc': '/nonexistent/env/bin/python'}, '/nonexistent/env/bin/python'),
        'not executable': ({'mnc': str(plain)}, str(plain)),
        'a directory': ({'mnc': str(tmp_path)}, str(tmp_path)),
        'no site file': (None, 'could not be read')}[case]
    if pythons is None:                                                   # the configuration loads the site file on import
        monkeypatch.delitem(sys.modules, 'exopipe.phase3.config')
    else:
        monkeypatch.setattr(CFG.site, 'PYTHON', pythons)
    with pytest.raises(U.MncLookupFailed) as e:
        U.lookup_bad_antennas(MJD, '01h 2019-11-22', LOG)
    assert want in str(e.value) and (site in str(e.value) or case not in ('no key', 'no site file')), str(e.value)
    assert calls['cmd'] == [] and calls['flagdata'] == [], calls


def test_valid_record_is_returned(monkeypatch):
    calls = _mnc_env(monkeypatch, (0, 'log line\n' + _good(MJD) + '\n', ''))
    rec = U.lookup_bad_antennas(MJD, '01h 2019-11-22', LOG)
    assert rec['bad_correlator_numbers'] == [3, 7] and rec['requested_mjd'] == MJD and rec['ms'] == '01h 2019-11-22', rec
    assert abs(rec['matched_health_mjd'] - (MJD - 0.25)) < 1e-9 and abs(rec['gap_days'] + 0.25) < 1e-9, rec
    assert calls['flagdata'] == []
    U.run_antenna_flagging('/x/a.ms', [3, 7], LOG)
    U.run_antenna_flagging('/x/a.ms', [], LOG)
    assert calls['flagdata'] == [dict(vis='/x/a.ms', mode='manual', antenna='3,7', flagbackup=False)], calls


def test_empty_list_from_a_valid_record_passes(monkeypatch):
    calls = _mnc_env(monkeypatch, (0, _good(MJD, bad=(), lag=0.0), ''))
    rec = U.lookup_bad_antennas(MJD, '01h 2019-11-22', LOG)
    assert rec['bad_correlator_numbers'] == [] and rec['gap_days'] == 0.0 and calls['flagdata'] == [], rec


def test_failed_flag_write_refuses(monkeypatch):
    _mnc_env(monkeypatch, (0, _good(MJD), ''), flagdata_fails=True)
    with pytest.raises(U.MncLookupFailed, match='a.ms: flagging the bad antennas 3,7 failed'):
        U.run_antenna_flagging('/x/a.ms', [3, 7], LOG)


# 4. the caller in staging ------------------------------------------------------------------------------------------------
def _stage_env(monkeypatch, tmp_path, n, fails=None):
    """stage_and_calibrate with n staged sets; copies, the zero, line and known-bad flags and calibration stubbed; the flags of the
    set named fails cannot be written. Returns (process_subband, archive names, work directory, calls)."""
    from exopipe.phase1 import process_subband as PS
    work = str(tmp_path / 'work')
    os.makedirs(os.path.join(work, 'QA'))
    names = ['20241221_0700%02d_50MHz_averaged.ms' % (10 * i) for i in range(n)]
    calls = []

    def copy(files, work_dir, sb, lg, attempts=None):
        out = []
        for f in files:
            p = os.path.join(work_dir, os.path.basename(f))
            os.makedirs(p, exist_ok=True)
            out.append(p)
        return out
    monkeypatch.setattr(PS.utils, 'copy_and_prepare_files', copy)
    monkeypatch.setattr(PS.aoflagger_step, 'flag_exact_zeros', lambda table, ms: (0, 0))
    monkeypatch.setattr(PS.line_channel_flag, 'flag_line_channels', lambda table, ms, raw: {'flagged_channels': []})
    monkeypatch.setattr(PS.known_bad_flag, 'flag_known_bad', lambda table, ms, kb: {'rows_flagged': 0})
    monkeypatch.setattr(PS.utils, 'apply_calibration', lambda ms, *a: calls.append(('calibration', os.path.basename(ms))) or True)

    def flag(ms, bad, logger):
        calls.append(('antennas', os.path.basename(ms), bad))
        if os.path.basename(ms) == fails:
            raise U.MncLookupFailed(f'{fails}: flagging the bad antennas failed: table is locked (test)')
    monkeypatch.setattr(PS.utils, 'run_antenna_flagging', flag)
    return PS, [os.path.join('/arch', x) for x in names], work, calls


HOUR = dict(ms='07h 2024-12-21', requested_mjd=60665.29, matched_health_mjd=60665.0, gap_days=-0.29, bad_correlator_numbers=[3, 7, 9],
            in_record=[3, 7], own_check={'bad_correlator_numbers': [7, 9], 'sets': []}, records_passed_over=[])


def test_stage_flags_the_hours_antennas_in_every_set(tmp_path, monkeypatch):
    PS, found, work, calls = _stage_env(monkeypatch, tmp_path, 3)
    valid = PS.stage_and_calibrate(found, work, '50MHz', 'bp', 'xy', HOUR)
    names = [os.path.basename(f) for f in found]
    assert [os.path.basename(v) for v in valid] == names
    rec = json.load(open(os.path.join(work, 'QA', 'staging_record_50MHz.json')))
    assert rec['bad_antennas'] == HOUR and 'antenna_flag_refused' not in rec
    assert 'removed_at_refusal' not in rec and all(os.path.isdir(v) for v in valid)
    assert calls == [('antennas', n, [3, 7, 9]) for n in names] + [('calibration', n) for n in names]


def test_stage_refuses_when_flags_cannot_be_written(tmp_path, monkeypatch):
    PS, found, work, calls = _stage_env(monkeypatch, tmp_path, 3, fails='20241221_070010_50MHz_averaged.ms')
    with pytest.raises(U.MncLookupFailed):
        PS.stage_and_calibrate(found, work, '50MHz', 'bp', 'xy', HOUR)
    names = [os.path.basename(f) for f in found]
    path = os.path.join(work, 'QA', 'staging_record_50MHz.json')
    rec = json.load(open(path))
    assert rec['bad_antennas'] == HOUR and 'table is locked' in rec['antenna_flag_refused'], rec
    assert rec['staged'] == names and 'removed_at_calibration' not in rec
    assert rec['removed_at_refusal'] == names and not any(os.path.exists(os.path.join(work, n)) for n in names), rec
    assert [c[:2] for c in calls] == [('antennas', names[0]), ('antennas', names[1])], calls
    # the setup run again, now with flags that can be written: a new record, the earlier refusal not kept
    monkeypatch.setattr(PS.utils, 'run_antenna_flagging', lambda *a: None)
    PS.stage_and_calibrate(found, work, '50MHz', 'bp', 'xy', HOUR)
    rec = json.load(open(path))
    assert 'antenna_flag_refused' not in rec and rec['bad_antennas'] == HOUR


# 5. the helper ------------------------------------------------------------------------------------------------------------
def _helper(monkeypatch, names, unmappable=()):
    """tools/get_bad_antennas_mnc.py loaded with stub mnc.anthealth (the record 0.1 d before the requested MJD, the given
    names) and lwa_antpos.mapping ('LWA-007' -> 7; the names in unmappable raise)"""
    import importlib.util
    anthealth = types.ModuleType('mnc.anthealth')
    anthealth.get_badants = lambda kind, time: (time - 0.1, list(names))
    mnc = types.ModuleType('mnc')
    mnc.anthealth = anthealth
    mapping = types.ModuleType('lwa_antpos.mapping')

    def a2c(n):
        if n in unmappable:
            raise KeyError(n)
        return int(n.split('-')[1])
    mapping.antname_to_correlator = a2c
    lap = types.ModuleType('lwa_antpos')
    lap.mapping = mapping
    for k, v in (('mnc', mnc), ('mnc.anthealth', anthealth), ('lwa_antpos', lap), ('lwa_antpos.mapping', mapping)):
        monkeypatch.setitem(sys.modules, k, v)
    spec = importlib.util.spec_from_file_location('get_bad_antennas_mnc_under_test',
                                                  os.path.join(REPO, 'tools', 'get_bad_antennas_mnc.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m._mnc_available
    return m


def test_helper_maps_names_and_refuses_an_unmapped_one(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['get_bad_antennas_mnc.py', '60665.29'])
    _helper(monkeypatch, ['LWA-007A', 'LWA-003B', 'LWA-003A']).main()
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out['bad_correlator_numbers'] == [3, 7] and abs(out['data_timestamp_mjd'] - 60665.19) < 1e-9, out
    m = _helper(monkeypatch, ['LWA-007A', 'LWA-999A'], unmappable=('LWA-999',))
    with pytest.raises(SystemExit) as e:
        m.main()
    cap = capsys.readouterr()
    assert e.value.code == 1 and cap.out.strip() == '' and 'LWA-999A' in cap.err.strip().splitlines()[-1], cap


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
