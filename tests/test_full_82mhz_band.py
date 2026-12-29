#!/usr/bin/env python3
"""The 82 MHz subband keeps its channels at and above 85 MHz (Gregg 2026-12-23, ledger
RULING-20261223-GREGG-DISABLE-85-100MHZ-FLAG-82MHZ-SUBBAND: "That step should be disabled").
1. pipeline_utils.apply_calibration on a set of the 82 MHz subband (48 channels, 82.34-86.84 MHz): no flagdata call, no
   table opened for writing and nothing written to one, and the CASA code it runs applies the two tables (applycal) and
   flags nothing.
2. No code line of exopipe/phase1, exopipe/phase2 or exopipe/common names 85 MHz as a number (in Hz, in MHz or as a CASA
   selection) or gives wsclean a channel range.
3. tools/orca_gh.py, which runs the ORCA code of another account, skips that code's 85-100 MHz flag and no other flag.
Limit: a cut by channel number in a new place, or through a bare 85 (in MHz) outside a CASA selection, is not found by 2.
Data-free (casacore, casatasks and bdsf stubbed where absent)."""
import logging
import os
import re
import runpy
import subprocess
import sys
import types

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def _stub_missing():
    try:
        import casacore.tables  # noqa: F401
    except Exception:
        casacore, tables = types.ModuleType('casacore'), types.ModuleType('casacore.tables')
        tables.table = None
        casacore.tables = tables
        sys.modules['casacore'], sys.modules['casacore.tables'] = casacore, tables
    try:
        import casatasks  # noqa: F401
    except Exception:
        casatasks = types.ModuleType('casatasks')
        casatasks.casalog, casatasks.concat, casatasks.flagdata = None, None, None
        sys.modules['casatasks'] = casatasks
    try:
        import bdsf  # noqa: F401
    except Exception:
        sys.modules['bdsf'] = types.ModuleType('bdsf')


_stub_missing()
from exopipe.phase2 import pipeline_utils as PU          # noqa: E402

CHANNELS_HZ = 82.34e6 + np.arange(48) * (86.84e6 - 82.34e6) / 47


class FakeTable:
    """The tables of one set of the 82 MHz subband; every way to write is recorded in `writes` (the old step was inside a
    try/except, so an error alone would not show)."""
    writes = []

    def __init__(self, *a, **k):
        if k.get('readonly') is False or 'rw' in a:
            self.writes.append(('open for writing', a))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def getcol(self, name):
        return CHANNELS_HZ[None, :]

    def close(self):
        pass

    def __getattr__(self, name):
        if name.startswith(('put', 'add', 'remove', 'flush')):
            self.writes.append(name)
        raise AttributeError(name)


def test_the_calibration_flags_no_channel_of_the_82mhz_subband_by_its_frequency(tmp_path, monkeypatch):
    assert CHANNELS_HZ.max() > 85e6 and (CHANNELS_HZ >= 85e6).sum() == 20
    flags, ran = [], []
    monkeypatch.setattr(FakeTable, 'writes', [])
    monkeypatch.setattr(PU, 'flagdata', lambda **k: flags.append(k))
    monkeypatch.setattr(PU, 'pt', types.SimpleNamespace(table=FakeTable))
    monkeypatch.setattr(PU, 'calculate_spwmap', lambda *a: [0])
    monkeypatch.setattr(PU.unknown_gains, 'flag', lambda *a: {0: []})     # by the table's solutions: tests/test_unknown_gains.py
    monkeypatch.setattr(PU.subprocess, 'run',
                        lambda argv, **k: ran.append(argv) or subprocess.CompletedProcess(argv, 0, '', ''))
    ms = str(tmp_path / '20261223_082000_82MHz.ms')
    assert PU.apply_calibration(ms, 'night.bandpass', 'night.xy', logging.getLogger('t')) is True
    assert flags == []
    assert FakeTable.writes == []
    assert len(ran) == 1
    code = ran[0][-1]
    assert 'applycal(' in code and 'night.bandpass' in code and 'night.xy' in code
    assert 'flag' not in code.replace(ms, '').replace('flagbackup=False', '') and 'spw=' not in code


CUT = re.compile(r"(?<![\w.-])85(\.0*)?\s*(e6|\*\s*1e6|_?000_?000|MHz|~)|~\s*\d+(\.\d+)?\s*MHz['\"]|channel-?_?range", re.I)


@pytest.mark.parametrize('line', ["spw='*:85.0~100.0MHz'", 'spw="*:85~100MHz"', 'if max_freq_hz > 85e6:', 'CUT_HZ = 85.0 * 1e6',
                                  'flag[:, (freq >= 85e6) & (freq <= 100e6)] = True', 'flag[:, 85e6 <= freq] = True',
                                  'TOP = 85_000_000', "spw=f'*:{TOP_MHZ}~100MHz'", "args += ['-channel-range', '0', '28']"])
def test_the_search_below_finds_every_form_of_the_cut(line):
    assert CUT.search(line)


@pytest.mark.parametrize('line', ["'64_85MHz'", "'18_85MHz'", 'Full-band (18-85 MHz) co-add', 'x = 185e6', 'x = 0.85e6', '86.875e6'])
def test_the_search_below_leaves_other_names_and_numbers(line):
    assert not CUT.search(line)


def test_no_phase_1_or_2_code_cuts_the_band_at_85mhz():
    found, read = [], 0
    for part in ('phase1', 'phase2', 'common'):
        for d, _, names in os.walk(os.path.join(REPO, 'exopipe', part)):
            for n in names:
                if n.endswith(('.py', '.sh', '.jl', '.yaml', '.yml', '.json', '.lua')):
                    read += 1
                    with open(os.path.join(d, n), encoding='utf-8', errors='replace') as h:
                        found += [f'{os.path.join(d, n)}:{i}: {x.strip()[:120]}' for i, x in enumerate(h, 1)
                                  if CUT.search(x) and not x.lstrip().startswith(('#', '--'))]
    assert read > 40
    assert found == []


def test_the_orca_launcher_skips_that_flag_and_no_other(monkeypatch):
    """The launcher runs with stand-ins for ORCA's modules and stops at its own 'mode must be' line."""
    calls = []
    names = ('orca', 'orca.resources', 'orca.resources.subband_config', 'orca.tasks', 'orca.tasks.subband_tasks',
             'orca.transform', 'orca.transform.subband_processing')
    mods = {n: types.ModuleType(n) for n in names}
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
        if '.' in n:
            setattr(mods[n.rsplit('.', 1)[0]], n.rsplit('.', 1)[1], m)
    sp = mods['orca.transform.subband_processing']
    sp.concatenate_ms, sp.NVME_BASE_DIR = None, '/fast/pipeline'
    sp.flagdata = lambda **k: calls.append(k) or 'flagged'
    exec("def apply_calibration(ms):\n"
         "    flagdata(vis=ms, mode='manual', spw='*:85.0~100.0MHz', flagbackup=False)\n"
         "    return flagdata(vis=ms, mode='manual', antenna='LWA-005', flagbackup=False)\n", sp.__dict__)
    mods['orca.tasks.subband_tasks'].apply_calibration = sp.apply_calibration      # ORCA's tasks import it by name
    monkeypatch.setattr(sys, 'argv', ['orca_gh.py', 'none'])
    monkeypatch.setattr(sys, 'path', list(sys.path))
    with pytest.raises(SystemExit, match='mode must be'):
        runpy.run_path(os.path.join(REPO, 'tools', 'orca_gh.py'), run_name='__main__')
    assert mods['orca.tasks.subband_tasks'].apply_calibration('x.ms') == 'flagged'
    assert calls == [dict(vis='x.ms', mode='manual', antenna='LWA-005', flagbackup=False)]


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
