#!/usr/bin/env python3
"""The 82 MHz subband keeps its channels at and above 85 MHz (Gregg 2026-12-23, ledger
RULING-20261223-GREGG-DISABLE-85-100MHZ-FLAG-82MHZ-SUBBAND: "That step should be disabled").
1. pipeline_utils.apply_calibration on a set of the 82 MHz subband (48 channels, 82.34-86.84 MHz): no flagdata call, and the
   CASA code it runs applies the two tables (applycal) and flags nothing by frequency.
2. No file of exopipe/phase1, exopipe/phase2 or exopipe/common selects channels for a flag by a frequency range that starts
   at 85 MHz (the CASA selection or the numpy form of the nightly imaging code).
Data-free (casacore, casatasks and bdsf stubbed where absent)."""
import logging
import os
import re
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
    """The SPECTRAL_WINDOW table of one set of the 82 MHz subband."""

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def getcol(self, name):
        return CHANNELS_HZ[None, :]

    def close(self):
        pass


def test_the_calibration_flags_no_channel_of_the_82mhz_subband_by_its_frequency(tmp_path, monkeypatch):
    assert CHANNELS_HZ.max() > 85e6 and (CHANNELS_HZ >= 85e6).sum() == 20
    flags, ran = [], []
    monkeypatch.setattr(PU, 'flagdata', lambda **k: flags.append(k))
    monkeypatch.setattr(PU, 'pt', types.SimpleNamespace(table=FakeTable))
    monkeypatch.setattr(PU, 'calculate_spwmap', lambda *a: [0])
    monkeypatch.setattr(PU.subprocess, 'run',
                        lambda argv, **k: ran.append(argv) or subprocess.CompletedProcess(argv, 0, '', ''))
    ms = str(tmp_path / '20261223_082000_82MHz.ms')
    assert PU.apply_calibration(ms, 'night.bandpass', 'night.xy', logging.getLogger('t')) is True
    assert flags == []
    assert len(ran) == 1
    code = ran[0][-1]
    assert 'applycal(' in code and 'night.bandpass' in code and 'night.xy' in code
    assert 'flagdata' not in code and 'MHz\'' not in code.replace(ms, '')


CUT = re.compile(r"85(\.0+)?~\d+(\.\d+)?\s*MHz|(>=|>|<=|<)\s*85(\.0*)?e6|\b85(\.0*)?e6\s*(>=|>|<=|<)")


@pytest.mark.parametrize('line', ["spw='*:85.0~100.0MHz'", 'spw="*:85~100MHz"', 'if max_freq_hz > 85e6:',
                                  'flag[:, (freq >= 85e6) & (freq <= 100e6)] = True', 'flag[:, 85e6 <= freq] = True'])
def test_the_search_below_finds_every_form_of_the_cut(line):
    assert CUT.search(line)


def test_no_phase_1_or_2_code_cuts_the_band_at_85mhz():
    found, read = [], 0
    for part in ('phase1', 'phase2', 'common'):
        for d, _, names in os.walk(os.path.join(REPO, 'exopipe', part)):
            for n in names:
                if n.endswith(('.py', '.sh', '.jl', '.yaml', '.yml', '.json', '.lua')):
                    read += 1
                    with open(os.path.join(d, n), encoding='utf-8', errors='replace') as h:
                        found += [f'{os.path.join(d, n)}:{i}: {x.strip()[:120]}' for i, x in enumerate(h, 1) if CUT.search(x)]
    assert read > 40
    assert found == []


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
