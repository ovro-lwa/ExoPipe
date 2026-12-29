"""The CPU route flags the data of channels beyond an antenna's first or last bandpass solution (common/unknown_gains.py).

Data-free; the tests that make tables need casacore. Run: python tests/test_unknown_gains.py
"""
import itertools
import logging
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.common import unknown_gains as U                                   # noqa: E402

NANT, NCHAN = 10, 16
FREQ = 82.3e6 + 24e3 * np.arange(NCHAN)
EDGES = [0, 1, 13, 14, 15]


def solutions():
    """Flags (antenna, channel, feed). Channels 0, 1 and 13 to 15 have no solution on any antenna, nor have 3 and 7, between others; antenna 4 begins at
    channel 5, its second feed at 4 and with a hole at 9; the first feed of antenna 5 ends at channel 10; antenna 6 has one feed without
    any solution, antenna 8 none at all."""
    f = np.zeros((NANT, NCHAN, 2), bool)
    f[:, [0, 1, 3, 7, 13, 14, 15]] = True
    f[4, :5, 0] = f[4, :4, 1] = f[4, 9, 1] = f[5, 11:, 0] = f[6, :, 0] = f[8] = True
    return f


def unknown():
    w = np.zeros((NANT, NCHAN, 2), bool)
    w[:, EDGES] = True
    w[[6, 8], :, 0] = w[8, :, 1] = False                 # without any solution: applycal flags them whole
    w[4, :5, 0] = w[4, :4, 1] = w[5, 11:, 0] = True      # not the holes between solutions: 3 and 7 of all antennas, 9 of one
    return w


def test_which_channels_have_no_known_gain():
    order = np.random.default_rng(5).permutation(NANT)
    assert np.argwhere(U.mask(FREQ, FREQ, solutions()[order], order, NANT) != unknown()).tolist() == []


def test_channels_wider_than_the_tables():
    x = solutions(); x[:, 2] = True
    got = U.mask(FREQ.reshape(-1, 4).mean(axis=1), FREQ, x, np.arange(NANT), NANT)     # centers between the table's channels 1|2, 5|6, 9|10, 13|14
    assert got[0, :, 0].tolist() == got[4, :, 1].tolist() == [True, False, False, True] and not got[:, 1:3].any()


@pytest.mark.parametrize('value', [False, True])
def test_a_table_without_flags_or_without_solutions(value):
    assert not U.mask(FREQ, FREQ, np.full((NANT, NCHAN, 2), value), np.arange(NANT), NANT).any()


def make(path, columns, **sub):
    """A table with the columns {name: array of one entry per row} and the subtables sub, the same way"""
    tables = pytest.importorskip('casacore.tables')
    d = tables.maketabdesc([tables.makearrcoldesc(k, v.flat[0].item(), ndim=v.ndim - 1) if v.ndim > 1 else tables.makescacoldesc(k, v.flat[0].item())
                            for k, v in columns.items()])
    with tables.table(path, d, nrow=len(next(iter(columns.values()))), ack=False) as t:
        for k, v in columns.items():
            t.putcol(k, v)
    for name, c in sub.items():
        make(f'{path}/{name}', c)
    return path


@pytest.fixture
def night(tmp_path):
    """(a set with two spectral windows, the second one calibrated by the table's third; its bandpass table; the flags of the set)"""
    a1, a2 = np.array(list(itertools.combinations_with_replacement(range(NANT), 2))).T
    n = len(a1); flags = np.random.default_rng(1).random((2 * n, NCHAN, 4)) < 0.1
    ms = make(str(tmp_path / 'x.ms'), dict(ANTENNA1=np.tile(a1, 2), ANTENNA2=np.tile(a2, 2), DATA_DESC_ID=np.repeat([0, 1], n), FLAG=flags),
              DATA_DESCRIPTION=dict(SPECTRAL_WINDOW_ID=np.array([0, 1])), ANTENNA=dict(STATION=np.arange(NANT)),
              SPECTRAL_WINDOW=dict(CHAN_FREQ=np.stack([FREQ, FREQ + 5e6])))
    none = np.zeros_like(solutions())
    bp = make(str(tmp_path / 'n.B'), dict(ANTENNA1=np.tile(np.arange(NANT), 3), SPECTRAL_WINDOW_ID=np.repeat([0, 1, 2], NANT),
                                          FLAG=np.concatenate([none, ~none, solutions()])),
              SPECTRAL_WINDOW=dict(CHAN_FREQ=np.stack([FREQ, FREQ + 1e6, FREQ + 5e6])))
    return ms, bp, flags


def read(ms):
    from casacore.tables import table
    with table(ms, ack=False) as t:
        return t.getcol('FLAG'), t.getcol('ANTENNA1'), t.getcol('ANTENNA2'), t.getcol('DATA_DESC_ID')


@pytest.mark.parametrize('rows', [7, 200000])
def test_flags_exactly_their_visibilities(night, monkeypatch, rows):
    ms, bp, before = night
    monkeypatch.setattr(U, 'ROWS', rows)
    assert U.flag(ms, bp, [0, 2]) == {0: [], 1: EDGES}
    got, a1, a2, ddid = read(ms)
    w, want = unknown(), before.copy()
    for row in np.flatnonzero(ddid == 1):
        for k, (p, q) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            want[row, :, k] |= w[a1[row], :, p] | w[a2[row], :, q]
    assert (got != want).sum() == 0 and (want != before).any()
    assert U.flag(ms, bp, [1, 2])[0] == []                # a window without any solution: applycal has flagged it whole


def test_a_table_without_that_window_is_an_error(night):
    ms, bp, before = night
    from casacore.tables import table
    with table(bp, readonly=False, ack=False) as t:
        t.putcol('SPECTRAL_WINDOW_ID', np.repeat([0, 1, 1], NANT))
    with pytest.raises(ValueError, match='no solutions in spectral window 2'):
        U.flag(ms, bp, [0, 2])


def test_the_calibration_flags_them_after_applycal_and_drops_a_set_where_it_cannot(night, monkeypatch, caplog):
    PU = pytest.importorskip('exopipe.phase2.pipeline_utils')
    ms, bp, before = night
    monkeypatch.setattr(PU, 'calculate_spwmap', lambda *a: [0, 2])
    code = [0]

    def run(argv, **k):
        assert (read(ms)[0] == before).all()              # applycal comes first
        return subprocess.CompletedProcess(argv, code[0], '', '')
    monkeypatch.setattr(PU.subprocess, 'run', run)
    with caplog.at_level(logging.INFO):
        assert PU.apply_calibration(ms, bp, 'x.xy', logging.getLogger('t')) is True
    assert (read(ms)[0] != before).any() and f'window 1: {EDGES}' in caplog.text
    before = read(ms)[0]
    monkeypatch.setattr(U, 'flag', lambda *a: 1 / 0)
    assert PU.apply_calibration(ms, bp, 'x.xy', logging.getLogger('t')) is False
    code[0] = 1
    monkeypatch.setattr(U, 'flag', lambda *a: pytest.fail('applycal failed'))
    assert PU.apply_calibration(ms, bp, 'x.xy', logging.getLogger('t')) is False


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
