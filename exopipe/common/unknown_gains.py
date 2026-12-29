"""The channels beyond an antenna's first or last bandpass solution: their data are flagged.

applycal gives a channel with a flagged solution the gain of its neighbors, between two solutions as well as beyond the last one, and
leaves the data unflagged. Beyond the last one that is an extrapolation: nobody knows the gain there. (interp 'linear,linearflag' would
flag every hole.)

The GPU engine is stricter (cal.unknown_gains = flag): it also flags a hole between solutions that all antennas share. This route keeps
those interpolated. It runs archived nights, whose tables have many: at 82 MHz on 2026-12-29 the flagged share of a set would grow from
26 to 55 %, for gains that are off by -3 to +2.4 % in flux. And the installed co-adds were made with them interpolated.
"""
import numpy as np

ROWS = 200000     # of a set, read and written at a time


def mask(freq, table_freq, flagged, antenna, n_ant):
    """(n_ant, channel, feed): whether the frequencies freq (Hz) lie beyond the solutions. flagged: (row, solution channel, feed) of the
    table, antenna: the antenna of each row. An antenna or feed without any solution stays out: applycal flags it whole."""
    freq, table_freq, flagged = np.asarray(freq, float), np.asarray(table_freq, float), np.asarray(flagged, bool)
    half = 0.5 * np.median(np.abs(np.diff(table_freq))) if len(table_freq) > 1 else 0.0
    out = np.zeros((n_ant, len(freq), flagged.shape[2]), bool)
    for row, p in zip(*np.nonzero(~flagged.all(axis=1))):
        good = table_freq[~flagged[row, :, p]]
        out[antenna[row], :, p] = (freq < good.min() - half) | (freq > good.max() + half)
    return out


def flag(ms, bp_table, spwmap):
    """Flags these data in the set ms; returns the channels, by spectral window, beyond the solutions of every antenna. spwmap: the table's
    spectral window for each of the set's (applycal's argument)."""
    from casacore.tables import table
    whole = {}
    with table(ms + '/DATA_DESCRIPTION', ack=False) as t:
        windows = t.getcol('SPECTRAL_WINDOW_ID')
    with table(ms + '/ANTENNA', ack=False) as t:
        n_ant = t.nrows()
    with table(ms, readonly=False, ack=False) as t:
        for ddid, spw in enumerate(windows):
            with table(ms + '/SPECTRAL_WINDOW', ack=False) as s, table(bp_table + '/SPECTRAL_WINDOW', ack=False) as b:
                freq, table_freq = s.getcell('CHAN_FREQ', int(spw)), b.getcell('CHAN_FREQ', int(spwmap[spw]))
            with table(bp_table, ack=False) as b, b.query(f'SPECTRAL_WINDOW_ID == {int(spwmap[spw])}') as q:
                if not q.nrows():
                    raise ValueError(f'{bp_table}: no solutions in spectral window {int(spwmap[spw])}')
                x, antenna = q.getcol('FLAG'), q.getcol('ANTENNA1')
            m = mask(freq, table_freq, x, antenna, n_ant)
            some = m.any(axis=(0, 2)); chans = np.flatnonzero(some)
            whole[int(spw)] = np.flatnonzero(some & m[antenna].transpose(0, 2, 1)[~x.all(axis=1)].all(axis=0)).tolist()
            if not len(chans):
                continue
            with t.query(f'DATA_DESC_ID == {ddid}') as rows:
                for start in range(0, rows.nrows(), ROWS):
                    n = min(ROWS, rows.nrows() - start)
                    a1, a2, f = rows.getcol('ANTENNA1', start, n), rows.getcol('ANTENNA2', start, n), rows.getcol('FLAG', start, n)
                    for k in range(f.shape[2]):     # XX, XY, YX, YY; or XX, YY
                        p, q = divmod(k, 2) if f.shape[2] == 4 else (k, k)
                        f[:, chans, k] |= m[a1][:, chans, p] | m[a2][:, chans, q]
                    rows.putcol('FLAG', f, start, n)
    return whole
