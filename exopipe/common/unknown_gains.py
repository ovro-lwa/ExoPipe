"""The channels of a set whose bandpass gain nobody measured: their data are flagged.

applycal gives a channel with a flagged solution the gain of its neighbors, between two solutions as well as beyond the last one, and
leaves the data unflagged. Between two solutions of an antenna that is right. It is not where no antenna has a solution, nor beyond an
antenna's first or last one: nobody knows the gain there. (interp 'linear,linearflag' would flag the data of a single antenna's hole, too.)
The GPU engine has the same rule: cal.unknown_gains = flag.
"""
import numpy as np

ROWS = 200000     # of a set, read and written at a time


def mask(freq, table_freq, flagged, antenna, n_ant):
    """(n_ant, channel, feed): whether the gain at the frequencies freq (Hz) is unknown. flagged: (row, solution channel, feed) of the
    table, antenna: the antenna of each row. An antenna or feed without any solution stays out: applycal flags it whole."""
    freq, table_freq, flagged = np.asarray(freq, float), np.asarray(table_freq, float), np.asarray(flagged, bool)
    half = 0.5 * np.median(np.abs(np.diff(table_freq))) if len(table_freq) > 1 else 0.0
    out, live = np.zeros((n_ant, len(freq), flagged.shape[2]), bool), ~flagged.all(axis=1)
    for row, p in zip(*np.nonzero(live)):
        good = table_freq[~flagged[row, :, p]]
        out[antenna[row], :, p] = (freq < good.min() - half) | (freq > good.max() + half)
    if live.any():     # a quarter of the interpolated gain: for a set's channels that are wider than the table's
        out[:, np.interp(freq, table_freq, flagged.all(axis=(0, 2)).astype(float)) > 0.25] = True
    return out


def flag(ms, bp_table, spwmap):
    """Flags these data in the set ms; returns the channels, by spectral window, that are flagged for every antenna. spwmap: the table's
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
                m = mask(freq, table_freq, q.getcol('FLAG'), q.getcol('ANTENNA1'), n_ant)
            chans = np.flatnonzero(m.any(axis=(0, 2)))
            whole[int(spw)] = np.flatnonzero(m.all(axis=(0, 2))).tolist()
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
