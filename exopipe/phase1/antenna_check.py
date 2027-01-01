#!/usr/bin/env python3
"""The bad antennas of an hour: the antenna-health record, and a check of our own on the hour's visibilities.

Gregg 2026-12-29 ("Yes, build it in."): (1) every hour uses the record plus this check; (2) the record may be up to 14 days old;
without one the hour is refused; (3) a record that lists more than 90 antennas counts only when the check confirms at least half of
them, otherwise the one before it is taken. The store gives the last record before a time.

The check reads six sets: two times of the hour in each of three subbands (more times where fewer subbands have sets). In a set an
antenna is bad when, in either feed, its power (autocorrelation) or the signal it has in common with the other antennas lies outside
0.3 to 3.3 of the array's median. The common signal is the amplitude of its products with them (median over them) without the noise:
of a faint sky the noise is the larger part, and hid receivers that have power but see no sky. It is bad for the hour when it is bad
in at least half of the sets that hold its data, or when none does. Data are missing where they are exactly zero (a recorder's loss, an antenna without a correlator input): a set lacking
more than half of an antenna's data says nothing about it, and one that says nothing about half of the antennas is replaced by
another. Raw sets are averaged over 4 channels first, as archived ones are.

The levels are relative, so an array that sees nothing at all looks healthy. In such a set the typical pair of antennas has no common
signal, only the noise that the bandwidth and the integration time leave: then every antenna is bad in it. An hour in which more than
half of the antennas are bad in at least half of the sets is refused; fewer such sets have no vote. With the front ends off the
recorded data show this at 50 MHz (1.2 times the noise; the faintest sky 1.8, and 1.5 with 100 antennas dead) but not at 82 MHz (2.4
to 5.0), where something else is common to the antennas; no such data exist at other frequencies.

An hour of images has two checks more (Gregg 2027-01-01, "Sure", and "A more aggressive cut than this probably warranted. Less than
2/3?"). (1) A set at its begin and one at its end: an antenna that is bad in either is bad for the hour, because those six sets do not
see a loss in the last quarter. (2) The hour is refused when fewer than MIN_LONG of the array's baselines beyond 500 m have two good
antennas: without the outer antennas the beam is several times larger. MIN_LONG is 2/3 of a normal night, which has 0.68 (0.61 to 0.69
on 2026-12-22 to 12-31); two thirds of all would refuse normal nights. On 2026-12-31, when 73 antennas failed 9 minutes before the end
of an hour, (1) finds them all; it adds none or one antenna to each of four normal hours.

Measured on 31 nights, 2026-10-07 to 11-16, and on the front-ends-off recording of 2026-12-27:
/lustre/gh/main/phase3/refactor_analysis/antenna_fallback_20261229/RESULT.md.

    antenna_check.py 2026-12-29T03:00:00 2026-12-29T04:00:00      prints the record of that time as JSON"""
import argparse
import datetime
import json
import logging
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from exopipe.common.exclusions import RawUnreadable, SubbandRefusal     # noqa: E402

STEP = 'bad antennas'
# The first three of these with sets are read. The first three are the ones the limits were measured on.
SUBBANDS = ('32MHz', '55MHz', '73MHz', '41MHz', '64MHz', '50MHz', '82MHz', '36MHz', '59MHz', '69MHz', '78MHz', '46MHz', '27MHz',
            '23MHz', '18MHz')
SETS, MIN_SETS = 6, 4            # sets wanted, and how many are enough
LEVEL = (0.3, 3.3)               # of the array's median
MAX_LOST = 0.5                   # share of an antenna's data missing, above which a set says nothing about it
NO_SIGNAL = 1.5                  # the median pair's correlation, in units of pure noise, below which the array sees nothing
CHANNELS = 48                    # per subband, as archived; raw sets have 4 times as many
MAX_RECORD_AGE_D = 14.0
LONG_LIST, CONFIRMED = 90, 0.5   # a longer record needs this share of its antennas confirmed
LONG_M, MIN_LONG = 500.0, 0.45   # the share of all baselines longer than this that an hour needs


def read_levels(path, scratch=None):
    """{'power', 'cross', 'lost'}, arrays (antenna, feed), 'pair', the correlation coefficient of the typical antenna with its typical
    partner in units of pure noise, and 'place', the antennas' positions in m, of one set (X.ms or X.ms.tar)."""
    from casacore.tables import table
    from exopipe._safe_copy import checked_untar
    tmp = tempfile.mkdtemp(prefix='antenna_check_', dir=scratch)
    try:
        if path.endswith('.tar'):
            checked_untar(path, os.path.join(tmp, os.path.basename(path)[:-4]))
            path = os.path.join(tmp, os.path.basename(path)[:-4])
        with table(path, ack=False) as t:
            a1, a2, data = t.getcol('ANTENNA1'), t.getcol('ANTENNA2'), t.getcol('DATA')[:, :, [0, -1]]
            seconds = float(np.median(t.getcol('EXPOSURE')))
        with table(os.path.join(path, 'SPECTRAL_WINDOW'), ack=False) as s:
            hertz = float(np.sum(np.abs(s.getcell('CHAN_WIDTH', 0)))) / CHANNELS
        with table(os.path.join(path, 'ANTENNA'), ack=False) as s:
            place = s.getcol('POSITION')
    finally:
        shutil.rmtree(tmp)
    return dict(levels(a1, a2, data, hertz * seconds), place=place)


def levels(a1, a2, data, samples):
    """read_levels of the visibilities data (row, channel, feed XX and YY); samples: bandwidth x time of one of CHANNELS channels."""
    if data.shape[1] % CHANNELS:
        raise ValueError(f'{data.shape[1]} channels, not a multiple of {CHANNELS}')
    n = int(max(a1.max(), a2.max())) + 1
    lost = (data == 0) | ~np.isfinite(data)
    size = np.abs(np.where(lost, 0, data).reshape(len(data), CHANNELS, -1, 2).mean(axis=2))         # (row, channel, feed)
    there, seen = 1 - lost.mean(axis=1), size > 0                                                  # there: (row, feed)
    own = a1 == a2
    auto, share = np.full((n, CHANNELS, 2), np.nan), np.ones((n, 2))
    auto[a1[own]], share[a1[own]] = np.where(seen[own], size[own], np.nan), 1 - there[own]
    i, j, size, there = a1[~own], a2[~own], np.where(seen[~own], size[~own], np.nan), there[~own]

    def of_antenna(v):
        """the pairs' values (pair, feed) as (antenna, other antenna, feed)"""
        full = np.full((n, n, 2), np.nan)
        full[i, j] = full[j, i] = v
        return full
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                                            # antennas and pairs without data
        noise2 = auto[i] * auto[j] / samples                                                       # mean square of a product of two pure noises
        common2 = np.nanmean(size ** 2 - noise2, axis=1)
        ratio = np.nanmedian(size / np.sqrt(noise2 * np.log(2)), axis=1)                           # log 2: the median of |noise|^2
        cross = np.sqrt(np.maximum(np.nanmedian(of_antenna(common2), axis=1), 0))
        typical = np.nanmedian(np.nanmedian(of_antenna(ratio), axis=1))                            # over its own pairs, then antennas
        power = np.nanmedian(auto, axis=1)
    share = np.maximum(share, 1 - np.nansum(of_antenna(there), axis=1) / (n - 1))
    return {'power': np.nan_to_num(power), 'cross': np.nan_to_num(cross), 'lost': share, 'pair': float(np.nan_to_num(typical))}


def bad_in_set(lev):
    """Per antenna: 1 bad, 0 good, NaN when the set lacks its data. All that have data are bad when the array sees nothing."""
    data = (lev['lost'] <= MAX_LOST).all(axis=1)
    bad = np.full(data.shape, lev['pair'] < NO_SIGNAL)
    for v in (lev['power'], lev['cross']):
        middle = np.median(v[data]) if data.any() else 0
        bad |= ((v < LEVEL[0] * middle) | (v > LEVEL[1] * middle)).any(axis=1)
    return np.where(data, bad, np.nan)


def choose_sets(files):
    """The sets to read of those given ({subband: sorted paths}): SETS of the first three subbands of SUBBANDS that have any (more
    when these hold too few), at times spread evenly; after them as many spare ones, at the times between."""
    have = [sb for sb in SUBBANDS if files.get(sb)]
    n = 3
    while n < len(have) and sum(len(files[sb]) for sb in have[:n]) < SETS:
        n += 1
    have = have[:n]
    first, spare = [], []
    for k, sb in enumerate(have):
        m = SETS // len(have) + (k < SETS % len(have))
        first += [files[sb][(2 * q + 1) * len(files[sb]) // (2 * m)] for q in range(m)]
        spare += [files[sb][q * len(files[sb]) // m] for q in range(m)]
    return list(dict.fromkeys(first + spare))


def check_sets(paths, logger, scratch=None):
    """The check's record of the first SETS of these sets that can be used. Refuses when there are fewer than MIN_SETS, or when more
    than half of the antennas are bad in at least half of them. Raises RawUnreadable when there are too few because the file system gave
    an error."""
    rows, bad, unread = [], [], None
    for path in paths:
        if len(bad) == SETS:
            break
        try:
            lev = read_levels(path, scratch)
            b = bad_in_set(lev)
            if np.isnan(b).mean() >= 0.5:
                raise ValueError(f'no data of {int(np.isnan(b).sum())} of {len(b)} antennas')
            if bad and len(b) != len(bad[0]):
                raise ValueError(f'{len(b)} antennas, the sets before it have {len(bad[0])}')
            bad.append(b)
            rows.append({'set': os.path.basename(path), 'bad': int(np.nansum(b)), 'without_data': int(np.isnan(b).sum()),
                         'pair_over_noise': round(lev['pair'], 2)})
        except Exception as e:       # one unusable set is no reason to refuse an hour: MIN_SETS decides
            logger.warning(f'antenna check: {path} is not used: {type(e).__name__}: {e}')
            rows.append({'set': os.path.basename(path), 'error': f'{type(e).__name__}: {e}'})
            unread = e if RawUnreadable.means(e) else unread
    if len(bad) < MIN_SETS and unread:
        raise RawUnreadable(f'the raw data cannot be read: {unread}') from unread
    if len(bad) < MIN_SETS:
        raise SubbandRefusal(f'the antennas cannot be checked: {len(bad)} sets of the hour can be used, {MIN_SETS} are needed: {rows}', step=STEP)
    votes = np.array([b for b in bad if np.nanmean(b) <= 0.5])
    blind = len(bad) - len(votes)
    if 2 * blind >= len(bad):
        raise SubbandRefusal(f'more than half of the antennas are bad in {blind} of {len(bad)} sets, or the array sees nothing in them: {rows}',
                             step=STEP)
    held = (~np.isnan(votes)).sum(axis=0)
    out = 2 * np.nansum(votes, axis=0) >= held       # also where no set holds its data
    return {'bad_correlator_numbers': [int(a) for a in np.flatnonzero(out)], 'sets': rows}


def check_ends(files, logger, scratch=None):
    """(record, positions): the antennas bad in the set at the hour's begin or in the one at its end, which has no vote when more than
    half are. Each is the first that can be used of the outermost three sets of three subbands; without one the hour is refused."""
    have, bad, rows = [files[sb] for sb in SUBBANDS if files.get(sb)][:3], set(), []
    for end in (False, True):
        unread, why = None, []
        for path in sorted((p for f in have for p in (f[-3:] if end else f[:3])), key=lambda p: os.path.basename(p)[:15], reverse=end):
            try:
                lev = read_levels(path, scratch)
                b = bad_in_set(lev)
                if np.isnan(b).mean() >= 0.5:
                    raise ValueError(f'no data of {int(np.isnan(b).sum())} of {len(b)} antennas')
                break
            except Exception as e:
                logger.warning(f'antenna check: {path} is not used: {type(e).__name__}: {e}')
                why.append(f'{os.path.basename(path)}: {type(e).__name__}: {e}')
                unread = e if RawUnreadable.means(e) else unread
        else:
            if unread:
                raise RawUnreadable(f'the raw data cannot be read: {unread}') from unread
            raise SubbandRefusal(f"the antennas cannot be checked at the hour's {'end' if end else 'begin'}: {why}", step=STEP)
        blind = bool(np.nanmean(b) > 0.5)
        rows.append({'set': os.path.basename(path), 'bad': int(np.nansum(b)), 'vote': not blind})
        bad |= set() if blind else {int(a) for a in np.flatnonzero(b == 1)}
    return {'bad_correlator_numbers': sorted(bad), 'sets': rows}, lev['place']


def long_baselines(place, bad):
    """The share of the baselines longer than LONG_M whose two antennas are good."""
    good = np.ones(len(place), bool)
    good[list(bad)] = False
    i, j = np.triu_indices(len(place), 1)
    return float((good[i] & good[j])[np.linalg.norm(place[i] - place[j], axis=1) > LONG_M].mean())


def usable_record(mjd, name, confirmed, logger):
    """The last antenna-health record before mjd that can be used, and those passed over for it. confirmed: the check's bad antennas."""
    from exopipe.phase2.pipeline_utils import lookup_bad_antennas
    passed, when = [], mjd
    while True:
        rec = lookup_bad_antennas(when, name, logger)
        found, listed = rec['matched_health_mjd'], rec['bad_correlator_numbers']
        if found > when or mjd - found > MAX_RECORD_AGE_D:       # the store gives its latest record when it has none before the time
            raise SubbandRefusal(f'no usable antenna-health record in the {MAX_RECORD_AGE_D:.0f} days before the hour (MJD {mjd:.3f}); '
                                 f'nearest: MJD {found:.3f}; passed over: {passed}', step=STEP)
        both = len(set(listed) & set(confirmed))
        if len(listed) <= LONG_LIST or both >= CONFIRMED * len(listed):
            return dict(rec, requested_mjd=mjd, gap_days=found - mjd), passed
        passed.append({'matched_health_mjd': found, 'listed': len(listed), 'confirmed': both})
        logger.warning(f'{name}: the antenna-health record of MJD {found:.3f} lists {len(listed)} antennas, the check confirms {both}: not used')
        when = found - 1e-3


def bad_antennas(mjd, name, files, logger, scratch=None):
    """The bad antennas at a time (MJD, UTC) by the last usable record before it and by the check of the sets near it, given as
    {subband: sorted paths}; with where each comes from. An hour of images and a calibration run take their list from here."""
    check = check_sets(choose_sets(files), logger, scratch)
    rec, passed = usable_record(mjd, name, check['bad_correlator_numbers'], logger)
    listed, own = rec['bad_correlator_numbers'], check['bad_correlator_numbers']
    logger.info(f"{name}: {len(listed)} bad antennas in the record of {-rec['gap_days']:.2f} days before, {len(own)} by our own check, "
                f'{len(set(own) - set(listed))} of them not in the record')
    return dict(rec, bad_correlator_numbers=sorted(set(listed) | set(own)), in_record=listed, own_check=check, records_passed_over=passed)


def hour_antennas(start, end, name, logger, input_dir=None, scratch=None, turned=()):
    """bad_antennas of the time from start to end (UTC datetimes), at its middle, with those bad at its begin or its end. Refuses an
    hour that lacks too many of the long baselines; those of the turned antennas, which the caller leaves out too, count as missing."""
    from exopipe.phase2.pipeline_utils import find_archive_files_for_subband
    files = {}
    for sb in SUBBANDS:
        files[sb] = find_archive_files_for_subband(start, end, sb, logger, input_dir=input_dir)
        if sum(map(bool, files.values())) >= 3 and len(choose_sets(files)) == 2 * SETS:      # enough, spare ones included
            break
    middle = start + (end - start) / 2
    rec = bad_antennas((middle - datetime.datetime(1858, 11, 17)).total_seconds() / 86400.0, name, files, logger, scratch)
    ends, place = check_ends(files, logger, scratch)
    bad = sorted({*rec['bad_correlator_numbers'], *ends['bad_correlator_numbers']})
    share = long_baselines(place, {*bad, *turned})
    logger.info(f"{name}: {len(bad) - len(rec['bad_correlator_numbers'])} more bad antennas by the sets at its begin and end; "
                f'{share:.2f} of the baselines beyond {LONG_M:.0f} m are good')
    if not share >= MIN_LONG:
        raise SubbandRefusal(f'{share:.2f} of the baselines beyond {LONG_M:.0f} m have two good antennas, {MIN_LONG} are needed '
                             f'({len({*bad, *turned})} antennas are bad or turned)', step=STEP)
    return dict(rec, bad_correlator_numbers=bad, ends_check=ends, long_baselines=round(share, 3))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('start', type=datetime.datetime.fromisoformat, help='UTC')
    p.add_argument('end', type=datetime.datetime.fromisoformat, help='UTC')
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    print(json.dumps(hour_antennas(a.start, a.end, f'{a.start:%Y-%m-%dT%H:%M}', logging.getLogger('antenna_check')), indent=1))


if __name__ == '__main__':
    main()
