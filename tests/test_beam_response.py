"""The antenna-response step (exopipe/phase1/beam_response.py, design PEEL_QA_IN_V2_DESIGN_20261217.md section 4), data-free.

Synthetic peel solutions at the 352 real antenna positions, on the real snapshot spacing, with everything the real gains hold:
a known response per antenna, feed and direction (RESPONSE_SD, smooth in azimuth and elevation); a gain error per antenna and
feed that is the same toward every source and belongs to the bandpass table (GAIN_SD); one random factor per snapshot common to
all antennas (FLICKER_SD); a random unitary matrix per snapshot and channel common to all antennas; a noise per antenna that is
correlated in time (the pilot found a lag-1 correlation of 0.55 to 0.8) and the same in all channels; independent noise per
channel; and a real hour's 45 flagged antennas (the identity matrix).  The truth is computed from the noise-free response.

The share of antennas whose error covers the truth is measured, for the errors inside a night and between nights, and printed.

Run: python tests/test_beam_response.py [name ...]   (TMPDIR on /fast for scratch)
"""
import contextlib
import csv
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from exopipe.common import config as cfg, exclusions      # noqa: E402
from exopipe.phase1 import beam_response as br            # noqa: E402
from exopipe.phase1 import diffractive_scale as ds        # noqa: E402

POSITIONS_CSV = os.path.join(ROOT, 'tests', 'fixtures', 'ovro_lwa_352_antenna_positions_itrf.csv')
SPACING_S, N_SNAP, A = 10.031, 358, 352
RESPONSE_SD, GAIN_SD, FLICKER_SD, CHANNEL_NOISE = 0.05, 0.05, 0.10, 0.02
# flagged in the real sky solutions of 50 MHz, LST 03h, 2024-12-22 (as in test_diffractive_scale.py)
FLAGGED = [0, 10, 17, 29, 37, 38, 41, 42, 44, 52, 56, 66, 69, 76, 92, 98, 109, 126, 143, 152, 166, 169, 182, 191, 197, 198, 208, 220,
           224, 236, 243, 244, 246, 248, 280, 287, 289, 296, 297, 300, 301, 304, 309, 334, 338]
PEEL = {'maxiter': 5, 'tolerance': 1e-4, 'peeliter': 3}
SHARE = 0.6827                                            # what a one-sigma error should cover

_SCRATCH = tempfile.mkdtemp(prefix='test_beam_response_')
REPORT = []
ENU, _ = ds.antenna_enu(ds.positions_from_file(POSITIONS_CSV), np.arange(A), POSITIONS_CSV)
CORE = np.hypot(*(ENU[:, :2] - np.median(ENU[:, :2], axis=0)).T) < 150.0
UP = ~np.isin(np.arange(A), FLAGGED)


# =================================================================================================================================
# synthetic data
# =================================================================================================================================
def times(lst, date, n=N_SNAP):
    return min(exclusions.lst_hour_starts(lst, date)) + 0.3 + ds.MJD_UNIX_OFFSET_S + SPACING_S * np.arange(n)


def response(source, t):
    """The known ln response (feed, antenna, snapshot): per antenna and feed a gradient over the sky and a term in elevation, the
    same function for every source, so that only the direction matters."""
    az, el = (np.radians(x) for x in br.azimuth_elevation(source, t))
    k = RESPONSE_SD * np.random.default_rng(77).standard_normal((3, 2, A, 1))
    return k[0] * np.cos(el) * np.sin(az) + k[1] * np.cos(el) * np.cos(az) + k[2] * np.sin(el) ** 2


def time_noise(rng, shape, sd, memory):
    """Noise of unit variance times sd along the last axis: 'white', or sums of processes with a memory of 10 and 33 snapshots."""
    from scipy.signal import lfilter
    parts = {'white': [(0.0, 1.0)], 'mixed': [(0.0, 0.5), (0.9, 0.5)], 'long': [(0.0, 0.3), (0.9, 0.3), (0.97, 0.4)]}[memory]
    out = 0.0
    for phi, var in parts:
        e = rng.standard_normal(shape[:-1] + (shape[-1] + 300,))
        out = out + np.sqrt(var * (1 - phi ** 2)) * lfilter([1.0], [1.0, -phi], e, axis=-1)[..., 300:]
    return sd * out


def make(lst='03h', date='2024-12-22', sources=('Cas A', 'Tau A'), seed=0, table=1, memory='mixed', noise=0.01, night_sd=0.0, band='55MHz',
         C=8, meta=None, common=True):
    """One band-hour as diffractive_scale.read_peel_file gives it, and the noise-free ln amplitudes {source: (feed, antenna,
    snapshot)}.  table: the bandpass table, with a gain error per antenna of its own.  night_sd: a further change per antenna,
    feed and source that lasts the whole night (what only the scatter between nights can show)."""
    t = times(lst, date)
    T, S = len(t), len(sources)
    rng = np.random.default_rng([seed, int(lst[:2]), int(date[-2:])])
    per_night = np.random.default_rng([seed, int(date[-2:]), 5])
    gain = GAIN_SD * np.random.default_rng([table, 11]).standard_normal((2, A, 1))
    gains, truth = np.empty((S, 4, A, C, T), np.complex64), {}
    cross = 0.1 * np.exp(1j * np.random.default_rng(3).uniform(-3, 3, (2, A, 1, 1)))
    for s, name in enumerate(sources):
        truth[name] = response(name, t) + gain
        ln = truth[name] + time_noise(rng, (2, A, T), noise, memory) + night_sd * per_night.standard_normal((2, A, 1))
        if common:
            ln = ln + FLICKER_SD * rng.standard_normal(T) + 0.7 * s
        amp = np.exp(ln)[:, :, None, :] / np.sqrt(1 + 0.1 ** 2)
        g = np.stack([amp[0] + 0j, amp[0] * cross[0], amp[1] * cross[1], amp[1] + 0j])
        g = np.broadcast_to(g, (4, A, C, T)).copy()
        g += CHANNEL_NOISE / np.sqrt(2) * np.abs(g).max(axis=0) * (rng.standard_normal(g.shape) + 1j * rng.standard_normal(g.shape))
        gains[s] = rotate(g, rng) if common else g
    gains[:, :, FLAGGED] = np.array([1, 0, 0, 1])[:, None, None, None]
    m = {'band': band, 'date': date, 'run_label': 'synthetic', 'sky_model': '/synthetic/sources.json', 'rfi_model': None,
         'bp_table': f'/synthetic/cal{table}.B.flagged', 'xy_table': None, 'peel': PEEL, 'schema_version': 2, 'stage': 'sky',
         'routine': 'zest', 'gain_axes': ds.GAIN_AXES, 'gains_dtype': 'complex64', 'convergence_flags_available': True, 'n_ms': T}
    m.update(meta or {})
    yes = np.ones((S, T), bool)
    f0 = np.mean([cfg.SUBBAND_FREQ_HZ[band][k] for k in ('lo', 'hi')])
    path = f'/synthetic/{lst}/{date}/{band}_{date}_{lst}_sky.npz'
    pf = dict(path=path, sha256='0' * 64, size_bytes=0, band=band, date=date, lst=lst, meta=m, gains=gains,
              elevation_deg=np.array([br.azimuth_elevation(n, t)[1] for n in sources]), solved=yes, accepted=yes.copy(),
              converged=yes.copy(), niters=np.full((S, T), 3), source_indices=np.arange(S), source_names=list(sources),
              antenna_indices=np.arange(A), frequencies_hz=f0 + 95.7e3 * (np.arange(C) - (C - 1) / 2), times_mjd_seconds=t)
    return pf, truth


def rotate(g, rng):
    """The same random unitary matrix per channel and snapshot applied to every antenna's matrix, from the source's side."""
    u = rng.uniform(0, 2 * np.pi, (3,) + g.shape[2:])
    c, s = np.cos(u[0]), np.sin(u[0])
    p, q = np.exp(1j * u[1]), np.exp(1j * u[2])
    a, b = c * p, s * q                                    # U = [[a, b], [-conj(b), conj(a)]]
    return np.stack([g[0] * a - g[1] * np.conj(b), g[0] * b + g[1] * np.conj(a),
                     g[2] * a - g[3] * np.conj(b), g[2] * b + g[3] * np.conj(a)])


def relative(ln):
    """Noise-free ln response relative to the median of the core antennas in use, per snapshot."""
    return ln - np.median(ln[:, CORE & UP], axis=1)[:, None]


def write_reduced(folder, **kw):
    """Make, reduce and write one band-hour; returns (path, truth)."""
    pf, truth = make(**kw)
    dst, raw, _ = br.reduce_opened(pf, folder, POSITIONS_CSV)
    ds.place_together({dst: raw})
    return dst, truth


def write_peel_file(folder, pf, **replace):
    S, T = len(pf['source_names']), len(pf['times_mjd_seconds'])
    a = {k: pf[k] for k in ('gains', 'elevation_deg', 'solved', 'accepted', 'converged', 'niters', 'source_indices', 'antenna_indices',
                            'frequencies_hz', 'times_mjd_seconds')}
    a.update(source_names=np.array(pf['source_names']), jones_order=np.array(ds.JONES_ORDER), backstop_reverted=np.zeros((S, T), bool),
             ms_names=np.array([f'{i:03d}' for i in range(T)]), metadata_json=np.array(json.dumps(pf['meta'])))
    a.update(replace)
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, f'{pf["band"]}_{pf["date"]}_{pf["lst"]}_sky.npz')
    with open(p, 'wb') as f:
        np.savez(f, **a)
    return p


def decisions(folder, *rows):
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, 'data_decisions.csv')
    with open(p, 'w') as f:
        f.write('\n'.join(('lst,subband,date,verdict,reason',) + rows) + '\n')
    return p


def combined(paths, folder, dd):
    files, summary = br.combine(paths, folder, dd)
    raw = {re.split('[-_]', os.path.basename(k))[0]: v for k, v in files.items()}
    assert [os.path.basename(k).split('-')[0] for k in files][-1] == 'antrespCombined', 'the npz is not the last to be renamed'
    z = np.load(io.BytesIO(raw['antrespCombined']))
    z = {k: z[k] for k in z.files}
    lines = [x for x in raw['antrespSummary'].decode().splitlines() if not x.startswith('#')]
    return z, json.loads(str(z['provenance_json'])), list(csv.DictReader(lines)), raw, summary


def rows_of(z, kind, **match):
    keep = np.ones(len(z[f'{kind}__band']), bool)
    for k, v in match.items():
        keep &= z[f'{kind}__{k}'] == v
    return np.flatnonzero(keep)


def refused(call, expect):
    try:
        call()
    except ds.DiffScaleRefusal as e:
        assert expect in str(e), f'expected {expect!r} in {e}'
        return str(e)
    raise AssertionError(f'not refused: {expect}')


# =================================================================================================================================
# the measurement of a band-hour
# =================================================================================================================================
def test_the_hour_and_bin_values_are_recovered_and_their_errors_cover_the_truth():
    """The error with the correlation in time covers its share of the antennas while the noise is short against the hour, and falls
    below it for noise that lasts a good part of the hour; the formal error covers far fewer in every case.  The core median has an
    uncertainty of its own, common to all antennas, which no antenna's error holds: it is measured apart."""
    floors = {'white': 0.63, 'mixed': 0.60, 'long': 0.55}
    for memory in ('white', 'mixed', 'long'):
        z, zf, zb, scatter, common = [], [], [], [], []
        for seed in range(3):
            pf, truth = make(memory=memory, seed=seed)
            out, reasons, _ = br.measure(pf, ENU)
            assert not reasons, reasons
            ib = br.lst_bins(pf['times_mjd_seconds'], pf['lst'], pf['date'], 'x')[0]
            for s, name in enumerate(pf['source_names']):
                rho = relative(truth[name])
                d = out['hour_response'][s] - np.median(rho, axis=-1)
                common.append(np.median(d[:, UP], axis=1))
                d = d - common[-1][:, None]
                z.append((d / out['hour_error'][s])[:, UP])
                zf.append((d / out['hour_error_formal'][s])[:, UP])
                bins = np.stack([np.median(rho[..., ib == b], axis=-1) for b in range(10)], axis=-1)
                zb.append(((out['response'][s, :, 0] - bins) / out['response_error'][s])[:, UP])
                for p in range(1, 5):                      # each block of channels holds the same response
                    assert np.nanstd((out['response'][s, :, p] - bins)[:, UP]) < 0.02
                scatter.append(np.median(out['hour_scatter'][s][:, UP]))
        share, formal, in_bins = (np.mean(np.abs(np.concatenate([x.ravel() for x in v])) < 1) for v in (z, zf, zb))
        REPORT.append(f'noise {memory:5s}: share of antennas within 1 sigma: hour error {share:.3f}, formal error of the hour {formal:.3f}, '
                      f'6-minute bins {in_bins:.3f} (expected {SHARE:.3f}); scatter per snapshot {100 * np.mean(scatter):.2f} %; offset common '
                      f'to all antennas {100 * np.std(common):.3f} % rms')
        assert floors[memory] < share < 0.73, (memory, share)
        assert 0.60 < in_bins < 0.74, (memory, in_bins)
        assert formal < 0.45 and np.abs(common).max() < 0.0025, (memory, formal, common)
        assert 0.0105 < np.mean(scatter) < 0.0135, scatter        # 1 % in all channels and the 0.9 % of a median of 8 channels


def test_a_common_factor_and_a_common_unitary_matrix_change_nothing():
    pf, _ = make(common=False)
    ref = br.measure(pf, ENU)[0]
    before = pf['gains'].copy()
    rng = np.random.default_rng(8)
    g = rotate(pf['gains'][0], rng) * np.exp(rng.standard_normal(N_SNAP))
    g[:, FLAGGED] = before[0][:, FLAGGED]
    out = br.measure(dict(pf, gains=np.stack([g.astype(np.complex64), pf['gains'][1]])), ENU)[0]
    for k in ('response', 'hour_response'):
        assert np.array_equal(np.isfinite(out[k]), np.isfinite(ref[k]))
        assert np.nanmax(np.abs(out[k] - ref[k])) < 1e-5, k
    assert np.array_equal(pf['gains'], before), 'measure changed the opened peel file, which the pipeline uses twice'
    # the core median itself is kept: it follows the factor
    change = np.log(out['core_median_amplitude'][0] / ref['core_median_amplitude'][0])
    assert np.nanstd(change) > 0.05 and np.isfinite(change).all()
    # each block of channels has a core median of its own, so a factor common to all antennas in one block changes nothing either
    g = pf['gains'].copy()
    g[0][:, UP, 2:4] *= 1.5
    out = br.measure(dict(pf, gains=g), ENU)[0]
    assert np.nanmax(np.abs(out['response'][0, :, 1:] - ref['response'][0, :, 1:])) < 1e-5
    change = out['core_median_amplitude'][0, :, 1:] / ref['core_median_amplitude'][0, :, 1:]
    assert np.allclose(change, np.array([1, 1.5, 1, 1])[None, :, None], rtol=1e-5)


def test_missing_antennas_channels_and_snapshots():
    pf, _ = make(memory='white')
    g, near = pf['gains'], np.flatnonzero(CORE & UP)
    identity = np.array([1, 0, 0, 1])[:, None, None]
    few_snapshots, half, few_channels, one_block, one_bin = near[:5]
    g[0][:, few_snapshots, :, :60] = identity                       # a solution in 83 % of the snapshots
    g[0][:, half, :4] = identity                                    # 4 of 8 channels: enough for the subband
    g[0][:, few_channels, :5] = identity                            # 3 of 8 channels: not
    g[0][:, one_block, :2] = identity                               # its first block of channels has none
    g[0][:, one_bin, :, 296:316] = identity                         # 20 of the about 36 snapshots of the ninth bin
    pf['solved'][0, 100:120], pf['accepted'][0, 120:140] = False, False
    pf['converged'][0, :72] = False
    g[0][..., 100:120] = np.nan
    out, reasons, _ = br.measure(pf, ENU)
    r, n = out['response'][0], out['n_snapshots'][0]
    assert not reasons
    assert np.isnan(r[:, :, FLAGGED]).all() and np.isnan(out['hour_response'][0][:, FLAGGED]).all()
    for a in (few_snapshots, few_channels):
        assert np.isnan(out['hour_response'][0][:, a]).all() and np.isnan(out['hour_error'][0][:, a]).all(), a
        assert np.isnan(r[:, 0, a]).all() and not out['core_used'][0][:, a].any(), a
    assert np.isfinite(out['hour_response'][0][:, [half, one_block]]).all()
    assert np.isnan(r[:, 1, one_block]).all() and np.isfinite(r[:, [0, 2, 3, 4], one_block][..., 6:]).all()
    assert np.isfinite(out['hour_response'][0][:, one_bin]).all() and (n[:, 0, one_bin, 8] < 18).all()
    assert np.isnan(r[:, 0, one_bin, 8]).all() and np.isfinite(r[:, 0, one_bin, [7, 9]]).all()
    assert np.array_equal(out['core_used'][0, 0], CORE & UP & ~np.isin(np.arange(A), [few_snapshots, few_channels]))
    ib = br.lst_bins(pf['times_mjd_seconds'], pf['lst'], pf['date'], 'x')[0]
    use = pf['solved'][0] & pf['accepted'][0]
    ref = near[10]
    for b in range(10):
        i = ib == b
        assert out['n_used'][0, b] == use[i].sum() and out['solved_fraction'][0, b] == np.float32(pf['solved'][0, i].mean())
        assert out['accepted_fraction'][0, b] == np.float32(pf['accepted'][0, i].mean())
        assert out['converged_fraction'][0, b] == np.float32(pf['converged'][0, i].mean())
        enough = use[i].sum() >= 18
        assert np.isfinite(r[0, 0, ref, b]) == enough and (n[0, 0, ref, b] == (use[i].sum() if enough else 0)), b
    assert min(out['n_used'][0]) < 18, 'the case holds no bin with too few snapshots'
    el = br.azimuth_elevation('Cas A', pf['times_mjd_seconds'])[1]
    assert abs(np.median(el[use]) - np.median(el)) > 0.02 and abs(out['hour_elevation_deg'][0] - np.median(el[use])) < 1e-4
    assert out['hour_n_snapshots'][0, 0, ref] == use.sum() and out['hour_n_snapshots'][0, 0, FLAGGED].max() == 0
    # too few snapshots, a source without coordinates, too few core antennas: no values, and the reason given
    pf, _ = make(memory='white', sources=('Cas A', 'Tau A', 'Per B'))
    pf['solved'][0, 59:] = False
    pf['source_names'][1] = 'Unknown'
    pf['gains'][2][:, np.flatnonzero(CORE & UP)[29:]] = np.array([1, 0, 0, 1])[:, None, None, None]
    out, reasons, _ = br.measure(pf, ENU)
    assert '59 snapshots' in reasons['Cas A'] and 'coordinates' in reasons['Unknown'] and '29 core' in reasons['Per B'], reasons
    assert np.isnan(out['hour_response']).all() and np.isnan(out['response']).all()
    pf, _ = make(memory='white', lst='05h', sources=('Vir A',))      # rises from 0 to 1 deg here: never above 10 deg
    assert '0 snapshots' in br.measure(pf, ENU)[1]['Vir A']


def test_directions_and_lst_bins():
    from exopipe.common.pipeline_config import OVRO_LOC
    lat = OVRO_LOC.lat.rad
    from astropy.coordinates import SkyCoord
    catalog = {'Cyg A': '19h59m28.36s +40d44m02.1s', 'Cas A': '23h23m24s +58d48m54s', 'Tau A': '05h34m31.94s +22d00m52.2s',
               'Vir A': '12h30m49.42s +12d23m28.0s', 'Her A': '16h51m08.15s +04d59m33.3s', 'Hya A': '09h18m05.65s -12d05m44.0s',
               'Per B': '04h37m04.38s +29d40m13.8s'}
    assert set(catalog) == set(br.SOURCES)
    for name, where in catalog.items():                                    # Cas A: its model's flux center is 1.5 arcmin off
        off = SkyCoord(where).separation(SkyCoord(*br.SOURCES[name], unit='deg')).deg
        assert off < 0.03, (name, off)
    for name, (_, dec) in br.SOURCES.items():
        t = times('03h', '2024-12-22') + np.arange(N_SNAP) * 230.0         # nearly a day
        az, el = br.azimuth_elevation(name, t)
        # the spherical triangle, with the J2000 declination (precession to 2024 moves it by less than 0.15 deg)
        want = (np.sin(np.radians(dec)) - np.sin(np.radians(el)) * np.sin(lat)) / (np.cos(np.radians(el)) * np.cos(lat))
        ok = np.abs(el) < 80
        assert np.abs(np.cos(np.radians(az)) - want)[ok].max() < 0.015, name
        rising = np.gradient(el) > 0
        clear = np.abs(np.gradient(el)) > 0.01
        assert np.array_equal(rising[clear], (az < 180)[clear]), name
    a, _ = make(date='2024-12-22', memory='white')
    b, _ = make(date='2026-12-13', memory='white')
    b['times_mjd_seconds'] = b['times_mjd_seconds'] + 4.9                  # snapshots at other times of the hour
    b['elevation_deg'] = np.array([br.azimuth_elevation(n, b['times_mjd_seconds'])[1] for n in b['source_names']])
    x, y = br.measure(a, ENU)[0], br.measure(b, ENU)[0]
    for k in ('azimuth_deg', 'elevation_deg'):                             # one bin, one position, on nights two years apart
        assert np.abs(x[k] - y[k]).max() < 0.05, (k, np.abs(x[k] - y[k]).max())
    ib, centers = br.lst_bins(a['times_mjd_seconds'], '03h', '2024-12-22', 'x')
    assert np.bincount(ib, minlength=10).min() >= 35 and np.bincount(ib).max() <= 37 and np.all(np.diff(ib) >= 0)
    inside = [np.mean(a['times_mjd_seconds'][ib == b]) - centers[b] for b in range(10)]
    assert np.abs(inside).max() < 10.0, inside
    el = br.azimuth_elevation('Cas A', centers)[1]
    assert np.abs(x['elevation_deg'][0] - el).max() < 1e-4
    refused(lambda: br.lst_bins(a['times_mjd_seconds'], '05h', '2024-12-22', 'the file'), 'not in LST 05h')


def test_small_functions():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((40, 9))
    x[rng.uniform(size=x.shape) < 0.4] = np.nan
    x[3] = np.nan
    with np.errstate(all='ignore'), contextlib.redirect_stderr(io.StringIO()):
        want = np.array([np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in x])
    assert np.allclose(br._median_last(x), want, equal_nan=True)
    e = np.random.default_rng(5).standard_normal(200000)
    assert abs(br._mad(e) - 1) < 0.01
    # one antenna, one snapshot, four channels: a solution; the identity (none); a diagonal of 1 with leakage (a solution); a feed of 0
    g = np.array([[3, 4j, 1, 2], [1, 0, 0, 1], [1, 0.5, 0, 1], [0, 0, 1, 1]], complex).T[:, None, :, None]
    amp = br.feed_amplitudes(g)[:, 0, 0]
    assert np.allclose(amp, [[5, np.nan, np.sqrt(1.25), np.nan], [np.sqrt(5), np.nan, 1, np.nan]], equal_nan=True), amp
    # the error of a median of 300 snapshots that drift by three times their scatter, against the scatter of 4000 such medians
    x = np.linspace(-0.5, 0.5, 300)
    for phi, drift in ((0.0, 0.0), (0.0, 3.0), (0.8, 0.0), (0.8, 3.0)):
        from scipy.signal import lfilter
        e = lfilter([1.0], [1.0, -phi], np.random.default_rng(6).standard_normal((4000, 500)), axis=-1)[:, 200:] * np.sqrt(1 - phi ** 2)
        c = 2 / np.pi * np.arcsin(phi ** np.arange(1.0, 60))[None]           # of the signs of normal noise
        seen = np.std(np.median(e + drift * x, axis=1))
        said = br.median_error_with_trend(np.ones(1), drift * x[None], np.arange(300), c)[0]
        assert abs(said / seen - 1) < 0.05, (phi, drift, said, seen)
        assert drift or np.isclose(said, np.sqrt(np.pi / 2 / 300 * br._variance_factor(c, 300)[0])), phi
    # what a removed line hides of the correlation: put back, about
    e = time_noise(np.random.default_rng(7), (600, 358), 1.0, 'mixed')
    res = e - np.stack([np.polyval(np.polyfit(np.arange(358), y, 1), np.arange(358)) for y in e])
    true = 1 + 2 * np.sum((1 - np.arange(1, 90) / 358) * 2 / np.pi * np.arcsin(0.5 * 0.9 ** np.arange(1, 90)))
    c = br.sign_correlation(res, np.arange(358), 179)
    full, lost = br.restore_correlation(c, 358)
    got = np.mean(br._variance_factor(full, 358)) / (1 - lost)
    assert 0.93 < got / true < 1.05 and 0.02 < lost < 0.08, (got, true, lost)
    # noise that lasts as long as the hour: at most half of the variance is put back
    assert br.restore_correlation(np.full((3, 100), 0.95), 200)[1] == 0.5
    # the scatter is that of the noise (1) before the line took its share, most of it recovered; antennas without values change nothing
    noise = time_noise(np.random.default_rng(8), (3000, 358), 1.0, 'mixed')
    t = np.arange(358) * 10.03
    st = br.time_statistics(noise, t)
    single = np.mean(st['of_bin'](np.ones((3000, 1), int))) / np.sqrt(np.pi / 2)
    assert 1 - np.mean(st['scatter']) > 0.02 and abs(1 - single) < 0.6 * (1 - np.mean(st['scatter'])), (single, np.mean(st['scatter']))
    half = noise[:200].copy()
    half[100:] = np.nan
    assert np.array_equal(br.time_statistics(half, t)['error'][:100], br.time_statistics(noise[:100], t)['error'])
    # a 6-minute bin without values is in no elevation bin, and a source without values in none at all
    d = {'elevation_deg': np.array([[41.0, 43.0, 46.0]] * 2), 'azimuth_deg': np.full((2, 3), 90.0), 'response': np.ones((2, 2, 4, 3)),
         'response_error': np.ones((2, 2, 4, 3)), 'n_snapshots': np.ones((2, 2, 4, 3)), 'core_median_amplitude': np.ones((2, 2, 3))}
    d['response'][0, ..., 1], d['response'][1] = np.nan, np.nan
    cells = {k: br._weighted(v) for k, v in br.elevation_cells(d, 0).items()}
    assert {k: v.el for k, v in cells.items()} == {('rising', 40.0): 41.0, ('rising', 45.0): 46.0} and br.elevation_cells(d, 1) == {}
    # the pair of nights that differs most is named
    rng = np.random.default_rng(9)
    v = {n: br.Value(sd * rng.standard_normal((2, 40)), np.full((2, 40), 0.1), 0, 0, None) for n, sd in (('a', 1), ('b', 1), ('c', 9))}
    row = br._group_statistics(v, br.average_nights(list(v.values())), np.arange(40) < 30)[0]
    d = {(m, n): float(br._mad((v[m].x - v[n].x)[0, :30])) for m, n in itertools.combinations(v, 2)}
    worst = max(d, key=d.get)
    assert row['n_night_pairs'] == 3 and np.isclose(row['repeatability'], np.median(list(d.values())))
    assert np.isclose(row['repeatability_largest'], d[worst]) and row['nights_of_largest'] == f'{worst[0]} c' != 'a b'
    # the mean over nights: hand-made, with the Student factors for 68.27 % from tables (1.837, 1.321)
    v = [br.Value(np.array([[a], [b]]), np.array([[0.3], [0.4]]), 0, 0, None) for a, b in ((1.0, 1.0), (2.0, np.nan), (6.0, 2.0))]
    m = br.average_nights(v)
    assert np.allclose(m['value'][:, 0], [3.0, 1.5]) and list(m['n_nights'][:, 0]) == [3, 2]
    assert np.allclose(m['error_nights'][:, 0], [np.sqrt(7) / np.sqrt(3) * 1.3213, np.sqrt(0.5) / np.sqrt(2) * 1.8373], rtol=1e-3)
    assert np.allclose(m['error_within'][:, 0], [0.3 / np.sqrt(3), 0.4 / np.sqrt(2)])
    assert np.isnan(br.average_nights(v[:1])['error_nights']).all()


def test_differences_and_hour_pairs_on_values_made_by_hand():
    # two 6-minute bins of 36 and 18 snapshots in one elevation bin
    items = [(np.full((2, 3), x), np.full((2, 3), e), np.full((2, 3), n), el, 90.0, np.array([x, 7.0]))
             for x, e, n, el in ((1.0, 0.1, 36, 41.0), (4.0, 0.2, 18, 43.0))]
    v = br._weighted(items)
    assert np.allclose(v.x, 2.0) and np.allclose(v.e, np.hypot(3.6, 3.6) / 54) and v.el == 42.0 and np.isclose(v.az, 90.0)
    assert np.allclose(v.level, [[2.5], [7.0]])
    # a difference: zero at the median of the core (the first three antennas), errors in quadrature, the place of the first
    a = br.Value(np.array([[5.0, 6.0, 8.0, 1.0]] * 2), np.full((2, 4), 3.0), 50.0, 100.0, np.array([[0.5], [0.6]]))
    b = br.Value(np.array([[1.0, 1.0, 1.0, 1.0]] * 2), np.full((2, 4), 4.0), 20.0, 200.0, np.array([[0.7], [0.8]]))
    v = br._difference(a, b, np.array([True, True, True, False]))
    assert np.allclose(v.x, [[-1.0, 0.0, 2.0, -5.0]] * 2) and np.allclose(v.e, 5.0) and (v.el, v.az) == (50.0, 100.0)
    assert np.allclose(v.level, [[0.5, 0.7], [0.6, 0.8]])
    # the hour before 00h is 23h, but only where it came just before: in a UTC date that starts within LST 00h, 23h is its last hour
    comp = br.comparability({'bp_table': '/synthetic/cal1.B.flagged', 'sky_model': '/synthetic/sources.json', 'peel': PEEL})

    def band_hour(lst, start, el):
        return {'core_antennas': np.ones(4, bool), 'date': '2024-12-21', 'lst': lst, 'band': '55MHz', 'comparability': comp,
                'source_names': ['Cas A'], 'hour_response': np.zeros((1, 2, 4)), 'hour_error': np.ones((1, 2, 4)), 'hour_elevation_deg': [el],
                'elevation_deg': np.array([[el]]), 'azimuth_deg': np.array([[90.0]]), 'response': np.zeros((1, 2, 4, 1)),
                'response_error': np.ones((1, 2, 4, 1)), 'n_snapshots': np.full((1, 2, 4, 1), 36), 'core_median_amplitude': np.ones((1, 2, 1)),
                'time_range_mjd_seconds': np.array([start, start + 3580.0])}
    for starts, pairs in (((0.0, 3590.0), {('00h', '23h', 46.0, 41.0)}), ((23 * 3590.0, 0.0), set())):
        found, skipped, reference = br.collect([band_hour('23h', starts[0], 41.0), band_hour('00h', starts[1], 46.0)],
                                               {br.settings_key(comp): 1})
        assert {k[1][5:7] + (v.el, v.az) for k, n in found.items() if k[0] == 'hour_difference' for v in n.values()} == pairs and not skipped
        # both elevation bins are held by one night: the higher one is the reference
        assert reference == {(1, 'Cas A'): ('rising', 45.0)}


def test_a_night_at_another_core_level_is_marked():
    """The front ends of 2026-12-21 were off until 07:35 UTC: the ratio to the core median hides that, the core level shows it."""
    def marks(levels):                                      # {night: levels of the X feed}; the Y feed is always at 1
        by_night = {n: br.Value(None, None, 0, 0, np.array([x, [1.0] * len(x)])) for n, x in levels.items()}
        x, y = br.core_level_marks(by_night)
        assert y['nights_off_level'] == ('' if len(levels) > 1 else 'not compared')
        return x['core_level'], x['nights_off_level']
    assert marks({'e': [0.1], 'a': [0.5], 'b': [0.6], 'c': [0.45], 'd': [0.55]}) == ('0.5 0.6 0.45 0.55 0.1', 'e')
    # just inside and just outside the factor, below and above
    for x, off in ((1.51, 'd'), (1.49, ''), (1 / 1.51, 'd'), (1 / 1.49, '')):
        assert marks({'a': [1.0], 'b': [1.0], 'c': [1.0], 'd': [x]})[1] == off, x
    # the median of the OTHER nights: 1.6 is 1.6 times their median 1.0, but 1.39 times the median of all four
    assert marks({'a': [1.0], 'b': [1.0], 'c': [1.3], 'd': [1.6]})[1] == 'd'
    # a difference is marked by either of its two levels
    assert marks({'a': [0.5, 1.0], 'b': [0.5, 1.0], 'c': [0.5, 1.0], 'd': [0.5, 0.2]}) == ('0.5/1 0.5/1 0.5/1 0.5/0.2', 'd')
    assert marks({'a': [0.5, 1.0], 'b': [0.5, 1.0], 'c': [0.5, 1.0], 'd': [0.1, 1.0]})[1] == 'd'
    # one night, two nights, three nights; a night without a level is not compared
    assert marks({'a': [0.1]}) == ('0.1', 'not compared')
    assert marks({'a': [0.1], 'b': [0.5]})[1] == 'a b' and marks({'a': [0.4], 'b': [0.5]})[1] == ''
    assert marks({'a': [0.1], 'b': [0.5], 'c': [0.5]})[1] == 'a b c' and marks({'a': [0.3], 'b': [0.5], 'c': [0.5]})[1] == 'a'
    assert marks({'a': [np.nan], 'b': [0.5]}) == ('nan 0.5', 'not compared')
    one, others = ({'a': br.Value(None, None, 0, 0, np.full((2, 1), 0.1))}, [br.Value(None, None, 0, 0, np.full((2, 1), 0.5))] * 2)
    assert br.core_level_marks(one, others) == [{'core_level': '0.1', 'nights_off_level': 'a'}] * 2
    assert marks({'a': [np.nan], 'b': [0.5], 'c': [0.5], 'd': [0.1], 'e': [0.5]})[1] == 'd'
    # through reduce and combine: five nights, and in one the gains toward every source a fifth for the first 41 minutes of an hour
    d = os.path.join(_SCRATCH, 'level')
    paths, want = [], {}
    for day in range(18, 23):
        date = f'2024-12-{day}'
        for lst in ('03h', '04h'):
            pf, _ = make(lst=lst, date=date, C=4, memory='white', table=day // 2)          # tables of 2, 2 and 1 nights
            if (day, lst) == (21, '04h'):
                pf['gains'][:, :, UP, :, :246] *= 0.2
            dst, raw, _ = br.reduce_opened(pf, d, POSITIONS_CSV)
            ds.place_together({dst: raw})
            paths.append(dst)
            amp = br.measure(pf, ENU)[0]['core_median_amplitude'][:, :, 0]
            want[date, lst] = {n: np.median(amp[s], axis=-1) for s, n in enumerate(pf['source_names'])}
    z, prov, table, _, _ = combined(paths, d, decisions(d))
    nights = [f'2024-12-{x}' for x in range(18, 23)]
    for kind, parts in (('hour_response', lambda r: [(r['lst'], r['source'])]),
                        ('source_difference', lambda r: [(r['lst'], r['source']), (r['lst'], r['source_2'])]),
                        ('hour_difference', lambda r: [(r['lst'], r['source']), (r['lst_2'], r['source'])])):
        rows = [r for r in table if r['kind'] == kind]
        assert len(rows) == {'hour_response': 16, 'source_difference': 8, 'hour_difference': 8}[kind]
        for r in rows:
            f = br.FEEDS.index(r['feed'])
            assert r['core_level'] == ' '.join('/'.join(f'{want[n, h][s][f]:.3g}' for h, s in parts(r)) for n in nights), r
            assert r['nights_off_level'] == ('2024-12-21' if r['lst'] == '04h' else ''), r
    # an elevation bin has the median of its own 6-minute bins: 65-70 deg is all before the change of level; one bin of 60-65 deg
    # and one of 70-75 deg are, a minority in each.  A response row has one bandpass table, but is compared with all five nights
    e = [r for r in table if r['kind'] == 'response' and r['source'] == 'Tau A' and r['antennas'] == 'core' and r['feed'] == 'X']
    assert len(e) == 15 and {r['nights'] for r in e} == {' '.join(x) for x in (nights[:2], nights[2:4], nights[4:])}
    off = {(r['nights'], r['elevation_lo_deg']): r['nights_off_level'] for r in e if r['nights_off_level']}
    assert off == {('2024-12-20 2024-12-21', '65.0'): '2024-12-21'}, [(r['elevation_lo_deg'], r['core_level']) for r in e]
    assert [len(r['core_level'].split()) for r in e] == [len(r['nights'].split()) for r in e]
    # with nights at the same level everywhere else, no other night is marked in any row (each source has its own level)
    assert {r['nights_off_level'] for r in table if r['kind'] == 'response'} == {'', '2024-12-21'}
    # two nights with a table each, one at 0.6 of the other's level: each is compared with the other, not with itself as well
    pf, _ = make(lst='03h', date='2024-12-26', C=4, memory='white', table=30)
    pf['gains'][:, :, UP] *= 0.6
    dst, raw, _ = br.reduce_opened(pf, d, POSITIONS_CSV)
    ds.place_together({dst: raw})
    two = combined([paths[0], dst], d, decisions(d))[2]
    assert {(r['nights'], r['nights_off_level']) for r in two if r['kind'] == 'response'} == {(n, n) for n in ('2024-12-18', '2024-12-26')}
    for kind in ('response', 'elevation_change', 'source_difference', 'hour_difference'):
        for q in ('core_level', 'nights_off_level'):        # the npz holds the same, per row and feed
            got = z[f'{kind}__{q}']
            assert got.shape == (len(z[f'{kind}__band']), 2)
            assert got.ravel().tolist() == [r[q] for r in table if r['kind'] == kind and r['antennas'] == 'core'], (kind, q)
    assert all(q in prov['columns'] for q in ('core_level', 'nights_off_level')) and '1.5' in prov['columns']['nights_off_level']


# =================================================================================================================================
# nights together
# =================================================================================================================================
def expected(truth, a, b=None):
    """The noise-free value of a difference of two hour medians, set to a core median of zero as the step does."""
    m = np.median(relative(truth[a[0]][a[1]]), axis=-1) - np.median(relative(truth[b[0]][b[1]]), axis=-1)
    return m - np.median(m[:, CORE & UP], axis=1)[:, None]


def test_differences_over_nights_recover_the_response_and_their_errors_cover_it():
    """Three nights, each with its own bandpass table and a change of its own per antenna and source (0.5 %): the differences are
    free of the gain errors (5 %), and only the error from the scatter between nights covers the truth."""
    d = os.path.join(_SCRATCH, 'nights')
    paths, truth = [], {}
    for i, date in enumerate(('2024-12-21', '2024-12-22', '2024-12-23')):
        for lst in ('03h', '04h'):
            p, tr = write_reduced(d, lst=lst, date=date, table=i + 1, seed=9, night_sd=0.005)
            paths.append(p)
            truth[lst] = tr                                 # the tables differ, but every value below is free of them
    z, prov, table, raw, summary = combined(paths, d, decisions(d))
    assert summary['settings_groups'] == 1 and summary['band_hours_used'] == 6 and prov['nights'] == ['2024-12-21', '2024-12-22', '2024-12-23']
    cases = [('source_difference', dict(source='Cas A', source_2='Tau A', lst=h), (h, 'Cas A'), (h, 'Tau A')) for h in ('03h', '04h')]
    cases += [('hour_difference', dict(source=s, lst='04h', lst_2='03h'), ('04h', s), ('03h', s)) for s in ('Cas A', 'Tau A')]
    ratio, within = [], []
    for kind, match, a, b in cases:
        i = rows_of(z, kind, **match)
        assert len(i) == 1 and z[f'{kind}__nights'][i[0]] == '2024-12-21 2024-12-22 2024-12-23', (kind, match, i)
        el = [np.median(br.azimuth_elevation(n, times(h, '2024-12-22'))[1]) for h, n in (a, b)]
        assert np.allclose([z[f'{kind}__{q}'][i[0]] for q in ('elevation_deg', 'elevation_2_deg')], el, atol=0.1), (kind, el)
        want = expected(truth, a, b)
        diff = z[f'{kind}__value'][i[0]] - want
        assert np.isnan(diff[:, ~UP]).all() and (z[f'{kind}__n_nights'][i[0]][:, UP] == 3).all()
        assert (z[f'{kind}__n_nights'][i[0]][:, ~UP] == 0).all()
        assert np.std(diff[:, UP]) < 0.008 < np.std(want[:, UP]), (kind, np.std(diff[:, UP]), np.std(want[:, UP]))
        ratio.append(np.abs(diff / z[f'{kind}__error_nights'][i[0]])[:, UP])
        within.append(np.abs(diff / z[f'{kind}__error_within'][i[0]])[:, UP])
    share, share_w = np.mean(np.array(ratio) < 1), np.mean(np.array(within) < 1)
    REPORT.append(f'differences over 3 nights (each antenna changes by 0.5 % from night to night): share within 1 sigma: error from the '
                  f'scatter between nights {share:.3f}, error from inside the nights {share_w:.3f} (expected {SHARE:.3f})')
    assert 0.63 < share < 0.74 and share_w < 0.45, (share, share_w)
    assert len(rows_of(z, 'source_difference')) == 2 and len(rows_of(z, 'hour_difference')) == 2
    # the change with elevation along a track: the truth at the bin centers
    want_ref = prov['reference_elevation_bins']['settings_group 1, Tau A']
    i = rows_of(z, 'elevation_change', source='Tau A')
    assert len(i) >= 3
    t = {h: times(h, '2024-12-22') for h in ('03h', '04h')}
    az, el = (np.concatenate(x) for x in zip(*(br.azimuth_elevation('Tau A', t[h]) for h in t)))
    ln = relative(np.concatenate([response('Tau A', t[h]) for h in t], axis=-1))
    lo = 5 * np.floor(el / 5)
    ref = lo == float(want_ref.split('-')[0])
    ratio = []
    for r in i:
        cell = (lo == z['elevation_change__elevation_lo_deg'][r]) & (np.where(az < 180, 'rising', 'setting') == z['elevation_change__side'][r])
        want = ln[..., cell].mean(axis=-1) - ln[..., ref].mean(axis=-1)
        want = want - np.median(want[:, CORE & UP], axis=1)[:, None]
        diff = (z['elevation_change__value'][r] - want)[:, UP]
        assert np.std(diff) < 0.008, np.std(diff)
        ratio.append(np.abs(diff / z['elevation_change__error_nights'][r][:, UP]))
    share = np.mean(np.array(ratio) < 1)
    REPORT.append(f'change with elevation over 3 nights: share within 1 sigma {share:.3f}, {len(i)} elevation bins')
    assert 0.60 < share < 0.76, share
    # the summary table: the scatter between two nights, from the arrays and from the simulated changes
    r = [x for x in table if x['kind'] == 'source_difference' and x['lst'] == '03h' and x['antennas'] == 'core' and x['feed'] == 'X']
    assert len(r) == 1 and r[0]['n_nights'] == '3' and r[0]['n_night_pairs'] == '3' and int(r[0]['n_antennas']) == (CORE & UP).sum()
    far = np.hypot(*(ENU[:, :2] - np.median(ENU[:, :2], axis=0)).T) >= 300.0
    assert {int(x['n_antennas']) for x in table if x['antennas'] == 'outer' and x['kind'] == 'source_difference'} == {(far & UP).sum()}
    assert 0.008 < float(r[0]['repeatability']) < 0.016, r[0]['repeatability']      # 0.5 % x sqrt(2 nights x 2 sources) and noise
    assert re.fullmatch(r'2024-12-2[12] 2024-12-2[23]', r[0]['nights_of_largest']), r[0]['nights_of_largest']
    assert float(r[0]['repeatability_expected_from_errors_within']) < 0.6 * float(r[0]['repeatability'])
    x = z['source_difference__value'][rows_of(z, 'source_difference', lst='03h')[0]][0, CORE]
    assert np.isclose(float(r[0]['antenna_scatter']), 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))), rtol=1e-4)
    h = [x for x in table if x['kind'] == 'hour_response']
    assert len(h) == 2 * 2 * 2 * 2 and all(x['antenna_scatter'] == '' and float(x['repeatability']) > 0.05 for x in h if x['antennas'] == 'core')


def test_which_nights_enter_a_value():
    """Nights 21 and 22 share a table, 23 has another, 24 other peel settings, 25 is excluded; the 04h of night 23 used a third
    table; night 22 names another path for a sky model with the same content, saves other solutions and names an option that is
    off, which older files do not."""
    d = os.path.join(_SCRATCH, 'rule')
    os.makedirs(d)
    for name, text in (('a', 'one'), ('b', 'one'), ('c', 'two')):
        with open(os.path.join(d, name + '.json'), 'w') as f:
            f.write(text)
    model = {k: {'sky_model': os.path.join(d, k + '.json')} for k in 'abc'}
    dd = decisions(d, '03h,55MHz,2024-12-25,exclude,synthetic test row')
    more_named = dict(PEEL, save_solutions='sky,rfi', wideband_maxiter=0, wideband_sources='')
    nights = [('21', 1, model['a']), ('22', 1, dict(model['b'], peel=more_named)), ('23', 2, model['a']),
              ('24', 1, dict(model['a'], peel=dict(PEEL, maxiter=9))), ('25', 1, model['a'])]
    kw = dict(memory='white', C=4)
    paths = [write_reduced(d, date='2024-12-' + n, table=t, meta=m, seed=2, **kw)[0] for n, t, m in nights]
    other_xy = dict(model['a'], xy_table='/synthetic/other.Xf')             # phases only: no reason to keep hours apart
    paths += [write_reduced(d, date='2024-12-' + n, lst='04h', table=t, meta=other_xy, seed=2, **kw)[0]
              for n, t in (('21', 1), ('23', 3))]
    z, prov, table, raw, _ = combined(paths, d, dd)
    n = {k: '2024-12-' + k for k in ('21', '22', '23', '24', '25')}
    by = {(z['response__settings_group'][i], os.path.basename(z['response__bandpass_table'][i]), z['response__nights'][i])
          for i in rows_of(z, 'response', source='Cas A')}
    assert {x[1:] for x in by if x[0] == 1} <= {('cal1.B.flagged', f'{n["21"]} {n["22"]}'), ('cal1.B.flagged', n['21']), ('cal2.B.flagged', n['23']),
                                                ('cal3.B.flagged', n['23'])}, by
    assert (1, 'cal1.B.flagged', f'{n["21"]} {n["22"]}') in by and (2, 'cal1.B.flagged', n['24']) in by, by
    assert {tuple(x) for x in zip(z['source_difference__settings_group'], z['source_difference__lst'], z['source_difference__nights'])} == \
        {(1, '03h', f'{n["21"]} {n["22"]} {n["23"]}'), (1, '04h', f'{n["21"]} {n["23"]}'), (2, '03h', n['24'])}
    assert set(z['hour_difference__nights']) == {n['21']}, 'two hours calibrated with different tables were subtracted'
    assert prov['hour_pairs_without_difference'] == [f'55MHz {n["23"]} LST 03h and 04h: different bandpass tables']
    one = rows_of(z, 'source_difference', settings_group=2)[0]
    assert np.isnan(z['source_difference__error_nights'][one]).all() and np.isfinite(z['source_difference__error_within'][one][:, UP]).all()
    # the table's gain error is in a response and in no difference
    i, j = (next(r for r in rows_of(z, 'response', source='Cas A', settings_group=1)
                 if z['response__bandpass_table'][r].endswith(t) and z['response__elevation_lo_deg'][r] == 45) for t in ('cal1.B.flagged', 'cal2.B.flagged'))
    assert np.nanstd(z['response__value'][i] - z['response__value'][j]) > GAIN_SD
    for kind in ('source_difference', 'elevation_change'):
        k = rows_of(z, kind, settings_group=1)
        assert len(k) and np.nanmedian(z[f'{kind}__error_nights'][k]) < 0.01, kind
    # the reference bin has no change of its own, and nothing holds the excluded night
    g, _, lo = 1, None, float(prov['reference_elevation_bins']['settings_group 1, Cas A'].split('-')[0])
    side = prov['reference_elevation_bins']['settings_group 1, Cas A'].split(', ')[1]
    assert not len(rows_of(z, 'elevation_change', source='Cas A', settings_group=g, elevation_lo_deg=lo, side=side))
    assert not any(n['25'] in str(x) for k in br.KINDS if k != 'hour_response' for x in z[f'{k}__nights'])
    assert not any(n['25'] in x['nights'] for x in table)
    assert prov['nights_excluded'] == [f'{n["25"]} 03h 55MHz'] and prov['exclusion_status'][f'{n["25"]} 03h']['excluded_subbands'] == ['55MHz']
    assert [x['excluded'] for x in prov['inputs']] == [x['night'] == n['25'] for x in prov['inputs']]
    assert len(prov['settings_groups']) == 2 and prov['settings_groups']['2']['nights'] == [n['24']]
    assert 'cancels' in prov['combination_rule']['bandpass table']
    # another content of the sky model is another group
    p2 = [paths[0], write_reduced(d, date='2024-12-26', table=1, meta=model['c'], seed=2, **kw)[0]]
    assert len(combined(p2, d, dd)[1]['settings_groups']) == 2
    p2 = [paths[0], write_reduced(d, date='2024-12-26', table=1, meta=dict(model['a'], rfi_model='/synthetic/rfi.json'), seed=2, **kw)[0]]
    assert len(combined(p2, d, dd)[1]['settings_groups']) == 2, 'another RFI model did not make another group'
    meta = make(**kw)[0]['meta']
    same, copied, other = (br.settings_key(br.comparability(dict(meta, rfi_model=os.path.join(d, k + '.json')))) for k in 'abc')
    assert same == copied != other, 'the RFI model does not count by its content'
    # refusals of combine
    twice = os.path.join(d, 'twice.npz')
    shutil.copyfile(paths[0], twice)
    refused(lambda: br.combine(paths + [twice], d, dd), 'two reduced files hold 55MHz of LST 03h 2024-12-21')
    refused(lambda: br.combine([paths[4]], d, dd), 'are excluded')
    refused(lambda: br.combine(paths, d, os.path.join(d, 'none.csv')), 'exclusion list unreadable')
    with open(twice, 'wb') as f:
        f.write(b'not an npz')
    refused(lambda: br.combine([paths[0], twice], d, dd), 'not a reduced product')
    for key, value, expect in (('response', np.zeros((2, 2, 5, 3, 10)), 'response shape'),
                               ('core_median_amplitude', np.ones((2, 2, 10)), 'core_median_amplitude shape'), ('antenna_indices', np.arange(A)[::-1], 'other antennas'),
                               ('provenance_json', json.dumps({'schema': 99}), 'schema 99')):
        with np.load(paths[1]) as y:
            a = dict({k: y[k] for k in y.files}, **{key: np.array(value)})
        with open(twice, 'wb') as f:
            np.savez(f, **a)
        refused(lambda: br.combine([paths[0], twice], d, dd), expect)
    with np.load(paths[1]) as y:
        a = {k: y[k] for k in y.files}
    pr = json.loads(str(a['provenance_json']))
    pr['settings']['MIN_ELEVATION_DEG'] = 5.0
    with open(twice, 'wb') as f:
        np.savez(f, **dict(a, provenance_json=np.array(json.dumps(pr))))
    refused(lambda: br.combine([paths[0], twice], d, dd), 'other settings of this step')


# =================================================================================================================================
# command line, products, wording
# =================================================================================================================================
def _cli(*args):
    return subprocess.run([sys.executable, '-m', 'exopipe.phase1.beam_response'] + list(args), cwd=ROOT, capture_output=True, text=True,
                          env=dict(os.environ, TMPDIR=_SCRATCH), timeout=900)


def check_wording(text, where):
    """No product, title or help text may call the result a beam (Gregg 2026-12-22); the module's own name and the folders the
    test happens to run in are not claims."""
    low = re.sub(r'(?<!\w)/[\w./+-]+', '', text).lower().replace('beam_response', '')
    assert 'beam' not in low, (where, low[max(0, low.index('beam') - 80):low.index('beam') + 80])


def test_command_line_products_refusals_and_wording():
    root = os.path.join(_SCRATCH, 'cli')
    out, dd = os.path.join(root, 'out'), decisions(root)
    good = [write_peel_file(root, make(date=x, table=i, C=4)[0]) for i, x in enumerate(('2024-12-21', '2024-12-22'))]
    pf, _ = make(date='2024-12-23', C=4)
    bad = write_peel_file(root, pf, elevation_deg=pf['elevation_deg'] + 0.5)
    p = _cli('reduce', *good, bad, '--out', out, '--positions', POSITIONS_CSV)
    assert p.returncode == 3 and 'REFUSED' in p.stderr and '0.50 deg from the elevation' in p.stderr, p.stderr[-2000:]
    lines = [json.loads(x) for x in p.stdout.splitlines()]
    assert [('refused' in x) for x in lines] == [False, False, True] and lines[2]['refused'] == bad
    names = sorted(os.listdir(out))
    assert len(names) == 2 and all(n.startswith('antrespReduced_55MHz_I_snap_') and '_LST03h_' in n for n in names), names
    with np.load(os.path.join(out, names[0])) as z:
        keys, prov = list(z.files), json.loads(str(z['provenance_json']))
        got = {k: z[k] for k in keys}
    want = br.measure(ds.read_peel_file(good[0]), ENU)[0]
    for k, v in want.items():
        assert np.array_equal(got[k], v, equal_nan=got[k].dtype.kind == 'f'), k
    assert np.array_equal(got['core_antennas'], CORE)
    c = prov['comparability']
    assert c['calibration']['bandpass_table'] == '/synthetic/cal0.B.flagged' and c['settings']['peel'] == PEEL
    assert c['settings']['sky_model'] == '/synthetic/sources.json' and prov['input']['sha256'] == ds._sha256(open(good[0], 'rb').read())
    assert prov['settings']['CORE_RADIUS_M'] == 150.0 and prov['code']['step_version'] == br.STEP_VERSION
    q = _cli('combine', out, '--out', out, '--decisions', dd)
    assert q.returncode == 0, q.stderr[-3000:]
    products = [x for x in sorted(os.listdir(out)) if x not in names]
    label = f"-55MHz-03h-{json.loads(q.stdout)['input_digest'][:8]}"
    assert [x.split('_')[0] for x in products] == [x + label for x in ('antrespCombined', 'antrespPlot', 'antrespSummary')] and all('_2n' in x or 'n2' in x or '2024' in x for x in products), products
    from exopipe.common import products as pr
    for n in names + products:
        ext = os.path.splitext(n)[1]
        assert pr.build_name(**dict(pr.parse_name(n[:-len(ext)] + '.fits'), ext=ext)) == n, n
    # other inputs have other names, the same inputs in another order the same ones
    r0, r1 = (os.path.join(out, n) for n in names)
    of = lambda *a: [os.path.basename(x) for x in br.combine(list(a[:-1]), out, a[-1])[0]]      # noqa: E731
    row = '03h,55MHz,2024-12-22,exclude,synthetic'
    one, both, left_out = of(r0, dd), of(r0, r1, dd), of(r0, r1, decisions(os.path.join(root, 'x'), row))
    assert sorted(both) == products and of(r1, r0, dd) == both and one[2][:25] == both[2][:25] == left_out[2][:25] == 'antrespCombined-55MHz-03h'
    # one night alone, and the same night beside an excluded one: the same values, but not the same product
    assert len({x[2].split('_')[0] for x in (one, both, left_out)}) == 3 and one[2].split('_', 1)[1] == left_out[2].split('_', 1)[1]
    assert br._span({'82MHz', '18MHz', '23MHz', '18MHz'}, 'MHz') == '18to82MHzx3' and br._span({'05h'}, 'h') == '05h'
    # every error in a product is defined there, in the reduced file, the combined one and the head of the table
    assert set(prov['errors']) == {'hour_error', 'response_error', 'hour_error_formal', 'note'}
    assert prov['errors']['hour_error_formal'].startswith('NOT the uncertainty')
    with np.load(os.path.join(out, products[0])) as z:
        cp = json.loads(str(z['provenance_json']))
    assert set(cp['errors']) == {'error_nights', 'error_within', 'error_nights_median, error_within_median',
                                 'repeatability_expected_from_errors_within', 'note'}
    assert 'Student t' in cp['errors']['error_nights'] and 'Too small' in cp['errors']['error_within']
    assert cp['input_digest'][:8] in products[0] and cp['settings']['CORE_LEVEL_FACTOR'] == 1.5
    with open(os.path.join(out, products[2])) as f:
        head = ''.join(x for x in f if x.startswith('#'))
    assert all(x in head for x in ('error_nights', 'error_within', 'half-width of the 68.3 %', 'nights_off_level')), head[:3000]
    # every word of every product, of the help and of the figure
    with open(os.path.join(out, products[2])) as f:
        table = f.read()
    check_wording(table, 'summary table')
    with np.load(os.path.join(out, products[0])) as z:
        check_wording(' '.join(z.files) + str(z['provenance_json']), 'combined product')
        arrays = {k: z[k] for k in z.files}
    check_wording(' '.join(keys) + json.dumps(prov), 'reduced product')
    check_wording(' '.join(names + products), 'names')
    for a in ((), ('reduce',), ('combine',)):
        h = _cli(*a, '--help')
        assert h.returncode == 0 and 'elative to the core median' in _cli('--help').stdout
        check_wording(h.stdout, f'help {a}')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # changes of tens of percent, where a natural log and a percentage differ
    arrays.update({f'elevation_change__{q}': 100 * arrays[f'elevation_change__{q}'] for q in ('value', 'error_nights', 'error_within')})
    kept, close = [], plt.close
    plt.close = kept.append
    try:
        png = br.plot_response(arrays, json.loads(str(arrays['provenance_json'])))
    finally:
        plt.close = close
    text = ' '.join(t.get_text() for t in kept[0].findobj(matplotlib.text.Text))
    ref = json.loads(str(arrays['provenance_json']))['reference_elevation_bins']['settings_group 1, Cas A']
    curves = [x.get_xydata() for x in kept[0].axes[0].lines if len(x.get_xdata()) > 1 and x.get_marker() == 'o']
    assert ref == '40-45 deg, setting' or ref == '45-50 deg, setting', ref
    k = np.flatnonzero((arrays['elevation_change__source'] == 'Cas A') & (arrays['elevation_change__band'] == '55MHz'))
    assert len(curves) == 3 and all([float(ref[:2]) + 2.5, 0.0] in c.tolist() and len(c) == len(k) + 1 for c in curves), curves
    # the points and the lengths of their error bars are those of the X feed, turned from the natural log into percent
    bars = [s for c in kept[0].axes[0].containers for s in c.lines[2][0].get_segments()]
    drawn = {(round(float(b[:, 1].mean()), 3), round(float(np.ptp(b[:, 1])) / 2, 3)) for b in bars if np.ptp(b[:, 1]) > 0}
    v, e = (np.float64(arrays[f'elevation_change__{q}'][k, 0]) for q in ('value', 'error_nights'))
    e = np.where(np.isfinite(e), e, np.float64(arrays['elevation_change__error_within'][k, 0]))
    table = np.stack([100 * np.expm1(v), 100 * np.exp(v) * e], axis=-1).reshape(-1, 2)
    assert max(abs(x) for x, _ in drawn) > 10, drawn
    assert len(drawn) == 3 * len(k) and all(np.nanmin(np.abs(table - d).max(axis=1)) < 2e-3 for d in drawn), drawn
    assert kept[0].axes[0].get_title(loc='left').startswith('Cas A') and kept[0].axes[1].get_title(loc='left').startswith('Tau A')
    close(kept[0])
    check_wording(text, 'figure')
    assert png[:4] == b'\x89PNG' and 'Antenna response relative to the core median' in text and 'Elevation of the source (deg)' in text
    assert 'change of response (%)' in text and '2 nights' in text and 'Cas A' in text and 'm from the array center' in text
    assert open(os.path.join(out, products[1]), 'rb').read()[:4] == b'\x89PNG'
    # a night at another core level is named in the title of the figure
    arrays['elevation_change__nights_off_level'] = arrays['elevation_change__nights_off_level'].astype('U10')
    arrays['elevation_change__nights_off_level'][k[0], 1] = '2024-12-22'
    plt.close = kept.append
    try:
        br.plot_response(arrays, json.loads(str(arrays['provenance_json'])))
    finally:
        plt.close = close
    title = kept[1]._suptitle.get_text()
    close(kept[1])
    assert 'more than a factor 1.5 off the other nights in part of the data: 2024-12-22' in title and 'off the other' not in text, title
    # an output folder that cannot be made is refused
    with open(os.path.join(root, 'a_file'), 'w'):
        pass
    for args in (('reduce', good[0], '--positions', POSITIONS_CSV), ('combine', out, '--decisions', dd)):
        p = _cli(*args, '--out', os.path.join(root, 'a_file', 'folder'))
        assert p.returncode == 3 and 'REFUSED' in p.stderr and 'cannot be written to' in p.stderr and 'Traceback' not in p.stderr, p.stderr[-900:]
    # refused commands leave nothing behind
    none = os.path.join(root, 'none')
    os.makedirs(none)
    for args, expect in ((('reduce', bad), 'elevation'), (('reduce', good[0], good[0]), 'two inputs reduce to the same product'),
                         (('combine', none), 'no antrespReduced_*.npz')):
        extra = ('--positions', POSITIONS_CSV) if args[0] == 'reduce' else ('--decisions', dd)
        p = _cli(*args, '--out', none, *extra)
        assert p.returncode == 3 and expect in p.stderr and os.listdir(none) == [], (args, p.returncode, p.stderr[-500:], os.listdir(none))
    for key in ('bp_table', 'sky_model', 'peel'):
        x = dict(pf, meta=dict(pf['meta'], **{key: None}))
        refused(lambda: br.reduce_opened(x, none, POSITIONS_CSV), f'names no {key}')
    refused(lambda: br.measure(dict(pf, gains=pf['gains'][:, :, :, :3]), ENU), 'do not divide')


TESTS = [v for k, v in list(globals().items()) if k.startswith('test_')]


def main():
    ds.no_hugepage_madvise()                               # as the step's own main() does
    only, failed = sys.argv[1:], 0
    run = [t for t in TESTS if not only or any(o in t.__name__ for o in only)]
    for t in run:
        t0 = time.time()
        try:
            t()
            print(f'PASS  {t.__name__} ({time.time() - t0:.0f} s)', flush=True)
        except Exception as e:                             # noqa: BLE001 (a failing test is reported, the others still run)
            failed += 1
            print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    print('\n'.join(['', 'measured:'] + ['  ' + x for x in REPORT]))
    print(f'{len(run) - failed}/{len(run)} passed')
    shutil.rmtree(_SCRATCH, ignore_errors=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
