#!/usr/bin/env python3
"""Stokes I to V leakage of a night's own images (exopipe/phase2/v_leakage.py). Data-free: small images made here.

Run standalone:  python tests/test_v_leakage.py
"""
import csv
import json
import logging
import os
import sys
import tempfile

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.phase2 import v_leakage as V  # noqa: E402
from exopipe.phase3.lib.masters.coadd_numbers import leakage_map  # noqa: E402

LOG = logging.getLogger('test_v_leakage')
SB, N, VERSION = '50MHz', 700, 'test-v1'
MAP = [0.001, 0.02, -0.03]                 # L = 0.001 + 0.02 m - 0.03 l
BEAM_ONLY = [0.0, 0.0, 0.01]
NO_PHASE_ERROR = [0.001, 0.005, 0.02]


def header(**cards):
    h = fits.Header()
    scale = 0.15
    for k, v in dict(CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=142.5, CRVAL2=37.2398, CRPIX1=N // 2 + 1.0, CRPIX2=N // 2 + 1.0,
                     CDELT1=-scale, CDELT2=scale, CUNIT1='deg', CUNIT2='deg', BMAJ=4 * scale, BMIN=3 * scale, BPA=0.0, **cards).items():
        h[k] = v
    return h


def table(folder, version=VERSION, c='0.002', rows=(('fixed', MAP), ('new-phase', NO_PHASE_ERROR), ('corrected', BEAM_ONLY))):
    p = os.path.join(folder, 'table.csv')
    with open(p, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow('band tables degree rmax coefficients version c c_err'.split())
        for tables, coef in rows:
            w.writerow([SB, tables, 1, 0.94, ' '.join(map(repr, coef)), version, c if tables != 'corrected' else '', '0.0001' if tables != 'corrected' and c else ''])
    return p


def night(folder, coef=MAP, c=0.005, noise=0.01, n_sources=90, i_cards=None, **cards):
    """A working folder with one hour and two 10-minute images: point sources, V = (L + c) x I + noise; returns the sources."""
    rng = np.random.default_rng(1)
    h = header(**cards)
    y, x = np.mgrid[:N, :N]
    place = []
    while len(place) < n_sources:
        a, b = rng.integers(60, N - 60, 2)
        if np.hypot(a - N // 2, b - N // 2) * np.radians(0.15) < 0.75 and all(np.hypot(a - p, b - q) > 30 for p, q in place):
            place.append((a, b))
    i = np.zeros((N, N))
    for k, (a, b) in enumerate(place):
        cut = np.s_[a - 12:a + 13, b - 12:b + 13]
        i[cut] += (5 + k) * np.exp(-((y[cut] - a) ** 2 + (x[cut] - b) ** 2) / (2 * 1.6 ** 2))
    v = (leakage_map(h, i.shape, 1, 0.94, np.array(coef)) + c) * i
    for cat, stamps in (('deep', ['3600s-Robust-0-20261229_100000']), ('10min', ['600s-Robust-0-20261229_100000', '600s-Robust-0-20261229_101000'])):
        for s in 'IV':
            os.makedirs(os.path.join(folder, SB, s, cat), exist_ok=True)
        for st in stamps:
            for s, d in (('I', i), ('V', v + noise * rng.standard_normal(i.shape))):
                hs = h.copy()
                for k_, v_ in (i_cards or {}).items() if s == 'I' else ():
                    hs[k_] = v_
                fits.writeto(os.path.join(folder, SB, s, cat, f'{SB}-{s}-Taper-{st}-image.fits'), d[None, None].astype(np.float32), hs)
    return place


def left(folder, place, cat='deep'):
    """V/I at the sources in the folder's images, largest over the images"""
    out = 0
    for v, i in V.images(os.path.join(folder, SB)):
        if f'/{cat}/' in v:
            a, b = (np.squeeze(fits.getdata(p)) for p in (v, i))
            out = max(out, max(abs(a[y, x] / b[y, x]) for y, x in place if b[y, x] > 20))
    return out


def run(folder, path, night_constant=False):
    before, V.TABLE, V.NIGHT_CONSTANT = (V.TABLE, V.NIGHT_CONSTANT), path, night_constant
    try:
        return V.correct_hour(folder, [SB], LOG, max_workers=1)
    finally:
        V.TABLE, V.NIGHT_CONSTANT = before


def refused(words, f, *a, **k):
    try:
        f(*a, **k)
    except V.LeakageRefused as e:
        assert words in str(e), f'{words!r} not in {e}'
        return
    raise AssertionError(f'not refused: {words}')


def test_off_touches_nothing():
    with tempfile.TemporaryDirectory() as d:
        night(d)
        before = {p: open(p, 'rb').read() for pair in V.images(os.path.join(d, SB)) for p in pair}
        assert run(d, None) == {}
        assert all(open(p, 'rb').read() == b for p, b in before.items()) and not os.path.exists(os.path.join(d, SB, 'V', f'{SB}-V-leakage.json'))


def test_on_in_production_with_the_final_table():
    from exopipe.phase2 import phase2_controller as P
    rows, version = V.read_table(V.TABLE)
    assert V.NIGHT_CONSTANT is True and version == 'night-v6-20261230', version
    bands = [b for b in P.SUBBANDS if b != '13MHz'] if hasattr(P, 'SUBBANDS') else [f'{b}MHz' for b in (18, 23, 27, 32, 36, 41, 46, 50, 55, 59, 64, 69, 73, 78, 82)]
    assert set(rows) == {(b, t) for b in bands for t in V.KINDS}, sorted(rows)
    n = 401                                                             # above 30 degrees elevation, l and m from -1 to 1
    h = dict(CRPIX1=n // 2 + 1.0, CRPIX2=n // 2 + 1.0, CDELT1=-np.degrees(2 / (n - 1)), CDELT2=np.degrees(2 / (n - 1)))
    m, ell = np.mgrid[-1:1:n * 1j, 1:-1:n * 1j]
    up = np.hypot(ell, m) < np.cos(np.radians(30))
    ell, m = ell[up], m[up]
    u, q = -2 * ell * m / (2 - ell ** 2 - m ** 2), (ell ** 2 - m ** 2) / (2 - ell ** 2 - m ** 2)     # I to U and I to Q of crossed dipoles
    a = np.stack([np.ones(len(u)), u, q], -1)
    for b in bands:
        f, p, k = (leakage_map(h, (n, n), rows[b, t]['degree'], rows[b, t]['rmax'], rows[b, t]['coefficients'])[up] for t in V.KINDS)
        s_f, s_p = (np.linalg.lstsq(a, z - k, rcond=None)[0][1] for z in (f, p))
        assert b != '23MHz' or s_f > 0.03, 'the old row must show the phase error that the new one has not'
        assert abs(s_p) < 2e-4, f'{b}: the new-phase row still has {s_p:+.4f} x the I to U leakage'
        assert np.abs(f - p - s_f * u).max() < 2e-4, f'{b}: the two rows differ by more than the phase error'
        assert rows[b, 'new-phase']['c'] == rows[b, 'fixed']['c'] is not None and rows[b, 'corrected']['c'] is None


def test_constant_of_the_table():
    with tempfile.TemporaryDirectory() as d:
        place = night(d, c=0.002)
        i_before = [open(i, 'rb').read() for _, i in V.images(os.path.join(d, SB))]
        r = run(d, table(d))[SB]
        assert r['c'] == 0.002 and r['c_from'] == 'table' and left(d, place) < 0.0025 and left(d, place, '10min') < 0.0025, left(d, place)
        assert [open(i, 'rb').read() for _, i in V.images(os.path.join(d, SB))] == i_before, 'a Stokes I image changed'


def test_constant_of_the_night_and_its_record():
    with tempfile.TemporaryDirectory() as d:
        place = night(d, c=0.005)
        first = {v: np.squeeze(fits.getdata(v)).astype(float) for v, _ in V.images(os.path.join(d, SB))}
        r = run(d, table(d), night_constant=True)[SB]
        assert r['c_from'] == 'night' and abs(r['c'] - 0.005) < 5 * r['c_err'] < 0.002 and r['n_sources'] > 50, r
        assert left(d, place) < 0.0025, left(d, place)
        with open(os.path.join(d, SB, 'V', f'{SB}-V-leakage.json')) as f:
            rec = json.load(f)
        for v, i in V.images(os.path.join(d, SB)):                      # the record alone gives the whole correction
            h, idata = fits.getheader(v), np.squeeze(fits.getdata(i)).astype(float)
            want = first[v] - leakage_map(h, idata.shape, rec['degree'], rec['rmax'], np.array(rec['coefficients'])) * idata
            assert np.abs(want - np.squeeze(fits.getdata(v))).max() < 1e-4 and h['LEAKVER'] == VERSION and h['LEAKN'] == r['n_sources']


def test_true_circular_polarization_stays():
    with tempfile.TemporaryDirectory() as d:
        place = night(d, c=0.005)
        a, b = place[-1]
        for v, _ in V.images(os.path.join(d, SB)):
            with fits.open(v, mode='update') as h:
                h[0].data[0, 0, a, b] += 30.0
        r = run(d, table(d), night_constant=True)[SB]
        assert abs(r['c'] - 0.005) < 0.0005, r['c']
        for v, _ in V.images(os.path.join(d, SB)):
            assert abs(np.squeeze(fits.getdata(v))[a, b] - 30.0) < 0.3


def test_nothing_is_taken_out_twice():
    with tempfile.TemporaryDirectory() as d:                            # visibilities corrected: only the beam's row
        place = night(d, coef=BEAM_ONLY, c=-0.003, LEAKCOR=True, XYCURVE='curve-2')
        r = run(d, table(d), night_constant=True)[SB]
        assert r['tables'] == 'corrected' and r['xycurve'] == 'curve-2' and abs(r['c'] + 0.003) < 0.0005 and left(d, place) < 0.0025
        again = run(d, table(d), night_constant=True)[SB]               # a rerun of the same folder leaves the images
        assert again == r and left(d, place) < 0.0025
        refused('corrected before', run, d, table(d, version='test-v2'), True)


def test_new_phase_without_leakage_correction():
    for cards in (dict(LEAKCOR=False, XYCURVE='curve-3'), dict(XYCURVE='curve-3')):
        with tempfile.TemporaryDirectory() as d:
            place = night(d, coef=NO_PHASE_ERROR, c=-0.004, **cards)
            r = run(d, table(d), night_constant=True)[SB]
            assert r['tables'] == 'new-phase' and r['xycurve'] == 'curve-3' and abs(r['c'] + 0.004) < 0.0005 and left(d, place) < 0.0025, r
            assert left(d, place, '10min') < 0.0025
    with tempfile.TemporaryDirectory() as d:                            # the card may name the old table
        night(d, LEAKCOR=False, XYCURVE='fixed')
        assert run(d, table(d), night_constant=True)[SB]['tables'] == 'fixed'
    with tempfile.TemporaryDirectory() as d:                            # a table without such a row does not lend another one
        night(d, XYCURVE='curve-3')
        refused("no row for images with tables 'new-phase'", run, d, table(d, rows=(('fixed', MAP), ('corrected', BEAM_ONLY))))
    for curve in (' ', 3):
        refused('is not a name', V.tables_of, {'XYCURVE': curve})


def test_refusals():
    with tempfile.TemporaryDirectory() as d:
        night(d, LEAKCOR=True)
        refused('no row for images', run, d, table(d, rows=(('fixed', MAP),)))
    with tempfile.TemporaryDirectory() as d:
        night(d, n_sources=20)
        assert run(d, table(d), night_constant=True)[SB]['c_from'] == 'table', 'too few sources: the constant of the table'
    with tempfile.TemporaryDirectory() as d:                            # none in the table either: 0, and the map is still taken out
        place = night(d, n_sources=20, coef=BEAM_ONLY, c=0.0, LEAKCOR=True)
        r = run(d, table(d), night_constant=True)[SB]
        h = fits.getheader(V.images(os.path.join(d, SB))[0][0])
        assert r['c'] == 0.0 and r['c_err'] is None and 'too few' in r['c_from'] and left(d, place) < 0.0025, r
        assert h['LEAKC'] == 0.0 and h['LEAKN'] == r['n_sources'] < V.MIN_SOURCES and 'LEAKCERR' not in h
    with tempfile.TemporaryDirectory() as d:
        night(d, i_cards={'LEAKCOR': True})
        refused('different calibration tables', run, d, table(d))
    with tempfile.TemporaryDirectory() as d:
        night(d)
        os.remove(V.images(os.path.join(d, SB))[1][1])
        refused('no Stokes I image', run, d, table(d))
    with tempfile.TemporaryDirectory() as d:
        night(d)
        refused('not one final version', V.read_table, table(d, version='v5-draft'))
        refused('not usable', V.read_table, table(d, rows=(('fixed', MAP), ('fixed', MAP))))
        refused('not usable', V.read_table, table(d, rows=(('fixed', MAP[:2]),)))


def main():
    bad = 0
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith('test_')]
    for name, f in tests:
        try:
            f()
            print(f'PASS {name}')
        except Exception as e:
            bad += 1
            print(f'FAIL {name}: {type(e).__name__}: {e}')
    print(f'{len(tests) - bad} of {len(tests)} passed')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
