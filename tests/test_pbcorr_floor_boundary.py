#!/usr/bin/env python3
"""STANDING TEST - the search-frame sibling check at the PB floor (data-free).

search_frame.pbcorr_matches_plain (lib/frames/tests.py) checks a pbcorr sibling against its plain frame and the PB map:
sibling x PB == plain where PB > floor, NaN at or below it. The writer (deep_search._write_pbcorr_sibling) compares the
float32 PB map with the floor 0.05 in float32, so a pixel whose float32 PB equals float32(0.05) = 0.0500000007 is at the
floor and NaN. The check compared in float64 and read that pixel as above the floor: 11h 41 MHz I 2026-12-12 refused at
verify, 1 pixel in each of its 32 frames (2026-12-15).

  1. a sibling made the writer's way from a PB map with a pixel at float32(0.05) passes; that pixel is NaN
  2. a sibling with a finite value at that pixel fails (the at-floor pixel must be NaN), and one off by 1% above the floor fails
  3. the writer still compares a float32 map with 0.05 (source pin: a change there must revisit the check)

Run standalone:  python tests/test_pbcorr_floor_boundary.py
"""
import os
import re
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
SCRATCH = os.environ.get('EXOPIPE3_TEST_SCRATCH') or None


def _frames(d, mutate=None):
    """A plain frame, a PB map (one pixel at float32(0.05), one below, one above) and the writer's sibling."""
    import numpy as np
    from astropy.io import fits
    rng = np.random.default_rng(7)
    plain = rng.normal(0.0, 0.1, (16, 16)).astype(np.float32)
    pb = np.full((16, 16), 0.5, np.float32)
    pb[3, 4] = np.float32(0.05)                 # at the floor in float32 (0.0500000007 in float64)
    pb[5, 6] = np.float32(0.04)                 # below
    pb[7, 8] = np.float32(0.0501)               # just above
    _pb = np.where(pb > 0.05, pb, np.nan)       # the writer's line (deep_search._write_pbcorr_sibling)
    sib = plain / _pb
    if mutate:
        mutate(sib, pb, plain)
    h = fits.Header()
    h['STOKES'], h['CADENCE'] = 'I', 'deep'
    hp = h.copy()
    hp['PRODNAME'] = 'x_dewarped_y.fits'
    hs = h.copy()
    hs['PBCORR'], hs['PBFILE'], hs['PRODNAME'] = True, 'PB_deep_R075_41MHz.fits', 'x_pbcorr_dewarped_y.fits'
    pp = os.path.join(d, '2026-12-12_I_redo_resid_41MHz.fits')
    sp = os.path.join(d, '2026-12-12_I_redo_resid_pbcorr_41MHz.fits')
    pbp = os.path.join(d, 'PB_deep_R075_41MHz.fits')
    fits.writeto(pp, plain, hp, overwrite=True)
    fits.writeto(sp, sib, hs, overwrite=True)
    fits.writeto(pbp, pb, overwrite=True)
    return sp, pbp, pp


def _check(sp, pbp, pp):
    from exopipe.phase3.lib.frames import tests as T
    return T.pbcorr_matches_plain(sp, pb_path=pbp, plain_path=pp, floor=0.05)


def test_the_writers_sibling_passes_at_the_floor():
    import numpy as np
    from astropy.io import fits
    d = tempfile.mkdtemp(dir=SCRATCH)
    try:
        sp, pbp, pp = _frames(d)
        sib = fits.getdata(sp)
        assert np.isnan(sib[3, 4]) and np.isnan(sib[5, 6]) and np.isfinite(sib[7, 8]), 'writer rule'
        pb = fits.getdata(pbp)
        # the case: above the floor in float64, not in the writer's array comparison (an array against a Python float
        # compares in float32; a NumPy scalar would promote to float64)
        assert pb.astype(np.float64)[3, 4] > 0.05 and not (pb > 0.05)[3, 4]
        ok, n, why = _check(sp, pbp, pp)
        assert ok and n == 16 * 16 - 2, (ok, n, why)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_a_value_at_or_off_the_floor_fails():
    import numpy as np
    d = tempfile.mkdtemp(dir=SCRATCH)
    try:
        def at_floor(sib, pb, plain):
            sib[3, 4] = plain[3, 4] / np.float32(0.05)
        ok, n, why = _check(*_frames(d, at_floor))
        assert not ok and 'not NaN' in why, (ok, n, why)

        def off(sib, pb, plain):
            sib[7, 8] = sib[7, 8] * 1.01 + 1e-3
        ok, n, why = _check(*_frames(d, off))
        assert not ok and n == 1 and 'sibling x PB != plain' in why, (ok, n, why)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_the_writer_compares_a_float32_map_with_0_05():
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_search.py')).read()
    assert re.search(r"_pb = np\.squeeze\(fits\.getdata\(pbp\)\)\.astype\(np\.float32\)\n\s+_PB_CACHE\[pbp\] = "
                     r"np\.where\(_pb > 0\.05, _pb, np\.nan\)", src), 'the writer changed: revisit pbcorr_matches_plain'


TESTS = [test_the_writers_sibling_passes_at_the_floor, test_a_value_at_or_off_the_floor_fails,
         test_the_writer_compares_a_float32_map_with_0_05]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'PASS  {t.__name__}', flush=True)
        except Exception as e:                 # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
