#!/usr/bin/env python3
"""STANDING TEST - the epoch restamp keeps the epoch's OWN RESTFRQ (R1 amendment #1).

Ruling: fix_ledger R1-amendment1-GO and R1-amendment1-complete (Gregg 2026-08-13): epoch products carry BMAJ/BMIN/BPA/RESTFRQ
from the epoch's OWN Phase-2 source, with fallback forbidden.

coadd.epoch_standard_header (the archive publish's restamp of a member's epoch, and D-ADMIT's stamp of an admitted night's epoch)
calls core/products.write_standard_header, whose frequency block writes cfg's band center into RESTFRQ and CRVAL3. Before this
test's fix that overwrote the epoch's own RESTFRQ: a wideband epoch (Green 10h 2024-12-29: own source 52,329,014.962 Hz, cfg
center 52,445,232.0 Hz) then failed the content tests that compare RESTFRQ with the own source at a relative 1e-9
(lib/masters/tests.py header_own_beam for coadd_epoch, admitted_header for admitted_epoch).

Asserts, on products written through the real write path (save_epoch_residual, then epoch_standard_header; no archive inputs):
  (i)   wideband: a Green epoch whose own source RESTFRQ = CRVAL3 differs from cfg's Green center keeps that value in RESTFRQ
        and CRVAL3 through the restamp, while FREQ_MIN / FREQ_MAX / CDELT3 / BANDWDTH are cfg's exact band edges; the stamped
        product passes header_own_beam and admitted_header against its source;
  (ii)  subband: a 50 MHz epoch keeps its own RESTFRQ, for the value an archived Phase-2 image carries (52,445,232.0 Hz, the
        RESTFRQ the pre-2026-12 cfg wrote) and for the WSClean channel-axis center of the same image (52,433,349.609375 Hz
        CRVAL3); whatever cfg's center is, at least one of the two differs from it, so the keep is not a coincidence with cfg;
  (iii) an epoch product with no RESTFRQ, or a non-finite or non-positive one, is REFUSED (RuntimeError) before anything is
        written - no fallback to cfg.

Run standalone:  python tests/test_epoch_restamp_own_restfrq.py
Missing third-party packages are reported UNTESTED-IMPORT (with the reason), never silently skipped.
"""
import csv
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

_IMPORT_ERROR = None
try:
    import numpy as np
    from astropy.io import fits
    from exopipe.common import config as cfg
    import exopipe.phase3.lib.masters.coadd as cfp
    from exopipe.phase3.lib.masters import tests as MT
except Exception as e:                                    # pragma: no cover
    _IMPORT_ERROR = f'{e.__class__.__name__}: {e}'

DATE = '2024-12-29'
LST = '10h'
# The archived Green 10h 2024-12-29 epoch's own Phase-2 source (RESTFRQ = CRVAL3 in that image), and the archived 50 MHz Phase-2
# image of the same night: RESTFRQ as the pre-2026-12 cfg wrote it, CRVAL3 as WSClean wrote it (the channel-axis center).
GREEN_OWN_HZ = 52329014.96230366
SB50_OLD_CFG_HZ = 52445232.0
SB50_WSCLEAN_HZ = 52433349.609375
BEAM = dict(BMAJ=0.1458810709937129, BMIN=0.1339876977856135, BPA=34.17104278661974)


def _band(scope):
    """cfg's exact band edges and center [Hz] for a scope (the frequency block's own lookup)."""
    if scope in cfg.SUBBAND_FREQ_HZ:
        b = cfg.SUBBAND_FREQ_HZ[scope]
        return b['lo'], b['hi'], b['center']
    lo, hi = cfg.WIDEBAND_BANDS_HZ[scope]
    return lo, hi, (lo + hi) / 2.0


def _cell(tmp, scope, own_hz, crval3_hz=None):
    """A minimal cell: the night's Phase-2 source under its Science dir, weights.csv naming that dir, and the night's I epoch
    written by save_epoch_residual (the epoch's own beam + RESTFRQ, BEAMSRC, HISTORY). Returns (epoch path, source path)."""
    sci = os.path.join(tmp, 'Science_test')
    src_dir = os.path.join(sci, scope, 'I', 'deep')
    os.makedirs(src_dir)
    src = os.path.join(src_dir, f'{scope}-I-Taper-3571s-Robust-0.75-20241229_114918-image.fits')
    sh = fits.Header()
    for k, v in BEAM.items():
        sh[k] = v
    sh['RESTFRQ'] = own_hz
    sh['CTYPE3'] = 'FREQ'
    sh['CRVAL3'] = own_hz if crval3_hz is None else crval3_hz
    sh['DATE-OBS'] = '2024-12-29T11:19:33.000'
    sh['DATE-END'] = '2024-12-29T12:19:04.000'
    sh['INTTIME'] = 3571.0
    fits.writeto(src, np.zeros((8, 8), dtype=np.float32), sh)
    cell = os.path.join(tmp, f'{LST}_{scope}')
    for d in ('coadd_final', 'subtracted'):
        os.makedirs(os.path.join(cell, d))
    with open(os.path.join(cell, 'coadd_final', 'weights.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'sci_dir', 'in_master'])
        w.writerow([DATE, sci, '1'])
    tmpl = fits.Header()
    tmpl['NAXIS'] = 2
    tmpl['NAXIS1'] = 8
    tmpl['NAXIS2'] = 8
    tmpl['CTYPE1'] = 'RA---SIN'
    tmpl['CTYPE2'] = 'DEC--SIN'
    tmpl['CRVAL1'] = 150.0
    tmpl['CRVAL2'] = 37.0
    tmpl['CDELT1'] = -0.03125
    tmpl['CDELT2'] = 0.03125
    tmpl['CRPIX1'] = 4.0
    tmpl['CRPIX2'] = 4.0
    for k, v in dict(BMAJ=0.1414852996307893, BMIN=0.1336650227868275, BPA=31.45531107254968,
                     RESTFRQ=52159673.584604).items():                  # a template whose beam + RESTFRQ are not the epoch's
        tmpl[k] = v
    ep = os.path.join(cell, 'subtracted', f'{DATE}_I_epoch_{scope}.fits')
    cfp.save_epoch_residual(ep, np.ones((8, 8), dtype=np.float32), cfp.epoch_time_header(tmpl, src), src, tmpl, 'I')
    return ep, src


def _assert_kept(ep, scope, own_hz):
    h = fits.getheader(ep)
    lo, hi, _c = _band(scope)
    assert float(h['RESTFRQ']) == own_hz, f'RESTFRQ {h["RESTFRQ"]!r} is not the own source value {own_hz!r}'
    assert float(h['CRVAL3']) == own_hz, f'CRVAL3 {h["CRVAL3"]!r} does not agree with the own RESTFRQ {own_hz!r}'
    assert h['CTYPE3'] == 'FREQ', h.get('CTYPE3')
    for k, v in (('FREQ_MIN', lo), ('FREQ_MAX', hi), ('CDELT3', hi - lo), ('BANDWDTH', hi - lo)):
        assert float(h[k]) == v, f'{k} {h[k]!r} is not cfg\'s exact band value {v!r}'
    assert h.get('BEAMSRC') == 'epoch', h.get('BEAMSRC')
    assert h.get('PRODNAME'), 'no PRODNAME stamped'
    for k in ('RESTFRQ', 'CRVAL3'):
        assert h.comments[k] == "[Hz] the epoch's own Phase-2 source frequency", (k, h.comments[k])


def test_wideband_keeps_own_restfrq():
    """(i) Green: own RESTFRQ/CRVAL3 kept; band edges are cfg's; header_own_beam and admitted_header pass."""
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    try:
        ep, src = _cell(tmp, 'Green', GREEN_OWN_HZ)
        _lo, _hi, center = _band('Green')
        assert abs(center - GREEN_OWN_HZ) > 1.0, ('the case does not bite: cfg Green center equals the own value', center)
        cfp.epoch_standard_header(ep, 'Green', 'I', LST)
        _assert_kept(ep, 'Green', GREEN_OWN_HZ)
        ok, n, detail = MT.header_own_beam(ep)
        assert ok and 'equal to own source' in detail, f'header_own_beam: {ok} {n} {detail}'
        ok, n, detail = MT.admitted_header(ep, source=src)
        assert ok and 'equal to its source' in detail, f'admitted_header: {ok} {n} {detail}'
        print(f'      Green: RESTFRQ = CRVAL3 = {GREEN_OWN_HZ} Hz kept (cfg center {center} Hz); {detail}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_subband_keeps_own_restfrq():
    """(ii) 50 MHz: the own RESTFRQ is kept for the old-cfg value and for the WSClean center (one differs from cfg)."""
    _lo, _hi, center = _band('50MHz')
    vals = (SB50_OLD_CFG_HZ, SB50_WSCLEAN_HZ)
    assert any(abs(v - center) > 1.0 for v in vals), ('neither value differs from cfg 50 MHz center', center)
    for own in vals:
        tmp = tempfile.mkdtemp(prefix='epochfreq_')
        try:
            ep, src = _cell(tmp, '50MHz', own, crval3_hz=SB50_WSCLEAN_HZ)
            cfp.epoch_standard_header(ep, '50MHz', 'I', LST)
            _assert_kept(ep, '50MHz', own)
            ok, n, detail = MT.header_own_beam(ep)
            assert ok and 'equal to own source' in detail, f'header_own_beam: {ok} {n} {detail}'
            ok, n, detail = MT.admitted_header(ep, source=src)
            assert ok, f'admitted_header: {ok} {n} {detail}'
            print(f'      50MHz: RESTFRQ = CRVAL3 = {own} Hz kept (cfg center {center} Hz)')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def test_missing_restfrq_refuses():
    """(iii) no RESTFRQ, NaN-like or non-positive RESTFRQ: RuntimeError, the file left as it was."""
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    try:
        cases = {'missing': None, 'not a number': 'none', 'zero': 0.0}
        for label, val in cases.items():
            ep = os.path.join(tmp, f'{DATE}_I_epoch_Green_{label.replace(" ", "")}.fits')
            h = fits.Header()
            for k, v in BEAM.items():
                h[k] = v
            if val is not None:
                h['RESTFRQ'] = val
            h['DATE-OBS'] = '2024-12-29T11:19:33.000'       # a complete time block: without the RESTFRQ gate this
            h['DATE-END'] = '2024-12-29T12:19:04.000'       # product would be stamped with cfg's center
            h['INTTIME'] = 3571.0
            h['BEAMSRC'] = 'epoch'
            fits.writeto(ep, np.ones((8, 8), dtype=np.float32), h)
            before = open(ep, 'rb').read()
            try:
                cfp.epoch_standard_header(ep, 'Green', 'I', LST)
                raise AssertionError(f'{label} RESTFRQ: stamped instead of refused')
            except RuntimeError as e:
                assert 'RESTFRQ' in str(e) and 'REFUSING' in str(e), str(e)
            assert open(ep, 'rb').read() == before, f'{label} RESTFRQ: the refused file was changed'
        print(f'      refused: {", ".join(cases)}; files unchanged')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


TESTS = [test_wideband_keeps_own_restfrq, test_subband_keeps_own_restfrq, test_missing_restfrq_refuses]


def main():
    if _IMPORT_ERROR is not None:
        print(f'UNTESTED-IMPORT: cannot import dependencies in this interpreter ({_IMPORT_ERROR}) - run under the pipeline env')
        return 1
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'PASS  {t.__name__}')
        except AssertionError as e:
            failed += 1
            print(f'FAIL  {t.__name__}: {e}')
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
