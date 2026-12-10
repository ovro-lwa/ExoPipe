#!/usr/bin/env python3
"""STANDING TEST - cfg's subband frequencies lie on the correlator's true channel axis.

The OVRO-LWA correlator's 196 MHz clock in an 8192-point FFT gives channels 196e6 / 8192 = 23,925.78125 Hz wide; raw channel
k (0..3071; subband i holds k = 192i..192i+191, i = 0 being '13MHz') is centered at (560 + k) x 196e6 / 8192 Hz. Until
2026-12-10 exopipe/common/phase2_config.py used 23,926.0 Hz per channel and a 13,398,000 Hz "edge", which put every subband edge
and center 11.5 to 12.2 kHz too high; at 64-82 MHz its lower edge lay above the center of the subband's raw channel 0.

Asserts, from the code and from pinned values read from archived products (data-free; on the cluster the archived headers are
also re-read, header only, memmap=False):
  (i)   at every subband the centers of raw channels 192i and 192i+191 equal (560 + k) x 196e6 / 8192 Hz, computed here
        independently of cfg, and lie inside cfg's [lo, hi]; lo and hi are those channels' outer edges, the center is the
        mean of the 192 channel centers, the subbands tile the band without gaps, and WIDEBAND_BANDS_HZ uses the same edges;
  (ii)  the real recorded values: WSClean's CRVAL3 (the channel-axis center) and CDELT3 (the bandwidth) in five archived
        Phase-2 images of night 2024-12-29, LST 10h, equal cfg's center and bandwidth exactly, and so does the mean
        CHAN_FREQ of an archived 50 MHz concatenation (tests/test_hot_baselines_item3.py F50, 2024-12-28);
  (iii) diffractive_scale.check_subband_frequencies accepts the true raw 192-channel axis of every subband, 64-82 MHz
        included, and still refuses a wrong axis (shifted by one channel either way, or one channel too long).

Run standalone:  python tests/test_cfg_subband_freq_axis.py
Missing third-party packages are reported UNTESTED-IMPORT (with the reason), never silently skipped.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

_IMPORT_ERROR = None
try:
    import numpy as np
    from astropy.io import fits
    from exopipe.common import config as cfg
    from exopipe.phase1 import diffractive_scale as DS
except Exception as e:                                    # pragma: no cover
    _IMPORT_ERROR = f'{e.__class__.__name__}: {e}'

BW = 196e6 / 8192                      # [Hz] channel width, written out here so the test does not read it from cfg
LABELS = ['13MHz', '18MHz', '23MHz', '27MHz', '32MHz', '36MHz', '41MHz', '46MHz', '50MHz', '55MHz', '59MHz', '64MHz',
          '69MHz', '73MHz', '78MHz', '82MHz']
# WSClean's CRVAL3 and CDELT3 [Hz], read 2026-12-10 (header only, memmap=False) from the archived Phase-2 deep images of night
# 2024-12-29, LST 10h; RESTFRQ in the same headers is the pre-2026-12 cfg value and is not used here.
P2DIR = '/lustre/pipeline/exopipe/phase2/10h/2024-12-29/Science_20260525_220814'
WSCLEAN_PINS = [
    ('18MHz', f'{P2DIR}/18MHz/I/deep/18MHz-I-NoTaper-3571s-Robust-0.75-20241229_114918-image.fits', 20277099.609375, 4593750.0),
    ('32MHz', f'{P2DIR}/32MHz/I/deep/32MHz-I-NoTaper-3571s-Robust-0.75-20241229_114918-image.fits', 34058349.609375, 4593750.0),
    ('50MHz', f'{P2DIR}/50MHz/I/deep/50MHz-I-Taper-3571s-Robust-0.75-20241229_114918-image.fits', 52433349.609375, 4593750.0),
    ('64MHz', f'{P2DIR}/64MHz/I/deep/64MHz-I-NoTaper-3571s-Robust-0.75-20241229_114918-image.fits', 66214599.609375, 4593750.0),
    ('82MHz', f'{P2DIR}/82MHz/I/deep/82MHz-I-NoTaper-3571s-Robust-0-20241229_114918-image.fits', 84589599.609375, 4593750.0),
]
F50 = 52433349.609375                  # [Hz] the mean CHAN_FREQ of an archived 50 MHz concatenation (2024-12-28)


def _raw_centers(i, n=192, shift=0):
    """[Hz] centers of raw channels 192i + shift .. 192i + shift + n - 1."""
    k = 192 * i + shift + np.arange(n)
    return (560 + k) * BW


def test_channel_centers_inside_edges():
    """(i) channel 0 and 191 centers on the true axis and inside [lo, hi]; exact edges, center, tiling, wideband edges."""
    assert cfg.CHANNEL_BW_HZ == BW, f'CHANNEL_BW_HZ {cfg.CHANNEL_BW_HZ!r} != 196e6/8192 = {BW!r}'
    assert list(cfg.SUBBAND_FREQ_HZ) == LABELS, list(cfg.SUBBAND_FREQ_HZ)
    for i, lab in enumerate(LABELS):
        b = cfg.SUBBAND_FREQ_HZ[lab]
        c0, c191 = (560 + 192 * i) * BW, (560 + 192 * i + 191) * BW
        assert b['lo'] <= c0 <= c191 <= b['hi'], f'{lab}: channels 0 and 191 at {c0!r}, {c191!r} Hz outside [{b["lo"]!r}, {b["hi"]!r}]'
        assert b['lo'] == c0 - BW / 2 and b['hi'] == c191 + BW / 2, f'{lab}: edges are not the outer channel edges'
        assert b['center'] == float(np.mean(_raw_centers(i))) == (560 + 192 * i + 95.5) * BW, f'{lab}: center {b["center"]!r}'
        assert b['bw'] == b['hi'] - b['lo'] == 192 * BW, f'{lab}: bandwidth {b["bw"]!r}'
        if i:
            assert b['lo'] == cfg.SUBBAND_FREQ_HZ[LABELS[i - 1]]['hi'], f'{lab}: gap or overlap with {LABELS[i - 1]}'
    assert cfg.FREQ_LO_HZ == cfg.SUBBAND_FREQ_HZ['13MHz']['lo'] and cfg.FREQ_HI_HZ == cfg.SUBBAND_FREQ_HZ['82MHz']['hi']
    for wb, (a, z) in (('Red', ('18MHz', '36MHz')), ('Green', ('41MHz', '59MHz')), ('Blue', ('64MHz', '82MHz')),
                       ('Full', ('18MHz', '82MHz'))):
        assert cfg.WIDEBAND_BANDS_HZ[wb] == (cfg.SUBBAND_FREQ_HZ[a]['lo'], cfg.SUBBAND_FREQ_HZ[z]['hi']), (wb, cfg.WIDEBAND_BANDS_HZ[wb])
    print(f'      16 subbands: lo {cfg.FREQ_LO_HZ!r} Hz .. hi {cfg.FREQ_HI_HZ!r} Hz, channel {BW!r} Hz, subband {192 * BW!r} Hz')


def test_real_recorded_values():
    """(ii) five WSClean CRVAL3/CDELT3 pins and the F50 mean CHAN_FREQ equal cfg's center and bandwidth exactly."""
    reread, absent = 0, 0
    for lab, path, crval3, cdelt3 in WSCLEAN_PINS:
        b = cfg.SUBBAND_FREQ_HZ[lab]
        assert b['center'] == crval3, f'{lab}: cfg center {b["center"]!r} != WSClean CRVAL3 {crval3!r} ({os.path.basename(path)})'
        assert b['bw'] == cdelt3, f'{lab}: cfg bandwidth {b["bw"]!r} != WSClean CDELT3 {cdelt3!r} ({os.path.basename(path)})'
        if os.path.exists(path):           # on the cluster: the pin is still what the archived header says
            h = fits.getheader(path, memmap=False)
            assert (float(h['CRVAL3']), float(h['CDELT3'])) == (crval3, cdelt3), (path, h['CRVAL3'], h['CDELT3'])
            reread += 1
        else:
            absent += 1
    assert cfg.SUBBAND_FREQ_HZ['50MHz']['center'] == F50, f'cfg 50MHz center {cfg.SUBBAND_FREQ_HZ["50MHz"]["center"]!r} != F50'
    print(f'      5 WSClean pins + F50 equal cfg; archived headers re-read: {reread}, not on this host: {absent}')


def test_check_subband_frequencies_true_axis():
    """(iii) the true raw axis of every subband is accepted (64-82 MHz included); a wrong axis is refused."""
    for i, lab in enumerate(LABELS):
        lo, hi = DS.check_subband_frequencies(lab, _raw_centers(i), f'true axis {lab}')
        assert (lo, hi) == (cfg.SUBBAND_FREQ_HZ[lab]['lo'], cfg.SUBBAND_FREQ_HZ[lab]['hi'])
        for what, f in (('one channel up', _raw_centers(i, shift=1)), ('one channel down', _raw_centers(i, shift=-1)),
                        ('193 channels', _raw_centers(i, n=193))):
            try:
                DS.check_subband_frequencies(lab, f, f'{what} {lab}')
            except DS.DiffScaleRefusal:
                continue
            raise AssertionError(f'{lab}: a wrong axis ({what}) was accepted')
    print(f'      true axes accepted at all {len(LABELS)} subbands; shifted and over-long axes refused at each')


TESTS = [test_channel_centers_inside_edges, test_real_recorded_values, test_check_subband_frequencies_true_axis]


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
