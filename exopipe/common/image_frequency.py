"""image_frequency.py  The frequency an image header names - one reader for Phase 2 and Phase 3.

Moved here unchanged from exopipe/phase2/pb_correct.py (PR #221, 2026-12-10) so that a caller that needs only the frequency
(Phase 3's epoch stamp, coadd._own_source_freq) does not import the beam model and its source finder (bdsf, h5py).
exopipe.phase2.pb_correct re-exports both names.
"""
import re

import numpy as np

from exopipe.common import phase2_config as cfg


class FrequencyRefused(ValueError):
    """The image header names no usable frequency: the beam is not evaluated and nothing is written (never a default)."""


_UNIT_HZ = {'HZ': 1.0, 'KHZ': 1e3, 'MHZ': 1e6, 'GHZ': 1e9}
_FREQ_KEYWORDS = ('RESTFRQ', 'RESTFREQ', 'OBSFREQ')  # the frequency keywords validate_fits_headers accepts


def image_frequency_hz(header):
    """The image's frequency [Hz]: the CRVAL of its frequency axis (the first CTYPEn containing 'FREQ', any n, so a
    squeezed header that kept its WCS cards counts), in CUNITn (Hz when absent); else RESTFRQ, RESTFREQ or OBSFREQ in Hz.

    Raises FrequencyRefused when there is none, it is not a number, its unit is not a frequency unit, or it lies outside
    the correlator band [cfg.FREQ_LO_HZ, cfg.FREQ_HI_HZ]: the beam is never evaluated at an assumed frequency (until
    2026-12-10 a header without CRVAL3 and RESTFRQ got the beam at 50 MHz, and CRVAL3 was read whatever axis 3 was)."""
    axes = sorted(int(k[5:]) for k in header.keys()
                  if re.fullmatch(r'CTYPE\d+', k) and 'FREQ' in str(header[k]).strip().upper())
    if axes:
        key, ukey = f'CRVAL{axes[0]}', f'CUNIT{axes[0]}'
        if key not in header:
            raise FrequencyRefused(f'CTYPE{axes[0]} = {header[f"CTYPE{axes[0]}"]!r} is a frequency axis but {key} is '
                                   'missing: refused')
        unit = str(header.get(ukey) or 'Hz').strip()
    else:
        key = next((k for k in _FREQ_KEYWORDS if k in header), None)
        if key is None:
            raise FrequencyRefused('no frequency in the header (no CTYPEn frequency axis and none of '
                                   f'{", ".join(_FREQ_KEYWORDS)}): refused, no beam frequency is assumed')
        ukey, unit = None, 'Hz'
    if unit.upper() not in _UNIT_HZ:
        raise FrequencyRefused(f'{ukey} = {unit!r} is not a frequency unit (Hz, kHz, MHz, GHz): refused')
    try:
        f = float(header[key]) * _UNIT_HZ[unit.upper()]
    except (TypeError, ValueError):
        raise FrequencyRefused(f'header {key} = {header[key]!r} is not a number: refused') from None
    if not (np.isfinite(f) and cfg.FREQ_LO_HZ <= f <= cfg.FREQ_HI_HZ):
        raise FrequencyRefused(f'header {key} = {header[key]!r} ({unit}) gives {f!r} Hz, outside the OVRO-LWA band '
                               f'{cfg.FREQ_LO_HZ:.0f}-{cfg.FREQ_HI_HZ:.0f} Hz: refused')
    return f
