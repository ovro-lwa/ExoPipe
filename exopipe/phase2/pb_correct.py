import os
import re
import sys
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from exopipe.phase2.extractor_pb_75 import BeamModel, BEAM_PATH
from exopipe.common import phase2_config as cfg

# Module-level singleton — loaded once, reused across all calls
_beam_model = None

def _get_beam():
    global _beam_model
    if _beam_model is None:
        _beam_model = BeamModel(BEAM_PATH)
    return _beam_model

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


def apply_pb_correction(fits_path):
    """
    Applies PB correction and saves a NEW file with suffix .pbcorr.fits
    Does NOT overwrite the original.
    SAFEGUARD: Checks header for 'PBCORR' to prevent double application.
    REFUSES (raises FrequencyRefused, nothing written) an image whose header names no usable frequency; every other
    failure is printed and the image skipped, as before.
    """
    if not os.path.exists(fits_path):
        print(f"Error: {fits_path} not found.")
        return

    # Skip files that are already corrected (based on filename)
    if fits_path.endswith('.pbcorr.fits'):
        print(f"[PB-Correct] Skipping {fits_path} (Already matches output suffix).")
        return

    try:
        with fits.open(fits_path) as hdul:
            # one open: the PBCORR check, the frequency and the WCS come from the same header, read before the data
            header = hdul[0].header.copy()
            if header.get('PBCORR', False) is True:
                print(f"[PB-Correct] Skipping {fits_path} (Header indicates PBCORR already applied).")
                return
            freq_hz = image_frequency_hz(header)  # refuses before the beam is loaded, the data read or anything written
            beam = _get_beam()
            data = hdul[0].data
            
            original_shape = data.shape
            data_sq = data.squeeze()
            
            wcs = WCS(header).celestial
            obs_date = header.get('DATE-OBS')
            
            # Grid & Response
            h, w = data_sq.shape
            y_inds, x_inds = np.indices((h, w))
            ra_map, dec_map = wcs.all_pix2world(x_inds, y_inds, 0)
            
            resp = beam.get_response(ra_map.ravel(), dec_map.ravel(), obs_date, freq_hz)
            resp_map = resp.reshape((h, w))
            
            # Apply
            valid_mask = resp_map > 0.05
            corrected_data = np.zeros_like(data_sq)
            corrected_data[valid_mask] = data_sq[valid_mask] / resp_map[valid_mask]
            corrected_data[~valid_mask] = np.nan
            
            # Save to NEW filename
            final_data = corrected_data.reshape(original_shape)
            header['PBCORR'] = (True, 'Applied OVRO-LWA Beam')
            
            # Insert .pbcorr before .fits
            base, ext = os.path.splitext(fits_path)
            out_name = f"{base}.pbcorr{ext}"
            
            fits.writeto(out_name, final_data, header, overwrite=True)
            print(f"[PB-Correct] Saved corrected image to {os.path.basename(out_name)}")
            
    except FrequencyRefused as e:
        raise FrequencyRefused(f"[PB-Correct] {fits_path}: {e}") from None
    except Exception as e:
        print(f"[PB-Correct] Failed on {fits_path}: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pb_correct.py <image.fits>")
        sys.exit(1)
    apply_pb_correction(sys.argv[1])
