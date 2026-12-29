import glob
import os
import re
import sys
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from astropy.io import fits
from astropy.time import Time, TimeDelta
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

# The image-frequency reader lives in exopipe/common/image_frequency.py (no beam model, no bdsf: Phase 3 reads it too);
# re-exported here for Phase 1 process_subband and the tests that import it from pb_correct.
from exopipe.common.image_frequency import FrequencyRefused, image_frequency_hz  # noqa: E402,F401


BEAM_TIME_KEY = 'PBTIME'         # the time (UTC) at which the primary beam of a corrected image was evaluated
BEAM_TIME_TOLERANCE_S = 1.0      # a corrected image whose PBTIME is further than this from its own middle is refused


class BeamCorrectionRefused(RuntimeError):
    """An image of the hour cannot be corrected at its middle time, or was corrected at another time."""


def middle_time(header):
    """The middle of the image's time span as an ISO string (UTC), from the time block that Phase 2's header step writes
    (validate_fits_headers._stamp_times: DATE-OBS = start of the first integration, DURATION = wall-clock span). Refuses a
    header without it: WSClean's own header holds the start only."""
    start, span = header.get('DATE-OBS'), header.get('DURATION')
    if not start or isinstance(span, (bool, str)) or span is None or not np.isfinite(span) or span <= 0:
        raise BeamCorrectionRefused(f"no middle time: DATE-OBS={start!r}, DURATION={span!r} (the header step writes both)")
    return (Time(start, scale='utc') + TimeDelta(float(span) / 2.0, format='sec')).isot


def time_in_name(fits_path):
    """The middle of the image's time span as an ISO string (UTC), from its file name: Phase 1 writes it into the name of
    every hour and 10-minute image (...-image-<time>.fits, ...-<time>-image.fits), to the second, from the integration times of
    the measurement set (pipeline_utils.add_timestamps_to_images). For Phase 1, whose WSClean headers hold the start only.
    Refuses a name without a time or with more than one."""
    try:
        stamp, = re.findall(r'-(\d{8}_\d{6})(?=[-.])', os.path.basename(fits_path))
        return datetime.strptime(stamp, '%Y%m%d_%H%M%S').strftime('%Y-%m-%dT%H:%M:%S.000')
    except ValueError:
        raise BeamCorrectionRefused(f"no middle time in the name of {os.path.basename(fits_path)}") from None


def apply_pb_correction(fits_path, obs_time=None):
    """
    Applies PB correction and saves a NEW file with suffix .pbcorr.fits
    Does NOT overwrite the original.
    SAFEGUARD: Checks header for 'PBCORR' to prevent double application.
    REFUSES (raises, nothing written) an image whose header names no usable frequency (FrequencyRefused) or, without
    obs_time, whose name holds no middle time (BeamCorrectionRefused); every other
    failure is printed and the image skipped, as before, but raised when obs_time is given (Phase 2). The corrected image
    gets its name only once it is completely written: a failed write (disk full) leaves none.
    obs_time (ISO, UTC): the time at which the beam is evaluated, written as PBTIME; None = the middle time in the file
    name (Phase 1's own copies). Never the header's DATE-OBS, the start of the image (Gregg 2026-12-26 and 12-27).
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
            obs_date = obs_time or time_in_name(fits_path)      # the same
            beam = _get_beam()
            data = hdul[0].data
            
            original_shape = data.shape
            data_sq = data.squeeze()
            
            wcs = WCS(header).celestial
            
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
            header[BEAM_TIME_KEY] = (obs_date, 'Time of the primary beam (UTC)')
            
            # Insert .pbcorr before .fits
            base, ext = os.path.splitext(fits_path)
            out_name = f"{base}.pbcorr{ext}"
            
            part = out_name + '.part'       # matches no *.fits pattern
            try:
                fits.writeto(part, final_data, header, overwrite=True)
                os.replace(part, out_name)
            finally:
                if os.path.exists(part):
                    os.remove(part)
            print(f"[PB-Correct] Saved corrected image to {os.path.basename(out_name)}")
            
    except (FrequencyRefused, BeamCorrectionRefused) as e:
        raise type(e)(f"[PB-Correct] {fits_path}: {e}") from None
    except Exception as e:
        if obs_time:
            raise
        print(f"[PB-Correct] Failed on {fits_path}: {e}")


def _uncorrected(sb_dir):
    """The images of one subband that Phase 2 corrects: every Stokes I and V hour and 10-minute image of the header step, and
    the hour's diffuse images."""
    return sorted(f for pol in ('I', 'V') for cat in ('deep', 'diffuse', '10min')
                  for f in glob.glob(os.path.join(sb_dir, pol, cat, '*-image*.fits'))
                  if 'pbcorr' not in os.path.basename(f) and '_dewarped' not in os.path.basename(f))


def _corrected_name(path):
    base, ext = os.path.splitext(path)
    return f"{base}.pbcorr{ext}"


def _correct_at_middle(path):
    """Correct one image at its middle time; returns its name, or raises."""
    out = _corrected_name(path)
    if os.path.exists(out):
        os.remove(out)          # a copy corrected at another time: a failure below must not leave it to be read
    obs_time = middle_time(fits.getheader(path, memmap=False))
    apply_pb_correction(path, obs_time=obs_time)
    if not os.path.isfile(out):
        raise BeamCorrectionRefused("no corrected image was written")
    return os.path.basename(out)


def check_beam_times(work_dir, subbands):
    """Refuse unless every corrected image of the subbands, dewarped copies included, names the middle of its own time span
    as the time of its beam, and every subband has one. A working folder made before 2026-12-26 (beam at the start) is
    refused. Returns the count."""
    if not subbands:
        raise BeamCorrectionRefused(f"no subband named for {work_dir}")
    bad, n = [], 0
    for sb in subbands:
        paths = sorted(glob.glob(os.path.join(work_dir, sb, '[IV]', '*', '*pbcorr*.fits')))
        if not paths:
            raise BeamCorrectionRefused(f"{sb}: no beam-corrected image in {work_dir}")
        for path in paths:
            n += 1
            h = fits.getheader(path, memmap=False)
            try:
                off = abs((Time(h[BEAM_TIME_KEY], scale='utc') - Time(middle_time(h), scale='utc')).sec)
                if off <= BEAM_TIME_TOLERANCE_S:
                    continue
                why = f"beam {off:.0f} s from the middle"
            except KeyError:
                why = f"no {BEAM_TIME_KEY}: beam at the start of the image"
            except BeamCorrectionRefused as e:
                why = str(e)
            bad.append(f"{sb}/{os.path.basename(path)}: {why}")
    if bad:
        raise BeamCorrectionRefused(f"{len(bad)} of {n} corrected images do not have the beam of their middle time, e.g. "
                                    + "; ".join(bad[:3]))
    return n


def correct_hour_at_middle(work_dir, subbands, logger, max_workers=8):
    """Phase 2's primary-beam step (Gregg 2026-12-13: "PB correction is part of Phase 2, not Phase 1"; 2026-12-26, beam at
    the middle of each image: "approved"). Writes <image>.pbcorr.fits beside every Stokes I and V hour and 10-minute image of
    the working folder, with the beam at that image's middle time, after the header step and before the dewarping, which
    extracts its sources from these images. Works on the working copies only. Refuses the hour when an image cannot be
    corrected or a subband has none. Returns the number of images corrected."""
    todo = []
    for sb in subbands:
        mine = _uncorrected(os.path.join(work_dir, sb))
        if not mine:
            raise BeamCorrectionRefused(f"{sb}: no image to correct in {work_dir}")
        todo += mine
    failed = []
    with ProcessPoolExecutor(max_workers=max(1, min(max_workers, len(todo)))) as pool:
        jobs = {pool.submit(_correct_at_middle, p): p for p in todo}
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as e:
                failed.append(f"{os.path.relpath(jobs[job], work_dir)}: {e}")
    if failed:
        raise BeamCorrectionRefused(f"{len(failed)} of {len(todo)} images not corrected, e.g. " + "; ".join(sorted(failed)[:3]))
    check_beam_times(work_dir, subbands)
    logger.info(f"Primary beam at the middle of each image: {len(todo)} images in {len(subbands)} subbands")
    return len(todo)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pb_correct.py <image.fits>")
        sys.exit(1)
    apply_pb_correction(sys.argv[1])
