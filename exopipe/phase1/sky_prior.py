"""Starting map of the hourly image's large-scale step: the filled m-mode sky map as one band-hour would see it.

Gregg 2026-12-27 ("And 1-3 are approved!"; decisions 1 and 2 of the deep imaging document): start from the filled map of the
same band at 36-82 MHz and from the filled 36 MHz map, scaled, below 36 MHz; its scale and one constant brightness are fitted
per hour (by the imager, which records both in the header); the zero level is set only in the mosaics.

    python -m exopipe.phase1.sky_prior --band 73MHz --lst-hour 7 --size 3122 --scale 0.037 --freq-hz 75402099.6 \\
           --start 2025-01-10T07:32:43 --end 2025-01-10T08:32:25 --out prior_07h_73MHz.npz

INPUT.  The maps of the m-mode pipeline 1.13 (nighttime, 190 h, large scales filled, positions corrected to VLSSr): HEALPix
nside 2048, equatorial, K.  From the map's mean frequency to the image's, each pixel is multiplied by the ratio of the Low
Frequency Sky Model (Dowell et al. 2017, 3-deg component maps) at the two frequencies, as Phase 3's large-scale step scales its
survey.  This matters below 36 MHz.  Measured against the multi-night dirty stacks of 24 LST hours (Robust -0.75, 4 deg
smoothing), the scaled map leaves a median of 0.17, 0.19, 0.17 and 0.13 of the data's rms at 18, 23, 27 and 32 MHz; a spectral
index per pixel between the LWA1 surveys at 35 and 45 MHz left 0.57, 0.43, 0.28 and 0.19.  The spectral index is at most -1.5:
below 22 MHz the model is negative in Cygnus X, where this limit fits the stacks best.

STEPS. Phase 1 peels seven sources from the visibilities (beam_response.SOURCES), so in the map each is replaced, within 1
deg, by a plane fitted to the ring 1.5-3 deg around it: the map holds only residues of them. A larger disc takes real
emission out: at 1-5 deg from the source the hour's data differ from the map by 1036 mJy/beam (Cyg A) and 371 (Cas A) with
this disc, by 3608 and 2029 with 5 deg (LST 18h of 2025-05-05, 46 MHz, 1 deg smoothing). The map is read at the image's
pixels (SIN projection about the field center) with HEALPix's bilinear interpolation, turned into Jy per pixel with the
pixel's solid angle, and multiplied by the primary beam averaged over the hour (seven times from first to last). Pixels where
that beam is below 0.1 are outside the sky mask.

OUTPUT. <out>.npz, the file of ttcalx_imager.largescale.Prior: map [Jy/pixel, as the array sees it], unit_K (the same for a
sky of 1 K everywhere, for the fitted constant), sky (mask), meta (JSON: grid, field center, frequency, map, everything
above). The imager refuses a file made for another grid, field center or frequency (image_frequency). meta names the map and
the sky model's two files with their sha256; with the expected checksums given, any other file is refused. A missing map, an unreadable
map or one with blank pixels inside the sky mask is refused here; no other map is ever used in its place. No Lustre file is
memory-mapped."""
import argparse
import hashlib
import io
import json
import os
import sys
import time

import exopipe  # noqa: F401  (turns the memory-mapping of FITS files off)
import numpy as np

from exopipe.phase1.beam_response import SOURCES as PEELED

MAP_DIR = '/lustre/gh/main/catalogs/mmode_filled_maps_1p13_20261220'      # a copy that does not change; README.md and SHA256SUMS there
MAP_NAME = '{band}-AB-053-clean-map-v4-auto-astrom.fits'
MODEL_DIR = '/lustre/gh/main/catalogs/lwa1_lfss/lfsm'                      # Low Frequency Sky Model, equatorial HEALPix nside 256, K
MODEL_FILES = ('lfsm_component_maps_3.0deg.dat', 'lfsm_components.dat')    # maps (a column per component); frequency, scale, weights
LOWEST_MAP_MHZ = 36                                        # decision 1: below this band, its map is scaled
LOWEST_BAND_MHZ = 18                                       # the recipe was tested at 18-82 MHz; 13 MHz is refused until it is measured there
MAP_BANDS = (36, 41, 46, 50, 55, 59, 64, 69, 73, 78, 82)
PEELED_DISC_DEG, PEELED_RING_DEG = 1.0, (1.5, 3.0)         # around each peeled source (beam_response.SOURCES)
INDEX_MAX = -1.5                                           # of the scaling from the map's frequency to the image's, per pixel
BEAM_TIMES, BEAM_MIN, BEAM_STEP_PX = 7, 0.1, 4
OVRO_DEC = '37d12m57.057s'                                 # orca's field center: <LST>h30m00s at the array's latitude
K_B, C_LIGHT = 1.380649e-23, 2.99792458e8
CHANNEL_HZ = 196e6 / 8192


class Refused(RuntimeError):
    """The starting map cannot be made as ruled."""


def map_band(band):
    """The band whose filled map starts this band's hour ('27MHz' -> 36)."""
    mhz = int(str(band).replace('MHz', ''))
    if mhz < LOWEST_BAND_MHZ:
        raise Refused(f'{band}: the starting map has not been tested below {LOWEST_BAND_MHZ} MHz')
    if mhz < LOWEST_MAP_MHZ:
        return LOWEST_MAP_MHZ
    if mhz not in MAP_BANDS:
        raise Refused(f'{band}: no filled m-mode map; known bands: {MAP_BANDS}')
    return mhz


def map_for_frequency(freq_hz):
    """The band whose filled map starts an image at freq_hz: the map nearest in frequency (at a band's own frequency, map_band)."""
    from exopipe.common import phase2_config as cfg
    if freq_hz < cfg.SUBBAND_FREQ_HZ[f'{LOWEST_BAND_MHZ}MHz']['lo']:
        raise Refused(f'{freq_hz / 1e6:.2f} MHz: the starting map has not been tested below the {LOWEST_BAND_MHZ} MHz band')
    return min(MAP_BANDS, key=lambda b: abs(map_mean_hz(b) - freq_hz))


def image_frequency(first_channel_hz, last_channel_hz):
    """The frequency a starting map is made for and the imager checks: the middle of the image's first and last channel."""
    return 0.5 * (float(first_channel_hz) + float(last_channel_hz))


def read_bytes(path, inputs=None, sha256=None):
    """The bytes of a file.  inputs: list that gets the file's path and sha256.  sha256: {file name: checksum}; a file that is
    not in it or differs is refused.  The bytes that are hashed are the bytes that are read."""
    if not os.path.isfile(path):
        raise Refused(f'no map {path}')
    with open(path, 'rb') as f:
        raw = f.read()
    got = hashlib.sha256(raw).hexdigest(); name = os.path.basename(path)
    if sha256 is not None and sha256.get(name) != got:
        raise Refused(f'{path}: sha256 {got}, expected {sha256.get(name, "none: the file is not listed")}')
    if inputs is not None:
        inputs.append(dict(path=path, sha256=got))
    return raw


def read_healpix(path, **read):
    """(map [float64], header) of a HEALPix table in RING order, equatorial.  read: inputs and sha256 of read_bytes."""
    from astropy.io import fits
    with fits.open(io.BytesIO(read_bytes(path, **read)), memmap=False) as h:
        hdr, v = h[1].header.copy(), np.asarray(h[1].data.field(0), dtype=np.float64).ravel()
    if str(hdr.get('ORDERING', 'RING')).strip().upper() != 'RING' or str(hdr.get('COORDSYS', 'C')).strip().upper() not in ('C', 'EQ', 'ICRS'):
        raise Refused(f'{path}: ORDERING {hdr.get("ORDERING")}, COORDSYS {hdr.get("COORDSYS")}; expected RING, equatorial')
    return v, hdr


def input_files(band, map_dir=MAP_DIR, model_dir=MODEL_DIR):
    """Paths of the files build() reads for a band, for the night plan: the map, then the sky model's two files."""
    return [os.path.join(map_dir, MAP_NAME.format(band=map_band(band)))] + [os.path.join(model_dir, f) for f in MODEL_FILES]


def read_sums(paths):
    """{file name: sha256} of files in the format of sha256sum."""
    out = {}
    for p in paths:
        with open(p) as f:
            out.update((ln.split(None, 1)[1].strip().lstrip('*'), ln.split(None, 1)[0]) for ln in f if ln.strip())
    return out


def frequency_factor(freq_hz, map_hz, model_dir=MODEL_DIR, **read):
    """Ratio of the sky model at freq_hz to the sky model at map_hz per pixel (RING order, equatorial).  The model at a
    frequency: the component maps summed with weights interpolated over log frequency (cubic), times a scale (a power law
    between the table's frequencies), as phase3/lib/hybrid/recon._lfsm.  Where the spectral index is above INDEX_MAX or the
    model at freq_hz is not positive, the index is INDEX_MAX."""
    from scipy.interpolate import interp1d
    maps, table = (read_bytes(os.path.join(model_dir, f), **read).decode() for f in MODEL_FILES)
    rows = np.array([[float(v) for v in ln.split()] for ln in table.splitlines() if ln.strip() and not ln.startswith('#')])
    maps = np.fromstring(maps, sep=' ').reshape(-1, rows.shape[1] - 2); x = np.log(rows[:, 0])

    def model(f_hz):
        y = np.log(f_hz / 1e6)
        return np.exp(interp1d(x, np.log(rows[:, 1]), kind='slinear')(y)) * (maps @ interp1d(x, rows[:, 2:], kind='cubic', axis=0)(y))
    at_map, limit = model(map_hz), (freq_hz / map_hz) ** INDEX_MAX
    if not at_map.min() > 0:
        raise Refused(f'{model_dir}: the sky model has no positive brightness everywhere at {map_hz / 1e6:.2f} MHz')
    k = model(freq_hz) / at_map
    if not np.isfinite(k).all():
        raise Refused(f'{model_dir}: the sky model has blank pixels at {freq_hz / 1e6:.2f} MHz')
    return np.maximum(k, limit) if freq_hz < map_hz else np.minimum(k, limit)


def pixel_sky(size, scale_deg, ra_deg, dec_deg):
    """(ra, dec [deg], n) of every pixel of the SIN image; NaN beyond the horizon.  Pixel size // 2 is the field center,
    x falls toward the east."""
    s = np.radians(scale_deg); j = (np.arange(size) - size // 2) * s; l, m = -j[None, :], j[:, None]
    n = np.sqrt(np.where(l * l + m * m < 1, 1 - l * l - m * m, np.nan)); d0 = np.radians(dec_deg)
    dec = np.degrees(np.arcsin(np.clip(m * np.cos(d0) + n * np.sin(d0), -1, 1)))
    ra = (ra_deg + np.degrees(np.arctan2(l + 0 * n, n * np.cos(d0) - m * np.sin(d0)))) % 360.0
    return ra, dec, n


def without_peeled_sources(sky_K, sources=tuple(PEELED)):
    """The map with each peeled source replaced by a plane fitted to the ring around it; (map, record).  sources: the names (of
    beam_response.SOURCES) of those peeled from the data that the map is for."""
    import healpy as hp
    out, ns, rec = sky_K.copy(), hp.npix2nside(sky_K.size), {}
    for name in sources:
        ra, dec = PEELED[name]
        v = hp.ang2vec(ra, dec, lonlat=True); r1, r2 = PEELED_RING_DEG
        inner = hp.query_disc(ns, v, np.radians(PEELED_DISC_DEG))
        ring = np.setdiff1d(hp.query_disc(ns, v, np.radians(r2)), hp.query_disc(ns, v, np.radians(r1)))

        def plane(i):
            a, d = hp.pix2ang(ns, i, lonlat=True)
            return np.stack([np.ones(i.size), ((a - ra + 540) % 360 - 180) * np.cos(np.radians(d)), d - dec], axis=1)
        ok = np.isfinite(out[ring])
        if ok.sum() < 100:
            raise Refused(f'{name}: the map is blank around it')
        c = np.linalg.lstsq(plane(ring[ok]), out[ring][ok], rcond=None)[0]
        rec[name] = dict(peak_K_before=float(np.nanmax(out[inner])), plane_K_at_source=float(c[0]))
        out[inner] = plane(inner) @ c
    return out, rec


def hour_beam(beam, ra, dec, n, times_iso, freq_hz):
    """Primary beam averaged over the times, at every pixel: computed on every BEAM_STEP_PX-th pixel (the beam changes over
    tens of degrees) and interpolated; 0 beyond the horizon and below the beam model's own elevation limit."""
    from scipy.ndimage import map_coordinates
    N, q = ra.shape[0], BEAM_STEP_PX; i = np.arange(0, N + q, q).clip(max=N - 1); i = np.unique(i)
    r, d = ra[np.ix_(i, i)], dec[np.ix_(i, i)]; fin = np.isfinite(r) & np.isfinite(d); c = np.zeros(r.shape)
    for t in times_iso:
        c[fin] += np.nan_to_num(beam.get_response(r[fin], d[fin], t, freq_hz)) / len(times_iso)
    y = np.interp(np.arange(N), i, np.arange(i.size)); g = np.meshgrid(y, y, indexing='ij')
    return np.where(np.isfinite(n), map_coordinates(c, g, order=1, mode='nearest'), 0.0)


def build(band, size, scale_deg, ra_deg, dec_deg, freq_hz, start, end, map_dir=MAP_DIR, model_dir=MODEL_DIR, beam=None, log=print, sha256=None):
    """dict(map, unit_K, sky, meta) of one band-hour (see OUTPUT above).  start, end: UTC of the first and last integration.
    sha256: {file name: checksum} of the map and the sky model's files (input_files); given, any other file is refused."""
    import healpy as hp
    from astropy.time import Time, TimeDelta
    t0 = time.time(); say = lambda *a: log(f'[{time.time() - t0:5.1f} s]', *a)
    a, b = Time(start, scale='utc'), Time(end, scale='utc')
    if not 0 < (b - a).sec < 2 * 3600:
        raise Refused(f'{start} ... {end} is not an hour of data')
    mb = map_band(band); path = os.path.join(map_dir, MAP_NAME.format(band=mb))
    read = dict(inputs=[], sha256=sha256)
    T, hdr = read_healpix(path, **read); map_hz = map_mean_hz(mb); say(f'{path}: nside {hp.npix2nside(T.size)}, {map_hz / 1e6:.4f} MHz')
    factor = frequency_factor(freq_hz, map_hz, model_dir, **read)
    T, peeled = without_peeled_sources(T); say('peeled sources replaced by planes')
    ra, dec, n = pixel_sky(size, scale_deg, ra_deg % 360.0, dec_deg); fin = np.isfinite(n)
    K = np.zeros((size, size)); k = np.zeros((size, size))
    K[fin] = hp.get_interp_val(T, ra[fin], dec[fin], lonlat=True); k[fin] = hp.get_interp_val(factor, ra[fin], dec[fin], lonlat=True)
    K *= k; say('map at the image\'s pixels')
    if beam is None:
        from exopipe.phase2.extractor_pb_75 import BEAM_PATH, BeamModel
        beam = BeamModel(BEAM_PATH)
    times = [(a + TimeDelta(f * (b - a).sec, format='sec')).isot for f in np.linspace(0, 1, BEAM_TIMES)]
    pb = hour_beam(beam, ra, dec, n, times, freq_hz); say(f'beam at {len(times)} times, maximum {pb.max():.3f}')
    sky = fin & (pb >= BEAM_MIN)
    if not np.isfinite(K[sky]).all() or (K[sky] < -1e20).any():
        raise Refused(f'{path}: blank pixels inside the image\'s sky')
    if not sky.any():
        raise Refused('the beam is below its limit everywhere')
    unit = np.where(sky, 2 * K_B * (freq_hz / C_LIGHT) ** 2 * np.radians(scale_deg) ** 2 / 1e-26 * pb / np.where(fin, n, 1.0), 0.0)
    meta = dict(map=os.path.basename(path), map_path=path, inputs=read['inputs'], map_source=str(hdr.get('ASTRSDIR', '')), map_freq_hz=map_hz, band=str(band),
                scale_deg=float(scale_deg), ra_deg=float(ra_deg % 360.0), dec_deg=float(dec_deg), freq_hz=float(freq_hz),
                frequency_model='Low Frequency Sky Model, 3.0 deg', frequency_factor_median=float(np.median(k[sky])),
                frequency_factor_range=[float(k[sky].min()), float(k[sky].max())],
                peeled_sources_replaced_by_plane=peeled, beam=str(getattr(beam, 'path', type(beam).__name__)), beam_times_utc=times, beam_min=BEAM_MIN,
                total_Jy=float((K * unit)[sky].sum()), mean_K=float((K * unit)[sky].sum() / unit[sky].sum()), sky_pixels=int(sky.sum()),
                made_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    say(f'total {meta["total_Jy"]:.0f} Jy and on average {meta["mean_K"]:.0f} K as the array sees it, {meta["sky_pixels"]} pixels')
    return dict(map=(K * unit).astype(np.float32), unit_K=unit.astype(np.float32), sky=sky, meta=meta)


def map_mean_hz(mhz):
    """Mean frequency of the channels of a band's map (the m-mode pipeline's record 053-clean-map-v4-fill.json): 192 channels per band, 73 MHz
    band: 75.402100 MHz."""
    from exopipe.common import phase2_config as cfg
    return CHANNEL_HZ * (1039.5 + 192 * (cfg.ALL_SUBBANDS.index(f'{mhz}MHz') - cfg.ALL_SUBBANDS.index('23MHz')))


def write(prior, out):
    """Write the .npz beside its final name, read it back, then rename."""
    if not out.endswith('.npz'):
        raise Refused(f'{out}: the name must end in .npz')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); part = f'{out[:-4]}.part{os.getpid()}.npz'
    try:
        np.savez(part, map=prior['map'], unit_K=prior['unit_K'], sky=prior['sky'], meta=json.dumps(prior['meta']))
        with np.load(part, allow_pickle=False) as z:
            if not (all(np.array_equal(z[k], prior[k]) for k in ('map', 'unit_K', 'sky')) and json.loads(str(z['meta'])) == prior['meta']):
                raise OSError(f'{part} does not read back as written')
        os.replace(part, out)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0]); p.add_argument('--band', required=True, help='subband, e.g. 73MHz')
    p.add_argument('--size', type=int, required=True, help='image size [pixels]'); p.add_argument('--scale', type=float, required=True, help='pixel [deg]')
    p.add_argument('--freq-hz', type=float, required=True, help="the image's frequency: middle of its first and last channel")
    g = p.add_mutually_exclusive_group(required=True); g.add_argument('--lst-hour', type=int, help='field center <LST>h30m00s ' + OVRO_DEC)
    g.add_argument('--center', help='field center RA,Dec [deg]'); p.add_argument('--start', required=True); p.add_argument('--end', required=True)
    p.add_argument('--map-dir', default=MAP_DIR); p.add_argument('--sha256sums', nargs='+', help='files of sha256sum: refuse any input that is not in them'); p.add_argument('--out', required=True); a = p.parse_args(argv)
    if a.center:
        ra, dec = (float(v) for v in a.center.split(','))
    else:
        from astropy.coordinates import Angle
        ra, dec = 15.0 * (a.lst_hour + 0.5), float(Angle(OVRO_DEC).deg)
    try:
        write(build(a.band, a.size, a.scale, ra, dec, a.freq_hz, a.start, a.end, map_dir=a.map_dir,
                    sha256=read_sums(a.sha256sums) if a.sha256sums else None), a.out)
    except Refused as e:
        print(f'REFUSED: {e}', file=sys.stderr); return 3
    print(f'written {a.out}'); return 0


if __name__ == '__main__':
    sys.exit(main())
