"""Starting map of the hourly image's large-scale step (exopipe/phase1/sky_prior.py), on small synthetic HEALPix maps: position
and orientation against astropy's projection, brightness units, the band rule (36 MHz map, scaled per pixel by the sky model,
below 36 MHz; same band above), peeled sources, refusals and the file.  Runs as a script or under pytest; needs healpy, no archive data."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.phase1 import sky_prior as S                                                             # noqa: E402

NS, SIZE, SCALE = 256, 361, 0.45
RA, DEC, T0, T1 = 112.5, 37.215849, '2025-01-10T07:32:43', '2025-01-10T08:32:25'


class FlatBeam:
    """1 above 10 degrees from the horizon of the field center at the middle time, a function of time only when asked."""
    path = 'flat test beam'

    def __init__(self, per_time=None):
        self.per_time, self.calls = per_time, 0

    def get_response(self, ra, dec, t, freq):
        self.calls += 1
        d, d0, h = np.radians(dec), np.radians(DEC), np.radians(ra - RA)
        n = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(h)
        return np.where(n > np.sin(np.radians(10)), 1.0 if self.per_time is None else self.per_time[self.calls - 1], np.nan)


def write_map(folder, mhz, values, **cards):
    from astropy.io import fits
    h = fits.BinTableHDU.from_columns([fits.Column(name='T', format='E', array=values.astype(np.float32), unit='K')])
    for k, v in dict(PIXTYPE='HEALPIX', ORDERING='RING', COORDSYS='C', NSIDE=NS, **cards).items():
        h.header[k] = v
    fits.HDUList([fits.PrimaryHDU(), h]).writeto(os.path.join(folder, S.MAP_NAME.format(band=mhz)), overwrite=True)


def sky_model(folder, beta, second=None):
    """A synthetic sky model that follows one spectral index, 2000 K at 38 MHz, as the real files' text.  second: (map of a
    second component, its weight per frequency)."""
    import healpy as hp
    f = np.array([10.0, 22.0, 40.0, 50.0, 60.0, 70.0, 80.0, 408.0]); m = np.zeros((hp.nside2npix(32), 3)); m[:, 0] = 1.0
    w = np.zeros((f.size, 3)); w[:, 0] = 1.0
    if second is not None:
        m[:, 1] = second[0]; w[:, 1] = [second[1](v) for v in f]
    np.savetxt(os.path.join(folder, S.MODEL_FILES[0]), m, fmt='%12.6f')
    with open(os.path.join(folder, S.MODEL_FILES[1]), 'w') as o:
        o.write('#45.0 9.9 9.9 9.9 9.9\n' + ''.join(f'{v} {2000.0 * (v / 38.0) ** beta!r} {" ".join(map(repr, map(float, r)))}\n' for v, r in zip(f, w)))
    return folder


def refused(f, word):
    try:
        f()
    except S.Refused as e:
        assert word in str(e), (word, str(e)); return
    raise AssertionError(f'not refused ({word})')


def world(tmp, beta=-2.5, base=1000.0, mhz=(36, 73)):
    import healpy as hp
    m = np.full(hp.nside2npix(NS), base)
    for f in mhz:
        write_map(tmp, f, m)
    return m, sky_model(tmp, beta)


def test_position_and_orientation():
    """A 3-degree source at a known RA, Dec lands where astropy's SIN projection puts it."""
    import healpy as hp
    from astropy.wcs import WCS
    w = WCS(naxis=2); w.wcs.ctype = ['RA---SIN', 'DEC--SIN']; w.wcs.crval = [RA, DEC]; w.wcs.cdelt = [-SCALE, SCALE]; w.wcs.crpix = [SIZE // 2 + 1] * 2
    with tempfile.TemporaryDirectory() as tmp:
        m, lf = world(tmp); a, d = hp.pix2ang(NS, np.arange(m.size), lonlat=True)
        for ra, dec in ((140.0, 20.0), (80.0, 55.0)):
            c = np.sin(np.radians(d)) * np.sin(np.radians(dec)) + np.cos(np.radians(d)) * np.cos(np.radians(dec)) * np.cos(np.radians(a - ra))
            write_map(tmp, 73, 1000.0 + 5000 * np.exp(-0.5 * (np.degrees(np.arccos(np.clip(c, -1, 1))) / 1.3) ** 2))
            p = S.build('73MHz', SIZE, SCALE, RA, DEC, S.map_mean_hz(73), T0, T1, map_dir=tmp, model_dir=lf, beam=FlatBeam(), log=lambda *x: None)
            T = np.where(p['sky'], p['map'] / np.where(p['sky'], p['unit_K'], 1), 0) - 1000 * p['sky']; T[T < 500] = 0
            y, x = (float((g * T).sum() / T.sum()) for g in np.indices(T.shape)); wx, wy = w.all_world2pix(ra, dec, 0)
            assert abs(x - wx) < 0.1 and abs(y - wy) < 0.1, (x, wx, y, wy)


def test_units_and_hour_beam():
    """1 K gives 2 k nu^2 / c^2 times the pixel's solid angle, times the mean of the hour's beams."""
    f = S.map_mean_hz(73); g = [0.2, 0.4, 0.6, 0.8, 0.6, 0.4, 0.4]
    with tempfile.TemporaryDirectory() as tmp:
        _, lf = world(tmp); b = FlatBeam(g)
        p = S.build('73MHz', SIZE, SCALE, RA, DEC, f, T0, T1, map_dir=tmp, model_dir=lf, beam=b, log=lambda *x: None); c = SIZE // 2
        want = 2 * 1.380649e-23 * (f / 2.99792458e8) ** 2 * np.radians(SCALE) ** 2 * 1e26 * np.mean(g)
        assert b.calls == 7 and abs(p['unit_K'][c, c] / want - 1) < 1e-5
        n = np.sqrt(1 - (100 * np.radians(SCALE)) ** 2); assert abs(p['unit_K'][c, c + 100] * n / want - 1) < 1e-4
        assert np.allclose(p['map'][p['sky']], 1000 * p['unit_K'][p['sky']], rtol=1e-4) and not p['map'][~p['sky']].any() and not p['sky'][0, 0]
        assert abs(p['meta']['mean_K'] / 1000 - 1) < 1e-4
        assert p['meta']['beam_times_utc'][0].startswith(T0) and p['meta']['beam_times_utc'][-1].startswith(T1)


def test_band_rule():
    """Below 36 MHz the 36 MHz map with the sky model's ratio; from 36 MHz the band's own map, unscaled at its own frequency."""
    assert [S.map_band(b) for b in ('18MHz', '32MHz', '36MHz', '41MHz', '82MHz')] == [36, 36, 36, 41, 82]
    assert abs(S.map_mean_hz(73) - 75402099.609375) < 1 and abs(S.map_mean_hz(36) - 38652099.609375) < 1
    refused(lambda: S.map_band('45MHz'), 'no filled'); refused(lambda: S.map_band('13MHz'), 'not been tested')
    assert S.image_frequency(73.1e6, 77.7e6) == 75.4e6
    with tempfile.TemporaryDirectory() as tmp:
        _, lf = world(tmp, beta=-2.4); q = lambda band, f: S.build(band, SIZE, SCALE, RA, DEC, f, T0, T1, map_dir=tmp, model_dir=lf, beam=FlatBeam(), log=lambda *x: None)
        lo = q('23MHz', 24.87e6); r = np.median(lo['map'][lo['sky']] / lo['unit_K'][lo['sky']])
        want = (24.87e6 / S.map_mean_hz(36)) ** -2.4; assert abs(r / (1000 * want) - 1) < 1e-4
        assert abs(lo['meta']['frequency_factor_median'] / want - 1) < 1e-4 and np.allclose(lo['meta']['frequency_factor_range'], want, rtol=1e-4)
        assert lo['meta']['map'] == S.MAP_NAME.format(band=36)
        refused(lambda: q('46MHz', 47.8e6), 'no map')                         # the same band's map is missing: nothing takes its place


def test_scaling_per_pixel():
    """Each pixel is scaled with the model's own ratio there: a component that is stronger at low frequencies in half the sky."""
    import healpy as hp
    with tempfile.TemporaryDirectory() as tmp:
        world(tmp, beta=-2.4); a, d = hp.pix2ang(32, np.arange(hp.nside2npix(32)), lonlat=True); half = (d > 40).astype(float)
        sky_model(tmp, -2.4, (half, lambda f: 0.3 if f < 30 else 0.0))
        f, f0 = 22e6, S.map_mean_hz(36); k = S.frequency_factor(f, f0, tmp); flat = (f / f0) ** -2.4
        assert np.allclose(k[half == 0], flat, rtol=1e-6) and np.allclose(S.frequency_factor(f0, f0, tmp), 1.0, rtol=1e-12)
        north = k[half == 1] / flat; assert np.ptp(north) < 1e-6 and 1.2 < north[0] < 1.4
        p = S.build('23MHz', SIZE, SCALE, RA, DEC, f, T0, T1, map_dir=tmp, model_dir=tmp, beam=FlatBeam(), log=lambda *x: None)
        ra, dec, n = S.pixel_sky(SIZE, SCALE, RA, DEC); t = np.divide(p['map'], p['unit_K'], out=np.zeros_like(p['map']), where=p['sky'])
        assert np.allclose(t[p['sky'] & (dec < 35)], 1000 * flat, rtol=1e-4) and np.allclose(t[p['sky'] & (dec > 45)], 1000 * flat * north[0], rtol=1e-4)
        limit = (f / f0) ** S.INDEX_MAX                       # the model negative at the image's frequency only; flatter than the limit, above and below
        sky_model(tmp, -2.4, (half, lambda f: -1.5 if f < 30 else 0.0)); k = S.frequency_factor(f, f0, tmp)
        assert np.allclose(k[half == 1], limit, rtol=1e-12) and np.allclose(k[half == 0], flat, rtol=1e-6)
        sky_model(tmp, -1.0); assert np.allclose([S.frequency_factor(v, f0, tmp).mean() / (v / f0) ** S.INDEX_MAX for v in (f, 45e6)], 1.0, rtol=1e-12)
        sky_model(tmp, -2.4, (half, lambda f: -1.5)); refused(lambda: S.frequency_factor(f, f0, tmp), 'no positive brightness')


def test_peeled_sources_are_removed():
    """A bright Vir A becomes the brightness around it."""
    import healpy as hp
    with tempfile.TemporaryDirectory() as tmp:
        m, lf = world(tmp); v = hp.ang2vec(*S.PEELED['Vir A'], lonlat=True); m[hp.query_disc(NS, v, np.radians(1))] = 50000.0
        out, rec = S.without_peeled_sources(m)
        assert abs(out - 1000).max() < 1 and rec['Vir A']['peak_K_before'] == 50000 and abs(rec['Vir A']['plane_K_at_source'] - 1000) < 1
        assert set(rec) == {'Cyg A', 'Cas A', 'Tau A', 'Vir A', 'Her A', 'Hya A', 'Per B'}


def test_build_removes_peeled_sources():
    """build() itself: a source at Tau A is not in the hour's map; emission 4 deg from it stays."""
    import healpy as hp
    with tempfile.TemporaryDirectory() as tmp:
        m, lf = world(tmp); q = lambda: S.build('73MHz', SIZE, SCALE, RA, DEC, S.map_mean_hz(73), T0, T1, map_dir=tmp, model_dir=lf, beam=FlatBeam(), log=lambda *x: None)
        flat = q(); ra, dec = S.PEELED['Tau A']; b = m.copy()
        b[hp.query_disc(NS, hp.ang2vec(ra, dec, lonlat=True), np.radians(0.7))] = 50000.0; write_map(tmp, 73, b); p = q()
        assert abs(p['map'] / np.where(p['sky'], flat['map'], 1) - p['sky']).max() < 1e-3 and p['meta']['peeled_sources_replaced_by_plane']['Tau A']['peak_K_before'] == 50000
        b[hp.query_disc(NS, hp.ang2vec(ra, dec + 4, lonlat=True), np.radians(0.7))] = 50000.0; write_map(tmp, 73, b); assert q()['meta']['total_Jy'] > 1.004 * flat['meta']['total_Jy']


def test_checksums():
    """The file names its inputs with their sha256; a changed or unlisted input is refused when checksums are given."""
    import hashlib
    with tempfile.TemporaryDirectory() as tmp:
        _, lf = world(tmp); f = S.map_mean_hz(73); files = S.input_files('73MHz', tmp, lf)
        assert [os.path.basename(p) for p in files] == [S.MAP_NAME.format(band=73), *S.MODEL_FILES]
        with open(os.path.join(tmp, 'SUMS'), 'w') as o:
            for p in files:
                with open(p, 'rb') as g:
                    o.write(f'{hashlib.sha256(g.read()).hexdigest()}  {os.path.basename(p)}\n')
        sums = S.read_sums([os.path.join(tmp, 'SUMS')])
        q = lambda s: S.build('73MHz', SIZE, SCALE, RA, DEC, f, T0, T1, map_dir=tmp, model_dir=lf, beam=FlatBeam(), log=lambda *x: None, sha256=s)
        assert q(sums)['meta']['inputs'] == [dict(path=p, sha256=sums[os.path.basename(p)]) for p in files] == q(None)['meta']['inputs']
        refused(lambda: q({k: v for k, v in sums.items() if k != S.MODEL_FILES[1]}), 'not listed')
        write_map(tmp, 73, np.full(12 * NS ** 2, 1001.0)); refused(lambda: q(sums), 'expected ' + sums[S.MAP_NAME.format(band=73)])


def test_refusals():
    """Blank pixels in the image's sky, a map in other coordinates, and times that are not one hour."""
    import healpy as hp
    with tempfile.TemporaryDirectory() as tmp:
        m, lf = world(tmp); q = lambda t1=T1: S.build('73MHz', SIZE, SCALE, RA, DEC, 75.4e6, T0, t1, map_dir=tmp, model_dir=lf, beam=FlatBeam(), log=lambda *x: None)
        for blank in (np.nan, -1.6375e30):
            b = m.copy(); b[hp.query_disc(NS, hp.ang2vec(120, 30, lonlat=True), np.radians(3))] = blank; write_map(tmp, 73, b); refused(q, 'blank')
        from astropy.io import fits
        write_map(tmp, 73, m); p = os.path.join(tmp, S.MAP_NAME.format(band=73)); fits.setval(p, 'COORDSYS', value='G', ext=1); refused(q, 'equatorial')
        write_map(tmp, 73, m); fits.setval(p, 'ORDERING', value='NESTED', ext=1); refused(q, 'RING')
        write_map(tmp, 73, m); refused(lambda: q(T0), 'not an hour')


def test_file():
    """The written file holds the four entries the imager reads and leaves no partial file."""
    with tempfile.TemporaryDirectory() as tmp:
        _, lf = world(tmp); p = S.build('73MHz', SIZE, SCALE, RA + 360, DEC, 75.4e6, T0, T1, map_dir=tmp, model_dir=lf, beam=FlatBeam(), log=lambda *x: None)
        out = S.write(p, os.path.join(tmp, 'new', 'prior.npz')); assert os.listdir(os.path.dirname(out)) == ['prior.npz']
        with np.load(out, allow_pickle=False) as z:
            m = json.loads(str(z['meta'])); assert set(z.files) == {'map', 'unit_K', 'sky', 'meta'} and z['map'].dtype == np.float32 and z['sky'].dtype == bool
        assert m['ra_deg'] == RA and m['scale_deg'] == SCALE and m['freq_hz'] == 75.4e6 and m['dec_deg'] == DEC
        refused(lambda: S.write(p, os.path.join(tmp, 'prior.fits')), '.npz')


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t(); print('PASS', t.__name__)
    print(f'{len(tests)} passed')
