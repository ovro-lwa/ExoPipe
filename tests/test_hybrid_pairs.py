#!/usr/bin/env python3
"""Tests of lib/hybrid/pairs.py (false compact sources of a reconstruction): data-free, some seconds.

    /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_hybrid_pairs.py

T1 a row of components of opposite sign that the PSF does not see is taken out, the source it runs through keeps its flux, a real source elsewhere
   and everything away from the row stay, and model (x) PSF + residual is unchanged.
T2 a real pair of unlike neighbors that the data hold (the co-add shows it) is left alone.
   In both the large scales that a hybrid takes stay the old reconstruction's, also at a source with negative remains.
T3 the test on the image: a compact peak of either sign that the co-add does not have is refused, a sidelobe at 3% of a bright source is not.
T6 the second CLEAN has positive components only; an old image that changed since its record is refused.
T7 the pass of a new reconstruction (recon.recon_variant) and of one taken over goes through the gate; --judge refuses another run's file, a link, a record
   without tests, a cell that is not there, and does the other cells after a fault.
T5 a flux near a strong source or a region that is neither the co-add's nor the old reconstruction's is refused; one that agrees with either is not.
T4 the limit rises with the co-add's own values near a source and falls back to the noise away from it.
"""
import json
import os
import sys
import tempfile

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.phase3.lib.hybrid import pairs as PR                                          # noqa: E402
from exopipe.phase3.lib.hybrid import recon as REC                                         # noqa: E402
from exopipe.phase3.lib.hybrid.common import HOUR_GEN, lowpass                             # noqa: E402
from exopipe.phase3.lib.install.steps_common import md5                                    # noqa: E402

REC.bind()
N, CD, BEAM = 256, 0.1, 4.0                       # pixels, degrees, beam width in pixels


def header():
    h = fits.Header()
    for k, v in dict(NAXIS=2, NAXIS1=N, NAXIS2=N, CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=100.0, CRVAL2=37.0, CRPIX1=N / 2 + 1, CRPIX2=N / 2 + 1,
                     CDELT1=-CD, CDELT2=CD, CUNIT1='deg', CUNIT2='deg', BMAJ=BEAM * CD, BMIN=BEAM * CD, BPA=0.0).items():
        h[k] = v
    return h


def disk_psf(n=2 * N + 1, short=1.0):
    """The PSF of a uniform disk of baselines: nothing finer than its longest baseline, a period of 6.7 pixels; `short` = the weight of the
    baselines with periods above 12 pixels."""
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing='ij')
    u = np.hypot(fy, fx)
    p = np.fft.fftshift(np.fft.ifft2(np.where(u < 1 / 12, short, 1.0) * (u < 0.6 / BEAM)).real)
    return p / p.max()


def comb():
    """Components of opposite sign along row 128 with a period of 5 pixels, as at LST 07h 18 MHz."""
    k, x = np.zeros((N, N)), np.arange(-32, 33)
    k[128, 128 + x] = 60 * np.cos(2 * np.pi * x / 5) * np.exp(-0.5 * (x / 10) ** 2)
    return k


def case(row=True, short=1.0):
    """(arrays, PSF, beam, co-add, header, image): a 40 Jy source at (128, 128), 10 Jy at (60, 60) and, along row 128, the comb."""
    h, P, rng = header(), disk_psf(short=short), np.random.RandomState(3)
    beam = REC.beam_image(h, (N, N))
    true = np.zeros((N, N))
    true[128, 128], true[60, 60] = 40, 10
    noise = REC.conv_kernel(rng.normal(0, 0.3, (N, N)), P)
    dirty = REC.conv_kernel(true, P) + noise
    K = true.copy()
    if row:
        K += comb()
    R = dirty - REC.conv_kernel(K, P)
    a = dict(model=K, final_residual=R, clean_residual=R.copy(), compact_restored=REC.conv_kernel(K, beam, N // 2, N // 2))
    return a, P, beam, REC.conv_kernel(true, beam, N // 2, N // 2) + noise, h, a['compact_restored'] + R


def test_row_is_taken_out():
    a, P, beam, master, h, image = case()
    # the premise: the Gaussian beam responds to the comb, the PSF does not
    assert np.abs(REC.conv_kernel(comb(), beam, N // 2, N // 2)).max() > 8 * np.abs(REC.conv_kernel(comb(), P)).max()
    b, change, regions = PR.corrected(a, P, beam, master, h)
    new = image + change
    assert len(regions) >= 1 and all(abs(g['y'] - 128) <= PR.BOX for g in regions)
    was, now = np.abs(image - master)[118:139, 90:167].max(), np.abs(new - master)[118:139, 90:167].max()
    assert was > 20 and now < 0.05 * was, (was, now)       # in this small image the row's period is 115 wavelengths, just inside the filter's end
    assert abs(new[128, 128] - master[128, 128]) < 1 and b['model'].min() > -0.5             # weak ends of the row, outside its region
    assert np.abs(b['model'] - a['model'])[:100].max() < 0.05 and np.abs(new - image)[40:80, 40:80].max() < 1.0
    total = lambda d: REC.conv_kernel(d['model'], P) + d['final_residual']
    assert np.abs(total(b) - total(a)).max() < 1e-6
    assert np.abs(REC.conv_kernel(b['model'], beam, N // 2, N // 2) + b['final_residual'] - new).max() < 1e-6


def test_large_scales_stay():
    """A partly subtracted source: the positive components that replace a row around it hold more flux than the old model, because the negative
    remains stay in the residual. The scales that the hybrid takes from a reconstruction do not get that excess."""
    a, P, beam, master, h, image = case(short=0.2)
    hole = -4.0 * (np.abs(np.hypot(*(np.indices((N, N)) - 128)) - 6) < 1)               # a ring of negative remains, CLEANed as such
    ring = REC.conv_kernel(hole, beam, N // 2, N // 2)
    a['model'], a['compact_restored'], image, master = a['model'] + hole, a['compact_restored'] + ring, image + ring, master + ring
    b, change, regions = PR.corrected(a, P, beam, master, h)
    wide = lambda d: np.abs(lowpass(d, abs(h['CDELT1']))).max()
    try:
        PR.lowpass = lambda d, cd, scale: np.zeros(d.shape)
        plain = PR.corrected(a, P, beam, master, h)[1]
    finally:
        PR.lowpass = lowpass
    assert regions and np.abs(change).max() > 20 and wide(plain) > 0.5
    assert max(wide(d) for d in (change, b['final_residual'] - a['final_residual'], b['clean_residual'] - a['clean_residual'])) < 0.01


def test_what_the_data_hold_stays():
    a, P, beam, master, h, image = case(row=False)
    a['model'][60, 63] = -3                       # an over-subtracted neighbor: opposite signs, but its response is within the data
    a['final_residual'] = a['final_residual'] + 3 * np.roll(P, (60 - N, 63 - N), (0, 1))[:N, :N]
    b, change, regions = PR.corrected(a, P, beam, master, h)
    assert regions == [] and (change == 0).all() and (b['model'] == a['model']).all()


def test_absent_peak_is_refused():
    _, _, beam, master, h, _ = case(row=False)
    s = PR.noise(master)
    assert PR.test_absent_peaks(master, master, h, 'same')['verdict'] == 'pass'
    lobe = master + 0.03 * 40 * np.roll(beam, (12, 12), (0, 1))
    assert PR.test_absent_peaks(lobe, master, h, 'sidelobe')['verdict'] == 'pass'
    at = PR.MAX_EXCESS * PR.EXCESS[0] * s                  # the limit away from every source, Jy/beam
    assert PR.test_absent_peaks(master + 0.8 * at * np.roll(beam, (-50, 30), (0, 1)), master, h, 'below the limit')['verdict'] == 'pass'
    for sign in (1, -1):
        bad = master + sign * 1.2 * at * np.roll(beam, (-50, 30), (0, 1))
        try:
            PR.test_absent_peaks(bad, master, h, 'false source')
        except REC.ReconRefusal as e:
            assert 'compact peak that the co-add does not have' in str(e)
        else:
            raise AssertionError('not refused')
        q = PR.absent_peaks(bad, master, h)['rows'][0]
        assert np.sign(q['excess_jy_beam']) == sign and abs(abs(q['excess_jy_beam']) - 1.2 * at) < 0.15 * at


def test_a_measurement_in_other_units_has_no_verdict():
    good = dict(rows=[dict(of_limit=0.1)], noise_jy_beam=0.1)
    for judged, limits in ((PR.judged_peaks, PR.peak_limits()), (PR.judged_flux, PR.flux_limits())):
        assert judged(dict(good, limits=limits), 'x')['verdict'] == 'pass'
        try:
            judged(dict(good, limits=dict(limits, elevation_deg=45)), 'x')
        except REC.ReconRefusal as e:
            assert 'units' in str(e)
        else:
            raise AssertionError('judged')


def low_field(target_elevation):
    """(header, y, x): a field 5 degrees across at the horizon, whose pixel (y, x) is this many degrees above it."""
    h, cd = header(), 0.02
    h['CDELT1'], h['CDELT2'], h['BMAJ'], h['BMIN'] = -cd, cd, BEAM * cd, BEAM * cd
    h['CRPIX1'] = 129 - round(np.degrees(np.cos(np.radians(PR.ELEVATION_DEG))) / cd)       # the cut is at pixel 128
    return h, 128, int(round(h['CRPIX1'] - 1 + np.degrees(np.cos(np.radians(target_elevation))) / cd))


def test_elevation_cut():
    y, x = np.indices((N, N))
    for deg, seen in ((PR.ELEVATION_DEG + 3, True), (PR.ELEVATION_DEG - 3, False)):
        h, j, i = low_field(deg)
        master = np.random.default_rng(1).normal(0, 0.2, (N, N))
        bad = master + 60 * np.exp(-0.5 * np.hypot(y - j, x - i) ** 2 / (BEAM / 2.3548) ** 2)
        t, f = PR.absent_peaks(bad, master, h), PR.source_fluxes(bad, master, master, h, [dict(y=j, x=i)])
        assert (t['verdict'] == 'fail') == seen, (deg, t['rows'][0])
        assert ('region' in {q['at'] for q in f['rows']}) == seen, (deg, f)


def test_second_clean_is_positive():
    P, beam = disk_psf(), REC.beam_image(header(), (N, N))
    true = np.zeros((N, N))
    true[128, 128], true[128, 138] = 40, -40
    take = np.zeros((N, N), bool)
    take[118:139, 118:149] = True
    c = PR.positive_clean(REC.conv_kernel(true, P) + np.random.default_rng(2).normal(0, 0.3, (N, N)), P, take)
    assert c.min() == 0 and c.max() > 5 and c[~take].max() == 0


class Run:
    """A run with the cell 06h 78 MHz: images of a field with Cygnus A in the middle and records whose tests are measured, not judged."""
    CELL, PEAK, FLUX = '06h_78MHz', dict(ra=1.0, dec=2.0, excess_jy_beam=3.0, coadd_peak_jy_beam=1.0), dict(at='strong source')

    def __init__(self, d):
        self.d, self.h = d, header()
        self.h['CRVAL1'], self.h['CRVAL2'] = 299.868, 40.734
        r = np.hypot(*(np.indices((N, N)) - 128))
        self.master = (np.random.default_rng(1).normal(0, 0.2, (N, N)) + 50 * np.exp(-0.5 * r ** 2 / (BEAM / 2.3548) ** 2)).astype('f4')
        self.broad, self.point = 20 * np.exp(-0.5 * r ** 2 / 4), 20 * np.exp(-0.5 * np.hypot(*(np.indices((N, N)) - 60)) ** 2 / (BEAM / 2.3548) ** 2)
        os.makedirs(f'{d}/{self.CELL}/inputs')
        for v in ('R075', 'R0'):
            fits.writeto(f'{d}/{self.CELL}/inputs/I_deep_NoTaper_{v}_78MHz.fits', self.master, self.h)
        fits.writeto(f'{d}/base.fits', self.master, self.h)

    def file(self, name, a, gen=None):
        h = self.h.copy()
        if gen:
            h['LSRGEN'] = gen
        fits.writeto(f'{self.d}/{name}', np.asarray(a, 'f4'), h, overwrite=True)
        return dict(path=f'{self.d}/{name}', md5=md5(f'{self.d}/{name}'))

    def measured(self, peak=0.1, blob=0.0, flux=0.1):
        """A record of hour_scales before the limits were set."""
        return dict(pairs=[], hours=[1], test_absent_peaks=dict(rows=[dict(self.PEAK, of_limit=peak)], noise_jy_beam=0.1, limits=PR.peak_limits(), max_of_limit=1e9, verdict='pass'),
                    test_blobs=dict(rows=[dict(blob_jy_taper_beam=blob)], limit=1e9, verdict='pass'),
                    test_source_flux=dict(rows=[dict(self.FLUX, of_limit=flux)], limits=PR.flux_limits(), max_of_limit=1e9, verdict='pass'),
                    base_reconstruction=dict(path=f'{self.d}/base.fits', md5=md5(f'{self.d}/base.fits')))

    def write(self, rec, image=None, cell=None):
        c = cell or self.CELL
        os.makedirs(f'{self.d}/{c}', exist_ok=True)
        for v in ('R075', 'R0'):
            p = f'{self.d}/{c}/{v}_lsrecon.json'
            if os.path.lexists(p):
                os.remove(p)
            with open(p, 'w') as f:
                json.dump(dict(rec, product=self.file(f'{c}/I_deep_NoTaper_{v}_lsrecon_78MHz.fits', self.master if image is None else image)), f)

    def read(self, v='R0', kind='lsrecon'):
        with open(f'{self.d}/{self.CELL}/{v}_{kind}.json') as f:
            return json.load(f)

    def refuses(self, word, cell=None):
        try:
            PR.judge(self.d, cell or self.CELL)
        except (RuntimeError, OSError) as e:
            assert word in str(e), (word, str(e)[:300])
        else:
            raise AssertionError(f'passed: {word}')


def test_judge_applies_the_limits_to_a_measured_cell():
    from exopipe.phase3.lib.hybrid import hour_scales as HS
    with tempfile.TemporaryDirectory() as d:
        r = Run(d)
        assert PR.unjudged(r.measured())          # measured only: the wideband and hybrid stages refuse it
        r.write(r.measured(0.99 * PR.MAX_EXCESS, -0.99 * HS.MAX_BLOB, 0.99 * PR.MAX_FLUX))
        PR.judge(d, r.CELL)
        assert not PR.unjudged(r.read())
        nan = float('nan')
        for bad, word in ((dict(peak=1.01 * PR.MAX_EXCESS), 'compact peak'), (dict(blob=-1.01 * HS.MAX_BLOB), 'blob'), (dict(flux=1.01 * PR.MAX_FLUX), 'flux of neither'),
                          (dict(peak=nan), 'compact peak'), (dict(blob=nan), 'blob'), (dict(flux=nan), 'flux of neither')):
            r.write(r.measured(**bad))
            r.refuses(word)
            assert PR.unjudged(r.read())
        for k, word in (('test_blobs', 'no place measured'), ('test_source_flux', 'at 0 places')):              # a test that looked nowhere
            rec = r.measured()
            rec[k]['rows'] = []
            r.write(rec)
            r.refuses(word)


def test_judge_measures_again_in_other_units():
    """Numbers measured in other units are no verdict; the images are there, so they are measured again."""
    with tempfile.TemporaryDirectory() as d:
        r = Run(d)
        for k in ('test_absent_peaks', 'test_source_flux'):
            rec = r.measured(0.0, 0.0, 0.0)
            rec[k].update(limits=dict(rec[k]['limits'], elevation_deg=45), max_of_limit=dict(test_absent_peaks=PR.MAX_EXCESS, test_source_flux=PR.MAX_FLUX)[k])
            assert PR.unjudged(rec)
            r.write(rec, r.master + (r.point if k == 'test_absent_peaks' else r.broad))
            r.refuses('compact peak' if k == 'test_absent_peaks' else 'flux of neither')
            r.write(rec)
            PR.judge(d, r.CELL)
            assert not PR.unjudged(r.read())
        rec = r.measured()
        del rec['base_reconstruction'], rec['test_source_flux']                     # a new reconstruction: its image before the correction is not kept
        r.write(rec)
        r.refuses('make the reconstruction again')


def test_judge_takes_only_the_records_own_files():
    with tempfile.TemporaryDirectory() as d:
        r = Run(d)
        r.write(r.measured())
        fits.writeto(f'{d}/{r.CELL}/I_deep_NoTaper_R0_lsrecon_78MHz.fits', r.master + r.broad, r.h, overwrite=True)
        r.refuses('another md5')
        r.write(r.measured())
        r.write(dict(r.measured()), cell='07h_78MHz')                               # the records of one cell, copied beside the images of another
        for v in ('R075', 'R0'):
            os.replace(f'{d}/{r.CELL}/{v}_lsrecon.json', f'{d}/07h_78MHz/{v}_lsrecon.json')
        r.refuses('not beside it', '07h_78MHz')
        fits.writeto(f'{d}/base.fits', r.master + 1, r.h, overwrite=True)
        rec = dict(r.measured(), base_reconstruction=dict(path=f'{d}/base.fits', md5='0' * 32))
        del rec['test_source_flux']
        r.write(rec)
        r.refuses('changed since')
        os.symlink(f'{d}/{r.CELL}', f'{d}/08h_78MHz')
        r.refuses('no folder of this run', '08h_78MHz')
        for name in ('08h_Bleu', '99h_Full', '99h_78MHz'):
            r.refuses('no folder of this run', name)
        os.makedirs(f'{d}/08h_Blue')
        r.refuses('nothing to judge', '08h_Blue')
        os.makedirs(f'{d}/09h_78MHz')
        os.symlink(f'{d}/{r.CELL}/R075_lsrecon.json', f'{d}/09h_78MHz/R075_lsrecon.json')
        r.refuses("is an older run's", '09h_78MHz')
        os.makedirs(f'{d}/10h_78MHz')
        r.refuses('No such file', '10h_78MHz')      # a subband without its record is not passed over
        r.write(r.measured())
        assert PR.main(['--judge', d, '08h_Bleu', r.CELL]) == 2 and not PR.unjudged(r.read())
        assert PR.main(['--judge', d, r.CELL]) == 0


def test_a_reconstruction_taken_over():
    """Without a mark it has no verdict; with it, it is measured against the co-add and judged as any other."""
    with tempfile.TemporaryDirectory() as d:
        r = Run(d)
        rec = dict(generation='lsrecon-v3-horizon-grad')
        assert PR.unjudged(rec) and PR.unjudged(dict(rec, taken_over=dict(record='x', md5='y')))
        r.write(rec)
        r.refuses('no mark that it was taken over')
        rec['taken_over'] = dict(record='x', md5='y')
        r.write(rec)
        assert '(taken over)' in PR.judge(d, r.CELL)
        assert not PR.unjudged(r.read()) and r.read()['test_source_flux']['rows'][0]['at'] == 'strong source'
        r.write(rec, r.master + r.broad)
        r.refuses('flux of neither')


def test_a_new_reconstruction_passes_the_gate():
    """recon.recon_variant with a CLEAN whose model has a false row at a source: the row goes, the flux is judged against the image before that, and the
    record passes the gate of the wideband and hybrid stages. Not here: the CLEAN itself, the step, the sky map and the files' cards."""
    from unittest import mock
    from exopipe.phase3.steps import hybrid as ST
    a, P, beam, master, h, image = case()
    h['CRVAL1'], h['CRVAL2'] = 299.868, 40.734    # Cygnus A at the row's source
    halo = 20 * np.exp(-0.5 * np.hypot(*(np.indices((N, N)) - 128)) ** 2 / 2.5 ** 2)              # what the CLEAN image has there and the co-add has not: not the
    a['final_residual'], image = a['final_residual'] + halo, image + halo                        # correction's doing, the test does not count it
    assert PR.source_fluxes(image, master, master, h, [])['rows'][0]['of_limit'] > 1.2
    with tempfile.TemporaryDirectory() as d:
        wd = f'{d}/18h_78MHz'
        os.makedirs(f'{wd}/inputs')
        fits.writeto(f'{wd}/inputs/I_deep_NoTaper_R075_78MHz.fits', master.astype('f4'), h)
        for k in ('dirty_stack', 'dirty_halfA', 'dirty_halfB', 'psf_stack'):
            fits.writeto(f'{wd}/R075_{k}.fits', np.zeros((N, N), 'f4') + (k == 'psf_stack'), h)
        fits.writeto(f'{d}/psf2x.fits', P.astype('f4'), h)
        with open(f'{wd}/R075_stack.json', 'w') as f:
            json.dump(dict(inputs={}, test_stack_rebuild={}, span={}), f)
        everywhere = np.ones((N, N), bool)
        kept = PR.corrected
        for damage in (0, -30):                   # Jy given to the source by a faulty correction
            def corrected(*x):
                b, change, regions = kept(*x)
                return b, change - damage * beam, regions
            stand = dict(test_field_center=lambda *x: {}, test_psf2x=lambda *x: {}, splice_psf=lambda *x: P, prior_scale_limits=lambda *x: (0, 1), masters_of=lambda *x: [],
                         diffuse_prior=lambda *x, **k: (np.zeros((N, N)), everywhere.copy(), everywhere.copy(), dict(sky_map=REC.SKY_MAP)),
                         prior_scale=lambda *x: dict(scale=1.0, rms=0.0, data_rms=1.0), test_prior_fit=lambda *x: {}, half_stack_noise=lambda *x: 0.1,
                         idclean=lambda *x, **k: (a['model'], np.zeros((N, N)), a['final_residual'], image, dict(components=1, residual_rms_in_mask=0.0)),
                         ls_step=lambda I, *x: (I, np.zeros((N, N)), dict(cg_iterations=0)), test_compact_sources=lambda *x: {}, test_large_scale_level=lambda *x: {},
                         write_master=lambda *x: dict(path='', md5=''), write_pbcorr_split=lambda *x: {})
            with mock.patch.multiple(REC, **stand), mock.patch.object(PR, 'corrected', corrected):
                try:
                    rec = REC.recon_variant('18h', '78MHz', 'R075', wd, f'{d}/psf2x.fits', None, 10, 1, 'horizon')
                except REC.ReconRefusal as e:
                    assert damage and ('flux of neither' in str(e) or 'compact peak' in str(e)), e
                    continue
            assert not damage and rec['pairs'] and any(q['at'] == 'strong source' for q in rec['test_source_flux']['rows']) and not PR.unjudged(rec)
            assert ST._sky_map_problem(d, '18h', ['78MHz'], 'R075') is None


def test_old_image_changed_since_its_record():
    with tempfile.TemporaryDirectory() as d:
        a, P, beam, master, h, image = case()
        for k, x in dict(a, product=image, psf2x=P, psf_stack=beam).items():
            fits.writeto(f'{d}/R0_{k}.fits' if k in ('product', 'psf2x', 'psf_stack') else f'{d}/R0_lsrecon_{k}.fits', np.asarray(x, 'f4'), h)
        sums = {k: md5(f'{d}/R0_{k}.fits') for k in ('product', 'psf2x')}
        for k in (None, 'product', 'psf2x'):
            s = dict(sums, **({k: '0' * 32} if k else {}))
            with open(f'{d}/R0_lsrecon.json', 'w') as f:
                json.dump(dict(product=dict(path=f'{d}/R0_product.fits', md5=s['product']), psf2x=f'{d}/R0_psf2x.fits', psf2x_md5=s['psf2x']), f)
            try:
                PR.load(d, 'R0')
            except REC.ReconRefusal as e:
                assert k and 'changed since its record' in str(e)
            else:
                assert k is None, k


def test_source_flux():
    h, y, x = header(), *np.indices((N, N))
    h['CRVAL1'], h['CRVAL2'] = 299.868, 40.734    # Cygnus A in the middle, 25.6 deg across: no other strong source
    g = lambda j, i, width: np.exp(-0.5 * np.hypot(y - j, x - i) ** 2 / width ** 2)
    master = np.random.default_rng(1).normal(0, 0.2, (N, N)) + 50 * g(128, 128, BEAM / 2.3548) - 8 * g(135, 128, 4.0)
    regions = [dict(y=60, x=70)]
    of = lambda new, old: PR.source_fluxes(new, old, master, h, regions)
    broad = 20 * g(128, 128, 2.0)                 # what positive components alone leave: 25 Jy too much around a source of 50 Jy/beam
    t = of(master, master)
    assert t['n'] == 2 and {q['at'] for q in t['rows']} == {'region', 'strong source'} and PR.judged_flux(t, '')['verdict'] == 'pass'
    for new, old, ok in ((master, master + broad, True), (master + broad, master + broad, True), (master + broad, master, False), (master - broad, master, False),
                         (master + 5 * g(60, 70, 4.0), master, False)):
        t = of(new, old)
        try:
            PR.judged_flux(t, '')
        except RuntimeError:
            assert not ok, t['rows'][0]
        else:
            assert ok, t['rows'][0]


def test_filled_hybrid_keeps_the_strong_sources():
    hour, standing = f'lsrecon-v3-horizon-grad+{HOUR_GEN}', 'lsrecon-v3-horizon-grad'
    good = dict(limits=PR.flux_limits(), max_of_limit=PR.MAX_FLUX, generation=hour, verdict='pass')
    judged = lambda **k: not PR.filled_unjudged(dict(test_strong_sources=dict(good, **k)))
    assert judged() and judged(verdict='caveat', generation=standing) and PR.filled_unjudged({})
    assert not any((judged(verdict='caveat'), judged(max_of_limit=2 * PR.MAX_FLUX), judged(limits={}), judged(verdict='fail', generation=standing)))
    with tempfile.TemporaryDirectory() as d:
        r = Run(d)
        fits.writeto(f'{d}/taper.fits', r.master, r.h)
        r.write(r.measured())
        os.makedirs(f'{d}/06h_Green')
        r2 = np.hypot(*(np.indices((N, N)) - 128))

        def filled(cell, add, gen):
            for v in ('R075', 'R0'):
                with open(f'{d}/{cell}/{v}_hybrid.json', 'w') as f:
                    json.dump(dict(product=r.file(f'{cell}/filled_{v}.fits', r.master + add, gen), taper_master=f'{d}/taper.fits'), f)
            return f'{d}/{cell}/R075_hybrid.json'
        for cell in (r.CELL, '06h_Green'):        # a wideband has only the filled hybrid to judge
            for add, ok in ((0, True), (10 * np.exp(-0.5 * r2 ** 2 / 40 ** 2), True), (r.broad, False), (-r.broad, False)):       # large scales may change, the source may not
                p = filled(cell, add, hour)
                if ok:
                    PR.judge(d, cell)
                else:
                    r.refuses('does not keep the co-add', cell)
                with open(p) as f:
                    assert PR.filled_unjudged(json.load(f)) != ok
        with open(filled('06h_Green', r.broad, standing)) as f:                   # of an hour without an hourly image: recorded, not refused
            assert PR.filled_unjudged(json.load(f))
        assert 'caveat' in PR.judge(d, '06h_Green')
        with open(f'{d}/06h_Green/R0_hybrid.json') as f:
            rec = json.load(f)
        assert rec['test_strong_sources']['verdict'] == 'caveat' and rec['test_strong_sources']['rows'][0]['of_limit'] > 1 and not PR.filled_unjudged(rec)
        r.file('06h_Green/filled_R0.fits', r.master + 1, standing)                 # changed since its record
        r.refuses('another md5', '06h_Green')


def test_limit():
    _, _, _, master, h, _ = case(row=False)
    lim, s = PR.allowed(master, h, PR.EXCESS), PR.noise(master)
    assert abs(lim[128, 128] - max(60 * s, master[128, 128])) < 1e-9
    assert abs(lim[200, 30] - max(60 * s, np.abs(master[160:241, :71]).max() * 0.05)) < 1e-9
    assert (lim >= 60 * s).all()


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)
    print('all passed')
