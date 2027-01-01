"""The m-mode map as the prior of the hybrid route's large-scale step (phase3/lib/hybrid/recon.mmode_temperature and the sky_map argument),
on small synthetic HEALPix maps: the map chosen by frequency, the sources taken out, the scaling, the files on record, refusals, the
choice of the map, and that a unit made with another map is neither finished nor combined.  Runs as a script or under pytest; needs healpy, no archive data."""
import ast
import hashlib
import inspect
import json
import os
import sys
import tempfile
import textwrap
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.common import phase2_config as cfg                                                       # noqa: E402
from exopipe.phase1 import sky_prior as S                                                             # noqa: E402
from exopipe.phase1.beam_response import SOURCES                                                      # noqa: E402
from exopipe.phase3.config import CFG                                                                 # noqa: E402
from exopipe.phase3.core import record, validate                                                      # noqa: E402
from exopipe.phase3.lib.hybrid import master as M, pairs as PR, recon as REC, wideband as WB                       # noqa: E402
from exopipe.phase3.steps import hybrid as HS                                                         # noqa: E402

NS, BETA = 256, -2.5


def world(tmp, bright=1e5):
    """Maps of the 36 and 46 MHz bands, 1000 K with a bright disc of 0.6 deg at each of the seven sources, a sky model with one
    spectral index, and the two checksum lists; returns the patches that point sky_prior at them."""
    import healpy as hp
    from astropy.io import fits
    m = np.full(hp.nside2npix(NS), 1000.0)
    for ra, dec in SOURCES.values():
        m[hp.query_disc(NS, hp.ang2vec(ra, dec, lonlat=True), np.radians(0.6))] = bright
    maps, model = os.path.join(tmp, 'maps'), os.path.join(tmp, 'model'); os.makedirs(maps); os.makedirs(model)
    for b in (36, 46):
        h = fits.BinTableHDU.from_columns([fits.Column(name='T', format='E', array=m.astype(np.float32), unit='K')])
        h.header.update(PIXTYPE='HEALPIX', ORDERING='RING', COORDSYS='C', NSIDE=NS)
        fits.HDUList([fits.PrimaryHDU(), h]).writeto(os.path.join(maps, S.MAP_NAME.format(band=b)))
    f = np.array([10.0, 22.0, 40.0, 50.0, 60.0, 80.0, 408.0]); c = np.zeros((hp.nside2npix(16), 2)); c[:, 0] = 1.0
    np.savetxt(os.path.join(model, S.MODEL_FILES[0]), c, fmt='%12.6f')
    with open(os.path.join(model, S.MODEL_FILES[1]), 'w') as o:
        o.write(''.join(f'{v} {2000.0 * (v / 38.0) ** BETA!r} 1.0 0.0\n' for v in f))
    for d in (maps, model):
        sums = [(hashlib.sha256(open(os.path.join(d, n), 'rb').read()).hexdigest(), n) for n in sorted(os.listdir(d))]
        with open(os.path.join(d, 'SHA256SUMS'), 'w') as o:
            o.write(''.join(f'{x}  {n}\n' for x, n in sums))
    return mock.patch.multiple(S, MAP_DIR=maps, MODEL_DIR=model)


def refused(f, word):
    try:
        f()
    except REC.ReconRefusal as e:
        assert word in str(e), (word, str(e)); return
    raise AssertionError(f'not refused ({word})')


def test_map_for_frequency():
    """At every subband's own frequency the map that the hourly images start from; between bands the nearest; none below 18 MHz."""
    for b in cfg.ALL_SUBBANDS:
        assert S.map_for_frequency(cfg.SUBBAND_FREQ_HZ[b]['center']) == S.map_band(b), b
    assert [S.map_for_frequency(f * 1e6) for f in (25.0, 40.0, 48.0, 74.0, 90.0)] == [36, 36, 46, 73, 82]
    try:
        S.map_for_frequency(cfg.SUBBAND_FREQ_HZ['13MHz']['center'])
    except S.Refused as e:
        assert '18 MHz' in str(e)
    else:
        raise AssertionError('13 MHz is not refused')


def test_temperature_and_peeled_sources():
    """Only the sources peeled from the stack's nights leave the map; the rest of the sky is scaled by the sky model."""
    import healpy as hp
    with tempfile.TemporaryDirectory() as tmp, world(tmp):
        for f_mhz, band in ((24.87, 36), (48.0, 46)):
            k = (f_mhz * 1e6 / S.map_mean_hz(band)) ** BETA; REC.READS.clear(); T, rec = REC.mmode_temperature(f_mhz)
            at = {n: T[hp.ang2pix(NS, ra, dec, lonlat=True)] for n, (ra, dec) in SOURCES.items()}
            for n, v in at.items():
                want = 1000.0 if n in ('Cyg A', 'Cas A', 'Vir A') else 1e5
                assert abs(v / (want * k) - 1) < 1e-3, (f_mhz, n, v, want * k)
            assert abs(np.median(T) / (1000.0 * k) - 1) < 1e-3 and sorted(rec['peeled']) == ['Cas A', 'Cyg A', 'Vir A']
            files = [os.path.join(S.MAP_DIR, S.MAP_NAME.format(band=band))] + [os.path.join(S.MODEL_DIR, n) for n in S.MODEL_FILES]
            assert REC.READS == set(files) and [i['path'] for i in rec['inputs']] == files
            assert all(i['sha256'] == hashlib.sha256(open(i['path'], 'rb').read()).hexdigest() for i in rec['inputs'])
            assert rec['sky_T'].startswith(S.MAP_NAME.format(band=band)) and len(rec['sky_T']) <= 68           # card LSPRIOR keeps 68
        T, rec = REC.mmode_temperature(48.0, peeled=tuple(SOURCES))
        assert len(rec['peeled']) == 7 and T.max() < 1100.0


def test_refusals():
    """No other map in place of the one asked for: a changed file, a missing one, a band below 18 MHz."""
    with tempfile.TemporaryDirectory() as tmp, world(tmp):
        refused(lambda: REC.mmode_temperature(15.68), '18 MHz')
        refused(lambda: REC.mmode_temperature(75.4), '73-AB')                                           # no such map here
        with open(os.path.join(S.MODEL_DIR, S.MODEL_FILES[1]), 'a') as o:
            o.write('# changed\n')
        REC.READS.clear(); refused(lambda: REC.mmode_temperature(48.0), 'sha256'); assert not REC.READS


def test_one_map_per_product():
    """A wideband, Full or hybrid product names its map, and takes no reconstructions made with two maps; archived records name none."""
    from astropy.io import fits
    new, old = dict(sky_map='mmode'), dict(sky_T='LFSS 45 MHz')
    h = fits.Header(); assert REC.set_sky_map(h, 'x', {'41MHz': new, '46MHz': new}) == 'mmode' and h['LSSKYMAP'] == 'mmode'
    h = fits.Header(); assert REC.set_sky_map(h, 'x', {'41MHz': old, '46MHz': dict(sky_map='survey'), '50MHz': None}) == 'survey' and not len(h)
    refused(lambda: REC.set_sky_map(fits.Header(), '18h Green R075', {'41MHz': old, '46MHz': new}), '18h Green R075')


def test_choice_of_the_map():
    """diffuse_prior takes the m-mode map unless asked for the survey, passes on the frequency, and the record names the choice."""
    import healpy as hp
    from astropy.io import fits
    n = 64; T = {'mmode': 1000.0, 'survey': 3000.0}; asked = []

    def fake(name):
        def f(f_mhz):
            asked.append((name, round(f_mhz, 3))); return np.full(hp.nside2npix(64), T[name]), dict(sky_T=name)
        return f
    h = fits.Header(dict(CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=112.5, CRVAL2=37.2, CRPIX1=n // 2 + 1, CRPIX2=n // 2 + 1, CDELT1=-1.5, CDELT2=1.5,
                         CTYPE3='FREQ', CRVAL3=47.84e6, CRPIX3=1.0, CDELT3=4.6e6, CUNIT1='deg', CUNIT2='deg', CUNIT3='Hz', PBBMAJ=100.0))
    with tempfile.TemporaryDirectory() as ind, mock.patch.dict(REC.SKY_MAPS, mmode=fake('mmode'), survey=fake('survey')), \
            mock.patch.object(REC.PBA, 'chromatic_gain', lambda ph, shape, f, b: (np.ones(shape), None)):
        for p in ('I_deep_NoTaper_R075_46MHz', 'PB_deep_R075_46MHz'):
            fits.writeto(os.path.join(ind, f'{p}.fits'), np.ones((1, n, n), np.float32), h)
        a, sky, horizon, rec = REC.diffuse_prior('46MHz', ind); b, _, _, old = REC.diffuse_prior('46MHz', ind, 50.0, sky_map='survey')
    assert asked == [('mmode', 47.84), ('survey', 50.0)] and rec['sky_map'] == 'mmode' and old['sky_map'] == 'survey'
    assert sky.any() and abs(np.median(b[sky] / a[sky]) / (3.0 * (50.0 / 47.84) ** 2) - 1) < 1e-6
    assert REC.sky_temperature is not REC.mmode_temperature


def test_recon_variant_passes_the_map():
    """The run's map is the m-mode map, by default in both functions, and recon_variant hands the one it was given to diffuse_prior."""
    assert REC.SKY_MAP == 'mmode' and set(REC.SKY_MAPS) == {'mmode', 'survey'}
    for f in (REC.recon_variant, REC.diffuse_prior):
        assert inspect.signature(f).parameters['sky_map'].default == 'mmode', f.__name__
    assert REC.SKY_MAPS['mmode'] is REC.mmode_temperature and REC.SKY_MAPS['survey'] is REC.sky_temperature

    class Asked(Exception):
        pass

    def prior(band, ind, freq_mhz=None, sky_map='not given'):
        raise Asked(band, freq_mhz, sky_map)
    with tempfile.TemporaryDirectory() as wd, mock.patch.multiple(
            REC, bind=lambda: None, rd=lambda p: np.zeros((4, 4)), test_psf2x=lambda *a: {}, splice_psf=lambda a, b: a, diffuse_prior=prior,
            create=True), mock.patch.object(REC.fits, 'getheader', lambda p: dict(CRVAL1=277.5)):
        with open(os.path.join(wd, 'R075_stack.json'), 'w') as f:
            json.dump(dict(inputs={}, lst='18h'), f)
        for kw, want in (({}, 'mmode'), (dict(sky_map='survey'), 'survey'), (dict(sky_map='mmode'), 'mmode')):
            try:
                REC.recon_variant('18h', '46MHz', 'R075', wd, 'psf2x.fits', 47.84, 1, 1, **kw)
            except Asked as e:
                assert e.args == ('46MHz', 47.84, want), (kw, e.args)
            else:
                raise AssertionError('diffuse_prior was not asked')


def test_wrong_hour_refused():
    """recon_variant refuses before it asks for the prior when the Master, the dirty stack, the PSF stack or the stack record is of another hour."""
    names = {'Master': 'I_deep_NoTaper_R075_46MHz.fits', 'dirty_stack': 'R075_dirty_stack.fits', 'psf_stack': 'R075_psf_stack.fits'}

    def run(centers=None, rec='18h', unit='18h'):
        h = {f: dict(CRVAL1=277.5) for f in names.values()}
        for n, c in (centers or {}).items():
            h[names[n]] = {} if c is None else dict(CRVAL1=c)
        with tempfile.TemporaryDirectory() as wd, mock.patch.multiple(
                REC, bind=lambda: None, rd=lambda p: np.zeros((4, 4)), test_psf2x=lambda *a: {}, splice_psf=lambda a, b: a,
                diffuse_prior=mock.Mock(side_effect=InterruptedError), create=True), \
                mock.patch.object(REC.fits, 'getheader', lambda p: h.get(os.path.basename(p), {})):
            with open(os.path.join(wd, 'R075_stack.json'), 'w') as f:
                json.dump(dict(inputs={}, lst=rec), f)
            REC.recon_variant(unit, '46MHz', 'R075', wd, 'psf2x.fits', 47.84, 1, 1)

    def passes(**kw):
        try:
            run(**kw)
        except InterruptedError:                                              # the prior was asked for: the check passed
            return
        raise AssertionError(kw)
    passes(); passes(centers={n: 277.55 for n in names}); passes(centers={n: 277.45 for n in names})
    for n in names:
        for c in (277.5 - 15, 277.5 + 15, 277.61, float('nan'), 'east', None):
            refused(lambda: run(centers={n: c}), n)
    refused(lambda: run(rec='17h'), 'is of 17h'); refused(lambda: run(rec=None), 'is of None'); refused(lambda: run(unit='19h', rec='19h'), 'Master')
    for lst, ra in (('00h', 7.5), ('23h', 352.5)):
        ok = {n: dict(CRVAL1=ra) for n in names}; assert REC.test_field_center(lst, ok, dict(lst=lst))['verdict'] == 'pass'
        assert REC.test_field_center('00h', {'Master': dict(CRVAL1=7.5 - 360)}, dict(lst='00h'))['offsets_deg'] == {'Master': 0.0}


def test_every_product_checks_its_maps():
    """Each function that writes a product calls set_sky_map once, unconditionally, on the product's header and with the priors of all
    its subbands: the call's own arguments are evaluated here on stand-ins for the function's variables."""
    P = {'41MHz': dict(sky_map='mmode'), '46MHz': dict(sky_map='survey')}; h = object()
    value = lambda node, **names: eval(compile(ast.fix_missing_locations(ast.Expression(node)), 'source', 'eval'), names)
    subs = [dict(band=b, prior=p) for b, p in P.items()]
    for f, names, want in ((REC.write_master, dict(band='46MHz', rec=dict(prior=P['46MHz'])), {'46MHz': P['46MHz']}),
                           (WB.combine_wideband, dict(subs=subs), P), (M.hybrid_full, dict(subs=subs), P),
                           (M.hybrid_unit, dict(recs={b: dict(prior=p) for b, p in P.items()}), P)):
        fn = ast.parse(textwrap.dedent(inspect.getsource(f))).body[0]
        is_call = lambda n: isinstance(n, ast.Call) and getattr(n.func, 'attr', getattr(n.func, 'id', None)) == 'set_sky_map'
        calls = [n for n in ast.walk(fn) if is_call(n)]
        assert len(calls) == 1 and any(calls[0] in ast.walk(s) for s in fn.body if isinstance(s, (ast.Expr, ast.Assign))), (f.__name__, len(calls))
        got = value(ast.Tuple(calls[0].args, ast.Load()), **dict(dict(h=h, lst='18h', scope='Green', v='R075'), **names))
        assert got[0] is h and got[2] == want, (f.__name__, got)
        for d in [n for n in ast.walk(fn) if isinstance(n, ast.Call) and any(k.arg == 'thermnoi_source' for k in n.keywords)
                  and any(k.arg == 'hdr' or k.arg == 'H' for k in n.keywords)]:                             # the rows of subs
            v = {k.arg: k.value for k in d.keywords}['prior']; rec = dict(prior=P['41MHz'])
            assert value(v, r=rec, rr=rec) is P['41MHz'], f.__name__
    src = ast.parse(textwrap.dedent(inspect.getsource(M.hybrid_unit)))                                      # and recs of hybrid_unit
    recs = [n.value for n in ast.walk(src) if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'recs']; seen = []
    got = value(recs[0], run_dir='/w', lst='18h', v='R0', subs=[('41MHz', 0.4), ('46MHz', 0.6)], _json=lambda p: seen.append(p) or p)
    assert len(recs) == 1 and seen == ['/w/18h_41MHz/R0_lsrecon.json', '/w/18h_46MHz/R0_lsrecon.json'] and list(got) == ['41MHz', '46MHz'], seen


def test_a_unit_made_with_another_map_is_not_finished():
    """The record's content test asks for the map this code uses, also for a unit record written before the test existed; the later
    stages refuse a reconstruction made with another map."""
    def passed(prior):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'R075_lsrecon.json')
            with open(p, 'w') as f:
                json.dump(dict(prior=prior), f)
            return [r['passed'] for r in validate.run('hybrid_recon_record', p) if r['name'] == 'hybrid_recon_record.recon_sky_map']
    survey, new = dict(sky_T='LFSS 45 MHz'), dict(sky_map='mmode')
    assert passed(new) == [True] and [passed(p) for p in (survey, None, dict(sky_map='survey'))] == [[False]] * 3
    with mock.patch.object(REC, 'SKY_MAP', 'survey'):
        assert passed(survey) == [True] and passed(new) == [False]
    members = tuple(CFG.hybrid.WIDEBAND_MEMBERS['Green'])
    judged = dict(pairs=[], test_absent_peaks=dict(limits=PR.peak_limits(), max_of_limit=PR.MAX_EXCESS, verdict='pass'),
                  test_source_flux=dict(limits=PR.flux_limits(), max_of_limit=PR.MAX_FLUX, verdict='pass'))

    def reached(*a):
        raise REC.ReconRefusal('reached')
    for stage, scope, fn, mod, name in (('wideband', 'Green', HS.wideband_unit, WB, 'combine_wideband'),
                                        ('hybrid', 'Green', HS.hybrid_master_unit, M, 'hybrid_unit'),
                                        ('hybrid', members[1], HS.hybrid_master_unit, M, 'hybrid_unit'),
                                        ('full', 'Full', HS.hybrid_master_unit, M, 'hybrid_unit')):
        for prior, tests, why in ((new, judged, 'reached'), (new, {}, f"reconstructions not judged by this code's limits: {members[1]} ("),
                                  (survey, judged, f'reconstructions made with another sky map than mmode: {members[1]} survey (')):
            with tempfile.TemporaryDirectory() as out, mock.patch.object(mod, name, reached):               # no unit record of another case
                for b, rec in [(b, dict(lsrecon=dict(tests, prior=prior) if b == members[1] else dict(judged, prior=new), hybrid={})) for b in CFG.hybrid_full.MEMBERS] \
                        + [('Green', dict(lsrecon_wb={}))]:
                    os.makedirs(os.path.join(out, f'18h_{b}'))
                    for k, r in rec.items():
                        with open(os.path.join(out, f'18h_{b}', f'R075_{k}.json'), 'w') as f:
                            json.dump(r, f)
                with record.Run('hybrid', ['test'], out, CFG).unit(f'{stage}.18h_{scope}_R075', stage=stage, lst='18h', scope=scope,
                                                                   weighting='R075') as u:
                    fn(u, '18h', scope, 'R075', out)
                assert u.status == 'refused' and u.reason.startswith(why), (stage, scope, u.status, u.reason)


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
