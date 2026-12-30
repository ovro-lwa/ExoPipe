#!/usr/bin/env python3
"""STANDING TEST - the hour's diffuse images (compact sources subtracted from the visibilities; Gregg 2026-12-03: the names
"Approved", and Phase 2 and 3 as for the NoTaper images "Approved") go through Phase 2 from a folder of their own,
<subband>/I/diffuse, and change nothing of what is read from I/deep.

The finders of Phase 2 and Phase 3 take every image in I/deep without "NoTaper" in its name for a tapered one. In I/deep the
diffuse images would be renamed to the tapered images' names and stacked in their place.

A small night of the 15 subbands and 13 MHz (Phase 1's names, six 10-minute intervals) goes through the real steps: copy-in, header step
with the renaming, primary beam at the middle, warp with the cascade's own file list and warp function (a zero shift), the cubic
resampling of the hour images, wideband formation, noise cards. Checked:
  1. the night with the folder makes the files of the night without it, byte for byte in pixels and card for card in headers
     (DATE and HISTORY times apart), and beside them only files in <scope>/I/diffuse;
  2. every image finder of Phase 2 and Phase 3 gives the same file on both nights;
  3. the diffuse images get their own standard names (Robust-0.75 and Robust+0.75 apart), the hour image's time block, the
     beam at the middle, a dewarped copy, the noise card, and Red, Green, Blue and Full stacks of the right images;
  4. the second tapered CLEAN and the model that Phase 1 keeps in the folder are not taken into Phase 2;
  5. a subband without one diffuse image blocks that diffuse product of its band and Full, each named in
     QA/wideband_not_formed.csv, and nothing else; a night without the folder has no such row;
  6. every name made is read back by core/products (taper Diffuse, the signed Robust value);
  7. the cards that say at which frequencies an image has data stay with it, and are on no stack of several subbands.
Data-free: bdsf, h5py and the casa modules stubbed where absent, the beam a constant; everything under pytest's tmp_path.
"""
import ast
import collections
import csv
import glob
import logging
import os
import sys
import types
import zlib

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
for _name in ('bdsf', 'h5py'):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)

import exopipe                                                       # noqa: E402,F401  (turns astropy memory maps off)
from astropy.io import fits                                          # noqa: E402
from astropy.time import Time, TimeDelta                             # noqa: E402
from astropy.wcs import WCS                                          # noqa: E402
from exopipe.common import phase2_config as cfg                      # noqa: E402
from exopipe.common import validate_fits_headers as VH               # noqa: E402
from exopipe.common import xy_curve                                  # noqa: E402
from exopipe.common.imaged_subbands import IMAGED_SUBBANDS           # noqa: E402
from exopipe.phase2 import cascade_dewarp as CD                      # noqa: E402
from exopipe.phase2 import hourly_resample as HR                      # noqa: E402
from exopipe.phase2 import pb_correct as PC                          # noqa: E402
from exopipe.phase2 import phase2_controller as CT                   # noqa: E402
from exopipe.phase2 import phase2_science_agg as SA                  # noqa: E402
from exopipe.phase3.core import inputs as IN                         # noqa: E402
from exopipe.phase3.core import products as P                        # noqa: E402

LST, DATE = '07h', '2024-12-28'                                      # a real hour's times (Run_20260322_061536)
START = Time('2024-12-28T08:23:53.3', scale='utc')
HOUR_STAMP = '20241228_085343'
TENMIN = tuple(f'20241228_{t}' for t in ('082851', '083848', '084845', '085842', '090839', '091836'))
SUBBANDS = list(IMAGED_SUBBANDS)
N = 24

# Phase 1's names -> a level that tells the image (the pixels are level x (1 + small noise))
HOUR = {'I/deep/{sb}-I-Deep-Taper-Robust-0-image-{t}': 1.0, 'I/deep/{sb}-I-Deep-Taper-Robust-0.75-image-{t}': 2.0,
        'I/deep/{sb}-I-Deep-NoTaper-Robust-0-image-{t}': 3.0, 'I/deep/{sb}-I-Deep-NoTaper-Robust-0.75-image-{t}': 4.0,
        'V/deep/{sb}-V-Taper-Deep-image-{t}': 0.0}
DIFFUSE = {'Robust-0': 10.0, 'Robust-0.75': 20.0, 'Robust+0.75': 30.0}
NOT_TAKEN = ('I-Deep-Taper2-Robust-0.75-image', 'I-Deep-Taper2-Robust-0-image', 'I-Deep-Diffuse-compact-model')


def _data_cards(sb, path):
    """The frequencies that the image has data at, as Phase 1's gate writes them: another number in every hour or 10-minute image"""
    k = zlib.crc32(os.path.basename(path).encode()) % 1000003
    return list(zip(xy_curve.BAND_CARDS, (cfg.SUBBAND_FREQ_HZ[sb]['center'] - 1e6 - k, cfg.SUBBAND_FREQ_HZ[sb]['center'] + 1e6 + k, 1e3 * k + 0.5, k)))


def _write(path, level, seed, start, sb):
    h = fits.Header()
    for k, v in (('CTYPE1', 'RA---SIN'), ('CRVAL1', 112.5), ('CRPIX1', N / 2 + 1), ('CDELT1', -2.0),
                 ('CTYPE2', 'DEC--SIN'), ('CRVAL2', 37.2), ('CRPIX2', N / 2 + 1), ('CDELT2', 2.0),
                 ('CTYPE3', 'FREQ'), ('CRVAL3', cfg.SUBBAND_FREQ_HZ[sb]['center']), ('CRPIX3', 1.0),
                 ('CDELT3', cfg.SUBBAND_FREQ_HZ[sb]['bw']),
                 ('CUNIT1', 'deg'), ('CUNIT2', 'deg'), ('CUNIT3', 'Hz'),
                 ('BUNIT', 'JY/BEAM'), ('BMAJ', 5.0), ('BMIN', 4.0), ('BPA', 10.0), ('EQUINOX', 2000.0),
                 ('DATE-OBS', start.isot), ('LSUSED', True), *_data_cards(sb, path)):
        h[k] = v
    if '/V/' in path:                              # as exopipe/phase2/v_leakage.py leaves them
        h.update(LEAKVER='night-v5', LEAKC=-0.004, LEAKCERR=0.0002, LEAKN=2000)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    noise = np.random.default_rng(seed).normal(0, 0.01, (1, N, N))
    fits.writeto(path, (level + noise).astype(np.float32), h)


def _phase1(root, diffuse, without=()):
    """A Phase 1 night; diffuse: with the recipe's folder; without: (subband, weighting) of diffuse images not made."""
    for i, sb in enumerate(SUBBANDS):
        for j, (pat, level) in enumerate(HOUR.items()):
            _write(f'{root}/{sb}/' + pat.format(sb=sb, t=HOUR_STAMP) + '.fits', level, 100 * i + j, START, sb)
        for j, t in enumerate(TENMIN):
            for k, s in enumerate('IV'):
                _write(f'{root}/{sb}/{s}/10min/{sb}-{s}-Taper-10min-{t}-image.fits', 5.0 * (s == 'I'), 100 * i + 20 + 2 * j + k,
                       START + TimeDelta(597.0 * j, format='sec'), sb)
        if not diffuse:
            continue
        for j, (r, level) in enumerate(DIFFUSE.items()):
            if (sb, r) not in without:
                _write(f'{root}/{sb}/I/diffuse/{sb}-I-Deep-Diffuse-{r}-image-{HOUR_STAMP}.fits', level, 100 * i + 40 + j, START, sb)
        for j, name in enumerate(NOT_TAKEN):
            _write(f'{root}/{sb}/I/diffuse/{sb}-{name}-{HOUR_STAMP}.fits', 90.0, 100 * i + 50 + j, START, sb)
    return {sb: f'{root}/{sb}' for sb in SUBBANDS}


class _Beam:
    def __init__(self, path):
        pass

    def get_response(self, ra, dec, obs_date, freq_hz):
        return np.full(np.shape(ra), 0.5)


def _controller_categories():
    """The categories that the controller hands to the cascade, read from its two calls (15 subbands; 13 MHz)."""
    tree = ast.parse(open(CT.__file__).read())
    calls = {name: n for n in ast.walk(tree) if isinstance(n, ast.Call)
             for name in ('run_cascade_dewarping', '_run_cascade_arm') if name in (getattr(n.func, 'id', ''), getattr(n.func, 'attr', ''))}
    got = [ast.literal_eval({k.arg: k.value for k in c.keywords}['warp_categories']) for c in calls.values()]
    assert len(got) == 2 and got[0] == got[1] == ['deep', 'diffuse'], got
    return got[0]


@pytest.fixture(scope='module')
def nights(tmp_path_factory):
    """{name: work folder} of the three nights, through Phase 2's steps."""
    mp = pytest.MonkeyPatch()
    mp.setattr(PC, 'BeamModel', _Beam, raising=False)
    mp.setattr(SA, 'run_flux_check', lambda *a, **k: None)
    for plot in ('_plot_thermal_noise', '_generate_dewarp_summary', '_generate_3color_pngs'):
        mp.setattr(SA, plot, lambda *a, **k: None)
    log, out = logging.getLogger('diffuse'), {}
    for name, diffuse, without in (('without', False, ()), ('with', True, ()), ('one missing', True, {('50MHz', 'Robust+0.75')})):
        top = tmp_path_factory.mktemp(name.replace(' ', '_'))
        src = _phase1(str(top / 'phase1'), diffuse, without)
        work = str(top / 'phase2' / LST / DATE / 'Science_test')
        CT.copy_to_nvme(src, work)
        VH.correct_interval_headers(work, log, subband_src_map=src)
        PC.correct_hour_at_middle(work, SUBBANDS, log, max_workers=4)
        zero = np.zeros((N, N))
        for sb in SUBBANDS:
            for path in CD.find_all_images_to_warp(work, sb, categories=_controller_categories() + ['10min']):
                with fits.open(path) as hf:
                    fits.writeto(path.replace('.fits', '_dewarped.fits'), CD.apply_warp(hf[0].data.squeeze(), zero, zero), hf[0].header)
            CD._save_warp_screen(zero, zero, WCS(naxis=2), sb, f'{work}/Dewarp_Diagnostics', 'rbf', 'mq', 9, log, work_dir=work)
        HR.resample_hour(work, SUBBANDS, log)
        SA.run_wideband_stacking(work)
        out[name] = work
    yield out
    mp.undo()


def _files(work):
    return {os.path.relpath(os.path.join(d, f), work) for d, _, fs in os.walk(work) for f in fs}


def _content(work, rel):
    path = os.path.join(work, rel)
    if not path.endswith('.fits'):                       # records name the work folder; the renaming record lists the new files too
        lines = open(path).read().replace(work, '<work>').splitlines()
        return [n for n in lines if 'iffuse' not in n and not n.startswith('# Filename standardization:')]
    with fits.open(path) as h:
        return [([(c.keyword, str(c.value)) for c in u.header.cards if c.keyword not in ('DATE', 'HISTORY', 'CHECKSUM', 'DATASUM')],
                 None if u.data is None else u.data.tobytes()) for u in h]


def _level(path):
    return round(float(np.nanmedian(fits.getdata(path))), 1)


def test_the_folder_changes_nothing_outside_itself(nights):
    a, b = _files(nights['without']), _files(nights['with'])
    assert not any('iffuse' in f for f in a)
    assert a <= b and all('/I/diffuse/' in f for f in b - a), sorted(b - a)[:5]
    changed = [f for f in sorted(a) if _content(nights['without'], f) != _content(nights['with'], f)]
    assert not changed, changed[:5]


def test_every_finder_gives_the_same_file(nights):
    log = logging.getLogger('diffuse')
    rel = lambda work, p: sorted(os.path.relpath(x, work) for x in ([p] if isinstance(p, str) else [x for x in p or () if isinstance(x, str)]))
    found = {}
    for name in ('without', 'with'):
        w, f = nights[name], {}
        for sb in SUBBANDS:
            mhz = int(sb[:-3])
            f[sb, 'search'] = IN.survey_subband(w, mhz)
            for v in ('Taper_R0', 'NoTaper_R0', 'NoTaper_R075'):
                f[sb, v] = IN.variant_subband(w, mhz, v)
            f[sb, 'V'] = IN.stokes_v_image(w, sb)
            f[sb, 'dewarp'] = CD.find_deep_pb_image(w, sb, log)
            f[sb, 'dewarp raw'] = CD.find_deep_raw_image_dewarped(w, sb, log)
            for t, r in (('Taper', 'Robust-0-'), ('Taper', 'Robust-0.75-'), ('NoTaper', 'Robust-0-'), ('NoTaper', 'Robust-0.75-')):
                for pb in (False, True):
                    f[sb, t, r, pb] = SA._find_subband_image(f'{w}/{sb}', 'I', 'deep', t, r, include_pbcorr=pb)
        for band in ('Red', 'Green', 'Blue', 'Full'):
            f[band] = IN.survey_wideband(w, band)
        found[name] = {k: rel(w, v) for k, v in f.items()}
    assert found['with'] == found['without']
    assert all(found['with'].values()), [k for k, v in found['with'].items() if not v]


def test_names_times_beam_warp_and_noise(nights):
    w = nights['with']
    for sb in SUBBANDS:
        names = sorted(f for f in os.listdir(f'{w}/{sb}/I/diffuse'))
        assert len(names) == 12 and all('Taper' not in n and 'model' not in n for n in names), names
        hour = fits.getheader(glob.glob(f'{w}/{sb}/I/deep/{sb}-I-NoTaper-*-Robust-0-*-image_dewarped.fits')[0])
        for r, level in DIFFUSE.items():
            for pb in ('', '.pbcorr'):
                for dw in ('', '_dewarped'):
                    hit = [n for n in names if f'-{r}-' in n and n.endswith(f'-image{pb}{dw}.fits')]
                    assert len(hit) == 1, (sb, r, pb, dw, names)
                    path = f'{w}/{sb}/I/diffuse/{hit[0]}'
                    p, h = P.parse_name(hit[0]), fits.getheader(path)
                    assert (p['taper'], p['robust'], p['cadence'], p['scope']) == ('Diffuse', float(r[6:]) + 0.0, 'deep', sb)
                    assert (p['pbcorr'], p['dewarped']) == (bool(pb), bool(dw))
                    assert _level(path) == level * (2 if pb else 1)
                    for key in ('DATE-OBS', 'DATE-END', 'DURATION', 'INTTIME', 'THERMNOI', 'RESTFRQ', 'FREQ_MIN', 'FREQ_MAX'):
                        assert h[key] == hour[key], (path, key)
                    assert h.get(HR.CARD) == (HR.METHOD if dw else None)          # 13 MHz too
                    if pb:
                        assert abs((Time(h[PC.BEAM_TIME_KEY]) - Time(PC.middle_time(h))).sec) < 1


def test_the_frequencies_with_data_stay_with_their_image(nights):
    """Beam-corrected, dewarped and resampled copies have the cards of Phase 1's image, that of its large-scale step too; a stack of
    several subbands has none"""
    w, seen = nights['with'], collections.Counter()
    phase1 = os.path.join(w.split('/phase2/')[0], 'phase1')
    for sb in SUBBANDS:
        cards = {tuple(v for _, v in _data_cards(sb, p)): p for p in glob.glob(f'{phase1}/{sb}/**/*.fits', recursive=True)}
        for path in glob.glob(f'{w}/{sb}/[IV]/*/*.fits'):
            h = fits.getheader(path)
            source = cards[tuple(h[k] for k in xy_curve.BAND_CARDS)]
            assert os.path.dirname(os.path.relpath(source, phase1)) == os.path.dirname(os.path.relpath(path, w)), path
            assert abs((Time(h['DATE-OBS']) - Time(fits.getheader(source)['DATE-OBS'])).sec) < 1 and h['LSUSED'] is True, path
            seen[path.split('/')[-2], path.endswith('_dewarped.fits')] += 1
    assert seen == {(k, d): n * 2 * len(SUBBANDS) for k, n in (('deep', 5), ('10min', 12), ('diffuse', 3)) for d in (True, False)}
    stacks = [p for band in ('Red', 'Green', 'Blue', 'Full') for p in glob.glob(f'{w}/{band}/**/*.fits', recursive=True)]
    assert len(stacks) > 30 and not [p for p in stacks if {'LSUSED', *xy_curve.BAND_CARDS, *xy_curve.LEAK_CARDS} & set(fits.getheader(p))]
    v = [p for p in stacks if '/V/' in p]            # the constant of one subband goes, the map's version stays
    assert v and all(fits.getheader(p)['LEAKVER'] == 'night-v5' for p in v)


def test_wideband_and_full_stacks(nights):
    w = nights['with']
    for band in ('Red', 'Green', 'Blue', 'Full'):
        names = sorted(os.listdir(f'{w}/{band}/I/diffuse'))
        assert names == sorted(f'{band}_I_deep_Diffuse_{r}_dewarped_20241228_LST07h.fits' for r in DIFFUSE)
        like = fits.getheader(f'{w}/{band}/I/deep/{band}_I_deep_NoTaper_Robust-0_dewarped_20241228_LST07h.fits')
        for r, level in DIFFUSE.items():
            path = f'{w}/{band}/I/diffuse/{band}_I_deep_Diffuse_{r}_dewarped_20241228_LST07h.fits'
            p, h = P.parse_name(os.path.basename(path)), fits.getheader(path)
            assert (p['taper'], p['robust'], p['cadence']) == ('Diffuse', float(r[6:]) + 0.0, 'deep')
            assert _level(path) == level
            assert h[HR.CARD] == like[HR.CARD] == HR.METHOD        # every member read had the spline (hourly_resample.stack_card)
            assert h['NSTACK'] == like['NSTACK'] and h['THERMNOI'] == like['THERMNOI'] and h['DATE-OBS'] == like['DATE-OBS']


def _not_formed(work):
    with open(glob.glob(f'{work}/QA/*wideband_not_formed.csv')[0], newline='') as f:
        return {(r['band'], r['product']) for r in csv.DictReader(f)}


def test_a_missing_member_blocks_its_diffuse_product_only(nights):
    assert _not_formed(nights['without']) == _not_formed(nights['with']) == set()
    w = nights['one missing']
    lost = _files(nights['with']) - _files(w)
    plus = 'I_deep_Diffuse_Robust+0.75'
    assert {f for f in lost if not f.startswith('50MHz')} == {
        f'{b}/I/diffuse/{b}_{plus}_dewarped_20241228_LST07h.fits' for b in ('Green', 'Full')}
    rows = _not_formed(w)
    assert {b for b, _ in rows} == {'Green', 'Full'} and len(rows) == 2 and all('Robust+0.75' in p for _, p in rows), rows
    same = _files(nights['without'])
    assert not [f for f in sorted(same) if f.endswith('.fits') and _content(nights['without'], f) != _content(w, f)]


@pytest.mark.parametrize('name, want', [
    ('50MHz-I-Deep-Diffuse-Robust-0.75-image-20241228_085343.fits', ('Diffuse', 'Robust-0.75')),
    ('50MHz-I-Deep-Diffuse-Robust+0.75-image-20241228_085343.fits', ('Diffuse', 'Robust+0.75')),
    ('50MHz-I-Deep-NoTaper-Robust-0-image-20241228_085343.fits', ('NoTaper', 'Robust-0')),
    ('50MHz-I-Deep-Taper-Robust-0.75-image-20241228_085343.fits', ('Taper', 'Robust-0.75')),
    ('50MHz-V-Taper-Deep-image-20241228_085343.fits', ('Taper', 'Robust-0')),
    ('50MHz-I-Taper-10min-20241228_082851-image.fits', ('Taper', 'Robust-0')),
    ('50MHz-I-Deep-Taper2-Robust-0.75-image-20241228_085343.fits', None)])
def test_an_unknown_hour_image_is_never_called_tapered(name, want):
    p = VH._parse_old_filename(name)
    assert (p and (p['taper'], p['robust'])) == want


def test_the_name_grammar_selftest():
    assert P._selftest_naming() == []


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
