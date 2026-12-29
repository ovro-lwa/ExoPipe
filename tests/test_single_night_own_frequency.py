#!/usr/bin/env python3
"""STANDING TEST - a product made from one night's image carries that image's own frequency; Masters keep cfg's center.

Ruling (Gregg 2026-12-11, fix ledger R-GREGG-20261211-*; ~/.claude/CLAUDE.md section 3): "a product made from one night's
image carries that image's own frequency"; band edges and centers come from cfg; Masters keep the nominal center.

Asserts:
  (i)    core/products.own_frequency reads RESTFRQ (RESTFREQ when absent) and the frequency axis of the night's image, names
         the image in FREQSRC (an image without a rest-frequency card, as a WSClean snapshot frame: its axis), and refuses
         (OwnFrequencyRefused) a missing, non-finite or out-of-band value - never cfg's center in its place;
  (ii)   write_standard_header(freq=...) writes the night's RESTFRQ, CRVAL3 and FREQSRC while FREQ_MIN, FREQ_MAX, CDELT3 and
         BANDWDTH stay cfg's exact edges; freq=None writes cfg's center and drops a template's FREQSRC and FREQAXIS; freq with
         other keys, and RESTFRQ / CRVAL3 / FREQSRC in extra=, are refused (ValueError);
  (iii)  carry_frequency / carried_frequency round-trip on an intermediate (FREQAXIS) and read a stamped product (CRVAL3 of a
         FREQ axis 3); a header without FREQSRC (written before 2026-12-11, or with cfg's center) is refused;
  (iv)   write_standard_header refuses (OwnFrequencyRefused), before the file is opened, a freq outside the product's own band
         (FREQ_MIN..FREQ_MAX): the file is left as it was;
  (v)    coadd.epoch_beam_header carries the night's FREQAXIS and FREQSRC on a stage-B residual and sets CRVAL3 when the
         header has a FREQ axis 3;
  (vi)   deep_search._archive_frame_header on a synthetic cell: a deep frame of a residual written before 2026-12-11 (no
         FREQSRC; production's) carries the frequency of the residual's own Phase-2 source (its HISTORY name, found under the
         weights.csv sci_dir); a residual that carries FREQSRC gives its carried values; a deep residual whose night has no
         weights.csv row is refused; a 10-minute sub-LST frame (no frequency recorded by its stack chain) carries the band
         center with no FREQSRC; the input-provenance gate's per-epoch lookup is the same function;
  (vii)  deep_search._frame_current: a work search frame is reused only when its RESTFRQ, CRVAL3 and FREQSRC are this run's;
  (viii) AST: EVERY write_standard_header call site in the package is classified (CALL_SITES); single-night writers pass
         freq= (the follow-up _stamp refuses at run time without it), Masters and multi-night products do not, and the
         single-night writers v2 does not run are listed with the reason; the archive writer of deep search frames calls
         coadd.refuse_archive_frequency_rewrite before placing a frame.

Run standalone:  python tests/test_single_night_own_frequency.py
"""
import ast
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np
import pytest
from astropy.io import fits

from exopipe.common import phase2_config as cfg
from exopipe.phase3.core import products as pp

GREEN_LO, GREEN_HI = cfg.WIDEBAND_BANDS_HZ['Green']
GREEN_CENTER = (GREEN_LO + GREEN_HI) / 2.0
GREEN_OWN = 52329014.962                       # the archived Green 10h 2024-12-29 source (RESTFRQ = its FREQ axis)
SB50 = cfg.SUBBAND_FREQ_HZ['50MHz']
SB50_WSCLEAN = 52433349.609375                 # WSClean's channel-axis center of a 50 MHz Phase-2 image
SB50_OLD_REST = 52445232.0                     # the RESTFRQ the pre-2026-12 cfg wrote into a 50 MHz Phase-2 image


def _img(rest=None, axis=None, restkey='RESTFRQ'):
    h = fits.Header()
    h['NAXIS'] = 2
    if axis is not None:
        h['CTYPE3'] = 'FREQ'; h['CRVAL3'] = axis; h['CDELT3'] = 1.0e6; h['CRPIX3'] = 1.0
    if rest is not None:
        h[restkey] = rest
    return h


def _stamp(freq=None, extra=None, template=None):
    h = template.copy() if template is not None else fits.Header()
    pp.write_standard_header(h, scope='Green', stokes='I', start='2024-12-29T11:19:33', end='2024-12-29T12:19:14',
                             inttime_s=3581.0, freq=freq, extra=extra, validate=False)
    return h


def test_own_frequency_reads_the_nights_image_and_refuses_otherwise():
    f = pp.own_frequency(_img(GREEN_OWN, GREEN_OWN), '/x/Green-I-image.fits')
    assert f == {'RESTFRQ': GREEN_OWN, 'CRVAL3': GREEN_OWN, 'FREQSRC': 'Green-I-image.fits'}, f
    f = pp.own_frequency(_img(SB50_OLD_REST, SB50_WSCLEAN), '50MHz-I-image.fits')
    assert f['RESTFRQ'] == SB50_OLD_REST and f['CRVAL3'] == SB50_WSCLEAN, f
    f = pp.own_frequency(_img(GREEN_OWN, None, restkey='RESTFREQ'), 'a.fits')     # no axis: the axis is RESTFREQ
    assert f['RESTFRQ'] == GREEN_OWN and f['CRVAL3'] == GREEN_OWN, f
    # a WSClean image (a Phase-1 snapshot frame: 50MHz-Pilot-Snapshot-20241229_111938-image, CRVAL3 52,433,349.609375 Hz,
    # no RESTFRQ card): its frequency is its axis
    f = pp.own_frequency(_img(None, SB50_WSCLEAN), '50MHz-Pilot-Snapshot-20241229_111938-image.fits')
    assert f['RESTFRQ'] == SB50_WSCLEAN and f['CRVAL3'] == SB50_WSCLEAN, f
    for why, h in {'no RESTFRQ and no axis': _img(None, None), 'NaN RESTFRQ': _img('NaN', GREEN_OWN),
                   'axis in MHz': _img(GREEN_OWN, 52.3),
                   'RESTFRQ in MHz': _img(52.3, GREEN_OWN), 'RESTFRQ text': _img('none', GREEN_OWN),
                   'RESTFRQ above the band': _img(cfg.FREQ_HI_HZ + 1.0, GREEN_OWN)}.items():
        with pytest.raises(pp.OwnFrequencyRefused, match='REFUSING'):
            pp.own_frequency(h, 'b.fits')
        print(f'      refused: {why}')


def test_write_standard_header_freq():
    own = pp.own_frequency(_img(GREEN_OWN, GREEN_OWN), 'Green-I-image.fits')
    h = _stamp(freq=own)
    assert (h['RESTFRQ'], h['CRVAL3'], h['FREQSRC']) == (GREEN_OWN, GREEN_OWN, 'Green-I-image.fits'), h['RESTFRQ']
    for k, v in (('FREQ_MIN', GREEN_LO), ('FREQ_MAX', GREEN_HI), ('CDELT3', GREEN_HI - GREEN_LO),
                 ('BANDWDTH', GREEN_HI - GREEN_LO)):
        assert h[k] == v, (k, h[k], v)
    tmpl = fits.Header(); tmpl['FREQSRC'] = 'old.fits'; tmpl['FREQAXIS'] = GREEN_OWN
    h = _stamp(freq=None, template=tmpl)                             # a Master: cfg's center, no night's cards
    assert h['RESTFRQ'] == GREEN_CENTER and h['CRVAL3'] == GREEN_CENTER, (h['RESTFRQ'], h['CRVAL3'])
    assert 'FREQSRC' not in h and 'FREQAXIS' not in h
    h = _stamp(freq=own, template=tmpl)
    assert h['FREQSRC'] == 'Green-I-image.fits' and 'FREQAXIS' not in h
    with pytest.raises(ValueError, match='freq must be'):
        _stamp(freq={'RESTFRQ': GREEN_OWN, 'CRVAL3': GREEN_OWN})
    for k in ('RESTFRQ', 'CRVAL3', 'FREQSRC'):
        with pytest.raises(ValueError, match='in extra'):
            _stamp(extra={k: GREEN_OWN})


def test_carried_frequency():
    own = pp.own_frequency(_img(SB50_OLD_REST, SB50_WSCLEAN), '50MHz-I-image.fits')
    inter = pp.carry_frequency(fits.Header(), own)                 # an intermediate without a FREQ axis
    assert pp.carried_frequency(inter, 'x') == own
    stamped = _stamp(freq=pp.own_frequency(_img(GREEN_OWN, GREEN_OWN), 'G.fits'))   # a stamped product: CRVAL3
    assert pp.carried_frequency(stamped, 'x') == {'RESTFRQ': GREEN_OWN, 'CRVAL3': GREEN_OWN, 'FREQSRC': 'G.fits'}
    with pytest.raises(pp.OwnFrequencyRefused, match='rebuild it'):
        pp.carried_frequency(_stamp(), 'a Master-centered product')          # cfg's center, no FREQSRC
    bad = inter.copy(); bad['FREQAXIS'] = 'NaN'
    with pytest.raises(pp.OwnFrequencyRefused):
        pp.carried_frequency(bad, 'x')


BAND = {'FREQLO': 50.3e6, 'FREQHI': 54.9e6, 'FREQEFF': 52.5e6, 'NCHANUSE': 180}


def _with_band(h, **cards):
    for k, v in {**BAND, **cards}.items():
        if v is not None:
            h[k] = v
    return h


def test_the_nights_band_travels_with_its_frequency(tmp_path):
    """FREQLO, FREQHI, FREQEFF, NCHANUSE of one night's image: on the intermediate, on the product; a co-add takes none."""
    from exopipe.phase3.lib.masters import coadd as C
    src = tmp_path / '50MHz-I-Taper-3571s-Robust-0.75-20241229_114918-image.fits'
    h = _with_band(_img(SB50_OLD_REST, SB50_WSCLEAN))
    h['BMAJ'], h['BMIN'], h['BPA'] = 0.5, 0.4, 10.0
    fits.writeto(src, np.zeros((4, 4), np.float32), h)
    own = pp.own_frequency(h, src)
    assert {k: own[k] for k in BAND} == BAND and isinstance(own['NCHANUSE'], int)
    inter = C.epoch_beam_header(_with_band(fits.Header(), FREQHI=52.0e6), str(src), 'I')        # over a template's
    assert {k: inter[k] for k in BAND} == BAND and pp.carried_frequency(inter, 'x') == own
    stamp = dict(scope='50MHz', stokes='I', start='2024-12-29T11:19:33', end='2024-12-29T12:19:14', inttime_s=3581.0, validate=False)
    p = fits.Header()
    pp.write_standard_header(p, freq=own, **stamp)
    assert {k: p[k] for k in BAND} == BAND and pp.carried_frequency(p, 'x') == own
    for freq in (None, {k: own[k] for k in ('RESTFRQ', 'CRVAL3', 'FREQSRC')}):  # a co-add; an image without the cards
        p = _with_band(fits.Header())
        pp.write_standard_header(p, freq=freq, **stamp)
        assert not set(BAND) & set(p), freq
    with pytest.raises(ValueError, match='or none'):
        pp.write_standard_header(fits.Header(), freq={k: v for k, v in own.items() if k != 'FREQHI'}, **stamp)
    for bad in ({'FREQHI': None}, {'FREQLO': 60.0e6}, {'FREQEFF': 50.0e6}, {'NCHANUSE': 0}, {'FREQHI': 54.9}, {'FREQLO': 'x'}):
        with pytest.raises(pp.OwnFrequencyRefused, match='are not the band of an image'):
            pp.own_frequency(_with_band(_img(SB50_OLD_REST, SB50_WSCLEAN), **bad), src)


def test_band_edges_refused_before_writing(tmp_path):
    p = tmp_path / 'p.fits'
    fits.writeto(p, np.zeros((2, 2), np.float32))
    before = open(p, 'rb').read()
    sb = pp.own_frequency(_img(SB50_OLD_REST, SB50_WSCLEAN), '50MHz-I-image.fits')     # a 50 MHz image on a Blue product
    lo, hi = cfg.WIDEBAND_BANDS_HZ['Blue']
    assert not lo <= SB50_WSCLEAN <= hi
    with pytest.raises(pp.OwnFrequencyRefused, match="outside Blue's band"):
        pp.write_standard_header(str(p), scope='Blue', stokes='I', start='2024-12-29T11:19:33',
                                 end='2024-12-29T12:19:14', inttime_s=3581.0, freq=sb, validate=False)
    assert open(p, 'rb').read() == before, 'a refused stamp must leave the file as it was'
    h = fits.Header()
    pp.write_standard_header(h, scope='50MHz', stokes='I', start='2024-12-29T11:19:33', end='2024-12-29T12:19:14',
                             inttime_s=3581.0, freq=sb, validate=False)
    assert h['CRVAL3'] == SB50_WSCLEAN and SB50['lo'] <= SB50_WSCLEAN <= SB50['hi']


def test_epoch_beam_header_carries_the_nights_frequency(tmp_path):
    from exopipe.phase3.lib.masters import coadd as C
    src = tmp_path / '50MHz-I-Taper-3571s-Robust-0.75-20241229_114918-image.fits'
    h = _img(SB50_OLD_REST, SB50_WSCLEAN)
    h['BMAJ'], h['BMIN'], h['BPA'] = 0.5, 0.4, 10.0
    fits.writeto(src, np.zeros((4, 4), np.float32), h)
    tmpl = fits.Header(); tmpl['CTYPE3'] = 'FREQ'; tmpl['CRVAL3'] = SB50['center']
    out = C.epoch_beam_header(tmpl, str(src), 'I')
    assert out['FREQAXIS'] == SB50_WSCLEAN and out['CRVAL3'] == SB50_WSCLEAN and out['RESTFRQ'] == SB50_OLD_REST
    assert out['FREQSRC'] == src.name
    out = C.epoch_beam_header(fits.Header(), str(src), 'I')         # no FREQ axis 3: none is added
    assert 'CRVAL3' not in out and out['FREQAXIS'] == SB50_WSCLEAN


def test_stale_work_frame_is_written_again(tmp_path):
    from exopipe.phase3.lib.search import deep_search as DS
    p = tmp_path / 'f.fits'
    own = _stamp(freq=pp.own_frequency(_img(GREEN_OWN, GREEN_OWN), 'G.fits'))
    assert not DS._frame_current(str(p), own)
    fits.writeto(p, np.zeros((2, 2), np.float32), _stamp())
    assert not DS._frame_current(str(p), own), 'a frame with cfg center (no FREQSRC) must be rewritten'
    assert DS._frame_current(str(p), _stamp()), 'a band-center frame is current for a band-center run (sub-LST)'
    fits.writeto(p, np.zeros((2, 2), np.float32), own, overwrite=True)
    assert DS._frame_current(str(p), own)
    other = _stamp(freq=pp.own_frequency(_img(GREEN_OWN + 1.0e5, GREEN_OWN + 1.0e5), 'G2.fits'))
    assert not DS._frame_current(str(p), other), 'a frame from another source must be rewritten'


def _cell(tmp_path, freqsrc=False, weights_row=True, src=(SB50_OLD_REST, SB50_WSCLEAN), carried=None, band=False):
    """A synthetic deep cell 10h_50MHz: one night's V residual (production-like: BEAMSRC epoch, HISTORY naming its own
    Phase-2 source, RESTFRQ, no FREQSRC), its own source under the night's Science dir, weights.csv, a master."""
    from astropy.wcs import WCS
    base = tmp_path / 'coadd' / '10h_50MHz'
    (base / 'subtracted').mkdir(parents=True)
    (base / 'coadd_final').mkdir()
    sci = tmp_path / 'phase2' / '10h' / '2024-12-29' / 'Science_x'
    (sci / '50MHz' / 'V' / 'deep').mkdir(parents=True)
    name = '50MHz-V-Taper-3571s-Robust-0-20241229_114918-image.fits'
    sh = _with_band(_img(*src)) if band else _img(*src)
    sh['BMAJ'], sh['BMIN'], sh['BPA'] = 0.5, 0.4, 10.0
    fits.writeto(sci / '50MHz' / 'V' / 'deep' / name, np.zeros((2, 2), np.float32), sh)
    with open(base / 'coadd_final' / 'weights.csv', 'w') as f:
        f.write('date,weight,sci_dir\n' + (f'2024-12-29,1.0,{sci}\n' if weights_row else '2024-12-30,1.0,/nowhere\n'))
    w = WCS(naxis=2); w.wcs.ctype = ['RA---SIN', 'DEC--SIN']; w.wcs.crval = [150.0, 40.0]; w.wcs.cdelt = [-0.1, 0.1]
    w.wcs.crpix = [1, 1]
    hdr0 = w.to_header()
    rh = hdr0.copy()
    rh['DATE-OBS'], rh['DATE-END'], rh['INTTIME'] = '2024-12-29T11:49:18', '2024-12-29T12:48:49', 3571.0
    rh['BMAJ'], rh['BMIN'], rh['BPA'], rh['BEAMSRC'], rh['RESTFRQ'] = 0.5, 0.4, 10.0, 'epoch', SB50_OLD_REST
    rh['HISTORY'] = f'Beam+RESTFRQ (V) from per-epoch source {name}'
    if freqsrc:
        pp.carry_frequency(rh, carried or {'RESTFRQ': 52.4e6, 'CRVAL3': 52.41e6, 'FREQSRC': 'carried.fits'})
    sp = base / 'subtracted' / '2024-12-29_V_sub_50MHz.fits'
    fits.writeto(sp, np.zeros((2, 2), np.float32), rh)
    m = base / 'coadd_final' / 'V_deep_Taper_R0_50MHz.fits'
    fits.writeto(m, np.zeros((2, 2), np.float32), hdr0)
    return str(base), hdr0, str(m), name


def _frame(DS, base, hdr0, m, cadence='deep', d='2024-12-29'):
    return DS._archive_frame_header(hdr0, base, d, '50MHz', 'V', 1.0, 0.01, 0.1, 0.1, m, None, m, 'T',
                                    '10h 50MHz', cadence=cadence)


def test_archive_frame_header_own_frequency(tmp_path, monkeypatch):
    from exopipe.phase3.lib.search import deep_search as DS
    from exopipe.phase3.lib.search import stack_frequency as SF
    monkeypatch.setattr(SF, '_cube_path', lambda lst, date, sb, S: str(tmp_path / 'no_cubes' / f'{lst}_{sb}.fits'))
    DS._RFREQ.clear(); DS._WSCI.clear()
    base, hdr0, m, name = _cell(tmp_path / 'a')                       # production's residual: no FREQSRC
    h = _frame(DS, base, hdr0, m)
    assert (h['RESTFRQ'], h['CRVAL3'], h['FREQSRC']) == (SB50_OLD_REST, SB50_WSCLEAN, name), (h['RESTFRQ'], h['CRVAL3'])
    assert h['FREQ_MIN'] == SB50['lo'] and h['FREQ_MAX'] == SB50['hi']
    sp = f'{base}/subtracted/2024-12-29_V_sub_50MHz.fits'
    assert DS._residual_frequency(sp, fits.getheader(sp), base, '2024-12-29', '50MHz', 'V', 'deep', 'x')['FREQSRC'] == name
    # a sub-LST stack without FREQSRC: read from its night's frames (stack_frequency); no flow cube here: refused
    with pytest.raises(pp.OwnFrequencyRefused, match='no flow cube'):
        _frame(DS, base, hdr0, m, cadence='10min')
    base, hdr0, m, _ = _cell(tmp_path / 'b', freqsrc=True)            # v2's residual: its carried values
    h = _frame(DS, base, hdr0, m)
    assert (h['RESTFRQ'], h['CRVAL3'], h['FREQSRC']) == (52.4e6, 52.41e6, 'carried.fits')
    assert not set(BAND) & set(h)
    base, hdr0, m, _ = _cell(tmp_path / 'e', band=True)               # with the frequencies it has data at
    h = _frame(DS, base, hdr0, m)
    assert {k: h[k] for k in BAND} == BAND
    base, hdr0, m, _ = _cell(tmp_path / 'f', freqsrc=True, carried={'RESTFRQ': 52.4e6, 'CRVAL3': 52.41e6, 'FREQSRC': 'c.fits', **BAND})
    h = _frame(DS, base, hdr0, m)
    assert {k: h[k] for k in BAND} == BAND
    base, hdr0, m, _ = _cell(tmp_path / 'c', weights_row=False)       # no weights.csv row for the night: refused
    with pytest.raises(pp.OwnFrequencyRefused, match='no Science dir'):
        _frame(DS, base, hdr0, m)
    base, hdr0, m, name = _cell(tmp_path / 'd')                       # its own source missing: refused
    os.remove(next(os.path.join(r, f) for r, _, fs in os.walk(tmp_path / 'd' / 'phase2') for f in fs if f == name))
    with pytest.raises(pp.OwnFrequencyRefused, match='not found'):
        _frame(DS, base, hdr0, m)


def test_provenance_gate_uses_the_same_lookup():
    """The input-provenance gate refuses an epoch whose own frequency cannot be read or lies outside the cell's band, per
    epoch (logged), before any frame is written: it calls _residual_frequency - the lookup _archive_frame_header uses, which
    applies the writer's own band check (products.refuse_out_of_band) - on every residual it reads, and records any other
    error of that lookup under its own reason."""
    src = open(os.path.join(REPO, 'exopipe/phase3/lib/search/deep_search.py')).read()
    fn = _funcs('exopipe/phase3/lib/search/deep_search.py')['run_deep_cell']
    gate = src.index('INPUT-PROVENANCE GATE (2026-09-05')
    calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, 'id', None) == '_residual_frequency']
    seg = src[gate:gate + 7000]
    assert calls and '_residual_frequency(_sp, _h, ebase, d, scope, _st, cadence' in seg and 'own frequency: ' in seg
    assert 'own frequency unreadable (' in seg
    wsh = _funcs('exopipe/phase3/core/products.py')['write_standard_header']
    assert any(isinstance(c, ast.Call) and getattr(c.func, 'id', None) == 'refuse_out_of_band' for c in ast.walk(wsh))


def test_gate_lookup_refuses_what_the_writer_would(tmp_path):
    """The reviewer's case (2026-12-11): a source whose RESTFRQ is in MHz, or another subband's, passed the gate and then
    failed the whole cell in the writer. Now the gate's lookup refuses it, for the own-source and the carried path."""
    from exopipe.phase3.lib.search import deep_search as DS
    for i, srcv in enumerate(((52.3, SB50_WSCLEAN), (40.0e6, 40.0e6))):   # RESTFRQ in MHz, axis in band; another subband
        DS._RFREQ.clear(); DS._WSCI.clear()
        base, hdr0, m, name = _cell(tmp_path / f's{i}', src=srcv)
        sp = f'{base}/subtracted/2024-12-29_V_sub_50MHz.fits'
        with pytest.raises(pp.OwnFrequencyRefused, match="outside 50MHz's band"):
            DS._residual_frequency(sp, fits.getheader(sp), base, '2024-12-29', '50MHz', 'V', 'deep', 'x')
    DS._RFREQ.clear(); DS._WSCI.clear()
    base, hdr0, m, _ = _cell(tmp_path / 'c', freqsrc=True, carried={'RESTFRQ': 40.0e6, 'CRVAL3': 40.0e6, 'FREQSRC': 'x.fits'})
    sp = f'{base}/subtracted/2024-12-29_V_sub_50MHz.fits'
    with pytest.raises(pp.OwnFrequencyRefused, match="outside 50MHz's band"):
        DS._residual_frequency(sp, fits.getheader(sp), base, '2024-12-29', '50MHz', 'V', 'deep', 'x')


def test_sublst_frame_frequency_read_for_stacks_built_before_1211(tmp_path, monkeypatch):
    """Gregg 2026-12-11 (item 2): a sub-LST stack carries its own frequency (the stack chain records it), replacing the
    band-center fallback. A 10-minute frame whose stack records none (built before 2026-12-11) carries the values read
    the stack chain's way from the night's frames (lib/search/stack_frequency, 2026-12-17: the full re-search of 9
    LSTs), never the band center and no fallback event; a stack whose frequency cannot be read, or lies outside the
    cell's band, is REFUSED (OwnFrequencyRefused - the gate refuses that night). The fallback site stays ruled
    'refuse' (a backstop); a deep frame is never it."""
    from exopipe.phase3.core import fallback
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.search import deep_search as DS
    from exopipe.phase3.lib.search import stack_frequency as SF
    assert CFG.fallbacks.SUBLST_FRAME_FREQUENCY_FALLBACK == 'refuse'
    assert CFG.fallbacks.RULED['SUBLST_FRAME_FREQUENCY_FALLBACK'].startswith('R-GREGG-20261211-RECOMMENDATIONS-APPROVED')
    DS._RFREQ.clear(); DS._WSCI.clear()
    base, hdr0, m, _ = _cell(tmp_path / 'a')
    calls = []

    def derived(value):
        def f(lst, date, scope, stokes, hs, what):
            calls.append((lst, date, scope, stokes, 'FREQSRC' in hs))
            if isinstance(value, Exception):
                raise value
            return {'RESTFRQ': value, 'CRVAL3': value, 'FREQSRC': '50MHz-Clean-Snapshot-20241229_114918-image.fits.fz'}
        return f
    KEY = '2024-12-29T00'                                  # a real 10-minute key: the night and its window
    shutil.copy(f'{base}/subtracted/2024-12-29_V_sub_50MHz.fits', f'{base}/subtracted/{KEY}_V_sub_50MHz.fits')
    monkeypatch.setattr(SF, 'stack_frequency', derived(SB50_WSCLEAN))
    m0 = fallback.mark()
    h = _frame(DS, base, hdr0, m, cadence='10min', d=KEY)
    assert (h['RESTFRQ'], h['CRVAL3'], h['FREQSRC']) == (SB50_WSCLEAN, SB50_WSCLEAN,
                                                         '50MHz-Clean-Snapshot-20241229_114918-image.fits.fz')
    assert calls == [('10h', '2024-12-29', '50MHz', 'V', False)], calls      # <lst>_<scope> tree dir, the night, Stokes
    assert 'SUBLST_FRAME_FREQUENCY_FALLBACK' not in str(fallback.since(m0))
    for value, match in ((pp.OwnFrequencyRefused('x: no flow cube'), 'no flow cube'), (40.0e6, "outside 50MHz's band")):
        DS._RFREQ.clear()
        monkeypatch.setattr(SF, 'stack_frequency', derived(value))
        with pytest.raises(pp.OwnFrequencyRefused, match=match):
            _frame(DS, base, hdr0, m, cadence='10min', d=KEY)
    DS._RFREQ.clear()
    sp = f'{base}/subtracted/{KEY}_V_sub_50MHz.fits'
    with pytest.raises(pp.OwnFrequencyRefused, match="outside 50MHz's band"):    # the gate's own call: the same check
        DS._residual_frequency(sp, fits.getheader(sp), base, KEY, '50MHz', 'V', '10min', 'x')
    DS._RFREQ.clear()
    other = tmp_path / 'b' / 'coadd' / 'not_a_cell'                    # a tree dir not named <lst>_<scope>: refused
    with pytest.raises(pp.OwnFrequencyRefused, match='is not <lst>_50MHz'):
        DS._residual_frequency(sp, fits.getheader(sp), str(other), KEY, '50MHz', 'V', '10min', 'x')
    m1 = fallback.mark()
    _frame(DS, base, hdr0, m, cadence='deep')
    assert 'SUBLST_FRAME_FREQUENCY_FALLBACK' not in str(fallback.since(m1)), 'a deep frame is never this fallback'


def test_sublst_cell_refused_before_any_frame_is_published():
    """#226 review S1 (2026-12-11): under the ruled 'refuse', a sub-LST cell with ANY searched night whose stack records no own
    frequency is refused at the input-provenance gate - after its per-epoch filtering, before the first archived frame is
    published - not inside the frame loop, where the nights sorted before it were already published. Under 'fallback' the
    gate does nothing (the band center is counted per frame in _frame_frequency)."""
    src = open(os.path.join(REPO, 'exopipe/phase3/lib/search/deep_search.py')).read()
    fn = _funcs('exopipe/phase3/lib/search/deep_search.py')['run_deep_cell']
    line = lambda i: src.count('\n', 0, i) + 1
    gate = src.index('INPUT-PROVENANCE GATE (2026-09-05')
    seg = src[gate:gate + 7000]
    assert '_nofreq.append((d, _st))' in seg
    chk = src.index("if fallback.policy('fallbacks.SUBLST_FRAME_FREQUENCY_FALLBACK') == 'refuse':")
    assert gate < chk and src.index('_nofreq = [x for x in _nofreq if x[0] in dates and (_inc is None or x[0] in _inc)]') < chk
    site = src.index("fallback.site('fallbacks.SUBLST_FRAME_FREQUENCY_FALLBACK'", chk)
    assert site - chk < 200
    pubs = [c.lineno for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, 'id', None) == '_archive_frame_publish']
    assert pubs and fn.lineno < line(chk) < min(pubs)
    # the check sits OUTSIDE the gate's try (whose except turns any exception into a RuntimeError, losing FallbackRefused)
    tail = src[src.index("input-provenance gate could not run ({_e}); REFUSING')"):chk]
    assert '_nofreq = [x for x in _nofreq if x[0] in dates and (_inc is None or x[0] in _inc)]' in tail
    # an APPEND (included_dates, the per-hour mode) is judged by the listed windows' stacks only: the cell's earlier frames
    # are published already (per-hour trial of 10h 2026-12-12: all 34 cells refused over earlier nights' stacks)
    inc = '_inc = set(included_dates) if included_dates else None'
    assert inc in tail and tail.index(inc) < tail.index('_nofreq = [x for x in _nofreq if x[0] in dates and (_inc is None or x[0] in _inc)]')
    code = inc + '\n' + '_nofreq = [x for x in _nofreq if x[0] in dates and (_inc is None or x[0] in _inc)]' + '\n'
    for included, want in ((None, [('2024-12-18', 'I'), ('2026-12-12', 'V')]),          # a whole-cell search: every night
                           (['2026-12-12'], [('2026-12-12', 'V')]),                       # an append: the listed night only
                           (['2026-12-13'], [])):                                         # an append of a night with its own
        ns = dict(included_dates=included, dates=['2024-12-18', '2026-12-12', '2026-12-13'],
                  _nofreq=[('2024-12-18', 'I'), ('2026-12-12', 'V'), ('2023-01-01', 'I')])  # 2023: not searched
        exec(code, ns)
        assert ns['_nofreq'] == want, (included, ns['_nofreq'])


def test_sublst_frame_carries_the_stacks_own_frequency(tmp_path):
    """A residual copied from a window the stack chain wrote since 2026-12-11 (clv15 phase3_sublst_stack.night_own_frequency:
    RESTFRQ/FREQAXIS/FREQSRC = the night's archived 10-s frame) makes a 10-minute frame with that frequency, no fallback; a
    wideband window's weighted mean (phase3_sublst_wideband.py) is checked against the group's own band."""
    from exopipe.phase3.core import fallback
    from exopipe.phase3.lib.search import deep_search as DS
    DS._RFREQ.clear(); DS._WSCI.clear()
    frame = '50MHz-Clean-Snapshot-20250414_132144-image.fits.fz'
    base, hdr0, m, _ = _cell(tmp_path / 'a', freqsrc=True,
                             carried={'RESTFRQ': SB50_WSCLEAN, 'CRVAL3': SB50_WSCLEAN, 'FREQSRC': frame})
    m0 = fallback.mark()
    h = _frame(DS, base, hdr0, m, cadence='10min')
    assert (h['RESTFRQ'], h['CRVAL3'], h['FREQSRC']) == (SB50_WSCLEAN, SB50_WSCLEAN, frame)
    assert 'SUBLST_FRAME_FREQUENCY_FALLBACK' not in str(fallback.since(m0))
    lo, hi = cfg.WIDEBAND_BANDS_HZ['Red']
    wb = fits.Header()
    pp.carry_frequency(wb, {'RESTFRQ': 33755093.0, 'CRVAL3': 33755093.0, 'FREQSRC': 'sublst_19h_2025-04-14_Red_V_w0.fits'})
    got = DS._residual_frequency('wb.fits', wb, base, '2025-04-14', 'Red', 'V', '10min', 'x')
    assert got['CRVAL3'] == 33755093.0 and lo <= got['RESTFRQ'] <= hi
    pp.carry_frequency(wb, {'RESTFRQ': SB50_WSCLEAN, 'CRVAL3': SB50_WSCLEAN, 'FREQSRC': 'x.fits'})
    with pytest.raises(pp.OwnFrequencyRefused, match="outside Red's band"):
        DS._residual_frequency('wb2.fits', wb, base, '2025-04-14', 'Red', 'V', '10min', 'x')


def test_sublst_window_content_checks_the_frames_own_frequency(tmp_path, monkeypatch):
    """#226 review S3: the sub-LST window content test re-reads the Phase-1 frame FREQSRC names (core.inputs.frame_root) and
    requires its own frequency, in the subband; the _nframes/_pb maps carry no frequency card."""
    from astropy.io import fits
    from exopipe.common import phase2_config as p2
    from exopipe.phase3.core import inputs
    from exopipe.phase3.lib.masters import tests_sublst as M
    fn = getattr(M.window_own_frequency, '__wrapped__', M.window_own_frequency)
    own = 52433349.609375
    fr = tmp_path / 'p1' / '19h' / '2025-04-14' / 'Run_X' / '50MHz' / 'snapshots_clean'
    fr.mkdir(parents=True)
    name = '50MHz-Clean-Snapshot-20250414_132144-image.fits'
    fh = fits.Header()
    fh['NAXIS'] = 0
    fh['CTYPE3'], fh['CRVAL3'] = 'FREQ', own
    fits.PrimaryHDU(header=fh).writeto(str(fr / name))
    monkeypatch.setattr(inputs, 'frame_root', lambda lst, date: str(tmp_path / 'p1'))
    monkeypatch.setattr(inputs, 'phase1_run_pin', lambda lst, date, path=None: None)
    d = tmp_path / 'w' / '19h_2025-04-14' / '50MHz' / 'I'
    d.mkdir(parents=True)
    w = str(d / 'sublst_19h_2025-04-14_50MHz_I_w0.fits')

    def write(rest, src=name, sib_card=False):
        h = fits.Header()
        h['RESTFRQ'], h['FREQAXIS'], h['FREQSRC'] = rest, rest, src
        fits.writeto(w, np.zeros((2, 2), np.float32), h, overwrite=True)
        for sfx in ('_nframes', '_pb'):
            hs = fits.Header()
            if sib_card:
                hs['RESTFRQ'] = rest
            fits.writeto(w[:-5] + sfx + '.fits', np.zeros((2, 2), np.float32), hs, overwrite=True)
        return fn(w)
    assert write(own)[0] is True
    assert write(p2.SUBBAND_FREQ_HZ['50MHz']['center'])[0] is False                 # cfg's center, a real frame named
    assert write(own, src='41MHz-Clean-Snapshot-20250414_132144-image.fits')[0] is False
    assert write(own, src='50MHz-Clean-Snapshot-20250414_132154-image.fits')[0] is False   # no such frame
    assert write(own, sib_card=True)[0] is False                                      # a PB / count map with RESTFRQ


def test_sublst_wideband_content_checks_the_weighted_own_frequency(tmp_path):
    """#226 review S3: a wideband window's RESTFRQ/FREQAXIS = the WBWGTS-weighted mean of its members' (within the 4-digit
    bound), RESTFRQ - FREQAXIS exact, FREQAXIS = WBFREQ, FREQSRC = the window stack; PB / count maps carry no card."""
    from astropy.io import fits
    from exopipe.phase3.lib.frames import tests_sublst as F
    f = {'18MHz': 20277099.609375, '23MHz': 24870849.609375}
    w = np.array([0.25, 0.75])
    ms = []
    for b, v in f.items():
        h = fits.Header()
        h['RESTFRQ'], h['FREQAXIS'], h['FREQSRC'] = v, v, b + '-Clean-Snapshot-20250414_132144-image.fits'
        ms.append(str(tmp_path / (b + '.fits')))
        fits.writeto(ms[-1], np.zeros((2, 2), np.float32), h)
    mean = float(np.sum(w * np.array(list(f.values()))))

    def run(rest, axis=None, src='sublst_19h_2025-04-14_Red_I_w0.fits', kind='stack', wb=None):
        h = fits.Header()
        axis = rest if axis is None else axis
        h['RESTFRQ'], h['FREQAXIS'], h['FREQSRC'], h['WBFREQ'] = rest, axis, src, axis if wb is None else wb
        return F._wideband_frequency_problems(h, 'Red', 'I', 0, '19h', '2025-04-14', kind, list(f), w, ms)
    assert run(mean) == []
    assert run(mean + 12000.0)                                  # every member at cfg's center instead: ~12 kHz off
    assert run(mean + 5.0, axis=mean)                           # RESTFRQ off its own weights
    assert run(mean, src='x.fits')
    assert run(mean, wb=mean + 100.0)
    h = fits.Header()
    h['RESTFRQ'] = mean
    assert F._wideband_frequency_problems(h, 'Red', 'I', 0, '19h', '2025-04-14', 'pb', list(f), w, ms)
    assert F._wideband_frequency_problems(fits.Header(), 'Red', 'I', 0, '19h', '2025-04-14', 'nf', list(f), w, ms) == []


def test_extra_frequency_refused_before_writing(tmp_path):
    p = tmp_path / 'p.fits'
    fits.writeto(p, np.zeros((2, 2), np.float32))
    before = open(p, 'rb').read()
    with pytest.raises(ValueError, match='in extra'):
        pp.write_standard_header(str(p), scope='50MHz', stokes='I', start='2024-12-29T11:19:33', end='2024-12-29T12:19:14',
                                 inttime_s=3581.0, extra={'CRVAL3': 5.0e7}, validate=False)
    assert open(p, 'rb').read() == before, 'a refused stamp must leave the file as it was'


def test_followup_refusals_reach_the_unit_gate():
    """A refused snapshot frame raises (the dossier prints '[io] WARN burst all-sky save failed:'), and a 10-minute dossier
    without its discovery frame's time block prints a refused-sub-product line: both prefixes are in the investigate step's
    gate (steps/followup._SWALLOWED), so the unit is refused, not done."""
    from exopipe.phase3.steps import followup as SF
    pre = [p for p, _ in SF._SWALLOWED]
    snap = open(os.path.join(REPO, 'exopipe/phase3/followup/snapshots.py')).read()
    i = snap.index('own = PP.own_frequency(hdr, src)')
    assert 'raise PP.OwnFrequencyRefused(' in snap[i:i + 700] and 'continue' not in snap[i:i + 700]
    assert 'os.remove(w)' in snap[i:i + 700], 'a refused set must remove the frames this call already wrote'
    assert '[io] WARN burst all-sky save failed:' in pre
    dos = open(os.path.join(REPO, 'exopipe/phase3/followup/dossier.py')).read()
    j = dos.index("elif cand.cadence == '10min':")
    line = dos[j:j + 300].split("print('", 1)[1].split("'", 1)[0].strip()
    assert any(line.startswith(p) for p in pre), line


def test_archive_guard_cards_absent(tmp_path):
    """coadd.refuse_archive_frequency_rewrite: a card absent from both frames is unchanged (passes); absent from one is a
    change (refused); a different value is refused."""
    from exopipe.phase3.lib.masters import coadd as C
    a, b = tmp_path / 'archived.fits', tmp_path / 'new.fits'
    fits.writeto(a, np.zeros((2, 2), np.float32))
    fits.writeto(b, np.zeros((2, 2), np.float32))
    C.refuse_archive_frequency_rewrite(str(b), str(a))
    fits.setval(b, 'RESTFRQ', value=GREEN_OWN)
    with pytest.raises(RuntimeError, match='REFUSING'):
        C.refuse_archive_frequency_rewrite(str(b), str(a))
    fits.setval(a, 'RESTFRQ', value=GREEN_CENTER)
    with pytest.raises(RuntimeError, match='RESTFRQ'):
        C.refuse_archive_frequency_rewrite(str(b), str(a))
    fits.setval(a, 'RESTFRQ', value=GREEN_OWN)
    C.refuse_archive_frequency_rewrite(str(b), str(a))


# ---- (viii) AST: every write_standard_header call site, classified ----
# (file, enclosing function as dotted nesting) -> class. 'single': a product of ONE night's image - passes freq=.
# 'single-runtime': passes its caller's **flags, and refuses at run time without freq (followup io_products._stamp, every
# follow-up product). 'master': a Master or another product of more than one night - cfg's center, no freq=.
# 'not run': a single-night writer no v2 step runs (traced 2026-12-11) - left as production wrote it. 'selftest'.
CALL_SITES = {
    ('exopipe/phase3/lib/masters/coadd.py', 'epoch_standard_header'): 'single',
    ('exopipe/phase3/lib/search/deep_search.py', '_archive_frame_header'): 'single',
    ('exopipe/phase3/followup/io_products.py', '_stamp'): 'single-runtime',
    ('exopipe/phase3/lib/masters/coadd.py', '_stamp_master_standard'): 'master',
    ('exopipe/phase3/lib/hybrid/master.py', '_write_product'): 'master',
    ('exopipe/phase3/lib/hybrid/recon.py', 'write_pbcorr_split'): 'master',
    ('exopipe/phase3/lib/hybrid/recon.py', 'write_master'): 'master',
    ('exopipe/phase3/lib/hybrid/wideband.py', 'combine_wideband'): 'master',
    ('exopipe/phase3/lib/masters/striation.py', 'write_products'): 'master',
    ('exopipe/phase3/lib/mosaic/conformance_pass.py', 'main.stamp'): 'master',
    ('exopipe/phase3/lib/mosaic/gen_common.py', 'stamp_products'): 'master',
    ('exopipe/phase3/lib/mosaic/steps_conform.py', 'stage_job.stamp'): 'master',
    ('exopipe/phase3/lib/search/identification.py', '_write_master'): 'master',
    ('exopipe/phase3/phase3_tenmin.py', '_write_master'): 'master',
    # reached only from identification's own CLI stages (main / stage_detect / stage_search / stage_msub), never from the
    # functions the deep search imports (build_sigma_stack, run_identification_i/_v, inner_rms)
    ('exopipe/phase3/lib/search/identification.py', 'stage_prep'): 'not run',
    ('exopipe/phase3/lib/search/identification.py', 'stage_msub._write_sub'): 'not run',
    ('exopipe/phase3/lib/search/identification.py', '_native_msub'): 'not run',
    ('exopipe/phase3/lib/search/identification.py', '_detection_header'): 'not run',
    # legacy top-level modules of the retired I-deep / old 10-minute chains (no step imports them)
    ('exopipe/phase3/phase3_i_deep.py', '_archive_matched_resid'): 'not run',
    ('exopipe/phase3/phase3_i_gate_ledger.py', 'run'): 'not run',
    ('exopipe/phase3/phase3_i_psfmatch_ab.py', 'main'): 'not run',
    ('exopipe/phase3/phase3_save_residuals.py', '_write'): 'not run',
    ('exopipe/phase3/phase3_tenmin.py', '_write_product'): 'not run',
    # the RETIRED old 10-minute chain (Run_P3T4; module docstring; the production 10-minute tier is the sub-LST chain)
    ('exopipe/phase3/tenmin_frames.py', '_build_night'): 'not run',
    ('exopipe/phase3/tenmin_frames.py', '_per_bin_loo_subtract'): 'not run',
    ('exopipe/phase3/core/products.py', '_selftest_header'): 'selftest',
}
# (writer, the call placing the archive frame: its function name and the source text of its first argument)
ARCHIVE_GUARD = {'exopipe/phase3/lib/search/deep_search.py': ('_archive_frame_publish', '_archive_write_merged', 'path')}


def _call_sites():
    """{(file, dotted enclosing function): [write_standard_header calls]} over every tracked module of the package."""
    import subprocess
    files = subprocess.run(['git', 'ls-files', 'exopipe/*.py', 'exopipe/**/*.py'], cwd=REPO, capture_output=True,
                           text=True, check=True).stdout.split()
    out = {}

    def walk(rel, node, stack):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(rel, ch, stack + [ch.name])
                continue
            if isinstance(ch, ast.Call) and getattr(ch.func, 'attr', getattr(ch.func, 'id', None)) == 'write_standard_header':
                out.setdefault((rel, '.'.join(stack) or '<module>'), []).append(ch)
            walk(rel, ch, stack)
    for rel in sorted(set(files)):
        walk(rel, ast.parse(open(os.path.join(REPO, rel)).read()), [])
    return out


def _funcs(rel):
    tree = ast.parse(open(os.path.join(REPO, rel)).read())
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _stamp_calls(fn):
    return [c for c in ast.walk(fn) if isinstance(c, ast.Call)
            and getattr(c.func, 'attr', getattr(c.func, 'id', None)) == 'write_standard_header']


def _freq_kw(call):
    kw = {k.arg: k.value for k in call.keywords}
    return 'freq' in kw and not (isinstance(kw['freq'], ast.Constant) and kw['freq'].value is None)


def test_every_call_site_is_classified():
    sites = _call_sites()
    unclassified = sorted(set(sites) - set(CALL_SITES))
    gone = sorted(set(CALL_SITES) - set(sites))
    assert not unclassified, f'write_standard_header call sites not classified in CALL_SITES: {unclassified}'
    assert not gone, f'CALL_SITES lists sites that no longer call write_standard_header: {gone}'
    for key, calls in sites.items():
        cls = CALL_SITES[key]
        for c in calls:
            if cls == 'single':
                assert _freq_kw(c), f'{key} line {c.lineno}: a single-night writer without freq='
            elif cls == 'master':
                assert not _freq_kw(c), f'{key} line {c.lineno}: a Master writer with freq='
            elif cls == 'single-runtime':
                assert any(k.arg is None for k in c.keywords), f'{key} line {c.lineno}: no **flags'
    from exopipe.phase3.followup import io_products
    import inspect
    assert "flags.get('freq') is None" in inspect.getsource(io_products._stamp)


def test_archive_writers_refuse_a_frequency_rewrite():
    for rel, (name, place, arg0) in ARCHIVE_GUARD.items():
        src = open(os.path.join(REPO, rel)).read()
        fn = _funcs(rel)[name]
        calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call)]
        fname = lambda c: getattr(c.func, 'attr', getattr(c.func, 'id', None))                     # noqa: E731
        guard = [c.lineno for c in calls if fname(c) == 'refuse_archive_frequency_rewrite']
        placed = [c.lineno for c in calls if fname(c) == place and c.args
                  and ast.get_source_segment(src, c.args[0]) == arg0]
        assert guard, f'{rel}:{name} does not call refuse_archive_frequency_rewrite'
        assert placed, f'{rel}:{name} has no {place}({arg0}, ...) call'
        assert min(guard) < min(placed), f'{rel}:{name}: the frame is placed (line {min(placed)}) before the guard'


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
