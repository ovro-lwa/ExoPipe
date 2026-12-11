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
  (iv)   tenmin_frames._frame_frequency: one Phase-2 frame -> its own; same-night frames that agree -> the longest's; frames
         that differ -> the duration-weighted mean, FREQSRC naming the count; a frame with no frequency -> refused;
  (v)    coadd.epoch_beam_header carries the night's FREQAXIS and FREQSRC on a stage-B residual and sets CRVAL3 when the
         header has a FREQ axis 3;
  (vi)   deep_search._frame_current: a work search frame without FREQSRC is written again;
  (vii)  AST: every single-night writer passes freq= to write_standard_header, every Master writer does not, and the
         archive writers of single-night frames call coadd.refuse_archive_frequency_rewrite before placing a frame.

Run standalone:  python tests/test_single_night_own_frequency.py
"""
import ast
import os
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


def test_tenmin_frame_frequency():
    from exopipe.phase3 import tenmin_frames as TF
    a = (None, 600.0, _img(SB50_OLD_REST, SB50_WSCLEAN), '/p/a.fits')
    b = (None, 300.0, _img(SB50_OLD_REST, SB50_WSCLEAN), '/p/b.fits')
    c = (None, 200.0, _img(SB50_OLD_REST + 6000.0, SB50_WSCLEAN + 6000.0), '/p/c.fits')
    assert TF._frame_frequency([a])['FREQSRC'] == 'a.fits'
    assert TF._frame_frequency([b, a])['FREQSRC'] == 'a.fits'                 # agree: the longest frame's
    f = TF._frame_frequency([a, c])
    assert f['FREQSRC'] == 'duration-weighted mean of 2 frames', f
    assert abs(f['CRVAL3'] - (SB50_WSCLEAN + 6000.0 * 200.0 / 800.0)) < 1e-6, f
    with pytest.raises(pp.OwnFrequencyRefused):
        TF._frame_frequency([a, (None, 100.0, _img(None, None), '/p/d.fits')])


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
    assert not DS._frame_current(str(p))
    fits.writeto(p, np.zeros((2, 2), np.float32), _stamp())
    assert not DS._frame_current(str(p)), 'a frame with cfg center (no FREQSRC) must be rewritten'
    fits.writeto(p, np.zeros((2, 2), np.float32), _stamp(freq=pp.own_frequency(_img(GREEN_OWN, GREEN_OWN), 'G.fits')),
                 overwrite=True)
    assert DS._frame_current(str(p))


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


# ---- (vii) AST: who passes freq= ----
SINGLE_NIGHT = {'exopipe/phase3/lib/masters/coadd.py': ['epoch_standard_header'],
                'exopipe/phase3/lib/search/deep_search.py': ['_archive_frame_header'],
                'exopipe/phase3/tenmin_frames.py': ['_build_night', '_per_bin_loo_subtract']}
MASTER = {'exopipe/phase3/lib/masters/coadd.py': ['_stamp_master_standard'],
          'exopipe/phase3/phase3_tenmin.py': ['_write_master'],
          'exopipe/phase3/lib/search/identification.py': ['_write_master']}
# (writer, the call placing the archive frame: its function name and the source text of its first argument)
ARCHIVE_GUARD = {'exopipe/phase3/lib/search/deep_search.py': ('_archive_frame_publish', '_archive_write_merged', 'path'),
                 'exopipe/phase3/tenmin_frames.py': ('_per_bin_loo_subtract', 'replace', "_fdst + '.part'")}


def _funcs(rel):
    tree = ast.parse(open(os.path.join(REPO, rel)).read())
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _stamp_calls(fn):
    return [c for c in ast.walk(fn) if isinstance(c, ast.Call)
            and getattr(c.func, 'attr', getattr(c.func, 'id', None)) == 'write_standard_header']


def _freq_kw(call):
    kw = {k.arg: k.value for k in call.keywords}
    return 'freq' in kw and not (isinstance(kw['freq'], ast.Constant) and kw['freq'].value is None)


def test_single_night_writers_pass_freq_and_masters_do_not():
    for table, want in ((SINGLE_NIGHT, True), (MASTER, False)):
        for rel, names in table.items():
            fns = _funcs(rel)
            for name in names:
                calls = _stamp_calls(fns[name])
                assert calls, f'{rel}:{name} no longer calls write_standard_header'
                for c in calls:
                    assert _freq_kw(c) is want, f'{rel}:{name} line {c.lineno}: freq= {"missing" if want else "given"}'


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
