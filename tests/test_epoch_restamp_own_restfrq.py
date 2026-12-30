#!/usr/bin/env python3
"""STANDING TEST - the epoch restamp keeps the epoch's OWN RESTFRQ (R1 amendment #1).

Ruling: fix_ledger R1-amendment1-GO and R1-amendment1-complete (Gregg 2026-08-13): epoch products carry BMAJ/BMIN/BPA/RESTFRQ
from the epoch's OWN Phase-2 source, with fallback forbidden.

coadd.epoch_standard_header (the archive publish's restamp of a member's epoch, and D-ADMIT's stamp of an admitted night's epoch)
calls core/products.write_standard_header, whose frequency block writes cfg's band center into RESTFRQ and CRVAL3. Before this
test's fix that overwrote the epoch's own RESTFRQ: a wideband epoch (Green 10h 2024-12-29: own source 52,329,014.962 Hz, cfg
center 52,445,232.0 Hz) then failed the content tests that compare RESTFRQ with the own source at a relative 1e-9
(lib/masters/tests.py header_own_beam for coadd_epoch, admitted_header for admitted_epoch).

Asserts, on products written through the real write path (save_epoch_residual, then epoch_standard_header; no archive inputs):
  (i)   wideband: a Green epoch whose own source RESTFRQ (= its frequency axis) differs from cfg's Green center gets the
        source's RESTFRQ and frequency axis (CRVAL3) through the restamp - read from the source its HISTORY names under the
        night's Science dir, also when the epoch's own cards hold cfg's center (as one stamped before the fix does), while
        FREQ_MIN / FREQ_MAX / CDELT3 / BANDWDTH are cfg's exact band edges; the stamped product passes header_own_beam and
        admitted_header against its source;
  (ii)  subband: a 50 MHz epoch gets its source's RESTFRQ, for the value an archived Phase-2 image carries (52,445,232.0 Hz,
        the RESTFRQ the pre-2026-12 cfg wrote) and for the WSClean channel-axis center of the same image (52,433,349.609375 Hz),
        and in CRVAL3 the source's frequency axis (that WSClean center) - both cards mirror the source, not cfg;
  (iii) REFUSED (coadd.EpochHeaderRefusal, a RuntimeError) before anything is written - no fallback to the epoch's card or
        cfg: an epoch product without its own-source provenance (BEAMSRC 'epoch' and the HISTORY line naming its per-epoch
        source for its Stokes, as save_epoch_residual writes them); no Science dir; the named source not found there; a
        source with no RESTFRQ, or a non-numeric or non-positive one; a source whose frequency axis is not a number; two
        copies of the source that disagree; a caller-given source (D-ADMIT's own_src) whose name is not the HISTORY's;
  (v)   the archive publish's stamp (coadd.epoch_publish_stamp): an epoch stamped before whose RESTFRQ is cfg's center (the
        pre-fix stamp) is stamped again with its own source's values, through a copy that replaces the file in one rename (a
        reader holding the old file still reads the old bytes; no temporary file left); one whose RESTFRQ and CRVAL3 are
        already its own source's is left as it was (same bytes, same inode);
  (vi)  the LAST HISTORY line naming a per-epoch source wins (a re-headered product), and a caller-given own_src is used
        without a Science dir;
  (vii) coadd.refuse_archive_frequency_rewrite: an archived epoch whose RESTFRQ or CRVAL3 differs from the stamped one is
        not replaced (RuntimeError); an identical one or a new destination passes.
  (iv)  D-ADMIT: a refused stamp inside core/placement.atomic_many places none of the night's products and leaves no
        temporary file, and admit_stages catches coadd.EpochHeaderRefusal around that block and refuses the night by name
        (gate 'admit.epoch_header') instead of ending the stage.
  (viii) the archive publish (coadd._archive_publish_cell) stamps and checks every epoch before its first archive write: an
        archived epoch whose frequency would change refuses the cell with nothing copied (no master, PB map, cell file or
        epoch); the stamp copy of the working epoch goes through placement.copy_verified; without the conflict the cell
        publishes.

Run standalone:  python tests/test_epoch_restamp_own_restfrq.py
Missing third-party packages are reported UNTESTED-IMPORT (with the reason), never silently skipped.
"""
import csv
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

_IMPORT_ERROR = None
try:
    import numpy as np
    from astropy.io import fits
    from exopipe.common import config as cfg
    import exopipe.phase3.lib.masters.coadd as cfp
    from exopipe.phase3.lib.masters import tests as MT
except Exception as e:                                    # pragma: no cover
    _IMPORT_ERROR = f'{e.__class__.__name__}: {e}'

DATE = '2024-12-29'
LST = '10h'
# The archived Green 10h 2024-12-29 epoch's own Phase-2 source (RESTFRQ = CRVAL3 in that image), and the archived 50 MHz Phase-2
# image of the same night: RESTFRQ as the pre-2026-12 cfg wrote it, CRVAL3 as WSClean wrote it (the channel-axis center).
GREEN_OWN_HZ = 52329014.96230366
SB50_OLD_CFG_HZ = 52445232.0
SB50_WSCLEAN_HZ = 52433349.609375
BEAM = dict(BMAJ=0.1458810709937129, BMIN=0.1339876977856135, BPA=34.17104278661974)


def _band(scope):
    """cfg's exact band edges and center [Hz] for a scope (the frequency block's own lookup)."""
    if scope in cfg.SUBBAND_FREQ_HZ:
        b = cfg.SUBBAND_FREQ_HZ[scope]
        return b['lo'], b['hi'], b['center']
    lo, hi = cfg.WIDEBAND_BANDS_HZ[scope]
    return lo, hi, (lo + hi) / 2.0


def _cell(tmp, scope, own_hz, crval3_hz=None):
    """A minimal cell: the night's Phase-2 source under its Science dir, weights.csv naming that dir, and the night's I epoch
    written by save_epoch_residual (the epoch's own beam + RESTFRQ, BEAMSRC, HISTORY). Returns (epoch path, source path)."""
    sci = os.path.join(tmp, 'Science_test')
    src_dir = os.path.join(sci, scope, 'I', 'deep')
    os.makedirs(src_dir)
    src = os.path.join(src_dir, f'{scope}-I-Taper-3571s-Robust-0.75-20241229_114918-image.fits')
    sh = fits.Header()
    for k, v in BEAM.items():
        sh[k] = v
    sh['RESTFRQ'] = own_hz
    sh['CTYPE3'] = 'FREQ'
    sh['CRVAL3'] = own_hz if crval3_hz is None else crval3_hz
    sh['DATE-OBS'] = '2024-12-29T11:19:33.000'
    sh['DATE-END'] = '2024-12-29T12:19:04.000'
    sh['INTTIME'] = 3571.0
    fits.writeto(src, np.zeros((8, 8), dtype=np.float32), sh)
    cell = os.path.join(tmp, f'{LST}_{scope}')
    for d in ('coadd_final', 'subtracted'):
        os.makedirs(os.path.join(cell, d))
    with open(os.path.join(cell, 'coadd_final', 'weights.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'sci_dir', 'in_master'])
        w.writerow([DATE, sci, '1'])
    tmpl = fits.Header()
    tmpl['NAXIS'] = 2
    tmpl['NAXIS1'] = 8
    tmpl['NAXIS2'] = 8
    tmpl['CTYPE1'] = 'RA---SIN'
    tmpl['CTYPE2'] = 'DEC--SIN'
    tmpl['CRVAL1'] = 150.0
    tmpl['CRVAL2'] = 37.0
    tmpl['CDELT1'] = -0.03125
    tmpl['CDELT2'] = 0.03125
    tmpl['CRPIX1'] = 4.0
    tmpl['CRPIX2'] = 4.0
    for k, v in dict(BMAJ=0.1414852996307893, BMIN=0.1336650227868275, BPA=31.45531107254968,
                     RESTFRQ=52159673.584604).items():                  # a template whose beam + RESTFRQ are not the epoch's
        tmpl[k] = v
    ep = os.path.join(cell, 'subtracted', f'{DATE}_I_epoch_{scope}.fits')
    cfp.save_epoch_residual(ep, np.ones((8, 8), dtype=np.float32), cfp.epoch_time_header(tmpl, src), src, tmpl, 'I')
    return ep, src


def _sci(src):
    """The Science dir above <sci>/<scope>/<st>/deep/<source>."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(src))))


def _assert_kept(ep, scope, own_hz, axis_hz=None):
    h = fits.getheader(ep)
    lo, hi, c = _band(scope)
    axis_hz = own_hz if axis_hz is None else axis_hz
    assert float(h['RESTFRQ']) == own_hz, f'RESTFRQ {h["RESTFRQ"]!r} is not the own source value {own_hz!r}'
    assert float(h['CRVAL3']) == axis_hz, f'CRVAL3 {h["CRVAL3"]!r} is not the own source frequency axis {axis_hz!r}'
    assert h['CTYPE3'] == 'FREQ', h.get('CTYPE3')
    for k, v in (('FREQ_MIN', lo), ('FREQ_MAX', hi), ('CDELT3', hi - lo), ('BANDWDTH', hi - lo)):
        assert float(h[k]) == v, f'{k} {h[k]!r} is not cfg\'s exact band value {v!r}'
    assert h.get('BEAMSRC') == 'epoch', h.get('BEAMSRC')
    assert h.get('PRODNAME'), 'no PRODNAME stamped'
    assert h.comments['RESTFRQ'] == "[Hz] the night's own image RESTFRQ", h.comments['RESTFRQ']
    assert h.comments['CRVAL3'] == "[Hz] the night's own image frequency axis", h.comments['CRVAL3']
    # FREQSRC (2026-12-11): the stamp names the image its frequency was read from - the epoch's own Phase-2 source
    assert h.get('FREQSRC') == f'{scope}-I-Taper-3571s-Robust-0.75-20241229_114918-image.fits', h.get('FREQSRC')
    assert 'FREQAXIS' not in h, 'an intermediate card (FREQAXIS) left on the stamped product'


def test_the_nights_band_is_stamped():
    """FREQLO, FREQHI, FREQEFF, NCHANUSE of the own source stand on the stamped epoch; three of them are refused, the file kept."""
    band = {'FREQLO': 50.3e6, 'FREQHI': 54.9e6, 'FREQEFF': 52.5e6, 'NCHANUSE': 180}
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    try:
        ep, src = _cell(tmp, '50MHz', SB50_OLD_CFG_HZ, SB50_WSCLEAN_HZ)
        for k, v in band.items():
            fits.setval(src, k, value=v)
        cfp.epoch_standard_header(ep, '50MHz', 'I', LST, sci_dir=_sci(src))
        _assert_kept(ep, '50MHz', SB50_OLD_CFG_HZ, SB50_WSCLEAN_HZ)
        h = fits.getheader(ep)
        assert {k: h.get(k) for k in band} == band, {k: h.get(k) for k in band}
        fits.delval(src, 'FREQHI')
        with open(ep, 'rb') as f:
            before = f.read()
        try:
            cfp.epoch_standard_header(ep, '50MHz', 'I', LST, sci_dir=_sci(src))
        except cfp.EpochHeaderRefusal as e:
            assert 'are not the band of an image' in str(e), e
        else:
            raise AssertionError('stamped with three of the four cards')
        with open(ep, 'rb') as f:
            assert f.read() == before
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_wideband_keeps_own_restfrq():
    """(i) Green: RESTFRQ and CRVAL3 from the own source; band edges are cfg's; header_own_beam and admitted_header pass."""
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    try:
        ep, src = _cell(tmp, 'Green', GREEN_OWN_HZ)
        _lo, _hi, center = _band('Green')
        assert abs(center - GREEN_OWN_HZ) > 1.0, ('the case does not bite: cfg Green center equals the own value', center)
        fits.setval(ep, 'RESTFRQ', value=center)              # the epoch's own cards as a pre-fix stamp left them: the values
        fits.setval(ep, 'CRVAL3', value=center)
        cfp.epoch_standard_header(ep, 'Green', 'I', LST, sci_dir=_sci(src))   # must come from the source, not the card
        _assert_kept(ep, 'Green', GREEN_OWN_HZ)
        ok, n, detail = MT.header_own_beam(ep)
        assert ok and 'equal to own source' in detail, f'header_own_beam: {ok} {n} {detail}'
        ok, n, detail = MT.admitted_header(ep, source=src)
        assert ok and 'equal to its source' in detail, f'admitted_header: {ok} {n} {detail}'
        print(f'      Green: RESTFRQ = CRVAL3 = {GREEN_OWN_HZ} Hz from the source (cfg center {center} Hz); {detail}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_subband_keeps_own_restfrq():
    """(ii) 50 MHz: RESTFRQ = the source's (old-cfg value or WSClean center), CRVAL3 = the source's axis (WSClean)."""
    _lo, _hi, center = _band('50MHz')
    vals = (SB50_OLD_CFG_HZ, SB50_WSCLEAN_HZ)
    assert any(abs(v - center) > 1.0 for v in vals), ('neither value differs from cfg 50 MHz center', center)
    for own in vals:
        tmp = tempfile.mkdtemp(prefix='epochfreq_')
        try:
            ep, src = _cell(tmp, '50MHz', own, crval3_hz=SB50_WSCLEAN_HZ)
            cfp.epoch_standard_header(ep, '50MHz', 'I', LST, sci_dir=_sci(src))
            _assert_kept(ep, '50MHz', own, SB50_WSCLEAN_HZ)
            ok, n, detail = MT.header_own_beam(ep)
            assert ok and 'equal to own source' in detail, f'header_own_beam: {ok} {n} {detail}'
            ok, n, detail = MT.admitted_header(ep, source=src)
            assert ok, f'admitted_header: {ok} {n} {detail}'
            print(f'      50MHz: RESTFRQ = {own} Hz, CRVAL3 = {SB50_WSCLEAN_HZ} Hz, both the source\'s (cfg center {center} Hz)')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


SRCNAME = 'Green_I_deep_Taper_Robust-0.75_dewarped_20241229_LST10h.fits'


def _bare_epoch(path, beamsrc='epoch', history='I'):
    """An epoch product with a complete time block (without the gates it would be stamped with cfg's center) whose RESTFRQ
    card is cfg's Green center, naming SRCNAME as its per-epoch source (split over two HISTORY cards, as astropy wraps it)."""
    h = fits.Header()
    for k, v in BEAM.items():
        h[k] = v
    h['RESTFRQ'] = _band('Green')[2]
    h['DATE-OBS'] = '2024-12-29T11:19:33.000'
    h['DATE-END'] = '2024-12-29T12:19:04.000'
    h['INTTIME'] = 3571.0
    if beamsrc is not None:
        h['BEAMSRC'] = beamsrc
    if history is not None:
        h.add_history(f'Beam+RESTFRQ ({history}) from per-epoch source {SRCNAME} [R1-amendment1]')
    fits.writeto(path, np.ones((8, 8), dtype=np.float32), h)
    return path


def _source(sci, restfrq, sub=('Green', 'I', 'deep'), name=SRCNAME, crval3=None):
    d = os.path.join(sci, *sub)
    os.makedirs(d, exist_ok=True)
    h = fits.Header()
    for k, v in BEAM.items():
        h[k] = v
    if restfrq is not None:
        h['RESTFRQ'] = restfrq
    if crval3 is not None:
        h['CTYPE3'] = 'FREQ'
        h['CRVAL3'] = crval3
    fits.writeto(os.path.join(d, name), np.zeros((4, 4), dtype=np.float32), h, overwrite=True)
    return os.path.join(d, name)


def test_refusals():
    """(iii) no provenance, no Science dir, no source, a source without a usable RESTFRQ, disagreeing copies:
    EpochHeaderRefusal (a RuntimeError), the file left as it was."""
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    try:
        cases = {'no BEAMSRC': (dict(beamsrc=None), GREEN_OWN_HZ, 'own-source provenance'),
                 'BEAMSRC template': (dict(beamsrc='template'), GREEN_OWN_HZ, 'own-source provenance'),
                 'no HISTORY line': (dict(history=None), GREEN_OWN_HZ, 'own-source provenance'),
                 'HISTORY for V only': (dict(history='V'), GREEN_OWN_HZ, 'own-source provenance'),
                 'no Science dir': ({}, 'nosci', 'not found'),
                 'source not found': ({}, 'nosrc', 'not found'),
                 'source RESTFRQ missing': ({}, None, 'finite, positive RESTFRQ'),
                 'source RESTFRQ not a number': ({}, 'none', 'finite, positive RESTFRQ'),
                 'source RESTFRQ zero': ({}, 0.0, 'finite, positive RESTFRQ'),
                 'source frequency axis not a number': ({}, 'badaxis', 'no usable frequency axis'),
                 'two copies disagree': ({}, 'two', 'disagree'),
                 'own_src not the HISTORY\'s': ({}, 'othersrc', 'not ')}
        for i, (label, (kw, src_f, want)) in enumerate(cases.items()):
            sci = os.path.join(tmp, f'sci{i}')
            os.makedirs(sci)
            if src_f == 'two':
                _source(sci, GREEN_OWN_HZ)
                _source(sci, GREEN_OWN_HZ * (1 + 1e-6), sub=('Green', 'I'))
            elif src_f == 'badaxis':
                _source(sci, GREEN_OWN_HZ, crval3='x')
            elif src_f == 'othersrc':
                _source(sci, GREEN_OWN_HZ)
                other = _source(sci, GREEN_OWN_HZ, name='Green_other.fits')
            elif src_f not in ('nosci', 'nosrc'):
                _source(sci, src_f)
            ep = _bare_epoch(os.path.join(tmp, f'{DATE}_I_epoch_Green_{i}.fits'), **kw)
            before = open(ep, 'rb').read()
            try:
                if src_f == 'othersrc':
                    cfp.epoch_standard_header(ep, 'Green', 'I', LST, own_src=other)
                else:
                    cfp.epoch_standard_header(ep, 'Green', 'I', LST, sci_dir=None if src_f == 'nosci' else sci)
                raise AssertionError(f'{label}: stamped instead of refused')
            except cfp.EpochHeaderRefusal as e:
                assert isinstance(e, RuntimeError) and want in str(e) and 'REFUSING' in str(e), (label, str(e))
            assert open(ep, 'rb').read() == before, f'{label}: the refused file was changed'
        sci = os.path.join(tmp, 'sci_ok')                                        # the control: provenance + one source
        _source(sci, GREEN_OWN_HZ)
        ok = _bare_epoch(os.path.join(tmp, f'{DATE}_I_epoch_Green_ok.fits'))
        cfp.epoch_standard_header(ok, 'Green', 'I', LST, sci_dir=sci)
        assert float(fits.getheader(ok)['RESTFRQ']) == GREEN_OWN_HZ
        print(f'      refused: {", ".join(cases)}; files unchanged; the control is stamped with its source\'s value')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_publish_stamp_restamps_a_prefix_stamp():
    """(v) epoch_publish_stamp: a stamped epoch holding cfg's center is stamped again through an atomic replace; a correct
    one is left untouched."""
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    try:
        ep, src = _cell(tmp, 'Green', GREEN_OWN_HZ)
        center = _band('Green')[2]
        name = cfp.epoch_standard_header(ep, 'Green', 'I', LST, sci_dir=_sci(src))
        fits.setval(ep, 'RESTFRQ', value=center)                             # the pre-fix stamp's RESTFRQ and CRVAL3
        fits.setval(ep, 'CRVAL3', value=center)
        assert fits.getheader(ep).get('PRODNAME') == name
        old_bytes, old_ino = open(ep, 'rb').read(), os.stat(ep).st_ino
        reader = open(ep, 'rb')                                              # a concurrent reader of the old file
        try:
            got = cfp.epoch_publish_stamp(ep, fits.getheader(ep), 'Green', 'I', LST, None, None, _sci(src))
            assert reader.read() == old_bytes, 'the reader of the old file saw a rewritten file (not an atomic replace)'
        finally:
            reader.close()
        assert got == name, (got, name)
        assert os.stat(ep).st_ino != old_ino, 'the stamp rewrote the file in place'
        hh = fits.getheader(ep)
        assert float(hh['RESTFRQ']) == GREEN_OWN_HZ and float(hh['CRVAL3']) == GREEN_OWN_HZ, (hh['RESTFRQ'], hh['CRVAL3'])
        left = [f for f in os.listdir(os.path.dirname(ep)) if f.endswith('.tmp')]
        assert left == [], f'temporary files left: {left}'
        before, ino = open(ep, 'rb').read(), os.stat(ep).st_ino
        got = cfp.epoch_publish_stamp(ep, fits.getheader(ep), 'Green', 'I', LST, None, None, _sci(src))
        assert got == name and open(ep, 'rb').read() == before and os.stat(ep).st_ino == ino, 'a correct stamp was rewritten'
        ok, n, detail = MT.header_own_beam(ep)
        assert ok and 'equal to own source' in detail, detail
        print(f'      a pre-fix stamp (RESTFRQ = CRVAL3 = {center} Hz) stamped again with {GREEN_OWN_HZ} Hz by an atomic '
              f'replace (old reader unaffected); a correct stamp left as it was')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_last_history_line_and_own_src():
    """(vi) the last HISTORY line naming a source wins; own_src is used without a Science dir."""
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    try:
        sci = os.path.join(tmp, 'sci')
        _source(sci, GREEN_OWN_HZ * (1 + 1e-4), name='Green_old_image.fits')    # the earlier image, another frequency
        new = _source(sci, GREEN_OWN_HZ)
        ep = os.path.join(tmp, f'{DATE}_I_epoch_Green.fits')
        h = fits.Header()
        for k, v in BEAM.items():
            h[k] = v
        h['RESTFRQ'] = GREEN_OWN_HZ * (1 + 1e-4)
        h['DATE-OBS'], h['DATE-END'], h['INTTIME'] = '2024-12-29T11:19:33.000', '2024-12-29T12:19:04.000', 3571.0
        h['BEAMSRC'] = 'epoch'
        h.add_history('Beam+RESTFRQ (I) from per-epoch source Green_old_image.fits [R1-amendment1]')
        h.add_history(f'Beam+RESTFRQ (I) from per-epoch source {SRCNAME} [R1-amendment1]')
        fits.writeto(ep, np.ones((8, 8), dtype=np.float32), h)
        assert cfp.own_source_name(fits.getheader(ep), 'I') == SRCNAME
        cfp.epoch_standard_header(ep, 'Green', 'I', LST, sci_dir=sci)
        assert float(fits.getheader(ep)['RESTFRQ']) == GREEN_OWN_HZ, fits.getheader(ep)['RESTFRQ']
        ep2 = _bare_epoch(os.path.join(tmp, f'{DATE}_I_epoch_Green_2.fits'))
        cfp.epoch_standard_header(ep2, 'Green', 'I', LST, own_src=new)          # D-ADMIT's form: no Science dir
        assert float(fits.getheader(ep2)['RESTFRQ']) == GREEN_OWN_HZ
        print('      the last HISTORY line names the source used; own_src stamps without a Science dir')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_archive_frequency_rewrite_refused():
    """(vii) an archived epoch with another RESTFRQ/CRVAL3 is not replaced; an identical one or a new path passes."""
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    try:
        def img(path, f):
            h = fits.Header()
            h['RESTFRQ'] = f
            h['CRVAL3'] = f
            fits.writeto(path, np.ones((4, 4), dtype=np.float32), h, overwrite=True)
            return path
        new = img(os.path.join(tmp, 'new.fits'), GREEN_OWN_HZ)
        assert cfp.refuse_archive_frequency_rewrite(new, os.path.join(tmp, 'absent.fits')) is None
        assert cfp.refuse_archive_frequency_rewrite(new, img(os.path.join(tmp, 'same.fits'), GREEN_OWN_HZ)) is None
        old = img(os.path.join(tmp, 'old.fits'), _band('Green')[2])
        try:
            cfp.refuse_archive_frequency_rewrite(new, old)
            raise AssertionError('an archived epoch with cfg\'s center would be replaced in place')
        except RuntimeError as e:
            assert 'REFUSING' in str(e) and 'RESTFRQ' in str(e) and 'CRVAL3' in str(e), str(e)
        print('      an archived epoch with another RESTFRQ/CRVAL3 is refused; identical or new destinations pass')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_dadmit_refuses_the_night_not_the_stage():
    """(iv) a refused stamp inside atomic_many places nothing; admit_stages catches it per night."""
    import ast
    import inspect
    from exopipe.phase3.core import placement
    from exopipe.phase3.lib.masters import admit_stages
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    try:
        dests = [os.path.join(tmp, f'{DATE}_I_{k}_Green.fits') for k in ('epoch', 'sub')]
        bad = _bare_epoch(os.path.join(tmp, 'baked_epoch.fits'), history=None)          # refused: no provenance
        dd, hd = fits.getdata(bad), fits.getheader(bad)
        try:
            with placement.atomic_many(dests) as tmps:
                for d in dests:
                    fits.writeto(tmps[d], dd, hd)
                cfp.epoch_standard_header(tmps[dests[0]], 'Green', 'I', LST, own_src=os.path.join(tmp, SRCNAME))
            raise AssertionError('stamped instead of refused')
        except cfp.EpochHeaderRefusal:
            pass
        left = sorted(f for f in os.listdir(tmp) if f != 'baked_epoch.fits')
        assert left == [], f'a refused night left files: {left}'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    tree = ast.parse(inspect.getsource(admit_stages))
    found = []
    for t in ast.walk(tree):
        if isinstance(t, ast.Try) and any(isinstance(w, ast.With) and 'atomic_many' in ast.dump(w) for w in t.body):
            for hnd in t.handlers:
                if hnd.type is not None and ast.dump(hnd.type) == ast.dump(ast.parse('co.EpochHeaderRefusal', mode='eval').body):
                    calls = [c for c in ast.walk(hnd) if isinstance(c, ast.Call) and getattr(c.func, 'id', None) == 'refuse_night']
                    conts = [c for c in hnd.body if isinstance(c, ast.Continue)]
                    gates = [a.value for c in calls for a in c.args if isinstance(a, ast.Constant)]
                    found.append((len(calls), 'admit.epoch_header' in gates, len(conts)))
    assert found == [(1, True, 1)], f'admit_stages: the atomic_many block\'s EpochHeaderRefusal handler: {found}'
    print('      a refused stamp placed none of the night\'s products; admit_stages refuses the night (admit.epoch_header)')


def test_publish_refusal_leaves_the_archive_untouched():
    """(viii) _archive_publish_cell stamps and checks every epoch BEFORE its first archive write: an archived epoch whose
    frequency would change refuses the cell with no master, PB map, cell file or epoch copied; the working epoch's stamp
    copy is verified (placement.copy_verified); without the conflicting archived epoch the same cell publishes."""
    from exopipe.phase3.core import placement
    tmp = tempfile.mkdtemp(prefix='epochfreq_')
    saved = (cfp._archive_root, cfp._epoch_content_check, placement.copy_verified,
             os.environ.get('P3_ARCHIVE_RUN'), os.environ.get('P3_ARCHIVE_WRITE'))
    calls = []
    try:
        ep, src = _cell(tmp, 'Green', GREEN_OWN_HZ)
        final, sub = os.path.dirname(ep).replace('subtracted', 'coadd_final'), os.path.dirname(ep)
        name = cfp.epoch_standard_header(ep, 'Green', 'I', LST, sci_dir=_sci(src))
        center = _band('Green')[2]
        fits.setval(ep, 'RESTFRQ', value=center)                             # the pre-fix stamp
        fits.setval(ep, 'CRVAL3', value=center)
        mh = fits.Header()
        mh['PRODNAME'] = 'test_master_I_Green'
        fits.writeto(os.path.join(final, 'I_deep_Taper_R075_Green.fits'), np.ones((8, 8), dtype=np.float32), mh)
        root = os.path.join(tmp, 'archive')
        run = 'Run_TEST_000000'
        cfp._archive_root = lambda: root
        cfp._epoch_content_check = lambda *a, **k: (True, 'test')
        real_cv = placement.copy_verified

        def spy(s, t, *a, **k):
            calls.append((s, t))
            return real_cv(s, t, *a, **k)
        placement.copy_verified = spy
        os.environ['P3_ARCHIVE_RUN'] = run
        os.environ.pop('P3_ARCHIVE_WRITE', None)
        dest = os.path.join(root, LST, DATE, run, 'Green', 'I', 'deep', name if name.endswith('.fits') else name + '.fits')
        os.makedirs(os.path.dirname(dest))
        ah = fits.Header()
        ah['RESTFRQ'] = center
        ah['CRVAL3'] = center
        fits.writeto(dest, np.ones((8, 8), dtype=np.float32), ah)            # archived before the fix: cfg's center
        archived = open(dest, 'rb').read()
        try:
            cfp._archive_publish_cell(final, sub, LST, 'Green')
            raise AssertionError('an archived epoch would be replaced with another frequency')
        except RuntimeError as e:
            assert 'REFUSING' in str(e), str(e)
        cdir = os.path.join(root, 'Coadd', run, LST, 'Green')
        assert not os.path.exists(cdir), f'the refused publish wrote cell products first: {os.listdir(cdir)}'
        assert open(dest, 'rb').read() == archived, 'the archived epoch was changed'
        assert sorted(os.listdir(os.path.dirname(dest))) == [os.path.basename(dest)], os.listdir(os.path.dirname(dest))
        assert any(s == ep and os.path.dirname(t) == sub for s, t in calls), \
            f'the stamp copy of the working epoch did not go through placement.copy_verified: {calls}'
        assert float(fits.getheader(ep)['RESTFRQ']) == GREEN_OWN_HZ                     # the working copy was stamped
        os.remove(dest)
        n = cfp._archive_publish_cell(final, sub, LST, 'Green')
        assert n == 3, n                                                     # master + weights.csv + epoch
        assert sorted(os.listdir(cdir)) == ['test_master_I_Green.fits', 'weights.csv'], os.listdir(cdir)
        assert float(fits.getheader(dest)['RESTFRQ']) == GREEN_OWN_HZ
        print('      a publish refused at an epoch wrote nothing to the archive (no master, no cell file, the archived '
              'epoch unchanged); the stamp copy was verified; the same cell publishes once the conflict is gone')
    finally:
        cfp._archive_root, cfp._epoch_content_check, placement.copy_verified = saved[:3]
        for k, v in (('P3_ARCHIVE_RUN', saved[3]), ('P3_ARCHIVE_WRITE', saved[4])):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)


TESTS = [test_the_nights_band_is_stamped, test_wideband_keeps_own_restfrq, test_subband_keeps_own_restfrq, test_refusals,
         test_publish_stamp_restamps_a_prefix_stamp, test_last_history_line_and_own_src,
         test_archive_frequency_rewrite_refused, test_dadmit_refuses_the_night_not_the_stage,
         test_publish_refusal_leaves_the_archive_untouched]


def main():
    if _IMPORT_ERROR is not None:
        print(f'UNTESTED-IMPORT: cannot import dependencies in this interpreter ({_IMPORT_ERROR}) - run under the pipeline env')
        return 1
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'PASS  {t.__name__}')
        except AssertionError as e:
            failed += 1
            print(f'FAIL  {t.__name__}: {e}')
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
