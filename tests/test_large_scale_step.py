"""An untapered or diffuse Stokes I image whose large-scale step diverged stays out of the co-adds and the wideband images of its own kind
(common/large_scale_step.py); every other image of the night is used as before.

Data-free. Run: python -m pytest tests/test_large_scale_step.py
"""
import os
import sys

import pytest
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_wideband_every_member as W                                           # noqa: E402
from test_xy_curve import OLD_NIGHT, NEW_NIGHT, R0, cell, cfg, image             # noqa: E402,F401
from exopipe.common import large_scale_step as L                                 # noqa: E402
from exopipe.phase3.core import validate                                         # noqa: E402
from exopipe.phase3.lib.masters import coadd as co, input_resolver as IR         # noqa: E402

UNTAPERED = {f'NoTaper_{r}': f'23MHz/I/deep/23MHz-I-NoTaper-3600s-Robust-{b}-image_dewarped.fits' for r, b in (('R0', '0'), ('R075', '0.75'))}


@pytest.mark.parametrize('card, want', [(False, True), (True, False), (None, False)])
def test_only_a_step_that_diverged_counts(tmp_path, card, want):
    assert L.without(image(str(tmp_path / 'i.fits'), **({} if card is None else {'LSUSED': card}))) is want


def test_the_co_add_of_its_kind_does_not_take_the_night_and_the_others_do(cell):      # noqa: F811
    sd, cd = cell
    for d, used in ((OLD_NIGHT, True), (NEW_NIGHT, False)):
        for kind, rel in UNTAPERED.items():
            image(os.path.join(sd[d], rel), LSUSED=used or kind != 'NoTaper_R0')
    found = {(d, k): bool(co.find_subband_variant_image(sd[d], '23', k)) for d in sd for k in ('Taper_R0', *UNTAPERED)}
    assert [k for k, there in found.items() if not there] == [(NEW_NIGHT, 'NoTaper_R0')]
    assert co.find_subband_alignment_image(sd[NEW_NIGHT], 23)
    row, = IR.read_refusals(cd)
    assert (row['date'], row['product']) == (NEW_NIGHT, 'I_NoTaper_R0') and 'LSUSED = F' in row['reason']
    dates = [(d, sd[d], None) for d in sorted(sd)]
    left = IR.nights_left('05h', '23MHz', dates)
    assert IR.preview('05h', '23MHz', dates)['I_NoTaper_R0'] == [NEW_NIGHT] and (left['I_NoTaper_R0'], left['I_NoTaper_R075']) == (1, 2)
    assert all(t['passed'] for t in validate.run('input_refusals', IR.refusals_path(cd)))
    image(os.path.join(sd[NEW_NIGHT], UNTAPERED['NoTaper_R0']), LSUSED=True)          # the night made again
    assert not all(t['passed'] for t in validate.run('input_refusals', IR.refusals_path(cd)))


def test_an_image_that_cannot_be_read_is_refused(cell):                              # noqa: F811
    sd, cd = cell
    with open(os.path.join(sd[NEW_NIGHT], R0), 'w'):
        pass
    assert co.find_subband_variant_image(sd[NEW_NIGHT], '23', 'Taper_R0') is None and 'cannot be read' in IR.read_refusals(cd)[0]['reason']


def test_a_co_add_does_not_take_the_cards_of_its_template_night(tmp_path):
    ims = [image(str(tmp_path / f'{k}.fits'), value=k, BMAJ=0.2, BMIN=0.2, BPA=0.0) for k in (1, 2, 3)]
    of_one_night = {'LSUSED': True, 'LSEXCESS': 2.0, 'LSCALLS': 4, 'CLMGAIN': 0.6, 'CLSTOP': True, 'CLPOSPSF': True, 'CLDIVERG': True}      # as the imager writes them
    co.coadd_inverse_variance(ims, [1, 1, 1], str(tmp_path / 'm.fits'), fits.Header(of_one_night))
    assert not set(of_one_night) & set(fits.getheader(str(tmp_path / 'm.fits')))


KIND = 'I-NoTaper-Robust-0-image'
LOST = '_I_deep_NoTaper_Robust-0_dewarped_20241228_LST07h.fits'


@pytest.mark.parametrize('sb, band', [('41MHz', 'Green'), ('18MHz', 'Red')])
def test_a_wideband_image_needs_the_step_in_every_member_but_18_mhz(monkeypatch, tmp_path, sb, band):
    """Another member without it: no image of the band and no Full of this kind. 18 MHz without it: both are formed without 18 MHz."""
    seen = {}
    stacked, full, rows = W._p2_stack(monkeypatch, W._p2_run_dir(tmp_path), seen=seen, without=lambda p: f'/{sb}-{KIND}' in p)
    names = {n for n, members in stacked.items() if not any(f'/{sb}/' in m for m in members) and n.startswith(band)}
    if sb == '18MHz':
        assert rows == [] and names == {band + LOST} and len(stacked) == 3 * W.P2_PER_BAND and len(full) == W.P2_PER_BAND
        assert [r[:2] for r in seen['carveout']] == [('Red', 'I deep NoTaper Robust-0'), ('Full', 'I/deep/I_deep_NoTaper_Robust-0_dewarped_20241228_LST07h.fits')]
    else:
        assert names == set() and len(stacked) == 3 * W.P2_PER_BAND - 1 and band + LOST not in stacked and len(full) == W.P2_PER_BAND - 1
        assert [r[:2] for r in rows][0] == (band, 'I deep NoTaper Robust-0') and sb in rows[0][2] and {r[0] for r in rows} == {band, 'Full'}, rows


def test_stokes_v_and_the_ten_minute_images_are_not_asked(monkeypatch, tmp_path):
    asked = []
    W._p2_stack(monkeypatch, W._p2_run_dir(tmp_path), without=lambda p: asked.append(p))
    assert asked and all('/I/deep/' in p for p in asked)
