"""Stokes V cleaning: a source with Stokes V of its own stays out of the leakage templates, and the stage refuses a cleaned image that is
worse than the plain one at many Stokes I sources (Jupiter in the 01h co-adds, 2026-12-31)."""
import json

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits

from exopipe.phase3.config import CFG
from exopipe.phase3.lib.masters import vclean_masters as VM
from exopipe.phase3.lib.search import search_v as SV


def _source(x, y, flux, ra, dec):
    return dict(pix_x=x, pix_y=y, flux=flux, total_flux=flux, source_class='point', coord=SkyCoord(ra, dec, unit='deg'))


def test_marked_source_is_not_in_the_template():
    v, src = np.zeros((200, 200)), []
    for k in range(12):                                         # twelve sources of 20 Jy with 1 per cent of leakage
        x, y = 20 + 13 * k, 100
        v[y, x] = 0.2
        src.append(_source(x, y, 20.0, 10.0 + k, 30.0))
    src[5].update(flux=100.0, total_flux=100.0)
    v[100, src[5]['pix_x']] = 40.0                              # and one polarized source of 100 Jy
    mask = np.zeros(v.shape, bool)
    assert SV.stack_cutouts(v, src, mask, 3, 10, 200)[0][3, 3] > 0.25
    marked = SV.mark_real_v(src, [[15.2, 30.0, 0.5, 'Jupiter 2024-12-18'], [200.0, 0.0, 0.5, 'elsewhere']])
    assert [m[0] for m in marked] == ['Jupiter 2024-12-18'] and [bool(s.get('real_v')) for s in src].count(True) == 1
    template, _, n, _ = SV.stack_cutouts(v, src, mask, 3, 10, 200)
    assert n == 11 and template[3, 3] == pytest.approx(0.01)
    assert SV.mark_real_v(src[:2], []) == []


def _cell(tmp_path, false_at):
    n, h = 1024, fits.Header()
    for k, val in dict(CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRPIX1=512.5, CRPIX2=512.5, CRVAL1=60.0, CRVAL2=-20.0, CDELT1=-0.1, CDELT2=0.1).items():
        h[k] = val
    rng = np.random.default_rng(1)
    i, v = np.zeros((n, n), np.float32), rng.normal(0, 0.05, (n, n)).astype(np.float32)
    places = [(300 + 40 * k, 480 + 30 * (k % 3)) for k in range(10)]
    clean = v.copy()
    for k, (x, y) in enumerate(places):
        i[y, x] = 50.0
        if k < false_at:
            clean[y, x] = -3.0
    out = []
    for name, a in (('v', v), ('i', i), ('clean', clean)):
        fits.writeto(tmp_path / f'{name}.fits', a, h)
        out.append(str(tmp_path / f'{name}.fits'))
    return out


def test_refuses_a_cleaning_that_makes_sources_worse(tmp_path):
    limit = CFG.masters_vclean.MAX_MADE_WORSE
    paths = _cell(tmp_path, limit + 1)
    assert len(VM.made_worse(*paths)) == limit + 1
    with pytest.raises(RuntimeError, match='made Stokes V worse at'):
        VM.refuse_made_worse(*paths)
    (tmp_path / 'b').mkdir()
    VM.refuse_made_worse(*_cell(tmp_path / 'b', limit))


def test_places_are_jupiter_on_each_night_of_the_co_add(tmp_path):
    (tmp_path / 'weights.csv').write_text('date,in_master\n2024-12-18,1\n2024-12-24,1\n2025-01-20,0\n')
    places = VM.real_v_places(str(tmp_path), '01h')
    assert [p[3] for p in places] == ['Jupiter 2024-12-18', 'Jupiter 2024-12-24']
    assert places[0][0] == pytest.approx(73.4, abs=0.6) and places[0][1] == pytest.approx(21.9, abs=0.3)
    option = VM.real_v_option(str(tmp_path), '01h', str(tmp_path))
    assert option[0] == '--real_v' and json.load(open(option[1])) == places
    (tmp_path / 'weights.csv').unlink()
    with pytest.raises(RuntimeError, match='no Jupiter position'):
        VM.real_v_places(str(tmp_path), '01h')
