"""The Stokes V search's mid-time of an image: of a co-add it is the middle of the LST hour on the first night, not half of the summed
integration of all nights (2026-12-31)."""
import pytest
from astropy.coordinates import EarthLocation
from astropy.time import Time

from exopipe.phase3.lib.search import search_v as SV

START = '2025-04-05T12:56:49.700'


def _seconds(**cards):
    return (SV.get_obs_time(dict({'DATE-OBS': START}, **cards)) - Time(START, format='isot', scale='utc')).sec


def test_one_night_is_unchanged():
    assert _seconds(INTTIME=3590.0) == pytest.approx(1795.0) and _seconds(INTTIME=600.0, NCOADD=1) == pytest.approx(300.0)
    assert _seconds(DURATION=3590.0) == pytest.approx(1795.0) and _seconds() == pytest.approx(1800.0)


def test_co_add_takes_one_nights_share():
    """LST 18h 78 MHz, 14 nights: before, the time was 7 hours late."""
    assert _seconds(INTTIME=50094.814, NCOADD=14, DURATION=2846998.16) == pytest.approx(50094.814 / 14 / 2)


def test_the_time_is_the_time_of_the_zenith():
    """The image's center (RA -82.5 deg = 18h30m) is at the zenith in the middle of the LST hour."""
    t = SV.get_obs_time({'DATE-OBS': START, 'INTTIME': 50094.814, 'NCOADD': 14})
    lst = t.sidereal_time('apparent', longitude=EarthLocation.from_geodetic(-118.2817, 37.2398).lon).deg
    assert abs((lst - 277.5 + 180.0) % 360.0 - 180.0) < 1.0
