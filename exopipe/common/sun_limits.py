"""The Sun limits, for every phase: the two numbers, and the one function that says whether an image lies outside them.

An image is refused, in every band, when the Sun stood higher than -12 deg while rising or -18 deg while setting
(R-GREGG-20261227-PHASE-3-SUN-LIMITS-BACK-TO-MINUS-12-MINUS-18: the limits of Phase 1, which hold again in Phase 3). The solar
audit's QUARANTINE and the refusal of a Sun above the horizon stay in force beside this rule.

A 10-second image is judged at the middle of its integration, a longer one over its whole interval: from the middle of its
second integration to the middle of the last but one. One integration at each end is left out because Phase 1 judges a
measurement set at its start: the last set it takes in the morning ends a few seconds after the limit.

Programs that run as scripts under another Python (3.6) load this file by its path: numpy only at import."""
import functools
import importlib.util
import os

import numpy as np

RISING_MAX_DEG = -12.0           # highest altitude of the Sun in an image, deg: while the Sun rises,
SETTING_MAX_DEG = -18.0          # and while it sets
INTEGRATION_S = 10.0310          # phase2_config.LWA_DT, one integration
HOUR_IMAGE_S = 1800.0            # an image longer than this is a one-hour image; a shorter one a window of a few minutes
FRACTIONS = np.linspace(0.0, 1.0, 5)
PARTLY = ('refuse', 'admit')     # what becomes of a one-hour image of which only a part lies outside
RULE, RULE_HOUR = 'sun limits', 'sun limits (part of the hour)'      # the names of the two cases among the removal rules
HOW = ('the whole image', 'a part of the window', 'a part of the hour')      # what lies outside, in the words of a refusal


def outside(alt_deg, rising):
    """Whether the Sun at this altitude (deg), rising or not, is past its limit; an altitude that is no number is."""
    return ~(np.asarray(alt_deg) <= np.where(rising, RISING_MAX_DEG, SETTING_MAX_DEG))


@functools.lru_cache(maxsize=None)
def site():
    """The observatory: OVRO_LOC of pipeline_config.py beside this file, by its path (see above)."""
    spec = importlib.util.spec_from_file_location('exopipe_pipeline_config_site', os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'pipeline_config.py'))
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config.OVRO_LOC


def sun(when):
    """(altitude of the Sun in deg, whether it rises) at the observatory, for an astropy Time of any shape."""
    import astropy.units as u
    from astropy.coordinates import AltAz, get_sun

    def altitude(t):
        return get_sun(t).transform_to(AltAz(obstime=t, location=site())).alt.deg
    alt = altitude(when)
    return alt, altitude(when + 60 * u.s) > alt


def refusals(starts, ends, partly):
    """Per image, given the UTC times of its start and end (DATE-OBS, DATE-END): '' within the limits, else the words of its
    refusal. ``partly``: 'refuse' or 'admit' a one-hour image of which only a part lies outside; a shorter image is outside as
    soon as a part of it is (a 10-minute window is stacked again without the images outside)."""
    if partly not in PARTLY:
        raise ValueError('sun_limits: %r is not one of %s' % (partly, PARTLY))
    from astropy.time import Time, TimeDelta
    if not len(starts):
        return []
    t0, t1 = Time([str(t) for t in starts], scale='utc'), Time([str(t) for t in ends], scale='utc')
    length = (t1 - t0).sec
    if not (length >= 0).all():
        raise ValueError('sun_limits: an image that ends before it starts (%s, %s)'
                         % (starts[int(np.argmin(length))], ends[int(np.argmin(length))]))
    skip = np.minimum(1.5 * INTEGRATION_S, length / 2.0)
    alt, rising = sun(t0[:, None] + TimeDelta(skip[:, None] + (length - 2 * skip)[:, None] * FRACTIONS[None, :], format='sec'))
    out = outside(alt, rising)
    words = []
    for a, bad, sec in zip(alt, out, length):
        hour = sec > HOUR_IMAGE_S
        how = HOW[0] if bad.all() else HOW[2] if hour else HOW[1]
        if not bad.any() or (hour and not bad.all() and partly == 'admit'):
            words.append('')
        else:
            words.append(f'twilight: Sun {a.min():.1f} to {a.max():.1f} deg, {how} above the limits of {RISING_MAX_DEG:g} deg '
                         f'rising and {SETTING_MAX_DEG:g} deg setting (Gregg 2026-12-27)')
    return words


def rule(words):
    """RULE or RULE_HOUR for the words of refusals(); None for other words."""
    if not words.startswith('twilight: Sun '):
        return None
    return RULE_HOUR if HOW[2] in words else RULE
