"""The shortest baseline of an image, in the header of what is made of it.

Every image at 46-82 MHz, tapered or not, Stokes I and V, leaves out the baselines shorter than 7 m (Gregg 2026-12-30: "I approve and
well done on identifying this!"; 2027-01-01: "of course it applies to *all* images."); at 13-41 MHz every baseline stays. The imager
writes the limit in meters on the image (BLMIN) and the number of baselines left out (BLMINN). In the untapered images the limit
changes the brightness of the large scales (at 46 MHz by 19 percent on the same data); a tapered image, in which these baselines have
about 1 percent of their weight, changes by much less than its noise, so that a night with the limit may be subtracted from, or compared
with, an installed co-add without the card. The nights of one co-add need the same limit in every kind of image. So

- a band stack says which of its members have it: BLMIN when all have the same limit, else BLMINSB, e.g. '7 m: 46 50 55 59' for
  Green, the members without a limit not named;
- a multi-night co-add says what its nights have in common; nights that differ are refused.

BLMINN is a number of one night's image: neither has it."""
import os

from exopipe.common import phase2_config as cfg

CARD, COUNT, MEMBERS = 'BLMIN', 'BLMINN', 'BLMINSB'


class LimitRefused(RuntimeError):
    """The nights of a co-add were not all imaged with the same shortest baseline."""


def of(header):
    """(BLMIN or None, BLMINSB or None) of an image."""
    return float(header.get(CARD) or 0) or None, header.get(MEMBERS) or None


def stamp(header, limit):
    """Write ``limit`` (as of() gives it) into header in place of what it had, a template's cards."""
    for k in (CARD, COUNT, MEMBERS):
        header.remove(k, ignore_missing=True)
    for k, v, text in zip((CARD, MEMBERS), limit, ('[m] baselines shorter than this left out', 'baselines shorter left out')):
        if v:
            header[k] = (v, text)


def named_by_band(headers):
    """[(name of the subband in MHz, header)] of subband images, by frequency. A name is a label (46MHz has its center at 47.84 MHz):
    the subband whose center is nearest to the image's own frequency."""
    center = {name[:-3]: b['center'] for name, b in cfg.SUBBAND_FREQ_HZ.items()}
    by_freq = sorted(((h.get('CRVAL3', 0), i, h) for i, h in enumerate(headers)), key=lambda x: x[:2])
    return [(min(center, key=lambda n: abs(center[n] - f)), h) for f, _, h in by_freq]


def stack_card(header, members):
    """The cards of a band stack (header) from its members, [(name, header)] in the order of frequency."""
    limits = [of(h) for _, h in members]
    if len(set(limits)) == 1:
        return stamp(header, limits[0])
    named = {}
    for (name, _), (whole, some) in zip(members, limits):
        for text in (some.split('; ') if some else [f'{whole:g} m: {name}'] if whole else []):
            limit, names = text.split(': ')
            named.setdefault(limit, []).append(names)
    stamp(header, (None, '; '.join(f'{k}: {" ".join(v)}' for k, v in named.items())))


def common(nights):
    """What the nights of a co-add ({path: header}) have in common, as of() gives it. Refuses nights that differ."""
    kinds = {}
    for path, h in nights.items():
        kinds.setdefault(of(h), []).append(os.path.basename(path))
    if len(kinds) > 1:
        raise LimitRefused('the images of these nights were not made with the same shortest baseline (' + '; '.join(
            f'{f"{k[0]:g} m" if k[0] else k[1] or "every baseline"}: {len(v)}, e.g. {", ".join(v[:3])}' for k, v in kinds.items())
            + (', a subband named in one band image and not in another was imaged with every baseline or is missing from that image'
               if any(k[1] for k in kinds) else '') + ') - no co-add made, REFUSING')
    return next(iter(kinds), (None, None))
