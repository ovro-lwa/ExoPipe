"""Which untapered and diffuse Stokes I images have the extended emission of the large-scale step.

The imager starts these images from a model of the sky and corrects their largest scales in a step of its own. When that step diverges,
it keeps the image from before the step and writes LSUSED = F on it. Such an image lacks extended emission that the other nights' have:
it stays out of the co-adds of its own kind (Phase 3's admission) and of the wideband images of its kind, which are formed only from
every member, 18 MHz excepted (Phase 2). The night's other images are used as before. Tapered images and images of before the step do
not have the card.
"""
from astropy.io import fits

CARD = 'LSUSED'
CARDS = (CARD, 'LSEXCESS', 'LSCALLS')     # of one image: a co-add or a stack does not take them from its template


def without(path):
    """Whether an image is one from before a step that diverged"""
    return fits.getheader(path, memmap=False).get(CARD) is False
