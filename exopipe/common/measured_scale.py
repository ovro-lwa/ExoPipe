"""How large a structure an image shows as the hour's own data measured it, in the header of the image and of what is made of it.

The untapered and diffuse Stokes I images of the imager's recipe start from a map of the sky (exopipe/phase1/sky_prior.py). The hour's
visibilities correct that map: small structure wholly, larger structure in part; the largest, and the zero level, is that of the map.
MEASSCL is the size in degrees (full width at half maximum) of a smooth structure of which the data measure 80 percent; 30, the largest
size that was tested, stands for 30 or more (engine_settings.MEASURED_SCALE_DEG says how it was measured). Phase 1's gate writes it on
each of these images. A band stack or a co-add has the smallest of its members' sizes, and no card when a member has none. Tapered
images and Stokes V do not start from the map and do not have the card."""

CARD = 'MEASSCL'
COMMENT = '[deg] 80% of this size is measured; 30: or more'


def carry(header, members):
    """Writes on header what the images with the headers ``members`` have in common, in place of what it had, a template's card."""
    header.remove(CARD, ignore_missing=True)
    sizes = [h.get(CARD) for h in members]
    if sizes and None not in sizes:
        header[CARD] = (min(map(float, sizes)), COMMENT)
