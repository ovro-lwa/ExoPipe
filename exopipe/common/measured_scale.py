"""How large a structure an image shows as the hour's own data measured it, in the header of the image and of what is made of it.

The untapered and diffuse Stokes I images of the imager's recipe start from a map of the sky (exopipe/phase1/sky_prior.py). Up to some
size the hour's visibilities correct that map; larger structure, and the zero level, is that of the map. The size was measured band by
band, by putting smooth sources of known size into the visibilities of a real hour (engine_settings.MEASURED_SCALE_DEG). Phase 1's gate
writes it on each of these images (MEASSCL, in degrees). A band stack or a co-add has the smallest of its members' sizes, and no card
when a member has none. Tapered images and Stokes V do not start from the map and do not have the card."""

CARD = 'MEASSCL'
COMMENT = '[deg] measured up to here, larger: starting map'


def carry(header, members):
    """Writes on header what the images with the headers ``members`` have in common, in place of what it had, a template's card."""
    header.remove(CARD, ignore_missing=True)
    sizes = [h.get(CARD) for h in members]
    if sizes and None not in sizes:
        header[CARD] = (min(map(float, sizes)), COMMENT)
