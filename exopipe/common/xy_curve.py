"""Which X-Y calibration a night's images were made with, and which nights a Stokes V co-add may take.

Until the new calibration every night had the same X-Y phase table. Since then a night has tables made from a measured curve, with the
leakage corrected. Stokes V of the two differs by a pattern that follows the sky (leakage of Stokes I), so that a co-add of the one
does not take it out of a night of the other. A co-add of Stokes V therefore takes nights of one curve, and is subtracted from nights
of that curve only. Stokes I is the same with both.

Phase 1 writes the curve's name on every image (card XYCURVE; 'fixed' = the table of before). An image or a co-add without the card is
from before: 'fixed'.
"""
from astropy.io import fits

from exopipe.common import large_scale_step

CARD = 'XYCURVE'
FIXED = 'fixed'
BAND_CARDS = ('FREQLO', 'FREQHI', 'FREQEFF', 'NCHANUSE')     # the frequencies that one image has data at (Phase 1's gate writes them)
LEAK_CARDS = ('LEAKC', 'LEAKCERR', 'LEAKN')     # the leakage constant of one subband of one night (exopipe/phase2/v_leakage.py)
NIGHT_CARDS = (CARD, 'LEAKCOR', 'VANTOUT') + BAND_CARDS + LEAK_CARDS + large_scale_step.CARDS     # cards of one night's images: a co-add does not take them from its template


def of(header):
    """The curve's name on a header."""
    return str(header.get(CARD, FIXED)).strip()


def of_file(path):
    return of(fits.getheader(path, memmap=False))


def carry_leakage(header, members):
    """LEAKCOR of an image stacked from subbands with the headers ``members``, in place of its template's: T when the leakage was taken out
    of the visibilities of every one of them. The calibration corrects it only in the subbands where that improves it."""
    header.remove('LEAKCOR', ignore_missing=True)
    has = [h.get('LEAKCOR') for h in members]
    if any(v is not None for v in has):
        header['LEAKCOR'] = (all(v is True for v in has), 'leakage into XY and YX corrected in every member')
