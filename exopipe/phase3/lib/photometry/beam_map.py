"""Which beam map a deep forced row is divided by, and what is read with it.

A cell written before the empirical beam (Gregg 2026-12-29) has two maps: photometry_frames.PB_NAME (Stokes I Robust -0.75, Stokes V
Robust 0) names the one of each Stokes parameter, bandwidth smearing included. A cell with the empirical beam (PBSMEAR False in the
map's header) has a map of its own for Stokes V, and a forced value, which is a peak, is divided by the map times the smearing loss
in PB_peak_* beside it (pb_apply.cell_pb, peak_beam). The map's own header decides, not the environment.
"""
import os


def _pba():
    from exopipe.phase3.lib.masters import pb_apply
    return pb_apply


def name_problem(path, S, band, names, header=None):
    """What is wrong with ``path`` as the beam map of the Stokes ``S`` rows of ``band`` ('' when nothing). ``names``:
    photometry_frames.PB_NAME; ``header``: the map's own, None when this host cannot read it (the name alone is then judged)."""
    old, new, b = names[S].format(band=band), _pba().deep_pb_name(band, 'R0', 'V'), os.path.basename(path)
    if b != old and not (S == 'V' and b == new):
        return 'Stokes %s needs %s' % (S, old if S == 'I' else '%s or, with the empirical beam, %s' % (old, new))
    if header is None or S == 'I':
        return ''
    empirical, st = header.get('PBSMEAR') is False, header.get('PBSTOKES')
    if b == new and not (empirical and st == 'V'):
        return '%s is not a Stokes V map of the empirical beam (PBSMEAR %r, PBSTOKES %r)' % (b, header.get('PBSMEAR'), st)
    if b == old and empirical:
        return '%s is the Stokes I map of a cell with the empirical beam: Stokes V needs %s' % (b, new)
    return ''


def companions(path, header):
    """The other files of the cell folder read with the map ``path``: none for a map before the empirical beam; else the cell's
    Robust 0 map (pb_apply.empirical_cell reads it) and the smearing loss of a peak at the map's weighting."""
    if header.get('PBSMEAR', True) is not False:
        return []
    PB, d, b = _pba(), os.path.dirname(path), os.path.basename(path)
    band = b[:-len('.fits')].replace('PB_deep_', '', 1).replace('V_', '', 1).replace('R075_', '', 1)
    rob = 'R075' if b.startswith('PB_deep_R075_') else 'R0'
    return sorted({os.path.join(d, n) for n in (PB.deep_pb_name(band, 'R0'), PB.peak_pb_name(band, rob))} - {path})
