"""Noise, name and source cards of a finished cell of the new co-adds, by the definitions of the installed ones (deep chat
2026-12-29, FINDING-20261229-NEW-COADDS-NOISE-AND-NAME-CARDS). The last step of a cell made by coadd_numbers.py: it runs after
the V cleaning and after every other header card is written, because the source cards are md5 sums of whole files.

  IMGRMS          noise of the image itself (coadd.get_uniform_rms of its own pixels), in all 12 images
  THERMNOI        noise of the cell's plain V image V_deep_Taper_R0, the same in all 12 (coadd._stamp_master_standard). The
                  wideband hybrids weight with it, so a value scaled from the installed co-add gives wrong weights
  PRODNAME        the cleaned V images carry the token vclean (lib/hybrid/rescale.py names files by PRODNAME)
  VCSRC, VCISRC   md5 of the V and I image as they are now; else vclean_masters.vclean_source_check calls the cleaned pair stale

Why they need it: coadd_numbers.py scales the installed noise cards, pb_apply.py and the V cleaning copy the header of the image
they start from. A cell with a missing image, an image without noise, a name that is not the image's own, or a cleaned V that was
made from another V or I image (its VCSRC or VCISRC is not the md5 of the present file) is REFUSED before anything is written.
Each file is written as a copy, compared (same stored pixels, cards read back) and then renamed over the old one.
usage: coadd_cards.py <root> <LST>_<scope> ... [--check]      --check: write nothing, exit 1 if a card differs
"""
import argparse
import hashlib
import os
import shutil
import sys

import numpy as np
from astropy.io import fits

from exopipe.phase3.lib.masters import vclean_masters as VC
from exopipe.phase3.lib.masters.coadd import get_uniform_rms

V_IMAGE = 'V_deep_Taper_R0'
CLEANED = (f'{V_IMAGE}_clean', f'{V_IMAGE}_clean_pbcorr')
IMAGES = tuple(f'I_deep_{t}_{r}{p}' for t in ('Taper', 'NoTaper') for r in ('R075', 'R0') for p in ('', '_pbcorr')) \
    + (V_IMAGE, f'{V_IMAGE}_pbcorr') + CLEANED
SAME = 1e-6                                 # relative difference below which a noise card is left as it is


def _read(path):
    """(header, sha256 of the stored pixels, noise of the image [Jy/beam])"""
    with fits.open(path, memmap=False) as u:
        d = u[0].data
        key = hashlib.sha256(d.tobytes()).hexdigest()
        a = np.squeeze(d).astype(np.float64)
        return u[0].header.copy(), key, float(get_uniform_rms(a, ~np.isfinite(a) | (a == 0)))


def _name(image, name):
    """PRODNAME of the image: as it is, with vclean after the weighting for a cleaned V. A name of another kind REFUSES."""
    if image in CLEANED and '_vclean_' not in name:
        name = name.replace('_Robust+0.0_', '_Robust+0.0_vclean_', 1)
    if not name.endswith('.fits') or ('_vclean_' in name) != (image in CLEANED) or ('_pbcorr_' in name) != image.endswith('_pbcorr'):
        raise RuntimeError(f'{image}: PRODNAME {name!r} is not the name of this image; REFUSING')
    return name


def _write(path, new, key, comments=(), why='values of this image itself (coadd_cards.py)'):
    """The cards into a copy of the file, which replaces it when its stored pixels are the same."""
    tmp = f'{path}.cards_part'
    try:
        shutil.copyfile(path, tmp)
        with fits.open(tmp, mode='update', memmap=False, do_not_scale_image_data=True) as u:
            for k, v in new.items():
                u[0].header[k] = (v, comments[k]) if k in comments else v
            u[0].header['HISTORY'] = f"{' '.join(sorted(new))}: {why}"
        h, now, _rms = _read(tmp)
        if now != key or any(h.get(k) != v for k, v in new.items()):
            raise RuntimeError(f'{path}: pixels or cards differ after writing; REFUSING')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _sources(folder, scope, v_path):
    from exopipe.phase3.lib.install.install import md5
    return {VC.VCSRC: md5(v_path), VC.VCISRC: md5(VC.pick_i_master(folder, scope))}


def cards(root, cell, check=False):
    """{image: {card: value}} of what differed; written unless ``check``."""
    folder, scope = f'{root}/{cell}/coadd_final', cell.split('_', 1)[1]
    path = {k: f'{folder}/{k}_{scope}.fits' for k in IMAGES}
    lost = [k for k, p in path.items() if not os.path.exists(p)]
    if lost:
        raise RuntimeError(f'{folder}: {lost} missing (the cards come after the V cleaning); REFUSING')
    seen = {k: _read(p) for k, p in path.items()}
    if not all(np.isfinite(r) and r > 0 for _h, _s, r in seen.values()):
        raise RuntimeError(f'{folder}: an image without noise; REFUSING')
    thermal, want = seen[V_IMAGE][2], {}
    for k, (h, _s, rms) in seen.items():
        want[k] = {c: v for c, v in (('IMGRMS', float(f'{rms:.9g}')), ('THERMNOI', float(f'{thermal:.9g}'))) if abs(float(h.get(c) or 0) - v) > SAME * v}
        name = _name(k, str(h.get('PRODNAME', '')))
        if name != h.get('PRODNAME'):
            want[k]['PRODNAME'] = name
    if len({want[k].get('PRODNAME', seen[k][0].get('PRODNAME')) for k in IMAGES}) != len(IMAGES):
        raise RuntimeError(f'{folder}: two images with one PRODNAME; REFUSING')
    was = _sources(folder, scope, path[V_IMAGE])
    for k in CLEANED:                       # made from these two files as they are before this step
        off = [c for c, m in was.items() if seen[k][0].get(c) != m]
        if off:
            raise RuntimeError(f'{path[k]}: {off} is not the md5 of the present V or I image: it was cleaned from others, or their '
                               'headers were changed since; REFUSING')
    if check:
        return {k: c for k, c in want.items() if c}
    for k in IMAGES:
        if k not in CLEANED and want[k]:
            _write(path[k], want[k], seen[k][1])
    now = _sources(folder, scope, path[V_IMAGE])
    for k in CLEANED:
        want[k].update({c: m for c, m in now.items() if m != was[c]})
        if want[k]:
            _write(path[k], want[k], seen[k][1])
        ok, why = VC.vclean_source_check(path[k], path[V_IMAGE])
        if not ok:
            raise RuntimeError(f'{path[k]}: {why}; REFUSING')
    return {k: c for k, c in want.items() if c}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root')
    p.add_argument('cells', nargs='+')
    p.add_argument('--check', action='store_true')
    a = p.parse_args(argv)
    n = 0
    for c in a.cells:
        d = cards(a.root, c, a.check)
        n += bool(d)
        what = '; '.join(f"{k} {' '.join(sorted(v))}" for k, v in d.items())
        print(f'{c}: ' + (f"{'differ' if a.check else 'written'}: {what}" if d else 'nothing to change'), flush=True)
    return int(a.check and n > 0)


if __name__ == '__main__':
    sys.exit(main())
