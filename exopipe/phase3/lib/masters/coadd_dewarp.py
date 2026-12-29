"""A newly accepted master dewarp for cells of the new co-add version (coadd_numbers.py) that hold Stokes I alone.

The displacement field is measured on the new Stokes I images by the pipeline's master dewarp step (lib/dewarp/master_dewarp.py,
which saves the field and a row in its table) and applied here with that step's own apply_saved: its gates decide, nothing is
measured here. For a cell <dst>/<cell>/coadd_stokes_i:
  1. the four I images, and the beam maps if the folder has them (then all of them: the measurement needs the beam-corrected
     survey image), are resampled with the saved field, the beam-corrected images are made again from both; MDW cards are added,
     the number and its cards stay;
  2. content test: every pixel read back = the pipeline's resampling of the file before; a corrected image x beam map = image;
     headers valid;
  3. the field and its table row are kept in <dst>/dewarp_fields/<cell>_warp_screen.fits and <cell>_row.csv: Stokes V needs the
     same field (coadd_numbers.py --stokes V takes it from there), and so do positions measured in the old frame;
  4. the images before the dewarp move to <dst>/before_dewarp/<cell>, the new ones become <cell>/coadd_stokes_i.
A cell that already has a master dewarp, that is not accepted in the table, whose field was measured on other images than these, or
that is finished (coadd_final): REFUSED.
usage: coadd_dewarp.py <dst> <LST> <scope> [<scope> ...] --table <csv> --screens <dir>[,<dir>] --work <node-local folder>
"""
import argparse
import csv
import glob
import os
import shutil
import sys

import numpy as np
from astropy.io import fits

from exopipe.common.validate_fits_headers import validate_header
from exopipe.phase3.lib.masters import coadd_numbers as C


def field_path(dst, cell):
    return f'{dst}/dewarp_fields/{cell}_warp_screen.fits'


def read_field(path):
    with fits.open(path, memmap=False) as h:
        return h['SCREEN_X'].data.astype(np.float64), h['SCREEN_Y'].data.astype(np.float64)


def same(a, b, limit=1e-6):
    """Equal blank pixels and values equal to ``limit`` of the brightest pixel."""
    ok = np.isfinite(b)
    return np.array_equal(np.isfinite(a), ok) and float(np.max(np.abs(a[ok] - b[ok]))) <= limit * float(np.max(np.abs(b[ok])))


def warp(data, field):
    """The master dewarp's resampling, array shape kept."""
    from exopipe.phase3.lib.dewarp import master_dewarp as MD
    out = MD.resample(np.squeeze(data).astype(np.float32), *field)
    if out is None:
        raise RuntimeError(f'image {np.squeeze(data).shape} and displacement field {field[0].shape} differ in shape; REFUSING')
    return out.astype(np.float32).reshape(data.shape)


def field_of(dst, cell, scope):
    """The field of a dewarp applied by dewarp_cell; None if there is none. Proven on the Taper Robust 0 image: the image before the
    dewarp, resampled with the field, is the cell's image; anything else REFUSES."""
    path, img = field_path(dst, cell), f'{C.V_PARENT}_{scope}.fits'
    if not os.path.exists(path):
        return None
    field = read_field(path)
    before, now = (np.squeeze(fits.getdata(f'{f}/{img}', memmap=False)) for f in (f'{dst}/before_dewarp/{cell}', f'{dst}/{cell}/{C.I_ONLY}'))
    if not same(np.squeeze(warp(before, field)), now):
        raise RuntimeError(f'{path} is not the field of the Stokes I images of {cell}; REFUSING')
    return field


def name_after_dewarp(hdr):
    """The product name of an image says 'mdewarp' exactly when the image had the master dewarp (card MDWARP), as in the archive: the
    installed name is no longer right after a new dewarp, nor for a wideband made again without its old one. The names of beam maps
    never carry the word."""
    from exopipe.phase3.core.products import build_name, parse_name
    old = hdr['PRODNAME']
    f = parse_name(old)
    if 'pbmap' in f['proc']:
        return old
    f['proc'] = [t for t in f['proc'] if t != 'mdewarp'] + (['mdewarp'] if hdr.get('MDWARP') is True else [])
    name = build_name(**f)
    if name != old:
        hdr['PRODNAME'] = (name, hdr.comments['PRODNAME'])
    return name


def dewarp_cell(dst, lst, scope, table, screens, work):
    from exopipe.phase3.lib.dewarp import master_dewarp as MD
    from exopipe.phase3.lib.masters import pb_apply as PB
    cell = f'{lst}_{scope}'
    here, keep, new = f'{dst}/{cell}/{C.I_ONLY}', f'{dst}/before_dewarp/{cell}', f'{dst}/{cell}/{C.NEW}'
    if not os.path.isdir(here) or any(os.path.exists(p) for p in (f'{dst}/{cell}/{C.DONE}', keep, new, field_path(dst, cell))):
        raise RuntimeError(f'{dst}/{cell}: no cell with Stokes I alone, or it already got a dewarp; REFUSING')
    row = ([r for r in csv.DictReader(open(table)) if r['lst'] == lst and r['scope'] == scope] or [None])[-1]
    if row is None or os.path.realpath(f"{row['input']}/{C.DONE}") != os.path.realpath(here):
        raise RuntimeError(f"{cell}: its field was measured on {row and row['input']}, not on the images in {here}; REFUSING")
    tmp = f'{work}/{cell}_dewarp'
    if os.path.exists(tmp):
        raise RuntimeError(f'{tmp} exists; REFUSING')
    os.makedirs(f'{tmp}/in/{cell}')
    os.symlink(os.path.realpath(here), f'{tmp}/in/{cell}/{C.DONE}')
    old = os.environ.get('MDEWARP_OUT_ROOT')
    os.environ['MDEWARP_OUT_ROOT'] = f'{tmp}/out'
    try:
        n = MD.apply_saved(lst, scope, f'{tmp}/in', None, table, screens)
    finally:
        os.environ.pop('MDEWARP_OUT_ROOT') if old is None else os.environ.update(MDEWARP_OUT_ROOT=old)
    names = sorted(os.path.basename(p) for p in glob.glob(f'{here}/*.fits'))
    plain = [f'{v}_{scope}.fits' for v in C.I_IMAGES]
    maps = PB.cell_pb_names(here, scope)[:2] + [PB.peak_pb_name(scope, r) for r in ('R0', 'R075')]
    full = sorted(plain + maps + [f'{v}_pbcorr_{scope}.fits' for v in C.I_IMAGES])
    if names not in (sorted(plain), full) or n != len(names):
        raise RuntimeError(f'{cell}: {n} files resampled of {names}, not the four Stokes I images, alone or with their beam maps; REFUSING')
    screen = next(p for p in (f'{d}/{lst}/maps/{scope}_warp_screen.fits' for d in screens) if os.path.exists(p))
    field = read_field(screen)
    os.makedirs(new)
    shutil.copyfile(f'{here}/weights.csv', f'{new}/weights.csv')
    pix = lambda p: np.squeeze(fits.getdata(p, memmap=False))
    for name in sorted(names, key=lambda x: '_pbcorr_' in x):
        path = f'{new}/{name}'
        shutil.copyfile(f'{tmp}/out/{cell}/{MD.OUT_GEN}/{C.DONE}/{MD._out_name(name, scope)}', path)
        with fits.open(path, mode='update', memmap=False) as f:
            name_after_dewarp(f[0].header)
        h, h0 = fits.getheader(path), fits.getheader(f'{here}/{name}')
        if h.get('MDWARP') is not True or any(h.get(c) != h0.get(c) for c in (C.CARD, C.CARD_ERR, C.CARD_VER, 'FLUXVER', 'PBSMEAR')):
            raise RuntimeError(f'{path}: without MDWARP, or its number changed; REFUSING')
        if name[0] == 'I' and not validate_header(path, level='standard').ok:
            raise RuntimeError(f'{path}: header not valid; REFUSING')
        if '_pbcorr_' in name:
            ok, why = PB.sibling_check(path, path.replace('_pbcorr_', '_'), pix(f"{new}/{PB.deep_pb_name(scope, 'R075' if '_R075_' in name else 'R0')}"))
        else:
            ok, why = same(pix(path), np.squeeze(warp(fits.getdata(f'{here}/{name}', memmap=False), field))), 'pixels are not the resampled file'
        if not ok:
            raise RuntimeError(f'{path}: {why}; REFUSING')
    for d in ('dewarp_fields', 'before_dewarp'):
        os.makedirs(f'{dst}/{d}', exist_ok=True)
    with open(f'{dst}/dewarp_fields/{cell}_row.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    os.rename(here, keep)
    os.rename(new, here)
    shutil.copyfile(screen, field_path(dst, cell))
    shutil.rmtree(tmp)
    if field_of(dst, cell, scope) is None:
        raise RuntimeError(f'{cell}: the field was not kept; REFUSING')
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dst')
    p.add_argument('lst')
    p.add_argument('scopes', nargs='+')
    p.add_argument('--table', required=True)
    p.add_argument('--screens', required=True)
    p.add_argument('--work', required=True)
    a = p.parse_args(argv)
    for s in a.scopes:
        r = dewarp_cell(a.dst, a.lst, s, a.table, a.screens.split(','), a.work)
        print(f"{a.lst} {s}: dewarped against {r['ref']}, {r['n_anchors']} anchors, offset {r['anchor_off_med_as']} -> held out {r['cv_resid_med_as']} arcsec; "
              f"read back, pixels as they should be; field kept", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
