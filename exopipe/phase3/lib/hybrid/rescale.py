"""The hybrid route's inputs for the new co-add version (lib/masters/coadd_numbers.py), made from the kept ones.

A co-add of the new version is the installed one times one number (card HRSCALE), and in a newly dewarped cell resampled with its
field (coadd_dewarp.py). The kept stacks hold the same nights with the same weights, so the new version's stacks are the kept ones
times that number, resampled with that field; the Phase 1 images are not read again. The stages recon, wideband, hybrid and full
then run as they are, with --out = the folder written here (--from recon).

stacks  for subbands: <out>/<cell>/{R075,R0}_{dirty_stack,dirty_halfA,dirty_halfB}.fits and _stack.json, the PSF stacks (peak 1, not
        scaled: links), {T075,T0}_residual_stack.fits and _stack.json, and inputs/ (copies of the new Masters and beam maps).
        Before anything is written: the new Master (before its new dewarp) = the number x the Master the kept stack was tested
        against (its copy in the kept run), pixel by pixel; a Taper stack's nights = the new Taper Master's constituents.
striation  for the units of hybrid.STRIATION_SELECTION: the kept striation model times the number, resampled with the same field, and
        the new Master minus it, with its beam-corrected sibling: <restored>/<cell>/. A wideband (Blue) is the weighted sum of its
        corrected subbands, not one number times the installed one: its model is multiplied by the wideband's HRSCALE (measured on
        bright pixels); the pixel test then proves the kept model on the installed Master, and the numbers of the subbands may differ from
        HRSCALE by WIDE_SPREAD at most: that part of the striation model is the error of this step.
cards   the header cards of the files the step striation wrote, by the finished co-add they correct (striation does it at its end; run it
        again when the co-add's cards were changed after that): every card key of the co-add, with its value (THERMNOI among them);
        IMGRMS measured on the file's own pixels (coadd_cards.py); PRODNAME = the file name, for the model too. Pixels unchanged.
hybrids the cards of hybrid_tilefill.REPAIR_KEYS and THERMNOI of the hybrids and reconstructions in <output folder>/<cell>/ by the
        finished co-add of the same taper and weighting: their stacks and Masters were copied before those cards were final. Products and
        records that are links to an older run (units a run took over unchanged) become files of this run first; the older run stays as it
        is, and so do the links to its models, residuals and stacks. The record of a reconstruction from before the tests of pairs.py gets the mark
        `taken_over` (the older record, its md5) once the pixels are proven to be the older run's: pairs.py --judge then measures it. A card present in both must agree, THERMNOI takes the co-add's value. The md5s that the cell's own
        records (<w>_*.json) quote follow (a run that died in between is completed by the next one). Pixels unchanged. Run it before the fill stage and the mosaics, which check those md5s.
names   for every scope: links to the new co-adds under their product names, <names>/<LST>/<scope>/ (the archive's layout, read as
        hybrid.ARCHIVE_MASTERS). Run it when the cells are finished: a cell's folder is renamed when its Stokes V is put in.
Every file is read back. A cell that is there already, or an input that does not fit: REFUSED.
usage: python3 -m exopipe.phase3.lib.hybrid.rescale stacks|striation|cards|hybrids|names <co-add folder> <output folder> <cell> [<cell> ...]
"""
import csv
import glob
import json
import os
import shutil
import sys

import numpy as np
from astropy.io import fits

from exopipe.phase3.core.products import build_name, parse_name
from exopipe.phase3.lib.hybrid.common import TAPER_OF, VARIANT, diag_header
from exopipe.phase3.lib.install.steps_common import md5
from exopipe.phase3.lib.masters import coadd as CFP
from exopipe.phase3.lib.masters import coadd_cards as CC
from exopipe.phase3.lib.masters import coadd_dewarp as CD
from exopipe.phase3.lib.masters import coadd_numbers as C
from exopipe.phase3.lib.masters import pb_apply as PBA

INSTALLED = '/lustre/pipeline/exopipe/phase3/Coadd/Run_20260909_000000'      # the co-adds the kept stacks and models belong to
WIDE_SPREAD = 0.10
MODEL = '_striationmodel.fits'
OWN_CARDS = {'HISTORY', 'COMMENT', '', 'SIMPLE', 'BITPIX', 'EXTEND', 'BSCALE', 'BZERO', 'CHECKSUM', 'DATASUM',      # not the co-add's:
             'PRODNAME', 'SSUB', 'IMGRMS'}                                                  # structure, name, state, own noise
IDENTITY = 2e-6                                   # of the brightest pixel: float32 images, the number's card has 7 digits or more


class Refused(RuntimeError):
    pass


def pix(path):
    return np.squeeze(fits.getdata(path, memmap=False)).astype(np.float64)


def folder(dst, cell):
    """The cell's images: with Stokes V (finished), or Stokes I alone."""
    p = [d for d in (f'{dst}/{cell}/{C.DONE}', f'{dst}/{cell}/{C.I_ONLY}') if os.path.isdir(d)]
    if len(p) != 1:
        raise Refused(f'{dst}/{cell}: {len(p)} image folders; REFUSING')
    return p[0]


def kept_run(band):
    from exopipe.phase3.config import CFG
    return CFG.hybrid.LSRECON_RUNS['R1' if int(band[:-3]) < 60 else 'R2']


def differs(a, b):
    """Largest difference in units of b's brightest pixel; infinite when the blank pixels differ."""
    ok = np.isfinite(b)
    if a.shape != b.shape or not np.array_equal(np.isfinite(a), ok):
        return float('inf')
    return float(np.max(np.abs(a[ok] - b[ok])) / np.max(np.abs(b[ok])))


def change(dst, cell, h):
    """(number, field or None) of a cell whose Master has the header h."""
    if h.get(C.CARD_VER) is None or h.get(C.CARD) is None:
        raise Refused(f'{cell}: its Master has no {C.CARD}; REFUSING')
    p = CD.field_path(dst, cell)
    return float(h[C.CARD]), CD.read_field(p) if os.path.exists(p) else None


def changed(a, number, field):
    """An image of the installed version -> the new version."""
    a = (a * number).astype(np.float32)
    return a if field is None else CD.warp(a, field)


def write(path, data, header):
    fits.writeto(path, data.astype(np.float32), header, checksum=False)
    if not np.array_equal(np.squeeze(fits.getdata(path, memmap=False)), np.squeeze(data).astype(np.float32), equal_nan=True):
        raise Refused(f'{path}: read back differently; REFUSING')


def stacks(dst, out, cell):
    lst, band = cell.split('_')
    new, old, here, part = folder(dst, cell), f'{kept_run(band)}/{cell}', f'{out}/{cell}', f'{out}/{cell}.part'
    if os.path.exists(here) or os.path.exists(part):
        raise Refused(f'{here}(.part) exists; REFUSING')
    os.makedirs(f'{part}/inputs')
    done = []
    for v, t in TAPER_OF.items():
        master = f'I_deep_NoTaper_{v}_{band}.fits'
        mh = fits.getheader(f'{new}/{master}')
        number, field = change(dst, cell, mh)
        before = f'{dst}/before_dewarp/{cell}/{master}' if field is not None else f'{new}/{master}'
        d = differs(pix(before), number * pix(f'{old}/inputs/{master}'))
        if not d <= IDENTITY:
            raise Refused(f'{cell} {v}: the new Master is not {number} x the Master of the kept stack ({d:.1e} of its peak); REFUSING')
        if field is not None and not differs(pix(f'{new}/{master}'), np.squeeze(CD.warp(fits.getdata(before, memmap=False), field)).astype(np.float64)) <= IDENTITY:
            raise Refused(f'{cell} {v}: the field is not the one of the new Master; REFUSING')
        with open(f'{old}/{v}_stack.json') as f:
            rec = json.load(f)
        if not str(rec['test_stack_rebuild'].get('verdict', '')).startswith('pass') and not rec['test_stack_rebuild'].get('hybrid_scale_admission'):
            raise Refused(f'{old}/{v}_stack.json: rebuild test {rec["test_stack_rebuild"].get("verdict")}; REFUSING')
        for k in ('dirty_stack', 'dirty_halfA', 'dirty_halfB'):
            write(f'{part}/{v}_{k}.fits', changed(pix(f'{old}/{v}_{k}.fits'), number, field), diag_header(mh, f'{k} x {number}' + (', dewarped' if field is not None else '')))
        os.symlink(os.path.realpath(f'{old}/{v}_psf_stack.fits'), f'{part}/{v}_psf_stack.fits')
        for name in (master, PBA.deep_pb_name(band, v)):
            shutil.copyfile(f'{new}/{name}', f'{part}/inputs/{name}')
        rec['inputs'] = {n: dict(installed=f'{new}/{n}', md5=md5(f'{part}/inputs/{n}')) for n in sorted({master, PBA.deep_pb_name(band, 'R075'), PBA.deep_pb_name(band, 'R0')})
                         if os.path.exists(f'{part}/inputs/{n}') or shutil.copyfile(f'{new}/{n}', f'{part}/inputs/{n}')}
        finish(rec, number, field, old, v, part)
        th = fits.getheader(f'{new}/I_deep_{VARIANT[t][0]}_{band}.fits')
        if not os.path.exists(f'{old}/{t}_stack.json'):
            why = refusal(cell, t)
            os.makedirs(f'{out}/_records/hybrid', exist_ok=True)
            with open(f'{out}/_records/hybrid/stack.{cell}_{v}.json', 'w') as f:      # master.stack_refused reads it: no CLEAN residual
                json.dump(dict(status='done', refused_items=[dict(path=os.path.abspath(f'{here}/{t}_residual_stack.fits'), reason=why, gate='HG5')]), f, indent=1)
            done.append(f'{t}: refused in the kept run, no CLEAN residual')
            continue
        with open(f'{old}/{t}_stack.json') as f:
            rec = json.load(f)
        a, b = sorted(n['date'] for n in rec['span_master']['nights']), sorted(CFP._constituent_dates(th))
        if a != b or th.get(C.CARD) != mh.get(C.CARD):
            raise Refused(f'{cell} {t}: the kept residual stack is of other nights or the numbers differ: {sorted(set(a) ^ set(b))}; REFUSING')
        write(f'{part}/{t}_residual_stack.fits', changed(pix(f'{old}/{t}_residual_stack.fits'), number, field), diag_header(th, f'residual_stack x {number}' + (', dewarped' if field is not None else '')))
        finish(rec, number, field, old, t, part)
    os.rename(part, here)
    return f'{cell}: number {number}' + (', new dewarp' if field is not None else '') + ''.join(f'; {x}' for x in done)


def refusal(cell, t):
    """Why the kept run has no residual stack of this unit: its stack fleet's row (the rebuild test's refusal, Gregg 2026-10-31)."""
    from exopipe.phase3.config import CFG
    for p in sorted(glob.glob(f'{CFG.hybrid.WORK_ROOT}/Run_20261031_*/fleet_stack_*.csv'), reverse=True):
        with open(p) as f:
            hit = [r for r in csv.reader(f) if r and r[0] == f'{cell}_{t}' and 'test_stack_rebuild FAILED' in r[-1]]
        if hit:
            return f'{hit[-1][-1][:600]} ({p})'
    raise Refused(f'{cell} {t}: no kept residual stack and no recorded refusal; REFUSING')


def finish(rec, number, field, old, v, part):
    """The kept stack's record with its brightness limits on the new scale."""
    test = rec['test_stack_rebuild']
    for k in ('max_abs_diff', 'rms_diff', 'master_peak', 'master_rms'):
        if isinstance(test.get(k), (int, float)):
            test[k] *= number
    adm = test.get('hybrid_scale_admission')
    if adm:
        for k in [k for k, x in adm.items() if isinstance(x, float) and ('rms' in k or 'max' in k) and 'frac' not in k and 'ratio' not in k]:
            adm[k] *= number
    rec['made_from'] = dict(stack=os.path.realpath(f'{old}/{v}_stack.json'), number=number, new_dewarp=field is not None)
    if field is not None:
        rec['master_dewarp'] = True
    with open(f'{part}/{v}_stack.json', 'w') as f:
        json.dump(rec, f, indent=1)


def striation(dst, out, cell):
    from exopipe.phase3.config import CFG
    lst, scope = cell.split('_')
    with open(CFG.hybrid.STRIATION_SELECTION) as f:
        units = [r['variant'] for r in csv.DictReader(f) if (r['lst'], r['band']) == (lst, scope)]
    if not units:
        return f'{cell}: not in the selection'
    new, old, here = folder(dst, cell), f'/lustre/gh/main/phase3/lsrecon/striation_restored_20261022/{cell}', f'{out}/{cell}'
    if os.path.exists(here):
        raise Refused(f'{here} exists; REFUSING')
    os.makedirs(f'{here}.part')
    for u in units:
        tok = 'Robust-0.75' if u == 'Taper_R075' else 'Robust+0.0'
        g = glob.glob(f'{old}/{scope}_I_deep_Taper_{tok}_*ssub-rst8_LST{lst}_*.fits')
        model = [p for p in g if p.endswith('_striationmodel.fits')]
        rest = [p for p in g if not p.endswith('_striationmodel.fits') and '_pbcorr_' not in p]
        if len(model) != 1 or len(rest) != 1:
            raise Refused(f'{old}: {len(rest)} restored images and {len(model)} models of {u}; REFUSING')
        path = f'{new}/I_deep_{u}_{scope}.fits'
        h, rh = fits.getheader(path), fits.getheader(rest[0])
        number, field = change(dst, cell, h)
        S = pix(model[0])
        if scope.endswith('MHz'):
            d = differs(pix(f'{dst}/before_dewarp/{cell}/{os.path.basename(path)}' if field is not None else path), number * (pix(rest[0]) + S))
        else:
            d = differs(pix(f"{INSTALLED}/{lst}/{scope}/{os.path.basename(rest[0]).replace('_ssub-rst8', '')}"), pix(rest[0]) + S)
            far = {b: x / number for b, x in member_numbers(dst, lst, scope).items() if abs(x / number - 1) > WIDE_SPREAD}
            if far:
                raise Refused(f'{cell} {u}: subband numbers / {C.CARD}: {far}, more than {WIDE_SPREAD} from 1; REFUSING')
        if not d <= IDENTITY:
            raise Refused(f'{cell} {u}: the Master is not {number} x (kept restored image + model) ({d:.1e} of its peak); REFUSING')
        M = changed(S, number, field)
        pn = parse_name(h['PRODNAME'])
        pn['proc'] = list(pn['proc']) + ['ssub-rst8']
        name = build_name(**pn)
        for k in ('SSUB', 'STRMETH', 'STRWIN', 'STRZONE', 'STRNBR', 'STRIDXB', 'STRIDXA', 'STRCOV', 'STRSRC', 'STRKIND'):
            if k in rh:
                h[k] = (rh[k], rh.comments[k])
        h['PRODNAME'] = (name, 'Phase 3 product name (grammar; CONTINUE cards)')
        h['HISTORY'] = f'striation model of 2026-10-22 x {number}' + (', resampled with the new dewarp' if field is not None else '') + ', taken out of this Master'
        write(f'{here}.part/{name}', np.squeeze(pix(path) - M).reshape(fits.getdata(path, memmap=False).shape), h)
        write(f'{here}.part/{name[:-5]}_striationmodel.fits', M, diag_header(h, 'striation model'))
        pb = f'{new}/{PBA.deep_pb_name(scope, u.split("_")[1])}'
        sib = PBA.apply_pbcorr(f'{here}.part/{name}', pix(pb).astype(np.float32), f'{here}.part/pbcorr.tmp', meta=None)
        sh = fits.getheader(sib)
        os.rename(sib, f"{here}.part/{sh['PRODNAME']}")
    _cards(new, f'{here}.part', scope)
    os.rename(f'{here}.part', here)
    return f'{cell}: {" ".join(units)}'


def _cards(new, d, scope):
    """The cards of the files in d by the co-adds in new (module docstring, cards). -> {file: [card]} of what was changed."""
    out = {}
    for f in sorted(os.listdir(d)):
        q = parse_name(f.replace(MODEL, '.fits'))
        v = {0.0: 'R0', -0.75: 'R075'}[q['robust']]
        of = fits.getheader(f"{new}/I_deep_{q['taper']}_{v}{'_pbcorr' if 'pbcorr' in q['proc'] else ''}_{scope}.fits")
        h, key, rms = CC._read(f'{d}/{f}')
        want = {c.keyword: c for c in of.cards if c.keyword not in OWN_CARDS and not c.keyword.startswith('NAXIS') and h.get(c.keyword) != c.value}
        new_cards = {k: c.value for k, c in want.items()}
        if abs(float(h.get('IMGRMS') or 0) - rms) > CC.SAME * rms:
            new_cards['IMGRMS'] = float(f'{rms:.9g}')
        if h.get('PRODNAME') != f:
            new_cards['PRODNAME'] = f
        if new_cards:
            CC._write(f'{d}/{f}', new_cards, key, {k: c.comment for k, c in want.items() if k not in h},
                      'cards of the co-add this file corrects, IMGRMS of its own pixels (rescale.py cards)')
            out[f] = sorted(new_cards)
    return out


def cards(dst, out, cell):
    done = _cards(folder(dst, cell), f'{out}/{cell}', cell.split('_', 1)[1])
    return f'{cell}: ' + ('; '.join(f'{f[-40:]} {" ".join(k)}' for f, k in done.items()) or 'nothing to change')


MD5_NOTE = 'md5_before_cards.txt'                              # in a cell's folder while its headers change: '<old md5>  <file>'


def own_copies(d, scope):
    """A unit that a run took over unchanged is a set of links to the older run. Its products and records become files of this run, and the
    records name them here; models, residuals and stacks stay links. Returns the number of files made."""
    n, here = 0, os.path.realpath(d)
    for p in sorted(glob.glob(f'{d}/I_deep_*_lsrecon*_{scope}.fits')):
        src = os.path.realpath(p)
        if os.path.dirname(src) != here:
            shutil.copyfile(src, f'{p}.part')
            if md5(f'{p}.part') != md5(src):
                raise Refused(f'{p}: the copy of {src} differs; REFUSING')
            os.replace(f'{p}.part', p)
            n += 1
    for p in sorted(glob.glob(f'{d}/*_lsrecon.json') + glob.glob(f'{d}/*_hybrid.json')):
        there = os.path.dirname(os.path.realpath(p))
        if there != here:
            with open(p) as fh:
                text = fh.read().replace(f'{there}/I_deep_', f'{here}/I_deep_')
            json.loads(text)
            with open(f'{p}.part', 'w') as fh:
                fh.write(text)
            os.replace(f'{p}.part', p)
            n += 1
    return n


def taken_over(d, scope):
    """The mark of the reconstructions this run did not make: their record has none of the tests of pairs.py and their sky model is a link to
    the older run. Returns the number of marks written."""
    from exopipe.phase3.lib.hybrid.pairs import tested
    n = 0
    for v in ('R075', 'R0') if scope.endswith('MHz') else ():
        p, model = f'{d}/{v}_lsrecon.json', f'{d}/{v}_lsrecon_model.fits'
        if not os.path.exists(p) or os.path.islink(p) or not os.path.islink(model):
            continue
        with open(p) as fh:
            rec = json.load(fh)
        if tested(rec):
            continue
        src = f'{os.path.dirname(os.path.realpath(model))}/{v}_lsrecon.json'
        with open(src) as fh:
            was = json.load(fh)
        for k in ('product', 'product_pbcorr'):
            if differs(pix(rec[k]['path']), pix(was[k]['path'])) != 0:
                raise Refused(f'{rec[k]["path"]}: not the pixels of {was[k]["path"]}; REFUSING')
        rec['taken_over'] = dict(record=src, md5=md5(src))
        with open(f'{p}.part', 'w') as fh:
            json.dump(rec, fh, indent=1)
        os.replace(f'{p}.part', p)
        n += 1
    return n


def hybrids(dst, out, cell):
    """The cards of a cell's hybrids and reconstructions, and the md5s of its records (module docstring)."""
    from exopipe.phase3.config import CFG
    REPAIR_KEYS = CFG.hybrid_tilefill.REPAIR_KEYS
    new, d, scope = folder(dst, cell), f'{out}/{cell}', cell.split('_', 1)[1]
    if os.path.realpath(d) != f'{os.path.realpath(out)}/{cell}' or not os.path.isdir(d):
        raise Refused(f'{d}: no folder of this run (a link to an older run\'s would be changed there); REFUSING')
    did, note, made, marks = {}, f'{d}/{MD5_NOTE}', own_copies(d, scope), taken_over(d, scope)
    for p in sorted(glob.glob(f'{d}/I_deep_*_lsrecon*_{scope}.fits')):
        f = os.path.basename(p)
        if os.path.islink(p):
            continue
        taper, v = f.split('_')[2:4]
        of = fits.getheader(f"{new}/I_deep_{taper}_{v}{'_pbcorr' if '_pbcorr_' in f else ''}_{scope}.fits")
        h, key, _rms = CC._read(p)
        bad = [k for k in REPAIR_KEYS if k in h and k in of and h[k] != of[k]]
        if bad or 'THERMNOI' not in of:
            raise Refused(f'{p}: {bad or "THERMNOI"} differ from the co-add or are missing there; REFUSING')
        want = {k: of[k] for k in (*REPAIR_KEYS, 'THERMNOI') if k in of and h.get(k) != of[k]}
        if want:
            with open(note, 'a') as fh:                       # the old md5 is on disk before the file changes
                fh.write(f'{md5(p)}  {f}\n')
                fh.flush()
                os.fsync(fh.fileno())
            CC._write(p, want, key, {k: of.comments[k] for k in want if k not in h}, 'cards of the co-add (rescale.py hybrids)')
            did[f] = sorted(want)
    sums = {}
    if os.path.exists(note):
        with open(note) as fh:
            lines = [ln.split() for ln in fh if ln.endswith('\n')]
        now = {f: md5(f'{d}/{f}') for f in {f for _m, f in lines}}
        sums = {m: now[f] for m, f in lines if m != now[f]}
    for p in sorted(glob.glob(f'{d}/*.json')) if sums else ():
        if os.path.islink(p):
            continue
        with open(p) as fh:
            text = was = fh.read()
        for a, b in sums.items():
            text = text.replace(a, b)
        if text != was:
            json.loads(text)
            with open(f'{p}.part', 'w') as fh:
                fh.write(text)
            os.replace(f'{p}.part', p)
    left = [(q, a) for q in glob.glob(f'{d}/*.json') for a in sums if a in open(q).read()]
    if left:
        raise Refused(f'{left[:3]}: an old md5 is left in a record; REFUSING')
    if os.path.exists(note):
        os.remove(note)
    return f'{cell}: ' + (f'{made} links made files; ' if made else '') + (f'{marks} marked as taken over; ' if marks else '') + ('; '.join(f'{f} {" ".join(k)}' for f, k in did.items()) or (f'md5s of {len(sums)} files brought into the records' if sums else 'nothing to change'))


def member_numbers(dst, lst, scope):
    """{subband: its number} of a wideband's five subbands."""
    from exopipe.common import phase2_config as cfg
    return {b: float(fits.getheader(f'{folder(dst, f"{lst}_{b}")}/I_deep_Taper_R075_{b}.fits')[C.CARD]) for b in cfg.SUBBAND_BANDS[scope]}


def names(dst, out, cell):
    lst, scope = cell.split('_')
    new, here = folder(dst, cell), f'{out}/{lst}/{scope}'
    os.makedirs(here)
    n = 0
    for p in sorted(glob.glob(f'{new}/*.fits')):
        b = os.path.basename(p)
        name = b if b.startswith('PB_') else fits.getheader(p).get('PRODNAME')
        if not name or os.path.lexists(f'{here}/{name}'):
            raise Refused(f'{p}: no product name, or {name} twice; REFUSING')
        os.symlink(p, f'{here}/{name}')
        n += 1
    return f'{cell}: {n} files'


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) < 4 or a[0] not in ('stacks', 'striation', 'cards', 'hybrids', 'names'):
        sys.exit(__doc__)
    bad = 0
    for cell in a[3:]:
        try:
            print(globals()[a[0]](a[1], a[2], cell), flush=True)
        except Exception as e:                    # any fault of one cell: the others are still done
            bad += 1
            print(f'{cell} REFUSED: {e}', flush=True)
    return 2 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
