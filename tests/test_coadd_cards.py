#!/usr/bin/env python3
"""Tests of coadd_cards.py (noise, name and source cards of a finished co-add cell): data-free, small images, some seconds.

    /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_coadd_cards.py

T1 the cards get the values of the images themselves; the pixels stay; a second pass finds nothing.
T2 --check writes nothing and says what differs.
T3 refused before anything is written: a missing image, a name of another image, a cleaned V made from another V image.
"""
import hashlib
import os
import shutil
import sys
import tempfile

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.phase3.lib.install.install import md5                                # noqa: E402
from exopipe.phase3.lib.masters import coadd_cards as K, vclean_masters as VC     # noqa: E402
from exopipe.phase3.lib.masters.coadd import get_uniform_rms                      # noqa: E402

TMP = tempfile.mkdtemp(prefix='coadd_cards_')
CELL, SCOPE, N = '09h_32MHz', '32MHz', 200
FAILED = []


def check(name, ok, note=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  {note}' if note else ''))
    if not ok:
        FAILED.append(name)


def refuses(fn, word=''):
    try:
        fn()
    except RuntimeError as e:
        return word in str(e)
    return False


def path(root, k):
    return f'{root}/{CELL}/coadd_final/{k}_{SCOPE}.fits'


def make(root):
    """A cell as coadd_numbers.py, pb_apply.py and the V cleaning leave it: noise cards of other images, the cleaned V named as the plain one."""
    os.makedirs(f'{root}/{CELL}/coadd_final')
    for i, k in enumerate(K.IMAGES):
        rob, pb = '-0.75' if 'R075' in k else '+0.0', '_pbcorr' if k.endswith('_pbcorr') else ''
        d = np.random.RandomState(i).normal(0, 0.01 * (i + 1), (N, N)).astype(np.float32)
        d[:5] = np.nan
        h = fits.Header()
        h['IMGRMS'], h['THERMNOI'] = (9.0, 'noise [Jy/beam]'), (9.0, 'noise [Jy/beam]')
        h['PRODNAME'] = f'{SCOPE}_{k[0]}_deep_{k.split("_")[2]}_Robust{rob}_shflux{pb}_dewarped_aligned_coadd_LST09h_x.fits'
        if k in K.CLEANED:
            h[VC.VCSRC], h[VC.VCISRC] = md5(path(root, K.V_IMAGE)), md5(VC.pick_i_master(f'{root}/{CELL}/coadd_final', SCOPE))
        fits.writeto(path(root, k), d, h)
    return root


def pixels(root):
    return {k: hashlib.sha256(fits.getdata(path(root, k), memmap=False).tobytes()).hexdigest() for k in K.IMAGES}


def files(root):
    return {k: md5(path(root, k)) for k in K.IMAGES}


def rms(root, k):
    a = fits.getdata(path(root, k), memmap=False).astype(float)
    return get_uniform_rms(a, ~np.isfinite(a) | (a == 0))


def main():
    a = make(f'{TMP}/a')
    before = files(a)
    d = K.cards(a, CELL, check=True)
    check('T2 check says what differs and writes nothing', set(d) == set(K.IMAGES) and files(a) == before and K.main([a, CELL, '--check']) == 1)
    px = pixels(a)
    K.cards(a, CELL)
    h = {k: fits.getheader(path(a, k)) for k in K.IMAGES}
    check('T1 pixels stay', pixels(a) == px)
    check('T1 IMGRMS is the noise of each image', all(abs(h[k]['IMGRMS'] / rms(a, k) - 1) < 1e-6 for k in K.IMAGES))
    check('T1 THERMNOI is the noise of the plain V in all', all(abs(h[k]['THERMNOI'] / rms(a, K.V_IMAGE) - 1) < 1e-6 for k in K.IMAGES))
    check('T1 only the cleaned V is named vclean, 12 names', all(('_vclean_' in h[k]['PRODNAME']) == (k in K.CLEANED) for k in K.IMAGES)
          and len({h[k]['PRODNAME'] for k in K.IMAGES}) == 12)
    check('T1 the cleaned pair matches its V image', all(VC.vclean_source_check(path(a, k), path(a, K.V_IMAGE))[0] for k in K.CLEANED))
    after = files(a)
    check('T1 a second pass finds nothing', K.cards(a, CELL) == {} and files(a) == after and K.main([a, CELL, '--check']) == 0)
    check('T1 no part file left', not [f for f in os.listdir(f'{a}/{CELL}/coadd_final') if 'part' in f])

    b = make(f'{TMP}/b')
    os.remove(path(b, 'I_deep_NoTaper_R0_pbcorr'))
    check('T3 a missing image', refuses(lambda: K.cards(b, CELL), 'missing'))
    c = make(f'{TMP}/c')
    fits.setval(path(c, 'I_deep_Taper_R0'), 'PRODNAME', value=h['I_deep_Taper_R0_pbcorr']['PRODNAME'])
    before = files(c)
    check('T3 a name of another image', refuses(lambda: K.cards(c, CELL), 'PRODNAME') and files(c) == before)
    e = make(f'{TMP}/e')
    fits.setval(path(e, K.CLEANED[0]), VC.VCSRC, value='0' * 32)
    before = files(e)
    check('T3 a cleaned V made from another V image', refuses(lambda: K.cards(e, CELL), VC.VCSRC) and files(e) == before)
    print(f'{len(FAILED)} failed' if FAILED else 'all passed')
    return int(bool(FAILED))


if __name__ == '__main__':
    try:
        sys.exit(main())
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
