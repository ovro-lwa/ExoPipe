#!/usr/bin/env python3
"""Data-free test of lib/pages/night.py and lib/pages/wraps/prep_catalog.py: the pages of a night (design 2.3a, stage 3).

Synthetic page runs of one set (V_sb) over a synthetic search tree, with a STUB renderer written from
build_tenmin_pages.py's own lines (the rows it keeps, its page order, its image names, its skip of a frame without a
searched image). Checks: the mirror of the renderer's rules and that production's renderer and prep still hold the mirrored
lines; an all-nights page run as the base and a night's run on it (which rows are carried, which rendered and why; the
reduced selection; the rename to the full selection's ranks; hard links; the content test) against a full render of the
night's selection (same image names, same bytes); every reason a whole set or a single row is rendered; the leave-one-out
window Masters carried or not; the staged catalog directory and its refusals; the code digest across two frozen trees; the
prep runner's pins, patch and refusals, and production's script against the configured pins.

Scratch: /tmp/exopipe3_tests_pages_night (removed at the end unless EXOPIPE3_TEST_KEEP is set).
"""
import collections
import csv
import errno
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')
from exopipe.phase3.lib.pages import night as NV                    # noqa: E402
from exopipe.phase3.lib.pages.wraps import prep_catalog as PC       # noqa: E402

T = '/tmp/exopipe3_tests_pages_night'
OPS = '/lustre/gh/main/exopipe_ops'
K = 'V_sb'
SUB = f'{T}/sub'
SR = f'{SUB}/search_B'
N1, N2, N3 = '2025-04-05', '2025-04-06', '2025-05-08'
HEAD = 'cand_id,member_cand_id,lst,date,band,stokes,snr,peak_jy,ra,dec'
N = [0]
FAILS = []


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + (f'  ({detail})' if (detail and not ok) else ''))
    if not ok:
        FAILS.append(name)


def line(cid, mid, night, k, snr, peak='1.0'):
    return f'{cid},{mid},17h,{night}T{k:02d},41MHz,V,{snr},{peak},250.0,40.0'


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        f.write(text)


def resid(night, k):
    return f'{SR}/17h_41MHz_V/Run_X/vresid/17h_41MHz/{night}T{k:02d}_V_redo_resid_41MHz.fits'


def stack(night, k):
    return f'{SUB}/17h/17h_{night}/41MHz/V/sublst_17h_{night}_41MHz_V_w{k}.fits'


def world():
    """the search tree: residual images and window stacks of every frame but (N2, window 2)"""
    for night in (N1, N2, N3):
        for k in range(4):
            if (night, k) == (N2, 2):
                continue
            put(resid(night, k), f'resid {night} {k}')
            put(stack(night, k), f'stack {night} {k}')
            put(stack(night, k)[:-5] + '_resid_loo.fits', f'loo {night} {k}')
    put(f'{SR}/17h_41MHz_V/v110_out/VD_P3_17h_41MHz_{N1}T00_0000_17h_{N1}T00_41MHz_predicted_cutout.fits', 'pred')
    put(f'{T}/parents/master_R075_17h_41MHz.gaul.csv', 'parent\n')
    put(f'{T}/parents2/master_R075_17h_41MHz.gaul.csv', 'parent\n')


def stub_prep(P, lines):
    """the leave-one-out window Masters prep writes: those the run does not hold (sublst_pages_prep.py:150-161)"""
    n = 0
    for r in csv.DictReader([HEAD] + lines):
        if 'T' not in r['date'] or r['snr'] == 'nan':
            continue
        night, b = r['date'].split('T')
        o = f'{P}/loo_masters/17h_{night}/41MHz/V/loo_master_w{int(b)}.fits'
        if os.path.exists(o) or not os.path.exists(stack(night, int(b))):
            continue
        put(o, f'master {night} {b}')
        n += 1
    return n


def mk_run(P, lines, frozen, pertie, tie=None, view_of=None, base=None, ident=None):
    """a page run before its build: selection, catalog directory, tables, links, Masters (carried from ``base`` first)"""
    put(f'{P}/source_catalogs/tenmin_selection_{K}.csv', '\n'.join([HEAD] + lines) + '\n')
    if view_of:
        put(f'{P}/source_catalogs_{K}/catalog_view.json',
            json.dumps(dict(frozen_record_sha1=NV._sha1(f'{view_of}/source_catalogs_{K}/builder_frozen.json'))))
    else:
        put(f'{P}/source_catalogs_{K}/builder_frozen.json', frozen)
    put(f'{P}/source_catalogs_{K}/E_params.json', '{"E": 1}')
    put(f'{P}/pertie_detections.csv', 'cand_id,sys_arcsec\n' + ''.join(f'{c},{v}\n' for c, v in pertie.items()))
    if tie is not None:
        put(f'{P}/tie_members.csv', 'cand_id,ref\n' + ''.join(f'{c},{v}\n' for c, v in tie.items()))
    os.symlink(f'{T}/parents', f'{P}/parent_catalogs')
    os.makedirs(f'{P}/v110_products')
    os.symlink(f'{SR}/17h_41MHz_V/v110_out', f'{P}/v110_products/17h_41MHz')
    lm = NV.link_masters(base, P, ident, SUB) if base else None
    if lm is not None:                  # the pairs carried (earlier run's file, this run's): their content test
        pairs = lm.pop('pairs')
        lm['test'] = NV.carried_test(pairs, 'link')[0] and len(pairs) == lm['carried']
    return lm, stub_prep(P, lines)


def stub_render(sel, run):
    """build_tenmin_pages.py in miniature (its lines 329-340, 352-356, 362, 387, 422-425): one file per kept row whose frame
    has a searched image, named by the row's rank in THIS selection file; the content is the row"""
    rows = []
    for r in csv.DictReader(open(sel)):
        d = r.get('date', '')
        if 'T' not in d:
            continue
        night, b = d.split('T', 1)
        if not b.isdigit():
            continue
        try:
            s = abs(float(r.get('snr')))
        except (TypeError, ValueError):
            s = float('nan')
        if not math.isfinite(s):
            continue
        r['_night'], r['_bin'], r['_snr'] = night, int(b), s
        rows.append(r)
    rows.sort(key=lambda r: -r['_snr'])
    n = 0
    for i, r in enumerate(rows):
        r['_rank'] = i + 1
    for r in rows:
        if not os.path.exists(resid(r['_night'], r['_bin'])):
            continue
        S = r.get('stokes') or 'V'
        sid = r.get('cand_id') or f"{r['lst']}_{r['date']}_{r['band']}_{r['_rank']:05d}"
        ddir = f'{run}/candidates/{S}/{sid}'
        os.makedirs(ddir, exist_ok=True)
        with open(f'{ddir}/rank{r["_rank"]:05d}_{r["lst"]}_{r["_night"]}_bin{r["_bin"]}_{r["band"]}.png', 'w') as f:
            json.dump({k: v for k, v in r.items() if not k.startswith('_')}, f, sort_keys=True)
        n += 1
    return n


def build(P, base, ident):
    """the build stage of lib/pages/tier_sublst.py in miniature"""
    frames = NV.run_frames(P, [K], ident['search_root'], SUB)
    pl = NV.plan(K, P, base, ident, frames)
    sel, moves = NV.reduced(pl, P)
    rendered = stub_render(sel, P) if sel else 0
    moved, none = NV.rename(P, moves)
    got = NV.link_blocks(base, P, pl) if pl['link'] else dict(linked=0, copied=0, pairs=[])
    got['test'] = NV.carried_test(got.pop('pairs'), 'link')[0]
    ok, detail, counts = NV.test(P, [K], frames)
    NV.write_record(P, dict(version=NV.VERSION, complete=bool(ok), frames=frames, **ident))
    return dict(pl=pl, sel=sel, moves=moves, rendered=rendered, moved=moved, none=none, got=got, ok=ok, detail=detail,
                counts=counts, frames=frames)


def images(P):
    return sorted(os.path.relpath(p, P) for p in glob.glob(f'{P}/candidates/*/*/*'))


BASE_LINES = [line('A', 'A1', N1, 0, 9), line('B', 'B1', N1, 1, 8), line('C', 'C1', N2, 0, -7.5), line('D', 'D1', N2, 2, 7),
              line('E', 'E1', N1, 3, 6), line('F', 'F1', N2, 3, 5), line('A', 'A2', N2, 0, 4.5),
              'X,X1,17h,nodate,41MHz,V,50,1.0,250.0,40.0', line('Y', 'Y1', N1, 2, 'nan')]
NEW_LINES = [line('A', 'A1', N1, 0, 9), line('B', 'B1', N1, 1, 8), line('D', 'D1', N2, 2, 7),
             line('E', 'E1', N1, 3, 6, peak='1.1'), line('F', 'F1', N2, 3, 5), line('A', 'A2', N2, 0, 4.5),
             'X,X1,17h,nodate,41MHz,V,50,1.0,250.0,40.0', line('Y', 'Y1', N1, 2, 'nan'),
             line('H', 'H1', N3, 1, 8.5), line('A', 'A3', N3, 2, 3)]
PERTIE = dict(A1='1', A2='1', B1='1', C1='1', D1='1', E1='1', F1='1')
PERTIE_NEW = dict(PERTIE, F1='2', H1='1', A3='1')


def test_mirror():
    rows = list(csv.DictReader([HEAD] + BASE_LINES))
    rk = NV.ranked(rows)
    check('ranked: a row without <night>T<digits> and a row without a finite S/N are dropped', len(rk) == 7, str(rk))
    check('ranked: falling |S/N| (a negative S/N by its size), ranks from 1',
          [(r, rows[i]['member_cand_id']) for r, i, _n, _k in rk]
          == [(1, 'A1'), (2, 'B1'), (3, 'C1'), (4, 'D1'), (5, 'E1'), (6, 'F1'), (7, 'A2')], str(rk))
    tie = list(csv.DictReader([HEAD, line('P', 'P1', N1, 0, 5), line('Q', 'Q1', N1, 1, -5), line('R', 'R1', N1, 2, 5)]))
    check('ranked: equal |S/N| keeps the file order', [tie[i]['cand_id'] for _r, i, _n, _k in NV.ranked(tie)] == ['P', 'Q', 'R'])
    r, i, night, k = rk[2]
    check('block_rel: candidates/<Stokes>/<page id>/rank<5 digits>_<LST>_<night>_bin<k>_<band>.png',
          NV.block_rel(rows[i], r, night, k) == f'candidates/V/C/rank00003_17h_{N2}_bin0_41MHz.png', NV.block_rel(rows[i], r, night, k))
    nocid = dict(rows[0], cand_id='', stokes='')
    check('block_rel: a row without page id is named by its rank; no Stokes reads V',
          NV.block_rel(nocid, 4, N1, 0) == f'candidates/V/17h_{N1}T00_41MHz_00004/rank00004_17h_{N1}_bin0_41MHz.png')
    check('frames_of: the frame keys of the kept rows', len(NV.frames_of(rows)) == 6 and ('17h', N2, 0, '41MHz') in NV.frames_of(rows))
    src = open(f'{OPS}/build_tenmin_pages.py').read()
    for what, text in (
            ('page order', "rows.sort(key=lambda r: -r['_snr'])"),
            ('rank', "for i, r in enumerate(rows): r['_rank'] = i + 1"),
            ('kept rows', "if not np.isfinite(r['_snr']): continue"),
            ('page id', '''sid = r.get('cand_id') or f"{lst}_{r['date']}_{band}_{r['_rank']:05d}"'''),
            ('block directory', "ddir = f'{RUN}/candidates/{S}/{sid}'"),
            ('image name', '''fig.savefig(f'{ddir}/rank{r["_rank"]:05d}_{lst}_{night}_bin{k}_{band}.png', dpi=110)'''),
            ('searched image', '''f"{night}T{k:02d}_{S}_redo_resid_{'pbcorr_' if pbcorr else ''}{band}.fits")'''),
            ('window Master', "p = f'{_SUBLST_M}/{lst}_{night}/{band}/{S}/loo_master_w{k}.fits'"),
            ('predicted V', "glob.glob(f'{RUN}/v110_products/{lst}_{band}/*_predicted_cutout.fits')"),
            ('parent catalog', "pth = f'{RUN}/parent_catalogs/master_R075_{lst}_{band}.gaul.csv'")):
        check(f'production build_tenmin_pages.py still holds the mirrored line: {what}', src.count(text) == 1, text)
    src = open(f'{OPS}/sublst_pages_prep.py').read()
    for what, text in (('window stack', "a = f'{SL}/{LST}/{LST}_{night}/{band}/{S}/sublst_{LST}_{night}_{band}_{S}_w{k}.fits'"),
                       ('leave-one-out residual', "r = a[:-5] + '_resid_loo.fits'"),
                       ('written only when absent',
                        'if os.path.exists(o) or not (os.path.exists(a) and os.path.exists(r)):'),
                       # the Masters it makes (tier_sublst.masters_prep_makes, the staging space gate)
                       ('the sets', "for S, T in (('V', 'sb'), ('I', 'sb'), ('V', 'wb'), ('I', 'wb')):"),
                       ('the sets\' catalogs', "src, dst = f'{CAT}/source_catalogs_noveto_{S}_{T}'"),
                       ('member tables', "for mf in glob.glob(f'{d}/*_source_members.csv'):"),
                       ('survivor tables', "sf = mf.replace('_source_members', '_sources_survivors')"),
                       ('surviving members of the hour',
                        "out += [r for r in csv.DictReader(open(mf)) if r['source_id'] in surv "
                        "and f'_{LST}_' in r['cand_id']]"),
                       ('the members of the copy', 'new = members(dst)'),
                       ('band and detection', "band, key = m['band'], m['det_date']"),
                       ('night and window', "night, k = key.split('T'); need.add((night, int(k), band))"),
                       ('both Stokes', "for S in ('I', 'V'):"),
                       ('the Master written',
                        "o = f'{OUT}/loo_masters/{LST}_{night}/{band}/{S}/loo_master_w{k}.fits'")):
        check(f'production sublst_pages_prep.py still holds the mirrored line: {what}', src.count(text) == 1, text)


def test_flow():
    ident = dict(code='c1', samples={'10pc': [10, 20]}, search_root=SR)
    B, P, F = f'{T}/base', f'{T}/night', f'{T}/full'
    mk_run(B, BASE_LINES, 'frozen-1', PERTIE)
    b = build(B, None, ident)
    check('base run: no earlier run, the whole set is rendered from the full selection',
          b['pl']['whole'] and b['sel'] == b['pl']['selection'] and b['rendered'] == 6 and not b['moves'], str(b['pl']['whole']))
    check('base run: content test passes; 6 images, 1 row without (its frame has no searched image)',
          b['ok'] and b['counts'][K] == dict(rows=7, images=6, without_image=1, same_frame_duplicates_dropped=0),
          b['detail'])
    lm, wrote = mk_run(P, NEW_LINES, None, PERTIE_NEW, view_of=B, base=B, ident=ident)
    check('night run: the earlier run\'s window Masters are carried, the new night\'s are written',
          lm == dict(carried=5, linked=5, copied=0, not_carried=0, why='', test=True) and wrote == 2, f'{lm} {wrote}')
    n = build(P, B, ident)
    pl = n['pl']
    mids = lambda poss: sorted(pl['rows'][pl['blocks'][p][1]]['member_cand_id'] for p in poss)    # noqa: E731
    check('night run: unchanged rows are carried', mids([p for p, _b in pl['link']]) == ['A1', 'A2', 'B1'], str(mids([p for p, _b in pl['link']])))
    check('night run: changed and new rows are rendered', mids(pl['render']) == ['A3', 'D1', 'E1', 'F1', 'H1'], str(mids(pl['render'])))
    check('night run: the reasons', pl['why'] == {'the row changed': 1, 'the window-tie row changed': 1,
                                                  'the row is not in the earlier page run': 2,
                                                  'the earlier page run holds no image of the row': 1}, str(pl['why']))
    red = open(n['sel']).read().split('\n')
    check('night run: the reduced selection holds the 5 rows, in the full file\'s order, under the set\'s name',
          os.path.basename(n['sel']) == f'tenmin_selection_{K}.csv' and n['sel'] != pl['selection']
          and red[0] == HEAD and [x.split(',')[1] for x in red[1:-1]] == ['D1', 'E1', 'F1', 'H1', 'A3'], str(red))
    check('night run: 4 images rendered and renamed to the full ranks, 1 row without image; 3 hard links',
          n['rendered'] == 4 and n['moved'] == 4 and len(n['none']) == 1
          and n['got'] == dict(linked=3, copied=0, test=True), str(n))
    check('night run: content test passes (7 images of 8 rows)',
          n['ok'] and n['counts'][K] == dict(rows=8, images=7, without_image=1, same_frame_duplicates_dropped=0),
          n['detail'])
    want = [f'candidates/V/A/rank00001_17h_{N1}_bin0_41MHz.png', f'candidates/V/A/rank00007_17h_{N2}_bin0_41MHz.png',
            f'candidates/V/A/rank00008_17h_{N3}_bin2_41MHz.png', f'candidates/V/B/rank00003_17h_{N1}_bin1_41MHz.png',
            f'candidates/V/E/rank00005_17h_{N1}_bin3_41MHz.png', f'candidates/V/F/rank00006_17h_{N2}_bin3_41MHz.png',
            f'candidates/V/H/rank00002_17h_{N3}_bin1_41MHz.png']
    check('night run: every image under its rank in the full selection', images(P) == want, str(images(P)))
    check('night run: a carried image is the earlier run\'s file (B: rank 2 there, rank 3 here)',
          os.stat(f'{P}/{want[3]}').st_ino == os.stat(f'{B}/candidates/V/B/rank00002_17h_{N1}_bin1_41MHz.png').st_ino)
    # an image the build dropped as a same-frame duplicate (tier_sublst.same_frame_duplicates) is counted under its own
    # name, not as a row without an image; a dropped image no row names fails like a stray one
    aside = f'{T}/dropped_aside.png'
    os.rename(f'{P}/{want[4]}', aside)
    try:
        ok_d, det_d, cnt_d = NV.test(P, [K], None, dropped=[want[4]])
        check('a dropped duplicate: counted as same_frame_duplicates_dropped, not without an image; the test passes',
              ok_d and cnt_d[K] == dict(rows=8, images=6, without_image=1, same_frame_duplicates_dropped=1)
              and 'dropped as a same-frame duplicate' in det_d, f'{cnt_d} {det_d}')
        ok_n, _det_n, cnt_n = NV.test(P, [K], None)
        check('without the drop list the same row is one without an image',
              ok_n and cnt_n[K]['without_image'] == 2 and cnt_n[K]['same_frame_duplicates_dropped'] == 0, str(cnt_n))
        ok_o, det_o, _cnt_o = NV.test(P, [K], None, dropped=[want[4], 'candidates/V/E/rank00099_17h_x_bin3_41MHz.png'])
        check('a dropped image no selection row names fails', not ok_o and 'dropped image(s) no selection row names'
              in det_o, det_o)
    finally:
        os.rename(aside, f'{P}/{want[4]}')
    mk_run(F, NEW_LINES, None, PERTIE_NEW, view_of=B)
    f = build(F, None, ident)
    check('night run = a full render of the night\'s selection: same image names, same bytes',
          f['ok'] and images(F) == images(P) and all(open(f'{F}/{r}').read() == open(f'{P}/{r}').read() for r in images(P)))
    check('the night run\'s record: complete, with the frames\' files', (NV.read_record(P) or {}).get('complete') is True
          and len(NV.read_record(P)['frames']) == 8)
    # a second night pass on the night's run: nothing changed but D (never an image) -> one row rendered, none drawn
    P2 = f'{T}/night2'
    mk_run(P2, NEW_LINES, None, PERTIE_NEW, view_of=B, base=P, ident=ident)
    n2 = build(P2, P, ident)
    check('a run on the night\'s run: 7 carried, the row without image tried again, same images',
          n2['got']['linked'] == 7 and n2['rendered'] == 0 and n2['ok'] and images(P2) == images(P), str(n2['got']))
    nod = [x for x in NEW_LINES if ',D1,' not in x]
    P3 = f'{T}/night3'
    mk_run(P3, nod, None, PERTIE_NEW, view_of=B, base=P, ident=ident)
    fr = NV.run_frames(P3, [K], SR, SUB)
    pl3 = NV.plan(K, P3, P, ident, fr)
    check('nothing to render: no reduced selection, no renderer', NV.reduced(pl3, P3) == (None, []) and len(pl3['link']) == 7, str(pl3['why']))
    return ident, B, P


def variant(name, src, lines=None, mutate=None):
    P = f'{T}/v_{name}'
    shutil.copytree(src, P, symlinks=True)
    shutil.rmtree(f'{P}/candidates', ignore_errors=True)
    if os.path.exists(f'{P}/{NV.RECORD}'):
        os.remove(f'{P}/{NV.RECORD}')
    if lines is not None:
        put(f'{P}/source_catalogs/tenmin_selection_{K}.csv', '\n'.join(lines) + '\n')
    if mutate:
        mutate(P)
    return P


def test_reasons(ident, B, P):
    full = [HEAD] + NEW_LINES

    def whole(name, expect, mutate=None, lines=None, base=P, idn=None, frames=True):
        V = variant(name, P, lines, mutate)
        fr = NV.run_frames(V, [K], SR, SUB) if frames else None
        pl = NV.plan(K, V, base, idn or ident, fr)
        check(f'whole set rendered: {name}', expect in pl['whole'] and len(pl['render']) == len(pl['blocks']) and not pl['link'], pl['whole'])

    def base_with(name, change):
        b = f'{T}/b_{name}'
        shutil.copytree(P, b, symlinks=True)
        change(b)
        return b

    def rec(b, **kw):
        r = NV.read_record(b)
        r.update(kw)
        NV.write_record(b, r)
    whole('no earlier run named', 'no earlier page run', base=None)
    whole('earlier run gone', 'does not exist', base=f'{T}/nowhere')
    whole('no record', f'holds no {NV.RECORD}', base=base_with('norec', lambda b: os.remove(f'{b}/{NV.RECORD}')))
    whole('record not complete', 'not complete', base=base_with('inc', lambda b: rec(b, complete=False)))
    whole('record of another version', 'another version', base=base_with('ver', lambda b: rec(b, version=0)))
    whole('code not pinned', 'not a frozen tree', idn=dict(ident, code=''))
    whole('another code', 'another code', idn=dict(ident, code='c2'))
    whole('other samples', 'other cross-match sample files', idn=dict(ident, samples={'10pc': [10, 21]}))
    whole('another search root', 'another search root', idn=dict(ident, search_root=SR + '_x'))
    whole('frames not recorded by this run', 'were not recorded', frames=False)
    whole('frames not recorded by the earlier run', 'were not recorded', base=base_with('nofr', lambda b: rec(b, frames={})))
    whole('no key columns', 'columns to name a block by', lines=[x.split(',', 2)[0] + ',' + x.split(',', 2)[2] for x in full])
    whole('a field spans lines', 'cannot be cut by lines', lines=[HEAD] + [NEW_LINES[0].replace(',9,', ',9,"1\n0",', 1).replace(',1.0,250', ',250', 1)] + NEW_LINES[1:])
    whole('a row without page id', 'no page id', lines=[HEAD] + [',' + NEW_LINES[1].split(',', 1)[1]] + NEW_LINES[2:])
    whole('no selection in the earlier run', 'holds no selection',
          base=base_with('nosel', lambda b: os.remove(f'{b}/source_catalogs/tenmin_selection_{K}.csv')))
    whole('other columns', 'columns differ', lines=[HEAD + ',extra'] + [x + ',' for x in NEW_LINES])
    whole('another all-nights build', 'all-nights build', mutate=lambda V: put(f'{V}/source_catalogs_{K}/catalog_view.json', '{"frozen_record_sha1": "x"}'))
    whole('no all-nights build named', 'all-nights build', mutate=lambda V: put(f'{V}/source_catalogs_{K}/catalog_view.json', '{}'))
    whole('E_params.json differs', 'E_params.json', mutate=lambda V: put(f'{V}/source_catalogs_{K}/E_params.json', '{"E": 2}'))

    def relink(V):
        os.remove(f'{V}/parent_catalogs')
        os.symlink(f'{T}/parents2', f'{V}/parent_catalogs')
    whole('another parent catalog directory', 'parent catalog directory', mutate=relink)
    whole('no window-tie table', 'window-tie table', mutate=lambda V: os.remove(f'{V}/pertie_detections.csv'))
    whole('reference-tie table in one run only', 'reference-tie table', mutate=lambda V: put(f'{V}/tie_members.csv', 'cand_id,ref\n'))

    def rows_why(name, expect, n, mutate=None, lines=None, base=P):
        V = variant(name, P, lines, mutate)
        pl = NV.plan(K, V, base, ident, NV.run_frames(V, [K], SR, SUB))
        check(f'row rendered: {name}', not pl['whole'] and pl['why'].get(expect) == n, f'{pl["whole"]} {pl["why"]}')
        return pl
    rows_why('the key names two rows', 'the page and member detection name more than one row', 2, lines=full + [line('B', 'B1', N1, 1, 2)])
    tb = base_with('tie', lambda b: put(f'{b}/tie_members.csv', 'cand_id,ref\nA1,r1\nB1,r1\n'))
    rows_why('reference-tie row changed', 'the reference-tie row changed', 1, base=tb,
             mutate=lambda V: put(f'{V}/tie_members.csv', 'cand_id,ref\nA1,r1\nB1,r2\n'))

    def cell(V):
        os.remove(f'{V}/v110_products/17h_41MHz')
        os.symlink(f'{T}/parents', f'{V}/v110_products/17h_41MHz')
    rows_why('another predicted-V directory', 'the predicted-V directory of the cell differs', 8, mutate=cell)
    FR = 'a file of the frame changed (searched image, predicted image, parent catalog or window Master)'
    st = os.stat(resid(N1, 1))
    os.utime(resid(N1, 1), ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
    pl = rows_why('a searched image changed', FR, 1)
    check('row rendered: a searched image changed - the row of that frame only',
          [pl['rows'][pl['blocks'][p][1]]['member_cand_id'] for p in pl['render'] if pl['fkeys'][p] == NV.frame_key('17h', N1, 1, '41MHz')] == ['B1'])
    os.utime(resid(N1, 1), ns=(st.st_atime_ns, st.st_mtime_ns))
    newpred = f'{SR}/17h_41MHz_V/v110_out/VD_P3_17h_41MHz_{N2}T00_0001_17h_{N2}T00_41MHz_predicted_cutout.fits'
    put(newpred, 'pred2')
    rows_why('a predicted image of the frame appeared', FR, 1)          # A2's frame (C is no longer selected)
    os.remove(newpred)
    rows_why('a window Master of the run changed', FR, 1,
             mutate=lambda V: put(f'{V}/loo_masters/17h_{N1}/41MHz/V/loo_master_w0.fits', 'another master'))
    par = f'{T}/parents/master_R075_17h_41MHz.gaul.csv'
    st = os.stat(par)
    os.utime(par, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
    rows_why('the parent catalog changed', FR, 8)
    os.utime(par, ns=(st.st_atime_ns, st.st_mtime_ns))
    # the Masters: a changed window stack is not carried
    st = os.stat(stack(N1, 3))
    os.utime(stack(N1, 3), ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
    V = f'{T}/v_masters'
    lm = NV.link_masters(P, V, ident, SUB)
    check('window Masters: the Master of a changed window stack is not carried',
          {k: lm[k] for k in ('carried', 'not_carried', 'why')} == dict(carried=6, not_carried=1, why='')
          and lm['linked'] == 6, str(lm))
    check('window Masters: not carried from a run that cannot vouch',
          NV.link_masters(P, f'{T}/v_masters2', dict(ident, code='c2'), SUB)['why'] != '' and not os.path.exists(f'{T}/v_masters2'))
    os.utime(stack(N1, 3), ns=(st.st_atime_ns, st.st_mtime_ns))


def test_files(ident, B, P):
    # rename, link, the content test
    V = variant('rn', P)
    put(f'{V}/candidates/V/Z/a.png', 'a')
    put(f'{V}/candidates/V/Z/b.png', 'b')
    try:
        NV.rename(V, [(1, 'candidates/V/Z/a.png', 'candidates/V/Z/b.png')])
        ok = False
    except NV.NightRefusal as e:
        ok = 'exists already' in str(e) and str(e).endswith('REFUSING')
    check('rename: REFUSES to name an image over an existing one', ok)
    os.remove(f'{V}/candidates/V/Z/b.png')
    put(f'{V}/candidates/V/Z/rank00002.png', 'two')
    mv = NV.rename(V, [(1, 'candidates/V/Z/a.png', 'candidates/V/Z/rank00002.png'), (2, 'candidates/V/Z/rank00002.png', 'candidates/V/Z/rank00005.png'),
                       (3, 'candidates/V/Z/none.png', 'candidates/V/Z/rank00009.png')])
    check('rename: from the highest reduced rank down (rank 2 moves before rank 1 takes its name); a row without image is listed',
          mv == (2, ['candidates/V/Z/rank00009.png']) and open(f'{V}/candidates/V/Z/rank00002.png').read() == 'a'
          and open(f'{V}/candidates/V/Z/rank00005.png').read() == 'two')
    shutil.rmtree(f'{V}/candidates')
    fr = NV.run_frames(V, [K], SR, SUB)
    pl = NV.plan(K, V, P, ident, fr)
    put(os.path.join(V, pl['blocks'][pl['link'][0][0]][2]), 'in the way')
    try:
        NV.link_blocks(P, V, pl)
        ok = False
    except NV.NightRefusal as e:
        ok = 'exists already' in str(e)
    check('link_blocks: REFUSES to carry an image over an existing one', ok)
    shutil.rmtree(f'{V}/candidates')
    real = os.link

    def nolink(a, b):
        raise OSError(errno.EXDEV, 'cross-device')
    os.link = nolink
    try:
        got = NV.link_blocks(P, V, pl)
    finally:
        os.link = real
    check('link_blocks: another file system - copies with the file\'s times',
          {k: got[k] for k in ('linked', 'copied')} == dict(linked=0, copied=len(pl['link']))
          and NV.carried_test(got['pairs'])[0] and not NV.carried_test(got['pairs'], 'link')[0]
          and all(os.stat(os.path.join(V, pl['blocks'][p][2])).st_mtime_ns == os.stat(os.path.join(P, b)).st_mtime_ns for p, b in pl['link']))
    from exopipe.phase3.core import placement
    LA = f'{T}/link_attrs'
    shutil.rmtree(LA, ignore_errors=True)
    put(f'{LA}/old/x/img.png', 'img')
    os.makedirs(f'{LA}/new/x')
    a0, b0 = f'{LA}/old/x/img.png', f'{LA}/new/x/img.png'
    want = placement.target_attrs(b0)
    os.chmod(a0, want['mode'])                    # the earlier image carries exactly what placement gives the new name
    r1, same = NV._link(a0, b0), os.stat(a0).st_ino == os.stat(b0).st_ino
    os.remove(b0)
    os.chmod(a0, 0o600)                           # an earlier image of another mode: a link would carry it to the new run
    r2, sb = NV._link(a0, b0), os.stat(b0)
    check('_link: a hard link only when the earlier image already carries the group, mode and ACL placement gives the new '
          'name; otherwise a copy placed by the directory\'s rule (the earlier image keeps its own), with its times, no '
          'temporary file left',
          r1 == 'linked' and same and r2 == 'copied' and sb.st_ino != os.stat(a0).st_ino
          and (sb.st_gid, placement.get_acl(b0), sb.st_mode & 0o777) == (want['gid'], want['acl'], want['mode'])
          and os.stat(a0).st_mode & 0o777 == 0o600 and sb.st_mtime_ns == os.stat(a0).st_mtime_ns
          and open(b0).read() == 'img' and os.listdir(f'{LA}/new/x') == ['img.png'],
          (r1, same, r2, oct(sb.st_mode), want))
    shutil.rmtree(LA)
    ok, detail, counts = NV.test(V, [K], fr)
    check('content test: rows without image are counted, not failed', ok and counts[K]['without_image'] == 8 - len(pl['link']), detail)
    put(f'{V}/candidates/V/A/rank00099_17h_{N1}_bin0_41MHz.png', 'stale rank')
    ok, detail, _c = NV.test(V, [K], fr)
    check('content test FAILS: an image no selection row names', not ok and '1 image(s) no selection row names' in detail, detail)
    os.remove(f'{V}/candidates/V/A/rank00099_17h_{N1}_bin0_41MHz.png')
    blind = {k: dict(v, n_searched=0) for k, v in fr.items()}
    ok, detail, _c = NV.test(V, [K], blind)
    check('content test FAILS: an image of a frame without a searched image this module finds', not ok and 'without a searched image' in detail, detail)
    dup = variant('dup', P, [HEAD, line('A', 'A1', N1, 0, 9)])
    put(f'{dup}/source_catalogs/tenmin_selection_I_sb.csv', '\n'.join([HEAD, line('A', 'A9', N1, 0, 9)]) + '\n')
    ok, detail, _c = NV.test(dup, [K, 'I_sb'])
    check('content test FAILS: two rows share an image name', not ok and 'shared by two rows' in detail, detail)
    # identities
    check('frozen_id: the sha1 of builder_frozen.json = the frozen_record_sha1 a view names; \'\' for neither',
          NV.frozen_id(f'{B}/source_catalogs_{K}') == NV.frozen_id(f'{P}/source_catalogs_{K}') == hashlib.sha1(b'frozen-1').hexdigest()
          and NV.frozen_id(f'{T}/parents') == '')
    put(f'{T}/xm/10pc.csv', 'a\n')
    sid = NV.samples_id(f'{T}/xm', ('10pc', 'absent'))
    check('samples_id: size and time of each sample file; a sample without file is omitted',
          list(sid) == ['10pc'] and sid['10pc'][0] == 2 and sid['10pc'][1] == os.stat(f'{T}/xm/10pc.csv').st_mtime_ns)
    for t in ('t1', 't2', 't3'):
        tree = f'{T}/trees/{t}'
        put(f'{tree}/exopipe_ops/a.py', f"ROOT = '{tree}/clv15'\n" + ('X = 2\n' if t == 't3' else 'X = 1\n'))
        put(f'{tree}/clv15/b.py', 'pass\n')
        put(f'{tree}/CLOSURE.txt', f'{tree} written {t}\n')
        with open(f'{tree}/MANIFEST.sha256', 'w') as f:
            for rel in ('CLOSURE.txt', 'clv15/b.py', 'exopipe_ops/a.py'):
                f.write(hashlib.sha256(open(f'{tree}/{rel}', 'rb').read()).hexdigest() + f'  {rel}\n')
    d1, d2, d3 = (NV.code_digest(f'{T}/trees/{t}') for t in ('t1', 't2', 't3'))
    check('code_digest: two frozen trees of one code agree (their own root normalized; the tree\'s bookkeeping left out)', d1 and d1 == d2)
    check('code_digest: another code differs; no tree gives \'\'', d3 and d3 != d1 and NV.code_digest(None) == '')


# ---- the stat pool (pages_sublst.FRAME_STAT_THREADS): frame_ids and link_masters as before it, stat by stat ----
REF_SEEN = []


def ref_stat(path, name=None):
    REF_SEEN.append(path)
    try:
        st = os.stat(path)
    except OSError:
        return None
    return [name or path, st.st_size, st.st_mtime_ns]


def ref_masters_in(sub_root, lst, night, k, band):
    st = []
    for S in ('I', 'V'):
        a = os.path.join(sub_root, lst, f'{lst}_{night}', band, S, f'sublst_{lst}_{night}_{band}_{S}_w{int(k)}.fits')
        st += [ref_stat(a), ref_stat(a[:-5] + '_resid_loo.fits')]
    return NV._digest(st)


def ref_masters_made_from(run, sub_root, lst, night, k, band):
    for S in ('I', 'V'):
        m = ref_stat(os.path.join(run, 'loo_masters', f'{lst}_{night}', band, S, f'loo_master_w{int(k)}.fits'))
        if m is None:
            continue
        a = os.path.join(sub_root, lst, f'{lst}_{night}', band, S, f'sublst_{lst}_{night}_{band}_{S}_w{int(k)}.fits')
        if any(x is not None and x[2] > m[2] for x in (ref_stat(a), ref_stat(a[:-5] + '_resid_loo.fits'))):
            return None
    return ref_masters_in(sub_root, lst, night, k, band)


def ref_frame_ids(run, search_root, sub_root, keys):
    """night.frame_ids of v2 611fa7ba, before the stat pool (verbatim but for the stat function)"""
    rdirs, preds, parents, out = {}, {}, {}, {}
    for lst, night, k, band in sorted(keys):
        dk = f'{night}T{int(k):02d}'
        st, n = [], 0
        for S in ('I', 'V'):
            c = (lst, band, S)
            if c not in rdirs:
                rdirs[c] = sorted(glob.glob(os.path.join(search_root, f'{lst}_{band}_{S}', 'Run_*',
                                                         'iresid' if S == 'I' else 'vresid', f'{lst}_{band}')))
            for d in rdirs[c]:
                for pb in ('', 'pbcorr_'):
                    x = ref_stat(os.path.join(d, f'{dk}_{S}_redo_resid_{pb}{band}.fits'))
                    if x:
                        st.append(x)
                        n += 1
        c = (lst, band)
        if c not in preds:
            preds[c] = {}
            d = os.path.realpath(os.path.join(run, 'v110_products', f'{lst}_{band}'))
            try:
                ents = list(os.scandir(d))
            except OSError:
                ents = []
            for e in ents:
                m = NV.PRED_NAME.search(e.name) if e.name.endswith('_predicted_cutout.fits') else None
                if m and (m.group(1), m.group(2)) == c:
                    x = ref_stat(os.path.join(d, e.name))
                    if x:
                        preds[c].setdefault(m.group(3), []).append(x)
            parents[c] = ref_stat(os.path.realpath(os.path.join(run, 'parent_catalogs',
                                                                f'master_R075_{lst}_{band}.gaul.csv')))
        st += preds[c].get(dk, [])
        st.append(parents[c])
        rels = [os.path.join('loo_masters', f'{lst}_{night}', band, S, f'loo_master_w{int(k)}.fits')
                for S in ('I', 'V')]
        out[NV.frame_key(lst, night, k, band)] = dict(
            searched=NV._digest(st), n_searched=n, masters_in=ref_masters_made_from(run, sub_root, lst, night, k, band),
            masters=NV._digest([ref_stat(os.path.join(run, rel), rel) for rel in rels]))
    return out


def ref_link_masters(base, run, ident, sub_root, carry='any'):
    """night.link_masters of v2 611fa7ba, before the stat pool (verbatim but for masters_in)"""
    out = dict(carried=0, linked=0, copied=0, not_carried=0, why=NV.run_vouches(base, ident), pairs=[])
    if out['why']:
        return out
    bframes = (NV.read_record(base) or {}).get('frames') or {}
    same = {}
    for d, _dirs, files in os.walk(os.path.join(base, 'loo_masters')):
        for f in sorted(files):
            a = os.path.join(d, f)
            rel = os.path.relpath(a, base)
            m = NV.MASTER_REL.match(rel.replace(os.sep, '/'))
            if not m:
                out['not_carried'] += 1
                continue
            lst, night, band, _S, k = m.groups()
            fk = NV.frame_key(lst, night, k, band)
            if fk not in same:
                bm = bframes[fk].get('masters_in') if fk in bframes else None
                same[fk] = bm is not None and bm == ref_masters_in(sub_root, lst, night, k, band)
            b = os.path.join(run, rel)
            if not same[fk] or os.path.lexists(b):
                out['not_carried'] += 1
                continue
            NV.placement.make_dirs(os.path.dirname(b))
            out[NV._link(a, b, carry)] += 1
            out['carried'] += 1
            out['pairs'].append((a, b))
    return out


class _Seen(list):
    """The paths stat'd; .outside: those stat'd outside night.stat_all (not by the pool)."""


def counting_stats():
    """night._size_time and night.stat_all wrapped: (the list of paths stat'd, with .outside, the restore function)"""
    seen, real, real_all, inside = _Seen(), NV._size_time, NV.stat_all, [0]
    seen.outside = []

    def counted(p):
        seen.append(p)
        if not inside[0]:
            seen.outside.append(p)
        return real(p)

    def stat_all(paths, threads=1):
        inside[0] += 1
        try:
            return real_all(paths, threads)
        finally:
            inside[0] -= 1
    NV._size_time, NV.stat_all = counted, stat_all

    def restore():
        NV._size_time, NV.stat_all = real, real_all
    return seen, restore


def test_stat_pool(ident, B, P):
    """stat_all, and frame_ids and link_masters under any pool size, against their code before the pool (ref_*): the
    same output; every distinct file stat'd once; the same files stat'd"""
    a, b, gone = f'{T}/sp/a', f'{T}/sp/b', f'{T}/sp/none'
    put(a, 'aa')
    put(b, 'bbb')
    bad = []
    for n in (0, 9, -1, True, 2.0, '8', None):
        try:
            NV.stat_all([a], n)
            bad.append(n)
        except ValueError:
            pass
    check('stat_all: threads other than an integer from 1 to STAT_THREADS_MAX (8) raise ValueError', not bad
          and NV.STAT_THREADS_MAX == 8, bad)
    seen, restore = counting_stats()
    try:
        r1, r8 = NV.stat_all([a, b, a, gone, b], 1), NV.stat_all([a, b, a, gone, b], 8)
    finally:
        restore()
    sa = os.stat(a)
    check('stat_all: each distinct path once, in order; (size, modification time in ns), None without a file; the '
          'same under 1 and 8 threads', r1 == r8 and list(r8) == [a, b, gone] and r8[a] == (sa.st_size, sa.st_mtime_ns)
          and r8[gone] is None and sorted(seen) == sorted([a, b, gone] * 2), (r8, seen))
    # only a missing file (OSError) is None: another exception of a stat propagates, under 1 and 8 threads - one a
    # stat raises in a pool thread (RuntimeError) and a path with a NUL byte (os.stat's own ValueError) - and no pool
    # thread outlives the call (returned or raised)
    many = [f'{T}/sp/m{i}' for i in range(12)]
    for x in many:
        put(x, x)
    real_st = NV._size_time

    def pool_threads():
        return {t for t in threading.enumerate() if t.name.startswith('ThreadPoolExecutor')}

    def boom(path):
        if path == many[5]:
            raise RuntimeError('boom')
        return real_st(path)
    before, got = pool_threads(), {}
    for n in (1, 8):
        NV._size_time = boom
        try:
            NV.stat_all(many, n)
            got[n, 'RuntimeError'] = 'returned'
        except RuntimeError as e:
            got[n, 'RuntimeError'] = f'raised {e}'
        finally:
            NV._size_time = real_st
        got[n, 'RuntimeError', 'threads'] = len(pool_threads() - before)
        try:
            NV.stat_all(many + [f'{T}/sp/a\0b'], n)
            got[n, 'NUL'] = 'returned'
        except ValueError as e:
            got[n, 'NUL'] = f'raised {"null" in str(e)}'
        got[n, 'NUL', 'threads'] = len(pool_threads() - before)
        NV.stat_all(many, n)
        got[n, 'returned', 'threads'] = len(pool_threads() - before)
    check('stat_all: a RuntimeError of a stat and the ValueError of a path with a NUL byte propagate, under 1 and 8 '
          'threads; no pool thread is left after a call that returned or raised', all(
              got[n, 'RuntimeError'] == 'raised boom' and got[n, 'NUL'] == 'raised True'
              and got[n, 'RuntimeError', 'threads'] == got[n, 'NUL', 'threads'] == got[n, 'returned', 'threads'] == 0
              for n in (1, 8)), got)
    # a variant of the night run with a window stack newer than its Master (masters_made_from None), restored after
    V = variant('sp', P)
    st0 = stack(N1, 0)
    m0 = os.stat(st0)
    om = os.stat(f'{V}/loo_masters/17h_{N1}/41MHz/V/loo_master_w0.fits').st_mtime_ns
    os.utime(st0, ns=(m0.st_atime_ns, om + 10 ** 9))
    try:
        for run in (B, P, V):
            keys = set()
            keys |= NV.frames_of(NV.read_selection(os.path.join(run, NV.SELECTION.format(K=K)))[2])
            keys.add(('17h', N3, 3, '41MHz'))                             # a frame no file names
            del REF_SEEN[:]
            ref = ref_frame_ids(run, SR, SUB, keys)
            ref_seen = set(REF_SEEN)
            # the inputs a frame whose masters_in is None (an input newer than a Master) may add: the code before the
            # pool returned at that Master without the other Stokes' inputs; the pool stats every input first
            spare = {p for fk, v in ref.items() if v['masters_in'] is None for S in ('I', 'V')
                     for p in NV.master_inputs(SUB, *fk.split('|')[:3], fk.split('|')[3], S)}
            outs, once = {}, {}
            for n in (1, 2, 8):
                seen, restore = counting_stats()
                try:
                    outs[n] = NV.frame_ids(run, SR, SUB, keys, n)
                finally:
                    restore()
                once[n] = (max(collections.Counter(seen).values()) == 1,
                           set(seen) >= ref_seen and set(seen) - ref_seen <= spare, not seen.outside,
                           sorted(set(seen) ^ ref_seen)[:3], seen.outside[:3])
            name = os.path.basename(run)
            check(f'frame_ids ({name}): byte-identical (json, sort_keys) to the code before the pool under 1, 2 and 8 '
                  f'threads',
                  all(json.dumps(o, sort_keys=True) == json.dumps(ref, sort_keys=True) for o in outs.values())
                  and len(ref) == len(keys), {n: o == ref for n, o in outs.items()})
            check(f'frame_ids ({name}): every file stat\'d once, all by the pool (stat_all): the files the code before '
                  f'the pool stat\'d, and the other Stokes\' inputs of a frame whose masters_in is None',
                  all(x[:3] == (True, True, True) for x in once.values()), once)
            if run == V:
                fk = NV.frame_key('17h', N1, 0, '41MHz')
                check('frame_ids: a window stack newer than the run\'s Master gives masters_in None (as before)',
                      outs[8][fk]['masters_in'] is None and ref[fk]['masters_in'] is None, outs[8][fk])
            del REF_SEEN[:]
    finally:
        os.utime(st0, ns=(m0.st_atime_ns, m0.st_mtime_ns))
    # link_masters: the earlier run B into fresh runs, before the pool and under 1 and 8 threads
    res = {}
    for n in ('ref', 1, 8):
        R = f'{T}/sp/lm_{n}'
        os.makedirs(R)
        seen, restore = counting_stats()
        try:
            got = (ref_link_masters(B, R, ident, SUB, 'link') if n == 'ref' else
                   NV.link_masters(B, R, ident, SUB, 'link', n))
        finally:
            restore()
        got['pairs'] = [(x, os.path.relpath(y, R)) for x, y in got['pairs']]
        res[n] = (got, sorted(os.path.relpath(x, R) for x in glob.glob(f'{R}/loo_masters/*/*/*/*')),
                  max(collections.Counter(seen).values(), default=1), seen.outside[:3])
    check('link_masters: the same carry (counts, pairs, files linked) as the code before the pool under 1 and 8 '
          'threads; each input stat\'d once, by the pool',
          res['ref'][:2] == res[1][:2] == res[8][:2] and res['ref'][0]['carried'] > 0
          and res[1][2:] == res[8][2:] == (1, []), res)
    # the pool the callers ask for is the one used: run_frames (the build) and link_masters (prep) pass their threads
    pools, real_tpe = [], NV.ThreadPoolExecutor

    class Recorded(real_tpe):
        def __init__(self, max_workers=None, *a, **k):
            pools.append(max_workers)
            super().__init__(max_workers, *a, **k)
    NV.ThreadPoolExecutor = Recorded
    try:
        got = {}
        for n in (8, 1):
            del pools[:]
            NV.run_frames(B, [K], SR, SUB, n)
            got[('run_frames', n)] = list(pools)
            del pools[:]
            os.makedirs(f'{T}/sp/lm_pool{n}')
            NV.link_masters(B, f'{T}/sp/lm_pool{n}', ident, SUB, 'link', n)
            got[('link_masters', n)] = list(pools)
    finally:
        NV.ThreadPoolExecutor = real_tpe
    check('run_frames and link_masters: 8 threads stat by one pool of 8 each, 1 thread by none',
          got == {('run_frames', 8): [8], ('link_masters', 8): [8], ('run_frames', 1): [], ('link_masters', 1): []},
          got)
    try:
        NV.link_masters(B, f'{T}/sp/lm_bad', ident, SUB, 'link', 9)
        ok = False
    except ValueError:
        ok = not os.path.exists(f'{T}/sp/lm_bad')
    check('link_masters: 9 threads raise ValueError before anything is linked', ok)


def test_stage_catalog():
    AN, VR, ST = f'{T}/an', f'{T}/an_night/views/17h', f'{T}/out/_night/17h/catalog'
    for n in ('rejected.csv', 'detection_ts.csv', 'selected_V_sb.csv', 'selected_I_sb.csv', 'master_catalog.csv', 'catalogs.log'):
        put(f'{AN}/{n}', f'all nights {n}')
    put(f'{AN}/pertie/pertie_detections.csv', 'all nights')
    put(f'{AN}/pertie/conform_inputs/SHA256SUMS', 'sums')
    put(f'{VR}/hour_view.json', json.dumps(dict(complete=True, all_nights=AN)))
    for n in ('master_catalog.csv', 'v_deep_images.csv', 'selected_V_sb.csv', 'catalogs_noveto_loc.log'):
        put(f'{VR}/{n}', f'view {n}')
    put(f'{VR}/pertie/pertie_detections.csv', 'view')
    CONF = ('pertie/conform_inputs/pertie_detections.csv', 'pertie/conform_inputs/pertie_frames.csv',
            'pertie/conform_inputs/SHA256SUMS', 'catalogs.log')            # config pages_sublst.NIGHT_CONFORM_FILES
    for n in CONF[:3]:
        put(f'{VR}/{n}', f'view read {os.path.basename(n)}')
    put(f'{VR}/catalogs.log', 'x CATALOGS B conform\nconform: window-tie table read: view-sha\n')
    put(f'{VR}/tie_members.csv', 'view tie')
    put(f'{AN}/pertie/conform_inputs/pertie_frames.csv', 'all nights frames')
    put(f'{VR}/source_catalogs_noveto_V_sb/x.csv', 'view')
    put(f'{VR}/localizations_noveto/localizations.csv', 'view')
    put(f'{VR}/_loc/side.csv', 'side')
    put(f'{ST}/stale.csv', 'from an earlier pass')
    files = ('rejected.csv', 'rejected_index.npz', 'detection_ts.csv')
    st = NV.stage_catalog(ST, VR, files, CONF)
    rd = lambda n: open(f'{ST}/{n}').read()                                    # noqa: E731
    check('staged catalog: the view root\'s tables, catalogs and window-tie table',
          rd('master_catalog.csv') == 'view master_catalog.csv' and rd('selected_V_sb.csv') == 'view selected_V_sb.csv'
          and rd('pertie/pertie_detections.csv') == 'view' and rd('source_catalogs_noveto_V_sb/x.csv') == 'view'
          and rd('localizations_noveto/localizations.csv') == 'view')
    check('staged catalog: from the all-nights directory, the records a night does not write and the keys it did not view',
          rd('rejected.csv') == 'all nights rejected.csv' and rd('selected_I_sb.csv') == 'all nights selected_I_sb.csv')
    check('staged catalog: the conformance read and its checksum log are the VIEW root\'s own, never the all-nights read '
          '(DECISION-20261114-PR50-VIEW-ROOT-RECORDS-ITS-OWN-CONFORMANCE-READ); the tie table is the view\'s '
          '(DECISION-20261114-PR50-VIEW-CARRIES-ITS-REFERENCE-TIE-TABLE)',
          rd('pertie/conform_inputs/SHA256SUMS') == 'view read SHA256SUMS'
          and rd('pertie/conform_inputs/pertie_frames.csv') == 'view read pertie_frames.csv'
          and 'view-sha' in rd('catalogs.log') and rd('tie_members.csv') == 'view tie'
          and os.path.realpath(f'{ST}/pertie/conform_inputs/SHA256SUMS') == os.path.realpath(f'{VR}/pertie/conform_inputs/SHA256SUMS'))
    check('staged catalog: the record, side directories and logs of the view stage are left out; an earlier staging is removed',
          not any(os.path.lexists(f'{ST}/{n}') for n in ('hour_view.json', '_loc', 'catalogs_noveto_loc.log', 'stale.csv')))
    check('staged catalog: what it returns', st['all_nights'] == AN and st['absent'] == ['rejected_index.npz']
          and not any(n.startswith('pertie/conform_inputs') for n in st['carried']) and 'catalogs.log' in st['view']
          and 'selected_I_sb.csv' in st['carried'] and 'pertie/pertie_detections.csv' in st['view'], str(st))

    def refuses(name, expect, prepare, restore):
        prepare()
        try:
            NV.stage_catalog(ST, VR, files, CONF)
            ok = False
        except NV.NightRefusal as e:
            ok = expect in str(e) and str(e).endswith('REFUSING')
        restore()
        check(f'staged catalog REFUSES: {name}', ok)
    rec = f'{VR}/hour_view.json'
    refuses('a view root that is not complete', 'not complete', lambda: put(rec, json.dumps(dict(complete=False, all_nights=AN))),
            lambda: put(rec, json.dumps(dict(complete=True, all_nights=AN))))
    refuses('an all-nights directory that is gone', 'is gone', lambda: put(rec, json.dumps(dict(complete=True, all_nights=AN + '_x'))),
            lambda: put(rec, json.dumps(dict(complete=True, all_nights=AN))))
    refuses('no window-tie table', 'window-tie table', lambda: os.rename(f'{VR}/pertie', f'{VR}/pertie_x'),
            lambda: os.rename(f'{VR}/pertie_x', f'{VR}/pertie'))
    refuses('not a view root', f'holds no {NV.VIEW_ROOT_RECORD}', lambda: os.rename(rec, rec + '_x'), lambda: os.rename(rec + '_x', rec))
    sums = f'{VR}/pertie/conform_inputs/SHA256SUMS'
    refuses('a view root without its own conformance read (the all-nights read is there)', 'no conformance read',
            lambda: os.rename(sums, sums + '_x'), lambda: os.rename(sums + '_x', sums))
    refuses('a view root whose log has no conform checksum line', 'checksum line',
            lambda: put(f'{VR}/catalogs.log', 'x CATALOGS B conform\n'),
            lambda: put(f'{VR}/catalogs.log', 'x CATALOGS B conform\nconform: window-tie table read: view-sha\n'))
    os.remove(f'{VR}/tie_members.csv')
    st = NV.stage_catalog(ST, VR, files, CONF)
    check('staged catalog: a view without a tie table is staged (an annotation, never refused) and never takes another one',
          not os.path.lexists(f'{ST}/tie_members.csv'))


STUB_PREP = '''import os, sys
LST = os.environ.get('SUBLST_LST', ''); ARM, OUT = sys.argv[1], sys.argv[2]
SL = '/nowhere'; CAT = f'{SL}/compare_{LST}/new_{ARM}/catalog'; OLD = f'{SL}/compare_{LST}/old'
print('STUB', __name__, os.path.basename(__file__), sys.argv[1:], CAT, OLD, sys.path[0] == os.path.dirname(os.path.abspath(__file__)))
'''

STUB_TIE = '''_RT = f'{SL}/compare_{LST}/new_{ARM}/tie/tie_members.csv'
print('TIE', _RT)
'''


def test_wrap():
    from exopipe.phase3.lib.pages import common
    S = common.CFG().pages_sublst
    wrap = os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'pages', 'wraps', 'prep_catalog.py')
    script = f'{T}/code/exopipe_ops/sublst_pages_prep.py'
    put(script, STUB_PREP)
    pin = PC.normalized_sha1(script, STUB_PREP)
    cat = f'{T}/an'

    def go(script=script, pins=pin, catalog=cat, tie=f'{T}/an/tie_members.csv'):
        env = dict(os.environ, EXOPIPE3_PAGES_CATALOG=catalog, EXOPIPE3_PAGES_PREP_SHA1=pins, SUBLST_LST='17h',
                   EXOPIPE3_PAGES_TIE=tie)
        r = subprocess.run([sys.executable, wrap, script, 'B', f'{T}/outrun'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        return r.returncode, r.stdout
    rc, out = go()
    check('prep runner: the script runs as __main__ in place with the catalog directory replaced and every other line as written',
          rc == 0 and f"STUB __main__ sublst_pages_prep.py ['B', '{T}/outrun'] {cat} /nowhere/compare_17h/old True" in out
          and 'PAGES-PREP done' in out, out)
    rc, out = go(pins='0' * 40)
    check('prep runner REFUSES a script that is not pinned (exit 2)', rc == 2 and 'PAGES-PREP REFUSING' in out and 'STUB' not in out, out)
    rc, out = go(pins='')
    check('prep runner REFUSES without pins', rc == 2 and 'is empty' in out, out)
    rc, out = go(catalog=f'{T}/nowhere')
    check('prep runner REFUSES a catalog directory that does not exist', rc == 2 and 'is not a directory' in out, out)
    rc, out = go(tie='')
    check('prep runner REFUSES when the tie table of the catalog is not named', rc == 2 and 'EXOPIPE3_PAGES_TIE' in out, out)
    tied = f'{T}/code4/exopipe_ops/sublst_pages_prep.py'
    put(tied, STUB_PREP + STUB_TIE)
    rc, out = go(script=tied, pins=PC.normalized_sha1(tied, open(tied).read()))
    check('prep runner: the tie table path is the one named (EXOPIPE3_PAGES_TIE), never production\'s current one',
          rc == 0 and f'TIE {T}/an/tie_members.csv' in out and '/nowhere/' not in out.split('TIE ')[-1].split('\n')[0], out)
    put(tied, STUB_PREP + STUB_TIE + STUB_TIE)
    rc, out = go(script=tied, pins=PC.normalized_sha1(tied, open(tied).read()))
    check('prep runner REFUSES a script that holds the tie-table path twice', rc == 2 and 'tie-table path 2 times' in out, out)
    twice = f'{T}/code2/exopipe_ops/sublst_pages_prep.py'
    put(twice, STUB_PREP + STUB_PREP.split('\n')[2] + '\n')
    rc, out = go(script=twice, pins=PC.normalized_sha1(twice, open(twice).read()))
    check('prep runner REFUSES a script that holds the assignment twice', rc == 2 and '2 times' in out, out)
    tree = f'{T}/code3'
    put(f'{tree}/exopipe_ops/sublst_pages_prep.py', STUB_PREP.replace("'/nowhere'", "'/lustre/gh/main/clv15'").replace('/lustre/gh/main/', tree + '/'))
    live = hashlib.sha1(STUB_PREP.replace("'/nowhere'", "'/lustre/gh/main/clv15'").encode()).hexdigest()
    check('prep runner: a frozen tree\'s copy has the live script\'s path-normalized sha1',
          PC.normalized_sha1(f'{tree}/exopipe_ops/sublst_pages_prep.py', open(f'{tree}/exopipe_ops/sublst_pages_prep.py').read()) == live)
    try:
        _src, sha1, norm = PC.patched(f'{OPS}/sublst_pages_prep.py', S.PREP_SHA1)
        ok = (norm in S.PREP_SHA1 and _src.count(PC.NEW) == 1 and PC.OLD not in _src
              and _src.count(PC.NEW_TIE) == 1 and PC.OLD_TIE not in _src)
    except PC.Refused as e:
        ok, sha1 = False, str(e)
    check('production sublst_pages_prep.py is one of pages_sublst.PREP_SHA1; its catalog assignment and tie-table path are '
          'each replaced once', ok, str(sha1))
    trees = sorted(glob.glob('/lustre/gh/main/phase3/sublst/code_frozen/[0-2][0-9]h_*/exopipe_ops/sublst_pages_prep.py'),
                   key=lambda p: p.split('/')[-3].split('_', 1)[1])          # the hours' trees, by their freeze time
    bad = []
    for p in trees[-3:]:
        try:
            PC.patched(p, S.PREP_SHA1)
        except PC.Refused as e:
            bad.append(str(e)[:200])
    check(f'the newest frozen code trees\' copies are accepted ({len(trees[-3:])} read)', not bad, str(bad))
    check('config: the night keys', S.NIGHT_INDEX == 'hour_views.json' and '{lst}' in S.NIGHT_STAGING
          and set(S.REQUIRED_FILES) - {'pertie/pertie_detections.csv'} <= set(S.NIGHT_ALL_NIGHTS_FILES)
          and 'PREP_SHA1' in S.PROTECTED_KEYS and 'catalogs.log' not in S.NIGHT_ALL_NIGHTS_FILES
          and 'catalogs.log' in S.NIGHT_CONFORM_FILES and S.NIGHT_TIE == 'tie_members.csv'
          and all(f.startswith('pertie/conform_inputs/') for f in S.NIGHT_CONFORM_FILES if f != 'catalogs.log'))


STUB_GUARD = '''import os, sys
class FrozenCodeGuard(object):
    def find_spec(self, name, path=None, target=None):
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, 'find_spec'):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                return spec
        return None
sys.meta_path.insert(0, FrozenCodeGuard())
try:                                   # the chain of exopipe_ops/sublst_frozen_guard/sitecustomize.py, as written there
    import importlib.machinery as _m
    _here = os.path.dirname(os.path.abspath(__file__))
    _spec = _m.PathFinder.find_spec('sitecustomize', [p for p in sys.path if p and os.path.abspath(p) != _here])
    if _spec is not None and _spec.origin and os.path.abspath(_spec.origin) != os.path.abspath(__file__):
        _code = compile(open(_spec.origin).read(), _spec.origin, 'exec')
        exec(_code, {'__name__': 'sitecustomize', '__file__': _spec.origin})
except SystemExit:
    raise
except Exception:
    pass
'''


def test_review50():
    """review of PR 50: a view root naming no all-nights directory refuses; a Master older than its inputs is vouched for by
    no record; a night run's frozen build comes from the pass index; the wrap's path normalization is builder_grouping's;
    the place stage does not publish the reduced selections"""
    VR = f'{T}/r50/views/17h'
    put(f'{VR}/hour_view.json', json.dumps(dict(complete=True)))
    put(f'{VR}/pertie/pertie_detections.csv', 'view')
    try:
        NV.stage_catalog(f'{T}/r50/st', VR, ())
        ok, msg = False, ''
    except NV.NightRefusal as e:
        ok, msg = 'names no all-nights' in str(e) and str(e).endswith('REFUSING'), str(e)
    check('stage_catalog: a view record without all_nights REFUSES (a NightRefusal, not a KeyError)', ok, msg)
    R, SB = f'{T}/r50/run', f'{T}/r50/sub'
    a = f'{SB}/17h/17h_2026-10-01/sb3/I/sublst_17h_2026-10-01_sb3_I_w2.fits'
    put(a, 'stack')
    put(a[:-5] + '_resid_loo.fits', 'resid')
    m = f'{R}/loo_masters/17h_2026-10-01/sb3/I/loo_master_w2.fits'
    put(m, 'master')
    t0 = os.stat(a).st_mtime_ns
    os.utime(m, ns=(t0 + 10 ** 9, t0 + 10 ** 9))
    fresh, want = NV.masters_made_from(R, SB, '17h', '2026-10-01', 2, 'sb3'), NV.masters_in(SB, '17h', '2026-10-01', 2, 'sb3')
    os.utime(a, ns=(t0 + 2 * 10 ** 9, t0 + 2 * 10 ** 9))                   # the stack rebuilt after its Master was written
    stale = NV.masters_made_from(R, SB, '17h', '2026-10-01', 2, 'sb3')
    check('masters_made_from: the inputs\' digest for a Master newer than its inputs; None once an input is newer',
          fresh == want and fresh is not None and stale is None, (fresh, want, stale))
    from exopipe.phase3.lib.pages import tier_sublst as TS
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    tag = TS.common.CFG().pages_sublst.SERVED_CATALOG_TAG
    P = f'{T}/r50/P'
    put(f'{P}/source_catalogs_V_sb/catalog_view.json', json.dumps(dict(frozen_record_sha1='from-the-carried-root')))
    c = type('C', (), {})()
    c.night_dir, c.views = f'{T}/r50', {'17h': dict(kind='view', root=VR, keys={f'{tag}_V_sb': dict(record_sha1='from-the-index')})}
    c2 = type('C', (), {})()
    c2.night_dir, c2.views = None, {}
    check('a night run\'s frozen build: the pass index entry\'s record_sha1, never the carried root\'s catalog_view.json '
          '(DECISION-20261114-PR47-CARRIED-ROOT-READERS-TAKE-TABLE-FROM-INDEX); an all-nights run reads its copy',
          TS.frozen_of(c, '17h', P, 'V_sb') == 'from-the-index' and TS.frozen_of(c, '17h', P, 'I_sb') == ''
          and TS.frozen_of(c2, '17h', P, 'V_sb') == 'from-the-carried-root')
    fz = f'{T}/r50/frozen_tree/exopipe_ops/sublst_pages_prep.py'
    src = "X = '/lustre/gh/main/exopipe_ops/a'; Y = '" + f'{T}/r50/frozen_tree' + "/exopipe_ops/b'\n"
    check('the wrap\'s path normalization is builder_grouping\'s (a frozen tree\'s root and the live root)',
          PC.normalized_sha1(fz, src) == BG.normalized_sha1(fz, src) and PC.LIVE_ROOT == BG.LIVE_ROOT)
    # the place stage puts the page run into a new version of the placed run (tier_sublst.place_version: rsync --exclude of
    # night.REDUCED_DIR, and its content test leaves that directory out on both sides): run it on a scratch page run holding a
    # reduced selection and a scratch placed run (the page run's own content tests stood in)
    PP, UU = f'{T}/r50/place/pages_out/Run_SLST17B', f'{T}/r50/place/transients/Run_SLST17B'
    put(f'{PP}/candidates/V/x.txt', 'the page run')
    put(f'{PP}/{NV.REDUCED_DIR}/sel.csv', 'the reduced selection')
    put(f'{UU}/old.txt', 'the legacy placement')
    pu = type('U', (), {})()
    pu.meta, pu.notes, pu.outputs = {}, [], []
    pu.note = pu.notes.append
    pu.add_output = lambda path, cls, **kw: pu.outputs.append((path, cls))
    real_check, err, sw = TS.page_run_check, '', None
    TS.page_run_check = lambda r, cat_dir: (True, f'stand-in page-run test on {r}')
    try:
        sw = TS.place_version(pu, PP, UU, 'test_pages_night: the place stage', f'{T}/r50/place/catalog')
    except Exception as e:                       # noqa: BLE001 - the check below reports it
        err = f'{type(e).__name__}: {e}'
    finally:
        TS.page_run_check = real_check
    check('place: the reduced selections (source_catalogs/_night/) are left out of the placed version (place_version: the '
          'rsync excludes them, the content test leaves them out on both sides); the rest of the page run is placed',
          not err and NV.REDUCED_DIR == os.path.join('source_catalogs', '_night') and os.path.islink(UU)
          and open(f'{UU}/candidates/V/x.txt').read() == 'the page run' and not os.path.exists(f'{UU}/{NV.REDUCED_DIR}')
          and os.path.isfile(f'{PP}/{NV.REDUCED_DIR}/sel.csv') and [c for _p, c in pu.outputs] == ['run_version'],
          err or (pu.meta.get('rsync'), pu.outputs))
    test_remove_staging(TS, PP, UU, sw)


def test_remove_staging(TS, PP, UU, sw):
    """_remove_staging with pages_sublst.NIGHT_OUT (Fix A: the stage root of the pages of a night) set to each test
    context's out root for its call, restored after"""
    S = TS.common.CFG().pages_sublst
    saved = S.NIGHT_OUT

    def staged(fn):
        def call(c, *a, **k):
            S.NIGHT_OUT = c.out
            return fn(c, *a, **k)
        return call
    try:
        _remove_staging(TS, PP, UU, sw, staged(TS.guard_staging), staged(TS.remove_staging))
    finally:
        S.NIGHT_OUT = saved


def _remove_staging(TS, PP, UU, sw, guard_staging, remove_staging):
    """the staging of a night's hour after its place (tier_sublst.remove_staging, PR-5): kept outside the pages of a
    night and after a place that did not pass (a failed or absent seal check, a record not sealed for the version, a
    pointer naming another version, a failed content test of the unit); a path that is not that directory directly under
    the out root (another root, a link, a link on the way) is REFUSED before the place by guard_staging and KEPT by
    remove_staging, nothing removed either way (PR #264 review: no refusal after the switch); a removal that fails
    (OSError) keeps what is left, with its reason and what was removed, never raising; after a place that passed, the
    page run and the staged catalog view are removed, their files and bytes in the unit's meta, the placed version and
    the files the staged links name untouched"""
    from types import SimpleNamespace as NS
    from exopipe.phase3.core.record import Refusal
    OUT, src = os.path.dirname(PP), f'{T}/r50/place/catalog_src.csv'
    ST = f'{OUT}/_night/17h/catalog'
    put(src, 'the all-nights table')
    os.makedirs(ST)
    os.symlink(src, f'{ST}/master_catalog.csv')                    # night.stage_catalog stages links
    fails = []
    pu = NS(meta={}, notes=[], failed_tests=lambda: fails)
    pu.note = pu.notes.append
    night, other = NS(night_dir=f'{T}/r50', out=OUT), NS(night_dir=None, out=OUT)
    rec = sw['record'] if sw else {}
    there = lambda: os.path.isdir(PP) and os.path.isdir(ST)       # noqa: E731
    kept = []
    for why, c, sw_, bad in (
            ('not the pages of a night', other, sw, []),
            ('a failed seal check', night, dict(sw or {}, record=dict(rec, checks=[dict(name='equals_page_run',
                                                                                       passed=False)])), []),
            ('no seal check', night, dict(sw or {}, record=dict(rec, checks=[])), []),
            ('not sealed', night, dict(sw or {}, record=dict(rec, state='adopted')), []),
            ('a pointer naming another version', night,
             dict(sw or {}, current=NS(vid=sw['current'].vid if sw else '', run=f'{T}/r50/place/elsewhere')), []),
            ('a failed content test of the unit', night, sw, [dict(name='sublst_page_run.x', passed=False)])):
        fails[:] = bad
        pu.meta.clear()
        try:
            r = remove_staging(c, pu, '17h', PP, UU, sw_)
        except Exception as e:                                     # noqa: BLE001 - the check below reports it
            r = e
        st = pu.meta.get('staging') or {}
        kept.append((why, r is None and there() and st.get('kept') == PP, st))
    fails[:] = []
    check('remove_staging: kept outside the pages of a night and after a place that did not pass (failed / absent seal '
          'check, not sealed, pointer elsewhere, a failed test of the unit); the reason in the unit\'s meta',
          sw is not None and all(ok for _w, ok, _m in kept), [(w, m) for w, ok, m in kept if not ok] or 'no sw')
    # REFUSED before the place (guard_staging), KEPT after it (remove_staging): another root, a link, a link on the way
    O2, O3, E3 = f'{T}/r50/place/out2', f'{T}/r50/place/out3', f'{T}/r50/place/elsewhere3'
    os.makedirs(O2)
    os.symlink(PP, f'{O2}/Run_SLST17B')
    put(f'{O3}/Run_SLST17B/x.txt', 'a page run')
    put(f'{E3}/17h/catalog/y.txt', 'a staged view elsewhere')
    os.symlink(E3, f'{O3}/_night')
    refused = []
    for why, c, P in (('another root', NS(night_dir=f'{T}/r50', out=f'{T}/r50/place/other'), PP),
                      ('the page run a link', NS(night_dir=f'{T}/r50', out=O2), f'{O2}/Run_SLST17B'),
                      ('a link on the way to the staged view', NS(night_dir=f'{T}/r50', out=O3), f'{O3}/Run_SLST17B')):
        try:
            guard_staging(c, '17h', P)
            refused.append((why, False, 'no refusal before the place'))
        except Refusal as e:
            ok = str(e).startswith('P17 place, 17h: the staging this place removes once it passed is not the hour\'s '
                                   'own:') and 'nothing placed' in str(e)
            refused.append((why, ok, str(e)[:200]))
        except Exception as e:                                     # noqa: BLE001
            refused.append((why, False, repr(e)))
        pu.meta.clear()
        try:
            r = remove_staging(c, pu, '17h', P, UU, sw)
            st = pu.meta.get('staging') or {}
            refused.append((why + ' (after the place)', r is None and st.get('kept') == P
                            and 'directly under the stage root' in st.get('why', ''), st))
        except Exception as e:                                     # noqa: BLE001
            refused.append((why + ' (after the place)', False, repr(e)))
    guard_staging(NS(night_dir=None, out=O2), '17h', f'{O2}/Run_SLST17B')     # outside a night: nothing checked
    guard_staging(night, '17h', PP)                                           # the hour's own: passes
    check('guard_staging REFUSES before the place, remove_staging KEEPS after it, a path not directly under the stage '
          'root (another root, a link, a link on the way), nothing removed',
          all(ok for _w, ok, _m in refused) and len(refused) == 6 and there() and os.path.islink(f'{O2}/Run_SLST17B')
          and os.path.isfile(f'{O3}/Run_SLST17B/x.txt') and os.path.isfile(f'{E3}/17h/catalog/y.txt'),
          [(w, m) for w, ok, m in refused if not ok])
    # a removal that fails (OSError): kept, the reason and what was removed recorded, no exception (the place stands)
    O4 = f'{T}/r50/place/out4'
    put(f'{O4}/Run_SLST17B/x.txt', 'a page run')
    put(f'{O4}/_night/17h/catalog/y.txt', 'a staged view')
    real, calls = TS.shutil.rmtree, []

    def boom(p, *a, **k):
        calls.append(p)
        if len(calls) > nreal:
            raise PermissionError(13, 'Permission denied', p)
        return real(p, *a, **k)
    failed = []
    try:
        for nreal, left in ((0, [f'{O4}/Run_SLST17B', f'{O4}/_night/17h/catalog']), (1, [f'{O4}/_night/17h/catalog'])):
            pu.meta.clear()
            calls[:] = []
            TS.shutil.rmtree = boom
            try:
                r = remove_staging(NS(night_dir=f'{T}/r50', out=O4), pu, '17h', f'{O4}/Run_SLST17B', UU, sw)
            except Exception as e:                                 # noqa: BLE001
                r = e
            finally:
                TS.shutil.rmtree = real
            st = pu.meta.get('staging') or {}
            failed.append((nreal, isinstance(r, list) and st.get('kept') == left
                           and st.get('why', '').startswith('removal failed: [Errno 13] Permission denied')
                           and [x['path'] for x in st.get('removed', [])] == [f'{O4}/Run_SLST17B'][:nreal]
                           and all(os.path.isdir(x) for x in left) and 'staging removal failed' in pu.notes[-1],
                           (r, st)))
    finally:
        TS.shutil.rmtree = real
    check('remove_staging: a removal that fails (OSError, at the first or the second path) keeps what is left, records '
          'the reason and what was removed, and raises nothing',
          sw is not None and [ok for _n, ok, _m in failed] == [True, True], [(n, m) for n, ok, m in failed if not ok])
    # a place that passed: both removed, recorded; the placed version and the linked files untouched
    pu.meta.clear()
    try:
        r = remove_staging(night, pu, '17h', PP, UU, sw)
    except Exception as e:                                         # noqa: BLE001
        r = e
    st = pu.meta.get('staging') or {}
    got = {x['path']: (x['files'], x['bytes']) for x in st.get('removed', [])}
    check('remove_staging: after a place that passed, the page run and the staged catalog view are removed (their file '
          'counts and bytes in the unit\'s meta), <out>/_night/<LST> with them; the placed version and the files the '
          'staged links name untouched',
          isinstance(r, list) and not os.path.exists(PP) and not os.path.exists(f'{OUT}/_night/17h')
          and got == {PP: (2, len('the page run') + len('the reduced selection')), ST: (0, 0)}
          and st.get('version') == (sw['current'].vid if sw else None)
          and open(f'{UU}/candidates/V/x.txt').read() == 'the page run' and open(src).read() == 'the all-nights table',
          (r, st))


def test_site_hooks():
    """the refactor's start-up hook first on PYTHONPATH and a sitecustomize that chains to the next one (the frozen-code
    guard) second: each is installed once, and imports work"""
    put(f'{T}/guard/sitecustomize.py', STUB_GUARD)
    boot = os.path.join(REPO, 'exopipe', 'phase3', 'core', 'parity_sitecustomize')
    env = {k: v for k, v in os.environ.items() if not k.startswith('EXOPIPE3_')}
    env['PYTHONPATH'] = boot + os.pathsep + f'{T}/guard'
    r = subprocess.run([sys.executable, '-c', 'import sys, csv, colorsys; print([type(f).__name__ for f in sys.meta_path])'],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, cwd=T)
    names = r.stdout.strip().split('\n')[-1]
    check('start-up hooks: the refactor\'s hook and a chaining guard are each installed once; imports work',
          r.returncode == 0 and names.count("'FrozenCodeGuard'") == 1 and names.count("'_PatchImportGuard'") == 1
          and 'RecursionError' not in r.stdout, r.stdout[-400:])
    env['PYTHONPATH'] = f'{T}/guard' + os.pathsep + boot          # review of PR 50: the guard FIRST (sublst_code_root.sh
    r = subprocess.run([sys.executable, '-c', 'import sys, csv, colorsys; print([type(f).__name__ for f in sys.meta_path])'],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, cwd=T)   # prepends it)
    names = r.stdout.strip().split('\n')[-1]
    check('start-up hooks, the guard first: the refactor\'s hook never chains back to it, each hook installed once, imports work',
          r.returncode == 0 and names.count("'FrozenCodeGuard'") == 1 and names.count("'_PatchImportGuard'") == 1
          and 'RecursionError' not in r.stdout, r.stdout[-400:])
    src = open(f'{OPS}/sublst_frozen_guard/sitecustomize.py').read()
    check('production\'s frozen-code guard still chains as the stub does',
          "_spec = _m.PathFinder.find_spec('sitecustomize', [p for p in sys.path if p and os.path.abspath(p) != _here])" in src
          and "exec(_code, {'__name__': 'sitecustomize', '__file__': _spec.origin})" in src)


def main():
    shutil.rmtree(T, ignore_errors=True)
    os.makedirs(T)
    try:
        world()
        test_mirror()
        ident, B, P = test_flow()
        test_reasons(ident, B, P)
        test_files(ident, B, P)
        test_stat_pool(ident, B, P)
        test_stage_catalog()
        test_wrap()
        test_review50()
        test_site_hooks()
    finally:
        if not os.environ.get('EXOPIPE3_TEST_KEEP'):
            shutil.rmtree(T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
