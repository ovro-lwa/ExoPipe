#!/usr/bin/env python3
"""Data-free tests of the per-hour deep steps after the catalog: `exopipe3 forced --tier deep --epochs ITEM` (lib/forced/
tier_deep.night_catflux), `pages --tier deep --deep-parent-dir pass --epochs ITEM` (lib/pages/overlay_deep.py) and `serve --tier
deep --epochs ITEM` (lib/serve/deep.added_night, snapshot_stage).

THE MADE-UP WORLD (World). A deep run of two LST hours with a finished all-nights pass F, versioned, and nights added to it. The
grouping, the frozen and delta builds through the runner (wraps/builder_grouping.py), the catalog view, union, identities,
cross-Stokes link, page planning, the merged tables, the seal, the switch, the removals gate and the labels are the production
code; replaced by small stand-ins are the scripts of exopipe_ops that need data (the catalog builder: tests/frozen_stub_
builder.py; localization, transient list, page builder, TESS, forced photometry), the night pass up to its selection, and the
mapping of positions to the common frame (astrom_frame).

Scratch: a fresh directory under $EXOPIPE3_TEST_SCRATCH, else the system temp directory, removed at exit.
Run: python tests/test_deep_added_nights.py [test names]   (exit 0 = all passed, 1 = a failure)
"""
import argparse
import collections
import contextlib
import csv
import glob
import hashlib
import io
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '')             # no site file (test_pages.py names the machine's own otherwise)

from frozen_stub_builder import FROZEN_BUILDER                         # noqa: E402
from test_catalog_frozen_builder import STUBCAT                        # noqa: E402
from test_catalog_incremental_deep import Patch, size_rule                      # noqa: E402
from test_publish_versions_deep_lst import release_writers             # noqa: E402
from test_pages import STUB_BUILDER, STUB_TESS                                    # noqa: E402

from exopipe.phase3.config import CFG                                  # noqa: E402
from exopipe.phase3.core import record                                 # noqa: E402
from exopipe.phase3.lib.catalog import conform_check as CC             # noqa: E402
from exopipe.phase3.lib.catalog import delta_build as DB               # noqa: E402
from exopipe.phase3.lib.catalog import deep_ported as DP               # noqa: E402
from exopipe.phase3.lib.catalog import grouping_inputs as GI           # noqa: E402
from exopipe.phase3.lib.catalog import grouping_stage as GS            # noqa: E402
from exopipe.phase3.lib.catalog import incremental_deep as ID          # noqa: E402
from exopipe.phase3.lib.catalog import night_view as NV                # noqa: E402
from exopipe.phase3.lib.catalog import stokes_link as SL               # noqa: E402
from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG    # noqa: E402
from exopipe.phase3.lib.forced import tier_deep as FD                  # noqa: E402
from exopipe.phase3.lib.pages import overlay_deep as OD                # noqa: E402
from exopipe.phase3.lib.search import size_rule as SZ                  # noqa: E402
from exopipe.phase3.lib.serve import versions as V                     # noqa: E402

LABEL = 'P3S5'
RUN = f'Run_{LABEL}'
KEYS = CFG.catalog.DEEP_ASSOC_KEYS
D1, D2, X, Y, Z = '2030-01-01', '2030-01-02', '2030-01-05', '2030-01-06', '2030-01-07'
H, H2 = '10h', '04h'
BANDS = ('46MHz', '50MHz', 'Blue')
NO_INPUT = record.EXIT_NO_INPUT
TMP = None


# ---------------------------------------------------------------------------------------------------------------------
# the detections
# ---------------------------------------------------------------------------------------------------------------------

def det(S, lst, night, band, n, ra, dec, snr, stat=20.0, sstack='0.5'):
    return dict(cand_id=f'{S}D_{lst}_{night}_{band}_{n:04d}', stokes=S, lst=lst, band=band, date=night, ra=repr(ra), dec=repr(dec),
                snr=repr(snr), pos_stat_maj_arcsec=repr(stat), pos_sys_arcsec='60.0', sstack=sstack, xsmp='', xsep='', sys='',
                peak_jy=repr(abs(snr) / 10), fp_prediction='', size_beams='', size_flag='', axis_ratio='', conform_note='')


DET_COLS = tuple(det('V', H, D1, '46MHz', 1, 0.0, 0.0, 1.0))
# a source near the edge of a J-name minute: a brighter detection of a later night, 40 arcsec away, renames it
A_RA, A_DEC = 150.0 + 0.247, 40.0
BASE = [det('V', H, D1, '46MHz', 1, A_RA, A_DEC, 9.0, stat=40.0),              # A: seen once; night X sees it again, brighter
        det('V', H, D1, '50MHz', 1, 160.0, 45.0, -9.0),                         # B: seen once
        det('V', H, D2, 'Blue', 1, 170.0, 50.0, 10.0),                          # C
        det('V', H, D1, '46MHz', 2, 155.0, 30.0, 6.2),                          # K: below 7 sigma and seen once: not served
        det('V', H2, D1, '46MHz', 1, 60.0, 35.0, 9.5),                          # H: another hour
        det('V', H2, D2, '46MHz', 1, 60.001, 35.0, 8.5),
        det('I', H, D1, '46MHz', 1, 140.0, 25.0, 12.0),                         # E
        det('I', H, D2, 'Blue', 1, 145.0, 20.0, 11.0),                          # G
        det('I', H, D1, 'Blue', 2, 200.0, 40.0, 7.3, sstack='2.0')]             # R: a single under its local noise floor, not served
NIGHT = {X: [det('V', H, X, '46MHz', 1, A_RA + 0.012, A_DEC, 15.0, stat=10.0),   # A again
             det('V', H, X, '46MHz', 2, 180.0, 55.0, 9.5),                      # N: new
             det('V', H, X, '46MHz', 3, 155.0005, 30.0, 6.3),                   # K again: no earlier verdict changes
             det('I', H, X, '46MHz', 1, 200.0005, 40.0, 9.0),                   # R again, in another band: a repeat, this one served
             det('V', H, X, '50MHz', 1, 205.0, 48.0, 6.4),                      # Q: a single below 7 sigma: this night's own removal
             det('I', H, X, 'Blue', 1, 185.0, 33.0, 10.0)],                     # M: new
         Y: [det('V', H, Y, '46MHz', 1, 180.001, 55.0, 9.0),                    # N again
             det('V', H, Y, '50MHz', 1, 160.0005, 45.0, -8.5),                  # B again
             det('V', H, Y, 'Blue', 1, 190.0, 60.0, 9.9)],                      # P: new
         Z: [det('V', H, Z, '46MHz', 1, A_RA + 0.01, A_DEC, 11.0),              # A again
             det('V', H, Z, '50MHz', 1, 190.001, 60.0, 9.7)]}                   # P again


def key_of(r):
    return r['stokes'] + ('_sb' if 'MHz' in r['band'] else '_wb')


def wcsv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def rows_of(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(x for x in f if not x.startswith('#')))


def tables(d, dets, nights):
    """The tables of a table pass in ``d``: its detections and the frames searched ({night: [LST, ...]})."""
    frames = [dict(stokes=S, lst=L, band=b, scope=b, date=n, date_obs=f'{n}T01:00:00', date_end=f'{n}T02:00:00', bmaj_deg='0.5',
                   ratio='1.1', rms='1.0') for n, lsts in sorted(nights.items()) for L in lsts for b in BANDS for S in 'IV']
    for n in ('master_catalog.csv', 'selected_all.csv', '_copies/master_catalog.csv'):
        wcsv(f'{d}/{n}', DET_COLS, dets)
    # the selection's removals: a table without a row has the column of its writer's reason alone, as production's
    gone = [dict(r, cand_id=r['cand_id'] + 'x', removal_reason='a test') for r in dets[:1]] if set(nights) == {X} else []
    wcsv(f'{d}/selected_all_removed.csv', (DET_COLS if gone else ()) + ('removal_reason',), gone)
    for K in KEYS:
        wcsv(f'{d}/{DB.SELECTED.format(key=K)}', DET_COLS, [r for r in dets if key_of(r) == K])
    wcsv(f'{d}/{DB.IMAGES}', ('lst', 'scope', 'stokes', 'date', 'rms'), frames)
    wcsv(f'{d}/frame_times.csv', ('stokes', 'lst', 'band', 'date', 'date_obs', 'date_end'), frames)
    wcsv(f'{d}/frame_beam_bmaj.csv', ('stokes', 'lst', 'band', 'date', 'bmaj_deg'), frames)
    wcsv(f'{d}/frame_beam_ratio.csv', ('stokes', 'lst', 'band', 'date', 'ratio'), frames)
    wcsv(f'{d}/v_deep_ledger.csv', ('cand_id', 'stokes', 'lst', 'scope', 'date', 'final'),
         [dict(r, scope=r['band'], final='1') for r in dets] + [dict(r, scope=r['band'], final='0') for r in dets])


# ---------------------------------------------------------------------------------------------------------------------
# the stand-ins of exopipe_ops
# ---------------------------------------------------------------------------------------------------------------------

LOCALIZE = r'''
import csv, glob, math, os, sys
root, out = sys.argv[1], os.environ.get('P3_LOC_OUT') or os.path.join(sys.argv[1], 'source_catalogs')
det = {}
for p in sorted(glob.glob(os.path.join(root, os.environ['P3_LOC_CATS'], '*_sources_survivors.csv'))):
    band = os.path.basename(p).split('_sources_')[0]
    mem = list(csv.DictReader(open(os.path.join(os.path.dirname(p), band + '_source_members.csv'), newline='')))
    for r in csv.DictReader(open(p, newline='')):
        for m in mem:
            if m['source_id'] == r['source_id']:
                det.setdefault(r['identity_id'] or r['source_id'], {})[m['cand_id']] = (float(m['det_ra']), float(m['det_dec']))
os.makedirs(out, exist_ok=True)
a = csv.writer(open(out + '/localizations.csv', 'w', newline='')); b = csv.writer(open(out + '/localization_offsets.csv', 'w', newline=''))
a.writerow(['identity_id', 'ra', 'dec', 'err_arcsec', 'n_det']); b.writerow(['cand_id', 'identity_id', 'sep_arcsec', 'sep_beams', 'offset_pct'])
for i in sorted(det):
    ra, dec = (sum(x[k] for x in det[i].values()) / len(det[i]) for k in (0, 1))
    a.writerow([i, '%.6f' % ra, '%.6f' % dec, '20.0', len(det[i])])
    for c, (r, d) in sorted(det[i].items()):
        b.writerow([c, i, '%.2f' % (3600 * math.hypot((r - ra) * math.cos(math.radians(dec)), d - dec)), '0.1', '50'])
'''
TRANSIENT_LIST = r'''
import csv, glob, os, sys
U, out = sys.argv[1:3]
rows = [r for p in sorted(glob.glob(U + '/source_catalogs/*_sources_survivors.csv')) for r in csv.DictReader(open(p, newline=''))]
with open(out, 'w', newline='') as f:
    f.write('# the transient list of the test\n')
    w = csv.writer(f); w.writerow(['stokes', 'band', 'source_id', 'identity_id', 'n_det', 'best_cand_id'])
    for r in rows: w.writerow([r[k] for k in ('stokes', 'band', 'source_id', 'identity_id', 'n_det', 'best_cand_id')])
'''
FORCED = r'''
import csv, glob, os, sys
U, n, no = sys.argv[1], 0, 0
for p in sorted(glob.glob(U + '/source_catalogs_[VI]*/*_sources_survivors.csv')):
    rows = list(csv.DictReader(open(p, newline='')))
    for r in rows:
        S, L = r['best_cand_id'][0], r['best_cand_id'].split('_')[1]
        fr = '%s/%s/%s_%s/%s_%s_redo_resid_%s.fits' % (U, dict(V='vresid', I='iresid')[S], L, r['band'], r['best_date'], S, r['band'])
        ok = os.path.exists(fr)
        n += ok; no += not ok
        flux = open(fr).read().strip() if ok else ''
        r.update(forced_jy=flux, forced_pixel_jy=flux, forced_rms_jy='0.1' if ok else '', forced_frame=os.path.basename(fr) if ok else '',
                 forced_method='fixed-gauss at catalog position, beam 30.0x25.0 arcmin from frame header' if ok else 'no frame / off-frame')
    if rows:
        with open(p, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('forced photometry: %d measured, %d without a frame' % (n, no))
'''
MERGE = r'''
import csv, glob, sys
U = sys.argv[1] + '/source_catalogs'
page = {}
for p in glob.glob(U + '/*_pages_index*.csv'):
    for r in csv.DictReader(open(p, newline='')):
        page[r['source_id']] = r['review_dir']
for p in glob.glob(U + '/*_sources_survivors.csv'):
    rows = list(csv.DictReader(open(p, newline='')))
    for r in rows:
        r['review_dir'] = page.get('_'.join((r['source_id'], r['best_cand_id'].split('_')[1], r['best_date'], r['band'])), '')
    if rows:
        with open(p, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('merged')
'''


def builder_text():
    """The stub catalog builder with the columns the page input reads, and what a survivors row of production carries."""
    s = FROZEN_BUILDER.lstrip()
    for old, new in (("'review_dir', 'e_rep']", "'review_dir', 'e_rep', 'peak_jy_best', 'gal_lat_deg']"),
                     ("            review_dir='', _rpt_pct", "            peak_jy_best=best['peak_jy'], gal_lat_deg='30.0', review_dir='', _rpt_pct")):
        assert s.count(old) == 1, (old, s.count(old))
        s = s.replace(old, new)
    return s


def page_builder():
    """The stub page builder of tests/test_pages.py; its panels also hold, in a text chunk, the row and the frame directory they
    were drawn from, and its first shard draws the astrometry figures (as build_i14_pages_std7.py does)."""
    s = STUB_BUILDER
    for old, new in (("from PIL import Image\n", 'from PIL import Image, PngImagePlugin\n'),
                     ("Image.new('RGBA', (1705, 968), (255, 255, 255, 255)).save(png)", 'panel(png, r, lst, date)'),
                     ("jobs = []\n", PANEL + "jobs = []\n"), ("    for old in glob.glob('%s/rank*_%s_%s_%s.png' % (ddir, lst, date, band)):\n        if old != png",
                                                               FIGURE + "    for old in glob.glob('%s/rank*_%s_%s_%s.png' % (ddir, lst, date, band)):\n        if old != png")):
        assert s.count(old) == 1, (old, s.count(old))
        s = s.replace(old, new)
    return s


def ops_root(root):
    """<root>/exopipe_ops with the stand-ins, and <root>/clv15 (empty)."""
    ops = os.path.join(root, 'exopipe_ops')
    os.makedirs(os.path.join(ops, 'tess'))
    os.makedirs(os.path.join(root, 'clv15'))
    for n, text in {'build_source_catalogs_v3.py': builder_text(), '_stubcat.py': STUBCAT, 'build_localizations.py': LOCALIZE,
                    'p3s2_transient_list.py': TRANSIENT_LIST, 'p3s3_merge_review_dir.py': MERGE, 'p3s3_forced_phot.py': FORCED,
                    'build_i14_pages_std7.py': page_builder(), 'std7_panel.py': '# stub\n', 'p3s3_astrom.py': '# stub\n',
                    'p3s3_stale_panels.py': "print('stale panels: none')\n", 'p3s3_stokes_queue.py': STOKES_QUEUE,
                    'tess/tess_coverage.py': STUB_TESS, 'classify_transients.py': PNG_RE,
                    'search_i_transients.py': "CONFIG = {'SIGMA_THRESHOLD': 7.0}\n"}.items():
        with open(os.path.join(ops, n), 'w') as f:
            f.write(text)
    return ops


STOKES_QUEUE = r'''
import os, sys
U, ST = sys.argv[1:3]
sec = {}
for t in ('wb', 'sb'):
    p, cur = '%s/judgements/queue_p3s3_%s_%s.txt' % (U, ST, t), '# selection: single-block sources'
    for l in open(p).read().split('\n') if os.path.exists(p) else []:
        if l.startswith('#'):
            cur = l
        elif l:
            sec.setdefault(cur, []).append(l)
with open('%s/judgements/queue_p3s3_%s.txt' % (U, ST), 'w') as f:
    f.write('# queue_name: p3s3_%s_deep\n' % ST + ''.join(k + '\n' + ''.join(i + '\n' for i in sorted(v)) for k, v in sorted(sec.items())))
print('queue written')
'''
# the page server's panel names (classify_transients.py)
PNG_RE = r"""import re
PNG_RE = re.compile(r'^rank\d+_(\d{2}h)_(\d{4}-\d{2}-\d{2}(?:_bin\d+)?)_([A-Za-z0-9]+?)'
                    r'(_blind)?\.png$')
"""
PANEL = r'''
LOC = {x['identity_id']: x for x in csv.DictReader(open(RUN + '/source_catalogs/localizations.csv', newline=''))}
def panel(png, r, lst, date):
    info = PngImagePlugin.PngInfo()
    S = r['stokes']
    fr = '%s/%s/%s_%s/%s_%s_redo_resid_%s.fits' % (RUN, 'vresid' if S == 'V' else 'iresid', lst, r['band'], date, S, r['band'])
    assert os.path.exists(fr), 'no frame of %s: %s' % (r['_sid'], fr)
    info.add_text('panel', json.dumps(dict(row={k: v for k, v in r.items() if k != '_rank'}, lst=lst, date=date,
                                           frame=open(fr).read()), sort_keys=True))
    Image.new('RGBA', (1705, 968), (255, 255, 255, 255)).save(png, pnginfo=info)
'''
# the astrometry figure of a source with two or more detections, drawn once in a pass and copied into its page folder
FIGURE = r'''
    ident = (r.get('identity_id') or '').strip() or r['_sid'].split('_')[0]
    if int(LOC.get(ident, dict(n_det=1))['n_det']) > 1:
        fig = '%s/localization_figs/%s.png' % (RUN, ident)
        if not os.path.exists(fig) or os.path.getmtime(fig) < t0:
            os.makedirs(RUN + '/localization_figs', exist_ok=True)
            info = PngImagePlugin.PngInfo()
            info.add_text('figure', json.dumps(LOC[ident], sort_keys=True))
            Image.new('RGB', (900, 700)).save(fig, pnginfo=info)
        open(ddir + '/astrometry.png', 'wb').write(open(fig, 'rb').read())
'''


# ---------------------------------------------------------------------------------------------------------------------
# the world
# ---------------------------------------------------------------------------------------------------------------------

def common_frame(det, tier, pertie=None):
    """grouping_inputs.common_frame without the ionosphere's screens (astrom_frame): the positions as they are."""
    import numpy as np
    z = np.zeros(len(det['ra']))
    return det['ra'].copy(), det['dec'].copy(), z, z, 'test'


def excluded_now(*cells):
    """The patch of paths.DATA_DECISIONS: a list that excludes the cell-nights ``cells`` ((lst, band, night))."""
    p = os.path.join(TMP, 'decisions_%s.csv' % hashlib.sha1(repr(cells).encode()).hexdigest()[:8])
    wcsv(p, ('lst', 'subband', 'date', 'verdict', 'reason'),
         [dict(lst=L, subband=b, date=n, verdict='exclude', reason='a test') for L, b, n in cells]
         + [dict(lst='23h', subband='13MHz', date='2020-01-01', verdict='exclude', reason='a row of another hour')])
    return CFG.paths, 'DATA_DECISIONS', p


@contextlib.contextmanager
def stage_unit(run, stage, product, name=None):
    """A unit of a stage the test plays: done, with one product."""
    with run.unit(name or f'{LABEL}.{stage}', tier='deep', stage=stage.split('.')[0]) as u:
        yield u
        u.add_output(product, 'made_up', test=False)


class World:
    """The run under ``root``. F: the all-nights pass's directory (the work directory of the versioned run)."""

    def __init__(self, root):
        self.root = root
        self.ops = ops_root(os.path.join(root, 'code'))
        self.T = os.path.join(root, 'transients')
        self.U = os.path.join(self.T, RUN)
        self.frames = os.path.join(root, 'collect', 'attempts')
        for n in ('REVIEW_HOST', 'NODE_LOCAL_ROOTS', 'PYTHON', 'LEGACY_CODE_ROOTS'):      # no site file on GitHub's machine
            if not hasattr(CFG.site, n):
                setattr(CFG.site, n, None)
        self.coadd = os.path.join(root, 'coadd_sb')
        os.makedirs(self.coadd)
        self.served = []            # the stages of servers and hub asked for
        self.master = os.path.join(root, 'master.fits')
        with open(self.master, 'wb') as f:
            f.write(b'M' * 2880)
        g = CFG.catalog_grouping
        b = os.path.join(self.ops, 'build_source_catalogs_v3.py')
        sha = BG.normalized_sha1(b, open(b).read())
        from exopipe.phase3.lib.photometry import steps_deep as SD
        self.patches = [(CFG.paths, 'TRANSIENTS_ROOT', self.T), (CFG.site, 'LEGACY_CODE_ROOTS', [self.ops, os.path.join(root, 'code', 'clv15')]),
                        (CFG.site, 'PYTHON', {k: sys.executable for k in ('default', 'flow', 'py36', 'casa', 'tess')}),
                        (CFG.site, 'REVIEW_HOST', os.uname().nodename.split('.')[0]),
                        (CFG.site, 'NODE_LOCAL_ROOTS', {}), (CFG.paths, 'COADD_SB_ROOT', self.coadd),
                        (CFG.fallbacks, 'GITTAG_FALLBACK', 'fallback'), (CFG.pages, 'MIRROR_CHECK', False),
                        (CFG.pages, 'DEEP_PAGE_SHARDS', 2), (CFG.pages_deep, 'TESS_PYTHON', 'default'),
                        (CFG.catalog_incremental, 'SSTACK_SOURCE', os.path.join(self.ops, 'search_i_transients.py')),
                        (g, 'BUILDER_SHA1', tuple(g.BUILDER_SHA1) + (sha,)), (g, 'FROZEN_BUILDER_SHA1', tuple(g.FROZEN_BUILDER_SHA1) + (sha,)),
                        (GI, 'common_frame', common_frame), (CFG.forced_catflux, 'RECHECK_ROWS', 0),      # the frames hold one number
                        # the root is a production root that opens to these keys only: each command below is the chain's own line, or
                        # the all-nights pass's
                        (CFG.paths, 'PRODUCTION_ROOTS', (root,)),
                        (CFG.paths, 'PRODUCTION_WRITES_ALLOWED', {k: (self.T,) for k in (
                            'catalog:deep:epoch', 'forced:deep:epoch', 'pages:deep:epoch', 'serve:deep:epoch', 'pages:deep:rebuild',
                            'serve:deep:switch', 'serve:deep:convert')}),
                        # a record of a tree with uncommitted changes is never resumed: the tests hold in both
                        (record, 'git_commit', lambda path: '0123abcd'),
                        excluded_now(), (SD, 'published_frame_dirs', self.published)]

    def published(self, label, nights, cells=None, **_k):
        """steps_deep.published_frame_dirs: the attempts under self.frames."""
        lsts = set(nights)
        out = {}
        for n in sorted(os.listdir(self.frames)):
            L, band, S = n.split('_')[:3]
            if L in lsts and (cells is None or f'{L}_{band}' in cells):
                out[(f'{L}_{band}', S)] = os.path.join(self.frames, n)
        return out, None

    def attempts(self, nights):
        """The searched frames of every cell, each a text file holding a flux."""
        for night, lsts in nights.items():
            for L in lsts:
                for b in BANDS:
                    for S in 'IV':
                        d = os.path.join(self.frames, f'{L}_{b}_{S}_20300101T000000')
                        os.makedirs(d, exist_ok=True)
                        with open(os.path.join(d, f'{night}_{S}_redo_resid_{b}.fits'), 'w') as f:
                            f.write('%.3f' % (1 + int(hashlib.sha1(f'{L}{b}{S}{night}'.encode()).hexdigest()[:4], 16) / 1e4))

    # ---- the all-nights pass --------------------------------------------------------------------------------------

    def all_nights(self, F, dets=BASE, more=()):
        """The finished all-nights pass in ``F``, its pages too. ``more``: added nights that it holds too (a later pass)."""
        lab, nights = LABEL, dict({D1: [H, H2], D2: [H, H2]}, **{n: [H] for n in more})
        self.attempts(nights)
        os.makedirs(F, exist_ok=True)
        tables(F, dets, nights)
        for S, d in (('V', 'vresid'), ('I', 'iresid')):
            os.makedirs(f'{F}/{d}', exist_ok=True)
            for (cell, s), p in self.published(lab, {H: None, H2: None})[0].items():
                if s == S and not os.path.islink(f'{F}/{d}/{cell}'):
                    os.symlink(p, f'{F}/{d}/{cell}')
        par = f'{F}/_parents'
        os.makedirs(par, exist_ok=True)
        run = record.Run('catalog', ['exopipe3', 'catalog', '--tier', 'deep', '--run', lab], F, CFG)
        cat = f'{F}/_copies/master_catalog.csv'
        k = OD.kit(run, lab, F, f'{F}/catalog.log', par, size_rule=size_rule())
        meta = dict(preflight=dict(parent_dir=par), fitpos=dict(copies={'master_catalog.csv': cat}),
                    multiples=dict(copies={'master_catalog.csv': cat}), merge=dict(size_rule=size_rule()))
        wcsv(f'{F}/{CC.PULSAR_EVIDENCE}', CC.EVIDENCE_COLS, [])
        wcsv(f'{F}/{OD.JUDGED}', CC.JUDGE_AGAIN_COLS, [])
        for s in ID.NIGHT_STAGES:
            with stage_unit(run, s, cat) as u:
                u.meta.update(meta.get(s, {}))
        state = os.path.join(F, CFG.catalog_grouping.STATE_SUBDIR)
        order, reserved = GS.naming_order(['V', 'I'])
        tab = {}
        for S in order:
            with stage_unit(run, f'group.{S}', cat) as u:
                d = GS.load_det('deep', S, cat, f'{F}/frame_beam_bmaj.csv')
                p, _s, _r = GS.run_group(d, 'deep', S, F, state, u.name, dict(master_catalog=cat, frame_beam=f'{F}/frame_beam_bmaj.csv'),
                                         new_state=not more, reserved_names=reserved.get(S))
                u.meta.update(grouping_table=p['detections'], grouping_table_sha1=p['detections_sha1'])
                tab[S] = (p['detections'], p['detections_sha1'])
        for K in KEYS:
            with stage_unit(run, f'associate.{K}', cat) as u:
                szr = SZ.record_of(size_rule(), K[0])
                env = k.env(dict(SZ.catalog_env(szr), STUB_MASTER=self.master, **GS.builder_env(
                    tab[K[0]][0], 'deep', GS.mode(), sha1=tab[K[0]][1], frozen='record', removed_dirs=[F], size_rule=szr)))
                rc, tail, hits = k.call(u, GS.builder_runner(), [k.script('build_source_catalogs_v3.py'), DB.SELECTED.format(key=K),
                                                                 f'source_catalogs_{K}', DB.IMAGES], env, k.log, keep=('GROUPING-BUILDER',))
                assert rc == 0, '\n'.join(tail)
        frun = record.Run('forced', ['exopipe3', 'forced'], F, CFG)
        with stage_unit(frun, 'catflux', cat, name='catflux') as u:
            rc, tail, _h = k.call(u, 'p3s3_forced_phot.py', [F], k.env(), k.log)
            assert rc == 0, tail
        self.publishable(run, k, F, set(tab))
        assert [x.status for x in run.units] == ['done'] * len(run.units), [(x.name, x.status, x.reason) for x in run.units]
        return F

    def publishable(self, run, k, F, stokes):
        """The stages union, identity, localize and list of the all-nights pass (deep_chain), with their own functions."""
        c = CFG.catalog_identity
        with stage_unit(run, 'union', f'{F}/master_catalog.csv'):
            files = {K: sorted(glob.glob(f'{F}/source_catalogs_{K}/*.csv')) for K in c.UNION_TIERS}
            DP.union_tiers(F, files, c.UNION_TIERS, c.UNION_KINDS)
        with stage_unit(run, 'identity', f'{F}/master_catalog.csv'):
            tier, union = DP.identity_reads(F, c.IDENTITY_SKIP_DIRS)
            GS.identity_writeback(tier, union, {S: os.path.join(GS.group_dir(F, S), GS.DETECTIONS) for S in stokes})
            SL.run_link(SL.dets_of_tables(F, 'deep'), F, 'deep')
        links = SL.current_links(F)
        with stage_unit(run, 'localize', f'{F}/master_catalog.csv') as u:
            rc, tail, _h = k.call(u, 'build_localizations.py', [F], k.env(dict(
                {SL.LOC_ENV: links}, P3_LOC_CATS=CFG.catalog_localize.CATS['deep'])), k.log)
            assert rc == 0, tail
        with stage_unit(run, 'list', f'{F}/master_catalog.csv') as u:
            name = CFG.catalog_localize.LIST_NAME
            rc, tail, _h = k.call(u, 'p3s2_transient_list.py', [F, os.path.join(F, name.format(label=LABEL, utc='20300103T0000'))], k.env(), k.log)
            assert rc == 0, tail
            SL.add_link_columns(os.path.join(F, name.format(label=LABEL, utc='20300103T0000')), F, links)
            latest = os.path.join(F, name.format(label=LABEL, utc='latest'))
            if not os.path.islink(latest):
                os.symlink(name.format(label=LABEL, utc='20300103T0000'), latest)

    # ---- the per-hour items ---------------------------------------------------------------------------------------

    def night_pass(self, args, run, st, view):
        """incremental_deep.night_run: the night pass's tables and the records its stages leave."""
        out, lst, night, w = run.out_root, st['lst'], st['night'], self
        d = OD.kit(run, LABEL, out, f'{out}/catalog.log', st['parent_dir'], size_rule=size_rule())
        d.view_root = os.path.join(out, ID.VIEW_DIR)
        os.makedirs(f'{out}/iresid', exist_ok=True)                    # its view: links into the night's own directory, as deep_chain's
        if not os.path.lexists(f'{out}/iresid/{lst}_46MHz'):
            os.symlink(f'{d.view_root}/attempts/iresid/{lst}_46MHz', f'{out}/iresid/{lst}_46MHz')
        d.args, d.chain = argparse.Namespace(), type('C', (), {'reload': lambda self_: None})()
        d.stages = tuple(s for s in ID.NIGHT_STAGES if s not in ID.LOCKED_STAGES)

        def execute():
            if d.stages != ID.LOCKED_STAGES:
                tables(out, [r for r in w.nights[night] if r['lst'] == lst], {night: [lst]})
            cat = os.path.join(out, '_copies', 'master_catalog.csv')
            for s in d.stages:
                with run.unit(f'{LABEL}.{s}', tier='deep', stage=s) as u:
                    u.add_output(cat, 'night_catalog', test=False)
                    if s in ('fitpos', 'multiples'):
                        u.meta['copies'] = {'master_catalog.csv': cat}
                    if s == 'merge':
                        u.meta['size_rule'] = size_rule()
        d.execute = execute
        return d

    @staticmethod
    def night_view(run, u, st, out, cfg):
        p = os.path.join(out, ID.VIEW_DIR, NV.MANIFEST)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as f:
            json.dump(dict(attempts={'made up': dict(stokes='V')}), f)
        u.add_output(p, 'night_view_manifest', test=False)

    nights = NIGHT

    def cli(self, step, *argv, patches=(), out=None):
        """`exopipe3 STEP ARGV` in this process: (exit code, its text, the units of its run [(name, status, reason)])."""
        from exopipe.phase3 import cli
        runs, real, text = [], record.Run.__init__, io.StringIO()

        def init(run, *a, **k):
            real(run, *a, **k)
            runs.append(run)
        from exopipe.phase3.lib.serve import deep, flow
        os.environ['STUB_MASTER'] = self.master

        def index(u, U, publisher=False):
            os.makedirs(f'{U}/page_index', exist_ok=True)
            with open(f'{U}/page_index/manifest.json', 'w') as f:
                json.dump(sorted(os.listdir(f'{U}/candidates/I')), f)
            return f'{U}/page_index/manifest.json'

        def server(name):
            return lambda *a, **k: self.served.append(name)
        # no page index reader, server, hub or probe in the test
        fakes = [(flow, 'build_page_index', index), (flow, '_index_current', lambda U: '' if os.path.isfile(
                     f'{U}/page_index/manifest.json') else 'no index'), (flow, 'test_stage', server('test')),
                 (flow, 'start_stage', server('start')), (flow, 'hub_stage', server('hub')), (flow, 'verify_stage', server('verify')),
                 (flow, 'page_index_describe', lambda U: ''), (ID, 'night_run', self.night_pass), (ID, '_view', self.night_view), (record.Run, '__init__', init)]
        with Patch(*self.patches, *fakes, *patches), contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            try:
                rc = cli.main([step] + [str(a) for a in argv] + ['--cores', 'none'])
            finally:
                release_writers()
        return rc, text.getvalue(), [(u.name, u.status, u.reason) for r in runs for u in r.units]

    def catalog(self, night, *more, **k):
        return self.line('catalog', night, *more, **k)

    def line(self, step, night, *more, **k):
        """The per-hour chain's own line of ``step`` for the deep tier (config runner.CHAINS['epoch'])."""
        (x,) = [ln for ln in CFG.runner.CHAINS['epoch'] if ln.split()[0] == step and '--run {deep_run}' in ln]
        return self.cli(*x.format(deep_run=LABEL, item=night if night == 'newest' else f'{H}_{night}').split(), *more, **k)

    def forced(self, night, *more, **k):
        return self.line('forced', night, *more, **k)

    def pages(self, night, *more, **k):
        return self.line('pages', night, *more, **k)

    def serve(self, night, *more, **k):
        return self.line('serve', night, *more, **k)



# ---------------------------------------------------------------------------------------------------------------------
# the states of the world, each made once
# ---------------------------------------------------------------------------------------------------------------------

WORLD, SAVED = None, None


def ended(got, rc=0, **units):
    """``got`` (World.cli) ended with ``rc``; units {last part of the name: status} hold. Returns its text."""
    code, text, us = got
    have = {u[0].replace(':', '.').replace('-', '_').rsplit('.', 1)[-1]: u for u in us}
    assert code == rc, (code, text[-1500:])
    for k, status in units.items():
        assert have.get(k, (0, 'absent', ''))[1] == status, (k, status, us, text[-1500:])
    return text


def label(run, S, name, says, **more):
    """A reviewer's label on the page row ``name``."""
    p = f'{run}/judgements_{S}/judgements.jsonl'
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'a') as f:
        f.write(json.dumps(dict(action='classify', scope='source', source_id=name, judge_confidence=says, judge_note='',
                                presentation_id='p1', run_id=RUN, ts='2030-01-03T00:00:00Z', **more)) + '\n')


def world(state):
    """The world with its deep run as it stood in ``state``:
      legacy   an earlier pass (without C) and its pages in the served directory, as before the conversion; one label on A
      pass     converted to a versioned run; the all-nights pass and its pages in the work directory W; switched
      X        night X appended, measured, its pages made and served;  XY  then night Y
      made     that pass made and not switched yet
      aX       night X appended;  pX  measured and its pages made, not served
      cX, cXY  the nights appended and measured, no page of them yet"""
    global WORLD, SAVED
    if WORLD is None:
        w, SAVED = World(tempfile.mkdtemp(prefix='w', dir=TMP)), tempfile.mkdtemp(prefix='saved', dir=TMP)
        w.attempts({X: [H], Y: [H], Z: [H]})
        with Patch(*w.patches):
            w.all_nights(w.U, [r for r in BASE if r['band'] != 'Blue' or r['stokes'] != 'V'])
        ended(w.cli('pages', '--tier', 'deep', '--run', LABEL, '--deep-parent-dir', 'pass'), merge='done')
        from exopipe.phase3.lib.serve import views
        with Patch(*w.patches):
            for S in 'VI':
                views.deep_stokes_view(w.U, S, review_dir=CFG.serve.DEEP_VIEW_REVIEW_DIR)
        label(w.U, 'V', 'J1000+4000', 'real')
        for n in ('_records', '_grouping_state', 'grouping_I', 'grouping_V'):      # production's earlier passes have none
            shutil.rmtree(f'{w.U}/{n}')
        shutil.copytree(w.T, f'{SAVED}/legacy', symlinks=True)
        WORLD = w
    w, d = WORLD, f'{SAVED}/{state}'
    if state == 'made' and not os.path.isdir(d):
        world('pass')                                                        # it is a station on that way
    if not os.path.isdir(d):
        if state == 'pass':
            world('legacy')
            ended(w.cli('serve', '--tier', 'deep', '--run', LABEL, '--stages', 'convert'))
            with Patch(*w.patches):
                w.all_nights(work(w))
            ended(w.cli('pages', '--tier', 'deep', '--run', LABEL, '--deep-parent-dir', 'pass'), merge='done')
            shutil.copytree(w.T, f'{SAVED}/made', symlinks=True)
            ended(w.cli('serve', '--tier', 'deep', '--run', LABEL), deep_Run_P3S5_switch='done')
        else:
            world({'aX': 'pass', 'cX': 'aX', 'pX': 'cX', 'X': 'pX', 'XY': 'X', 'cXY': 'cX'}[state])
            n = dict(X=X, Y=Y)[state[-1]]
            if state in ('aX', 'cXY', 'XY'):
                ended(w.catalog(n), record='done')
            if state in ('cX', 'cXY', 'XY'):
                ended(w.forced(n), catflux='done')
            if state in ('pX', 'XY'):
                ended(w.pages(n), overlay='done')
            if state in ('X', 'XY'):
                ended(w.serve(n), deep_Run_P3S5_added_nights='done')
        shutil.copytree(w.T, d, symlinks=True)
    shutil.rmtree(w.T)
    shutil.copytree(d, w.T, symlinks=True)
    return w


def panel_text(p):
    from PIL import Image
    with Image.open(p) as im:
        return dict(im.text)


def content(run, skip=()):
    """What a served run (or the overlay) shows: {relative path: rows, text or panel text} of its catalogs, grouping tables, links,
    detection and frame tables, queues, journals, pages and figures - without the times of day."""
    out = {}
    for base, dirs, files in os.walk(run):
        rel = os.path.relpath(base, run)
        if rel == '.':
            dirs[:] = [d for d in dirs if d.startswith(('source_catalogs', 'grouping_', 'judgements', 'candidates', 'localization_figs'))
                       and not d.endswith('.versions')]
            files = [f for f in files if f.endswith('.csv') and 'TRANSIENT' not in f]
        for f in files:
            r, p = os.path.normpath(os.path.join(rel, f)), os.path.join(base, f)
            if f.endswith('.png'):
                out[r] = panel_text(p)
            elif f.endswith('.csv'):
                out[r] = rows_of(p)
            elif f.endswith('.txt'):
                out[r] = open(p).read()
            elif f.endswith('.jsonl'):
                out[r] = [{k: v for k, v in json.loads(ln).items() if k not in ('carried_ts', 'ts')} for ln in open(p)]
    for n in ('stokes_link/stokes_links.csv', f'TRANSIENT_LIST_{LABEL}_latest.csv'):
        p = os.path.join(run, n)
        if os.path.exists(p):
            out[n] = open(p).read()
    return {k: v for k, v in out.items() if not k.startswith(tuple(skip) or ('\0',))}


def tree(d, skip=('_records',)):
    """{relative path: sha1, or the target of a link} of everything under ``d`` but its records."""
    out = {}
    for base, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if x not in skip]
        for f in files + [x for x in dirs if os.path.islink(os.path.join(base, x))]:
            p = os.path.join(base, f)
            r = os.path.relpath(p, d)
            if r.endswith('.lock') or os.path.basename(r) in ('summary.json', ID.GATE_RECORD):     # what each run found, by the clock
                continue
            out[r] = os.readlink(p) if os.path.islink(p) else hashlib.sha1(open(p, 'rb').read()).hexdigest()
    return out


def differ(a, b):
    """The keys on which two dicts differ."""
    return sorted(k for k in {*a, *b} if a.get(k) != b.get(k))


def survivors(run, sub='source_catalogs'):
    """{(Stokes, band, name): row} of the served sources."""
    return {(r['best_cand_id'][0], r['band'], r['source_id']): r for p in sorted(glob.glob(f'{run}/{sub}/*_sources_survivors.csv'))
            for r in rows_of(p)}


def shown(run):
    """{page id: {(LST, night): what the panel was drawn from}} of the page folders."""
    out = {}
    for p in sorted(glob.glob(f'{run}/candidates/I/*/rank*.png')):
        _r, L, n, _b = os.path.basename(p)[:-4].split('_')
        x = json.loads(panel_text(p)['panel'])
        out.setdefault(os.path.basename(os.path.dirname(p)), {})[(L, n)] = x['frame']
    return out


def frame(w, S, lst, band, night):
    return open(f'{w.frames}/{lst}_{band}_{S}_20300101T000000/{night}_{S}_redo_resid_{band}.fits').read()


def work(w):
    return V.work_path(w.U)


# ---------------------------------------------------------------------------------------------------------------------
# the tests
# ---------------------------------------------------------------------------------------------------------------------

def test_a_new_night_is_on_the_served_pages_and_earlier_sources_keep_their_rows():
    w = world('pass')
    before, W = os.path.realpath(w.U), work(w)
    was, frozen = content(before), tree(W, skip=('_records', '_per_hour', '_nights', '_grouping_state', 'grouping_I', 'grouping_V'))
    w = world('X')
    now = os.path.realpath(w.U)
    assert now != before
    a, b = survivors(before), survivors(now)
    assert set(b) - set(a) == {('V', '46MHz', 'J1001+4000'), ('V', '46MHz', 'J1200+5500'), ('V', '46MHz', 'J1020+3000'),
                               ('I', 'Blue', 'J1220+3300'), ('I', '46MHz', 'J1320+4000')}, set(b) - set(a)
    assert os.path.isdir(f'{work(w)}/_nights') and not os.path.lexists(f'{now}/_nights')     # the nights' own work is in no version
    # R: its first detection, removed as a single, stays removed: a multiple of the table on no page, named in the version's record
    gone = f'ID_{H}_{D1}_Blue_0002'
    assert [(x['multiple'], x['identity_name']) for x in rows_of(f'{now}/grouping_I/detections.csv') if x['cand_id'] == gone] == [
        ('1', 'J1320+4000')]
    assert ('I', 'Blue', 'J1320+4000') not in b and OD.held(now)[gone][:4] == ['I_wb', 'Blue', D1, 'sigma-stack singleton'], OD.held(now)
    assert set(a) - set(b) == {('V', '46MHz', 'J1000+4000')}                     # seen again: its mean position names it anew
    for k in set(a) & set(b):
        d = differ(a[k], b[k])
        assert set(d) <= {'rank'}, (k, {c: (a[k][c], b[k][c]) for c in d})
    r = b[('V', '46MHz', 'J1001+4000')]
    assert (r['n_det'], r['best_cand_id'], r['best_date']) == ('2', f'VD_{H}_{X}_46MHz_0001', X), r
    # its page holds a panel of each night, drawn from that night's searched frame
    pid = f'J1001+4000_{H}_{X}_46MHz'
    pages = shown(now)
    assert pages[pid] == {(H, D1): frame(w, 'V', H, '46MHz', D1), (H, X): frame(w, 'V', H, '46MHz', X)}, pages.get(pid)
    assert pages[f'J1220+3300_{H}_{X}_Blue'] == {(H, X): frame(w, 'I', H, 'Blue', X)}
    assert set(pages) == {f"{r['source_id']}_{r['best_cand_id'].split('_')[1]}_{r['best_date']}_{r['band']}" for r in b.values()}
    after = content(now)
    for pid in {p.split('/')[2] for p in was if p.startswith('candidates/')} - {f'J1000+4000_{H}_{D1}_46MHz'}:
        x, y = ({k.split('_', 1)[1]: v for k, v in c.items() if k.startswith(f'candidates/I/{pid}/rank')} for c in (was, after))
        assert x == y and x, pid
    # only the pages the night changed were drawn
    O = OD.overlay_dir(work(w), LABEL)
    assert set(os.listdir(f'{O}/candidates/I')) == {f'J1001+4000_{H}_{X}_46MHz', f'J1320+4000_{H}_{X}_46MHz',
                                                    f'J1200+5500_{H}_{X}_46MHz', f'J1020+3000_{H}_{X}_46MHz',
                                                    f'J1220+3300_{H}_{X}_Blue'}
    # the detections: every earlier one, and the night's
    ids = lambda c, t: {x['cand_id'] for x in c[t]}                                                       # noqa: E731
    for t in ('master_catalog.csv', 'selected_all.csv'):
        assert ids(after, t) == ids(was, t) | {x['cand_id'] for x in NIGHT[X]}, t
    assert was['selected_all_removed.csv'] == [] and [x['removal_reason'] for x in after['selected_all_removed.csv']] == ['a test']
    assert {(x['date'], x['lst']) for x in after['frame_times.csv']} == {(n, L) for n in (D1, D2) for L in (H, H2)} | {(X, H)}
    # the all-nights pass itself is what it was
    assert tree(work(w), skip=('_records', '_per_hour', '_nights', '_grouping_state', 'grouping_I', 'grouping_V')) == frozen
    assert w.served[-3:] == ['start', 'hub', 'verify']
    for q, name in (('V', 'J1001+4000'), ('I', 'J1220+3300')):
        assert name in after[f'judgements/queue_p3s3_{q}.txt'] and 'J1000+4000' not in after[f'judgements/queue_p3s3_{q}.txt']


def test_a_label_follows_the_source_whose_name_changes():
    for state, name, other in (('pass', 'J1000+4000', 'J1001+4000'), ('X', 'J1001+4000', 'J1000+4000')):
        w = world(state)
        now = GS.read_journal(f'{w.U}/judgements_V/judgements.jsonl')
        assert now[name]['judge_confidence'] == 'real' and other not in now, (state, now)
        assert set(now) == {name}, now
    lines = [json.loads(x) for x in open(f'{w.U}/judgements_V/judgements.jsonl')]
    assert lines[0]['source_id'] == 'J1000+4000' and lines[0]['ts'] == '2030-01-03T00:00:00Z'      # the reviewer's line stays


def test_the_same_item_again_changes_nothing():
    w = world('X')
    was = tree(w.T)
    ended(w.catalog(X))
    ended(w.forced(X), catflux='skipped-valid')
    ended(w.pages(X), overlay='skipped-valid')
    ended(w.serve(X), deep_Run_P3S5_snapshot='skipped-valid')
    d = differ(was, tree(w.T))
    assert not d, d



def test_before_the_pass_and_before_the_step_before_each_ends_in_words():
    """Nothing is written (but the record of the attempt) where a step may not work yet."""
    def stops(w, got, *words, rc=2):
        code, text, _u = got
        assert code == rc and all(x in text for x in words), (code, words, text[-1200:])
        d = differ(was, tree(w.T))
        assert not d, d
    w = world('legacy')                                                     # not converted: no work directory
    was = tree(w.T)
    for step in (w.forced, w.pages, w.serve):
        stops(w, step(X), 'convert')
    w = world('pass')                                                       # nothing was added
    was = tree(w.T)
    stops(w, w.forced(X), 'per-hour catalog step', rc=NO_INPUT)
    stops(w, w.pages(X), 'per-hour catalog step', rc=NO_INPUT)
    stops(w, w.pages('newest'), 'no added night', rc=NO_INPUT)
    stops(w, w.serve(X), 'no night was added to the all-nights pass', rc=NO_INPUT)
    ended(w.catalog(X), record='done')                                      # added, its forced flux not measured
    was = tree(w.T)
    stops(w, w.pages(X), f'exopipe3 forced --tier deep --run {LABEL} --epochs {H}_{X}')
    stops(w, w.serve(X), f'exopipe3 pages --tier deep --run {LABEL}')
    stops(w, w.forced(Y), 'per-hour catalog step', rc=NO_INPUT)
    # the flux of another state of the night's catalogs, or a catalog that lost its columns: measured again first
    w = world('cX')
    out = ID.night_dir(work(w), H, X)
    os.remove(record.record_path(out, 'forced', 'catflux'))
    was = tree(w.T)
    stops(w, w.pages(X), 'its forced flux is not measured')
    w = world('cX')
    p = f'{out}/source_catalogs_V_sb/46MHz_sources_survivors.csv'
    rows = rows_of(p)
    wcsv(p, [c for c in rows[0] if not c.startswith('forced_')], rows)
    was = tree(w.T)
    stops(w, w.pages(X), 'lacks the forced flux columns')
    w = world('cX')                                                         # its pages not made
    was = tree(w.T)
    stops(w, w.serve(X), f'exopipe3 pages --tier deep --run {LABEL}')


def test_the_all_nights_pass_is_switched_first():
    """Nights appended to a pass that is made and not yet switched: its own switch, with its own checks, comes first."""
    w = world('made')
    ended(w.catalog(X), record='done')
    ended(w.forced(X), catflux='done')
    ended(w.pages(X), overlay='done')
    was = tree(w.T)
    code, text, _u = w.serve(X)
    assert code == 2 and 'that pass is switched first' in text, text[-1200:]
    d = differ(was, tree(w.T))
    assert not d, d
    ended(w.cli('serve', '--tier', 'deep', '--run', LABEL), deep_Run_P3S5_switch='done')      # it takes the finished pages along
    assert ('V', '46MHz', 'J1200+5500') in survivors(w.U)


def test_dry_runs_write_nothing():
    w = world('cX')
    was = tree(w.T, skip=())
    for step, word in ((w.forced, 'p3s3_forced_phot.py'), (w.pages, 'added'), (w.serve, 'added')):
        code, text, _u = step(X, '--dry-run')
        assert word in text, (code, text[-800:])
        d = differ(was, tree(w.T, skip=()))
        assert not d, (step, d)


def test_the_order_of_two_nights_does_not_matter():
    """X then Y, Y then X, and both appended before either's pages: the same served run, but for the running numbers of the
    identities (given in the order of arrival)."""
    def same(run):
        """content(), each identity's number replaced by its earliest detection, rows sorted, panels without their rank; without
        the event journals of the grouping (the history of the arrivals)"""
        first = {}
        for S in 'VI':
            for r in rows_of(f'{run}/grouping_{S}/{GS.DETECTIONS}'):
                for g in (v for v in r.values() if NUMBER.fullmatch(v or '')):
                    first[g] = min(first.get(g, '~'), r['cand_id'])
        out = {}
        for k, v in content(run).items():
            if k.endswith('events.jsonl'):
                continue
            if isinstance(v, list):
                v = sorted(json.dumps({c: x for c, x in r.items() if c != 'rank'}, sort_keys=True) for r in v)
            elif isinstance(v, str):
                v = sorted(v.splitlines())
            t = NUMBER.sub(lambda m: f'<{first[m.group()]}>', json.dumps(v, sort_keys=True))
            t = json.loads(t)
            out[re.sub(r'/rank\d+_', '/', k)] = sorted(t) if isinstance(t, list) else t
        return out

    def equal(got):
        for k in differ(want, got):
            x, y = want.get(k, []), got.get(k, [])
            assert x == y, (k, [i for i in x if i not in y][:2], [i for i in y if i not in x][:2])
    NUMBER = re.compile(r'[GM]D[VI]-\d+')

    def frames(run):
        """The tables with one row per frame, byte by byte (the TESS table without its first line, the time it was made)."""
        return {n: b''.join(x for x in open(f'{run}/{n}', 'rb') if not x.startswith(b'#')) for n in FRAMES}
    w = world('XY')
    # a source whose page keeps its name (its best detection is the earlier one) shows the added night too
    assert shown(w.U)[f'J1040+4500_{H}_{D1}_50MHz'] == {(H, n): frame(w, 'V', H, '50MHz', n) for n in (D1, Y)}, shown(w.U)
    want, bytes_ = same(w.U), frames(w.U)
    assert {k[2] for k in survivors(w.U)} >= {'J1001+4000', 'J1200+5500', 'J1240+6000'}, sorted(survivors(w.U))
    w = world('pass')
    for n in (Y, X):
        ended(w.catalog(n), record='done')
        ended(w.forced(n), catflux='done')
        ended(w.pages(n), overlay='done')
        ended(w.serve(n), deep_Run_P3S5_added_nights='done')
    equal(same(w.U))
    assert frames(w.U) == bytes_, differ(frames(w.U), bytes_)
    w = world('cXY')
    ended(w.pages(X), overlay='done')
    ended(w.serve(X), deep_Run_P3S5_added_nights='done')
    ended(w.pages(Y), overlay='skipped-valid')
    ended(w.serve(Y), deep_Run_P3S5_snapshot='skipped-valid')
    equal(same(w.U))
    assert frames(w.U) == bytes_


FRAMES = ('frame_times.csv', 'frame_beam_bmaj.csv', 'frame_beam_ratio.csv', 'tess_coverage.csv')


def test_a_frame_has_one_row():
    d = tempfile.mkdtemp(prefix='frames', dir=TMP)
    row = lambda n, v, L=H: dict(stokes='V', lst=L, band='46MHz', date=n, v=v)                               # noqa: E731
    cols, out = ('stokes', 'lst', 'band', 'date', 'v'), f'{d}/out.csv'
    for n, rows in dict(base=[row(D2, 1), row(D1, 1), row(D1, 1)], y=[row(Y, 1), row(D1, 1)], x=[row(X, 1), row(X, 1, H2)],
                        other=[row(Y, 2)], old=[row(D1, 2)]).items():
        wcsv(f'{d}/{n}.csv', cols, rows)
    got = []
    for order in ('yx', 'xy'):
        assert OD.merge_frames(f'{d}/base.csv', [f'{d}/{n}.csv' for n in order], out) == 3
        got.append(open(out, 'rb').read())
    assert got[0] == got[1] and [(r['date'], r['lst']) for r in rows_of(out)] == [(D2, H), (D1, H), (D1, H), (X, H2), (X, H), (Y, H)]
    for nights in (['y', 'other'], ['old']):                                 # against a night's row, against the all-nights pass's
        refused(lambda: OD.merge_frames(f'{d}/base.csv', [f'{d}/{n}.csv' for n in nights], out), 'with other values')


def test_an_excluded_added_night_leaves_the_served_tables():
    w = world('XY')
    out = excluded_now((H, '46MHz', X))

    def standing(run):
        """The rows of every other cell-night: the member tables, and each detection's identity in the grouping."""
        rows = {(os.path.relpath(p, run), r['cand_id']) for p in glob.glob(f'{run}/source_catalogs_*/*_source_members.csv') for r in rows_of(p)}
        ident = {r['cand_id']: r['identity_id'] for S in 'IV' for r in rows_of(f'{run}/grouping_{S}/detections.csv')}
        return {x for x in rows if not (X in x[1] and '46MHz' in x[1])}, {c: i for c, i in ident.items() if not (X in c and '46MHz' in c)}
    stood = standing(w.U)
    a = survivors(w.U)
    code, text, _u = w.serve('newest', patches=[out])                       # the pages still hold it: refused
    assert code == 2 and 'excluded now' in text, text[-1200:]
    ended(w.pages('newest', patches=[out]), overlay='done')
    was = tree(w.T)
    # its removal has the exclusion's own reason in the gate: without it the publish refuses
    O = OD.overlay_dir(work(w), LABEL)
    p = f'{O}/{OD.JUDGED}'
    rows = rows_of(p)
    assert {r['rule'] for r in rows} == {'excluded'} and all(X in r['cand_id'] and '46MHz' in r['cand_id'] for r in rows), rows
    ended(w.serve('newest', patches=[out]), deep_Run_P3S5_added_nights='done')
    b = survivors(w.U)
    assert set(a) - set(b) == {('V', '46MHz', 'J1001+4000'), ('V', '46MHz', 'J1020+3000'), ('I', '46MHz', 'J1320+4000')}, (
        set(a) - set(b))
    assert set(b) - set(a) == {('V', '46MHz', 'J1000+4000')}, set(b) - set(a)
    stand = standing(w.U)                                                   # a detection no build served keeps its row, too
    assert not stood[0] - stand[0], sorted(stood[0] - stand[0])
    assert all(D1 in c for _t, c in stand[0] - stood[0]), sorted(stand[0] - stood[0])      # the all-nights rows X had touched
    was_of, now_of = (collections.defaultdict(set) for _ in range(2))
    for of, ident in ((was_of, stood[1]), (now_of, stand[1])):
        for c, i in ident.items():
            of[i].add(c)
    assert set(stood[1]) == set(stand[1]) and not [i for i in was_of if i in now_of and not was_of[i] & now_of[i]], (was_of, now_of)
    n = b[('V', '46MHz', 'J1200+5500')]                                      # seen in Y too
    assert (n['n_det'], n['best_date']) == ('1', Y), n
    for t in ('master_catalog.csv', 'selected_all.csv', 'frame_times.csv', 'grouping_V/detections.csv', 'source_catalogs_V_sb/46MHz_source_members.csv'):
        bad = [r for r in rows_of(f'{w.U}/{t}') if X in json.dumps(r) and '46MHz' in json.dumps(r)]
        assert not bad, (t, bad[:2])
    assert not [p for p in glob.glob(f'{w.U}/candidates/I/*/rank*.png') if f'{X}_46MHz' in os.path.basename(p)]
    assert ('I', 'Blue', 'J1220+3300') in b                                  # the night's other cells stay
    lines = [json.loads(x) for x in open(f'{w.U}/judgements_V/judgements.jsonl')]
    assert GS.read_journal(f'{w.U}/judgements_V/judgements.jsonl')['J1000+4000']['judge_confidence'] == 'real', lines
    assert was != tree(w.T)


def names(d, cands, cell):
    """The files under ``d`` that name a detection of ``cands`` or hold a row of ``cell`` ((lst, band, night)); without the records
    of the attempts and the list that says why a detection left the pages."""
    L, b, n = cell
    out = []
    for base, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if x not in ('_records', '_side', '_per_hour', '_nights', '_copies') and not x.startswith('night_view')]
        for f in files:
            p = os.path.join(base, f)
            if f == OD.JUDGED or f.endswith(('.log', '.lock')) or not os.path.isfile(p):
                continue
            t = open(p, 'rb').read().decode('latin-1')
            if any(c in t for c in cands) or (f.endswith('.csv') and any(
                    r.get('lst') == L and r.get('date') == n and b in (r.get('band'), r.get('scope')) for r in rows_of(p))):
                out.append(os.path.relpath(p, d))
    return out


def test_after_a_later_exclusion_the_next_nights_go_on_without_the_cell():
    """A cell-night of an added night excluded after its publish: the catalog item of the next night starts from a grouping without
    it, and no table, state or page of that night and of the one after holds it; withdrawn, it is there again."""
    cell = (H, '46MHz', X)
    out, cands = excluded_now(cell), {r['cand_id'] for r in NIGHT[X] if r['band'] == '46MHz'}
    plain = lambda run: {k: {c: v for c, v in r.items() if not re.match('[GM]D[VI]-', v or '')}               # noqa: E731
                         for k, r in survivors(run).items()}
    w = world('XY')
    ended(w.pages('newest', patches=[out]), overlay='done')
    ended(w.serve('newest', patches=[out]), deep_Run_P3S5_added_nights='done')
    want = plain(w.U)                                                        # what the pages step makes of both nights without the cell

    def clean(n):
        W = work(w)
        for d in (f'{W}/_grouping_state', ID.night_dir(W, H, n), OD.overlay_dir(W, LABEL), os.path.realpath(w.U)):
            assert not names(d, cands, cell), (n, d, names(d, cands, cell))
        with open(f'{ID.night_dir(W, H, n)}/{ID.DELTA}') as f:
            assert json.load(f)['left_out'] == {ID.night_dir(W, H, X): [list(cell)]}
    w = world('X')
    assert names(f'{work(w)}/_grouping_state', cands, cell) and names(w.U, cands, cell)
    for n, again in ((Y, 'done'), (Z, 'absent')):
        code, text, us = w.catalog(n, patches=[out])
        have = {u[0]: u[1] for u in us}
        assert code == 0 and have.get(f'{LABEL}.night.regroup') == 'done' and have.get(f'{LABEL}.night.record') == 'done', (us, text[-1500:])
        assert have.get(f'{LABEL}.night.regroup.V', 'absent') == again, us   # Z: the state of Y holds no such row
        ended(w.forced(n, patches=[out]), catflux='done')
        ended(w.pages(n, patches=[out]), overlay='done')
        ended(w.serve(n, patches=[out]), deep_Run_P3S5_added_nights='done')
        clean(n)
        if n == Y:
            got = plain(w.U)
            assert got == want, [(k, want.get(k), got.get(k)) for k in differ(want, got)][:2]
    s = survivors(w.U)
    assert (s[('V', '46MHz', 'J1001+4000')]['n_det'], s[('V', '46MHz', 'J1200+5500')]['n_det']) == ('2', '1'), s.keys()     # A: D1, Z
    # the items again: nothing is made anew, and none brings the cell back
    ended(w.catalog(Z, patches=[out]), record='skipped-valid')
    p = f'{ID.night_dir(work(w), H, X)}/{ID.DELTA}'
    was = tree(work(w))
    for n in (X, Y):
        w.catalog(n, patches=[out])
        clean(Y)
    assert not [k for k in differ(was, tree(work(w))) if not k.endswith('.log')] and os.path.isfile(p)
    # withdrawn: the pages, and the next item's grouping, hold it again
    ended(w.pages('newest'), overlay='done')
    ended(w.serve('newest'), deep_Run_P3S5_added_nights='done')
    assert survivors(w.U)[('V', '46MHz', 'J1001+4000')]['n_det'] == '3' and names(w.U, cands, cell)
    w = world('X')
    ended(w.catalog(Y, patches=[out]), record='done')
    ended(w.catalog(Z), record='done')
    state = open(GS.state_path(f'{work(w)}/_grouping_state', 'deep', 'V')).read()
    assert all(c in state for c in cands if c[0] == 'V')


def test_a_night_grouped_with_a_cell_excluded_since_builds_no_catalog():
    """The item of Y died after its grouping, then a cell of X was excluded: the rerun refuses, the next night goes on."""
    w = world('X')
    out, cell = excluded_now((H, '46MHz', X)), (H, '46MHz', X)
    killed(lambda **k: w.catalog(Y, **k), ID, '_delta')
    code, text, us = w.catalog(Y, patches=[out])
    assert code == 2 and us[-1][:2] == (f'{LABEL}.night.group.before', 'refused') and 'grouped with other cell-nights' in us[-1][2], us
    assert not glob.glob(f'{ID.night_dir(work(w), H, Y)}/source_catalogs*')
    ended(w.catalog(Z, patches=[out]), record='done')
    ended(w.forced(Z, patches=[out]), catflux='done')
    ended(w.pages('newest', patches=[out]), overlay='done')
    cands = {r['cand_id'] for r in NIGHT[X] if r['band'] == '46MHz'}
    for d in (f'{work(w)}/_grouping_state', ID.night_dir(work(w), H, Z), OD.overlay_dir(work(w), LABEL)):
        assert not names(d, cands, cell), names(d, cands, cell)
    assert ('V', 'Blue', 'J1240+6000') in survivors(OD.overlay_dir(work(w), LABEL)), 'Y is in the grouping and the deltas of Z'


def test_a_night_excluded_whole_leaves_the_all_nights_pass():
    """Every cell-night of the only added night excluded: the served run shows the all-nights pass again."""
    w = world('X')
    out = excluded_now((H, '46MHz', X), (H, '50MHz', X), (H, 'Blue', X))
    ended(w.pages('newest', patches=[out]), overlay='done')
    ended(w.serve('newest', patches=[out]), deep_Run_P3S5_added_nights='done')
    got = content(w.U)
    want = content(world('pass').U)
    # the labels keep their history, the grouping its journal of events; the transient list and the judge-again report name the exclusion
    d = [k for k in differ(want, got) if not k.startswith('judgements') and not k.endswith('events.jsonl') and k != OD.JUDGED]
    assert not d, (d, str(want.get(d[0]))[:700], str(got.get(d[0]))[:700])


def test_a_removal_without_its_reason_is_refused():
    w = world('XY')
    out = excluded_now((H, '46MHz', X))
    before = os.path.realpath(w.U)

    def silent(base, dropped, dst):
        with open(dst, 'w', newline='') as f:
            csv.writer(f).writerow(CC.JUDGE_AGAIN_COLS)
    ended(w.pages('newest', patches=[out, (OD, 'judged_again', silent)]), overlay='done')
    code, text, _u = w.serve('newest', patches=[out])
    assert code == 2 and 'V J1001+4000: ' in text and 'no record of the version names it' in text, text[-1500:]
    assert os.path.realpath(w.U) == before


def test_an_excluded_night_of_the_all_nights_pass_owes_a_new_pass():
    w = world('cX')
    out = excluded_now((H, '46MHz', D1))
    code, text, _u = w.pages(X, patches=[out])
    assert code == 2 and 'D-I8' in text, text[-1200:]


def test_nights_of_an_earlier_pass_are_not_shown():
    """The registry of nights names the pass they were added to: after another all-nights pass they are not placed, in words."""
    w = world('X')
    W = work(w)
    p = f'{W}/{ID.PER_HOUR}/{ID.NIGHTS}'
    rows = rows_of(p)
    wcsv(p, list(rows[0]), [dict(r, frozen_grouping='0' * 12) for r in rows])
    O, why = OD.check(W, LABEL)
    assert O is None and 'an earlier all-nights pass' in why, (O, why)
    wcsv(p, list(rows[0]), rows + [dict(r, frozen_grouping='0' * 12) for r in rows])
    refused(lambda: OD.check(W, LABEL), 'D-I9')


def test_nights_go_on_after_a_second_all_nights_pass():
    """A new all-nights pass that holds X: the registry of the old one is kept under its name, and the next night starts a new one,
    in the directory of an attempt that stood on the old pass too."""
    w = world('X')
    ended(w.catalog(Y), record='done')
    W = work(w)
    p = f'{W}/{ID.PER_HOUR}/{ID.NIGHTS}'
    old, tie = open(p).read(), ID.frozen_tie(W, LABEL)
    with Patch(*w.patches):
        w.all_nights(W, BASE + NIGHT[X], more=[X])
    assert ID.frozen_tie(W, LABEL) != tie
    ended(w.cli('pages', '--tier', 'deep', '--run', LABEL, '--deep-parent-dir', 'pass'), merge='done')
    ended(w.cli('serve', '--tier', 'deep', '--run', LABEL), deep_Run_P3S5_switch='done')
    assert not OD.applied(w.U) and open(p).read() == old                     # the pass alone; nothing was added to it yet
    code, text, _u = w.forced(Y)
    assert code == NO_INPUT, text[-800:]
    for n in (Y, Z):
        ended(w.catalog(n), record='done')
        ended(w.forced(n), catflux='done')
        ended(w.pages(n), overlay='done')
        ended(w.serve(n), deep_Run_P3S5_added_nights='done')
    now = ID.frozen_tie(W, LABEL)
    assert [(r['night'], r['frozen_grouping']) for r in rows_of(p)] == [(Y, now), (Z, now)]
    aside = sorted(glob.glob(f'{p}.of_*'))
    assert [os.path.basename(x) for x in aside] == [f'{ID.NIGHTS}.of_{ID.short_tie(tie)}'] and open(aside[0]).read() == old, aside
    # the stages of Y's first attempt, on the old pass, were run again: its records are kept under another name
    r = record.record_path(ID.night_dir(W, H, Y), 'catalog', f'{LABEL}.fitpos')
    assert os.path.isfile(r) and os.path.isfile(f'{r}.of_{ID.short_tie(tie)}'), os.listdir(os.path.dirname(r))
    s = survivors(w.U)
    assert (s[('V', '46MHz', 'J1001+4000')]['n_det'], s[('V', '46MHz', 'J1200+5500')]['n_det']) == ('3', '2'), sorted(s)
    # rows of both passes in one registry: refused, with both ties and the way out
    append(p, old.splitlines(True)[1])
    code, text, _u = w.catalog(Z)
    assert code == 2 and all(x in text for x in ('D-I9 1 of the 3 rows', ID.short_tie(tie), ID.short_tie(now), 'To go on: move those rows')), (
        text[-1200:])


def test_an_overlay_that_moved_is_not_placed():
    for name, words, change in (
            ('a table of the overlay', 'changed since', lambda W, O: append(f'{O}/grouping_V/detections.csv', '\n')),
            ('a page of the overlay', 'changed since', lambda W, O: os.remove(sorted(glob.glob(f'{O}/candidates/I/*/rank*.png'))[0])),
            ('a table of the all-nights pass', 'all-nights tables changed', lambda W, O: append(f'{W}/v_deep_images.csv', '\n'))):
        w = world('cX')
        ended(w.pages(X), overlay='done')
        W, before = work(w), os.path.realpath(w.U)
        change(W, OD.overlay_dir(W, LABEL))
        code, text, _u = w.serve(X)
        assert code == 2 and words in text, (name, text[-1500:])
        assert os.path.realpath(w.U) == before, name


def append(p, text):
    with open(p, 'a') as f:
        f.write(text)


def refused(call, words):
    try:
        call()
    except record.Refusal as e:
        assert words in str(e), e
        return
    raise AssertionError(f'not refused: {words}')


def killed(command, obj, name, after=False):
    """``command`` in a process of its own that is killed (SIGKILL) where ``obj.name`` is called first (``after``: has returned)."""
    real = getattr(obj, name)

    def die(*a, **k):
        if after:
            real(*a, **k)
        os.kill(os.getpid(), signal.SIGKILL)
    pid = os.fork()
    if pid == 0:
        try:
            command(patches=[(obj, name, die)])
        finally:
            os._exit(3)
    st = os.waitpid(pid, 0)[1]
    assert os.WIFSIGNALED(st) and os.WTERMSIG(st) == signal.SIGKILL, (name, st)


def test_forced_flux_is_of_the_published_attempts():
    """The rows of the added night: measured on its own searched frame; no frame, or no published attempt, refuses. A row of an
    hour without a published attempt is measured where the all-nights pass read it."""
    w = world('aX')
    cats = f'{ID.night_dir(work(w), H, X)}/source_catalogs_V_sb/46MHz_sources_survivors.csv'
    fr = f'{w.frames}/{H}_46MHz_V_20300101T000000'
    aside = os.path.join(w.root, 'old_attempt')
    os.rename(fr, aside)
    try:
        code, text, _u = w.forced(X)
        assert code == 2 and 'G21 10h_46MHz Stokes V: no published attempt' in text, text[-1200:]
    finally:
        os.rename(aside, fr)
    f = f'{fr}/{X}_V_redo_resid_46MHz.fits'
    os.rename(f, f + '.away')
    try:
        code, text, _u = w.forced(X)
        assert code == 2 and 'without its searched frame in the published attempt' in text and 'J1200+5500' in text, text[-1200:]
    finally:
        os.rename(f + '.away', f)
    assert not any(r.get('forced_method') for r in rows_of(cats))
    ended(w.forced(X), catflux='done')
    got = {r['source_id']: r['forced_jy'] for r in rows_of(cats)}
    assert got['J1200+5500'] == got['J1001+4000'] == frame(w, 'V', H, '46MHz', X), got
    # a cell of an hour that is the all-nights pass's alone: without a published attempt, the pass's own link, and it is said
    late, link, want = f'{w.frames}/{H2}_46MHz_V_20300101T000000', f'{work(w)}/vresid/{H2}_46MHz', {(f'{H2}_46MHz', 'V')}
    with Patch(*w.patches):
        assert FD.frame_dirs(LABEL, work(w), want, {H}) == ({(f'{H2}_46MHz', 'V'): late}, [])
        os.rename(late, aside)
        os.remove(link)
        os.symlink(aside, link)
        try:
            dirs, notes = FD.frame_dirs(LABEL, work(w), want, {H})
            refused(lambda: FD.frame_dirs(LABEL, work(w), want, {H, H2}), 'no published attempt')
        finally:
            os.rename(aside, late)
    assert dirs == {(f'{H2}_46MHz', 'V'): os.path.realpath(aside)} and 'where the all-nights pass read them' in notes[0], (dirs, notes)


def test_a_killed_step_ends_the_same_on_the_next_run():
    from exopipe.phase3.lib.pages import merge as PM
    from exopipe.phase3.core import placement
    w = world('X')
    want, over = content(w.U), content(OD.overlay_dir(work(w), LABEL))
    cats = tree(f'{work(w)}/_nights')
    points = [('aX', w.forced, placement, 'copy', True), ('aX', w.forced, FD, 'link_frames', True)]
    points += [('cX', w.pages, *x) for x in ((OD, 'stage_tables', False), (OD, 'merge_frames', True), (OD, 'stage_select', True),
                                            (OD, 'frames', True), (PM, 'add_outputs', False), (OD, 'stage_record', False),
                                            (OD, '_dump', True))]
    points += [('pX', w.serve, *x) for x in ((OD, 'apply', False), (OD, 'summary', False), (V, 'seal', False), (V, 'seal', True),
                                            (V, 'switch', False), (V, 'switch', True))]
    for state, command, obj, name, after in points:
        w = world(state)
        killed(lambda **k: command(X, **k), obj, name, after)
        for step in (w.forced, w.pages, w.serve)[('aX', 'cX', 'pX').index(state):]:
            ended(step(X))
        what = f'{command.__name__} killed {"after" if after else "before"} {name}'
        for got, exp in ((content(w.U), want), (content(OD.overlay_dir(work(w), LABEL)), over)):
            d = differ(exp, got)
            assert not d, (what, d, str(exp.get(d[0]))[:600], str(got.get(d[0]))[:600])
        d = [x for x in differ(cats, tree(f'{work(w)}/_nights')) if not x.endswith('.log')]
        assert not d, (what, d)
        assert V.served(w.U).run == os.path.realpath(w.U), what
    # a run without a label: the switch killed before its end is completed too, and what follows it is made
    w = world('pX')
    for d in (os.path.realpath(w.U), work(w)):
        for S in 'VI':
            if os.path.exists(f'{d}/judgements_{S}/judgements.jsonl'):
                os.remove(f'{d}/judgements_{S}/judgements.jsonl')
    killed(lambda **k: w.serve(X, **k), V, 'switch', True)
    ended(w.serve(X), deep_Run_P3S5_added_nights='done')
    # the second night's pages, killed over the first night's: what is half made is not served
    want = content(world('XY').U)
    for name, after in (('stage_tables', True), ('stage_index', True), ('place', True)):
        w = world('X')
        ended(w.catalog(Y), record='done')
        ended(w.forced(Y), catflux='done')
        if name != 'place':
            killed(lambda **k: w.pages(Y, **k), OD, name, after)
            code, text, _u = w.serve('newest')
            assert code == 2 and 'missing, not finished or changed since' in text, (name, text[-800:])
        ended(w.pages(Y), overlay='done')
        if name == 'place':
            killed(lambda **k: w.serve(Y, **k), OD, name, after)
        ended(w.serve(Y), deep_Run_P3S5_added_nights='done')
        d = differ(want, content(w.U))
        assert not d, (name, d)


def in_child(command):
    """``command`` () -> exit code, in a process of its own: its pid."""
    pid = os.fork()
    if pid == 0:
        rc = 99
        try:
            rc = command()
        finally:
            os._exit(rc)
    return pid


def test_one_writer_at_a_time():
    """Two items at once: the pages and the publish hold the run's writer lock alone; a third process holding it stops them in
    words, and two started together end one after the other with the pages and the served run of one after the other."""
    w = world('cX')
    was = tree(w.T)
    with V.writer_lock(w.U, 'a test'):                                       # (the lock of this process: the child gets its own)
        def steps():
            V._EXCL.clear()
            got = [step(X, patches=[(CFG.serve, 'WRITER_LOCK_WAIT_S', 0.3)]) for step in (w.forced, w.pages, w.serve)]
            return 0 if all(rc == 2 and 'G32 writer lock' in text for rc, text, _u in got) else 1
        assert os.WEXITSTATUS(os.waitpid(in_child(steps), 0)[1]) == 0
    d = differ(was, tree(w.T))
    assert not d, d
    w = world('XY')
    want = content(w.U)
    # what is placed is judged and cloned under one hold of the lock; the pages read the added nights under theirs
    w, held = world('cX'), []
    for obj, name, f in ((OD, 'check', OD.check), (V, 'snapshot', V.snapshot), (ID, 'standing', ID.standing)):
        def seen(*a, _f=f, _n=name, **k):
            held.append((_n, len(V._EXCL)))                                  # called under the lock
            return _f(*a, **k)
        w.patches.append((obj, name, seen))
    try:
        ended(w.pages(X), overlay='done')
        ended(w.serve(X), deep_Run_P3S5_added_nights='done')
    finally:
        del w.patches[-3:]
    assert held[-3:] == [('check', 1), ('check', 1), ('snapshot', 1)] and {('standing', 1)} == set(held[:-3]), held
    w = world('cXY')
    for step in (w.pages, w.serve):
        pids = [in_child(lambda n=n: step(n)[0]) for n in (X, Y)]
        assert [os.WEXITSTATUS(os.waitpid(p, 0)[1]) for p in pids] == [0, 0], step.__name__
    d = differ(want, content(w.U))
    assert not d, d


def until(true, what, s=60):
    end = time.time() + s
    while not true():
        assert time.time() < end, f'not within {s} s: {what}'
        time.sleep(0.05)


def test_the_steps_wait_for_another_hours_commit():
    """forced and pages while the catalog item of another night commits its grouping: they wait for it to end. The commit file of a
    dead item refuses, and that item's next run finishes the commit."""
    real = ID._roll_forward
    for step, state in (('forced', 'cX'), ('pages', 'cX'), ('forced', 'aX')):
        w = world(state)
        pend = f'{work(w)}/{ID.PER_HOUR}/{ID.PENDING}'

        def slow(*a):
            time.sleep(4)
            return real(*a)
        pid = in_child(lambda: w.catalog(Y, patches=[(ID, '_roll_forward', slow)])[0])
        until(lambda: os.path.exists(pend), 'the commit of Y')
        got = getattr(w, step)(X)
        assert os.WEXITSTATUS(os.waitpid(pid, 0)[1]) == 0
        ended(got, **{dict(forced='catflux', pages='overlay')[step]: 'skipped-valid' if (step, state) == ('forced', 'cX') else 'done'})
    w = world('cX')
    pend = f'{work(w)}/{ID.PER_HOUR}/{ID.PENDING}'
    killed(lambda **k: w.catalog(Y, **k), ID, 'register_night')
    was = tree(w.T)
    for step in (w.forced, w.pages):
        code, text, _u = step(X)
        assert code == 2 and 'is not finished and its item has ended' in text and f'--epochs {H}_{Y}' in text, text[-1200:]
    d = differ(was, tree(w.T))
    assert not d and os.path.exists(pend), d
    ended(w.catalog(Y), record='done')
    ended(w.pages(X), overlay='done')
    # an item that holds the lock for longer than a step waits is named
    with open(pend, 'w') as f:
        json.dump(dict(lst=H, night=Y), f)
    with ID.nights_lock(work(w), 0, 'a slow item'):
        t = time.time()
        refused(lambda: ID.no_commit(work(w), LABEL, 1), f'pid {os.getpid()} ')
        assert 1 <= time.time() - t < 10
    os.remove(pend)


def test_an_item_that_waits_holds_up_no_other_step():
    """While another hour holds the items' lock, the catalog item of Y waits for it without the run's writer lock: the pages and
    the publish of X go on. The item takes the writer lock after the items' lock."""
    w = world('cX')
    W, go = work(w), os.path.join(w.root, 'go')
    order, lock, writer = [], ID.nights_lock, V.hold_writer

    def other():
        with lock(W, 0, 'another hour'):
            with open(f'{go}.held', 'w'):
                pass
            until(lambda: os.path.exists(go), 'the pages and the publish', 300)
        return 0

    def item():
        def items(*a):
            order.append('items')
            with open(f'{go}.waits', 'w'):
                pass
            return lock(*a)

        def hold(*a, **k):
            order.append('writer')
            return writer(*a, **k)
        rc = w.catalog(Y, patches=[(ID, 'nights_lock', items), (V, 'hold_writer', hold)])[0]
        return rc or int(order != ['items', 'writer'])
    a = in_child(other)
    try:
        until(lambda: os.path.exists(f'{go}.held'), 'the lock')
        b = in_child(item)
        until(lambda: os.path.exists(f'{go}.waits'), 'the item of Y at the lock')
        time.sleep(0.5)
        short = [(CFG.serve, 'WRITER_LOCK_WAIT_S', 1.0)]
        ended(w.pages(X, patches=short), overlay='done')
        ended(w.serve(X, patches=short), deep_Run_P3S5_added_nights='done')
    finally:
        with open(go, 'w'):
            pass
        rc = [os.WEXITSTATUS(os.waitpid(p, 0)[1]) for p in (a, b)]
        for p in (go, f'{go}.waits', f'{go}.held'):
            os.remove(p)
    assert rc == [0, 0], rc
    ended(w.forced(Y), catflux='done')
    assert CFG.serve.WRITER_LOCK_WAIT_S > CFG.catalog_incremental.DEEP_NIGHT_LOCK_WAIT_S


def test_the_pages_are_made_whole_and_a_publish_names_the_nights_they_lack():
    w = world('pX')
    code, text, _u = w.pages(X, '--fresh', patches=[(CFG.paths, 'PRODUCTION_WRITES_ALLOWED', {'pages': (w.T,)})])
    assert code == 2 and 'do not give --fresh' in text, text[-800:]
    assert 'on no page yet' not in w.serve(X, '--dry-run')[1]
    ended(w.catalog(Y), record='done')
    ended(w.forced(Y), catflux='done')
    said = f'added since and on no page yet: {H}_{Y}'
    assert said in w.cli('serve', '--tier', 'deep', '--run', LABEL, '--dry-run')[1]
    text = ended(w.cli('serve', '--tier', 'deep', '--run', LABEL), deep_Run_P3S5_switch='done')
    assert said in text, text[-1500:]
    # an earlier detection of a source seen again that a gate removed is named, with the gate
    line = f'J1320+4000 (Stokes I, Blue): its detection of {D1} (ID_{H}_{D1}_Blue_0002) is on no page: removed by the all-nights build: '
    assert line + 'sigma-stack singleton' in text, text[-1500:]
    ended(w.pages(Y), overlay='done')
    assert said not in ended(w.serve(Y), deep_Run_P3S5_added_nights='done')


def main(names):
    global TMP
    TMP = tempfile.mkdtemp(prefix='deep_added_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)
             and (not names or any(n in k for n in names))]
    bad = []
    try:
        for k, v in tests:
            t = time.time()
            try:
                v()
                print(f'PASS {k} ({time.time() - t:.0f} s)', flush=True)
            except Exception:
                import traceback
                bad.append(k)
                print(f'FAIL {k}\n{traceback.format_exc()[-3500:]}', flush=True)
    finally:
        if not os.environ.get('KEEP_TEST_WORLD'):
            shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(tests) - len(bad)} of {len(tests)} tests passed' + (f'; FAILED: {bad}' if bad else ''))
    return bool(bad) or not tests


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
