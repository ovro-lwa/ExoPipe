#!/usr/bin/env python3
"""Tests of `exopipe3 pages` (unit pages of the refactor window). Plain asserts; run with
    NUMPY_MADVISE_HUGEPAGE=0 EXOPIPE3_SITE=/lustre/gh/main/exopipe_ops/exopipe3_site.py \
        /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_pages.py

Synthetic part (fresh directory /tmp/exopipe3_tests_pages/, removed at the end): a stub legacy code root holding a stub
build_i14_pages_std7.py (the builder's page plan, sidecar fingerprint skip, index and queue rules in miniature) and a stub
tess_coverage.py, plus LINKS to the real in-place scripts p3s3_tier_pages_input.py, p3s3_merge_review_dir.py and
classify_transients.py. Checked: the full deep chain through the CLI (exit codes, records, planned outputs, content tests),
incremental re-run (0 rendered), one changed row (1 rendered), --full (all rendered), --dry-run writes nothing, P1 / P2 / P4 /
protected-key refusals, the environment scrub, M14 per-set layout + keyed merge, the singles pages-input port byte-identical to
the production heredoc extracted from p3s3_pass.sh, the fork rows recomputation equal to the real p3s3_tier_pages_input.py,
mirror drift detection, negative content tests.
Read-only part: the content tests on existing production products (Run_P3S5 with a served page of each view,
Run_SLST14B with its copies compared with the catalog its served version was prepped from, by its place record, and the
snapshot combined view the review hub serves with one of its batches) - results are PRINTED, and every FAIL must be a
known defect of EXPECTED_FAILURES, keyed by its defect id (any other FAIL fails the test). Every test runs, whatever an
earlier one did; the failures are listed at the end (exit 1).
"""
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')
PY = sys.executable
T = '/tmp/exopipe3_tests_pages'
OPS = '/lustre/gh/main/exopipe_ops'
INDEX_COLS = ['source_id', 'band', 'rank', 'review_dir', 'kind', 'date', 'ra', 'dec', 'flux_jy', 'xm_best', 'xm_all',
              'xm_dist_pc', 'xm_sep_arcmin', 'xm_offset_pct', 'xm_p_chance']
DIRTY = subprocess.run(['git', '-C', REPO, 'status', '--porcelain', '--untracked-files=no'], stdout=subprocess.PIPE,
                       universal_newlines=True).stdout.strip() != ''

STUB_BUILDER = r'''#!/usr/bin/env python3
"""STUB of build_i14_pages_std7.py for tests: same argv, env, page plan, panel names, sidecar fingerprint skip, pass-T0 cleanup,
index (shard 0) and queue rules; draws a blank 1705x968 RGBA panel instead of the 7-cutout figure."""
import csv, glob, hashlib, json, os, re, sys
from PIL import Image
SURV, RUN = sys.argv[1], sys.argv[2]
SHARD, N = int(sys.argv[3]), int(sys.argv[4])
with open(os.path.join(RUN, '_stub_env_%s_%d.json' % (os.path.basename(SURV), SHARD)), 'w') as f:
    json.dump({k: v for k, v in os.environ.items() if k.startswith(('P3', 'SUBLST', 'SNAP'))}, f)
D = os.path.dirname(os.path.abspath(__file__))
CODE = hashlib.sha1(b''.join(open(p, 'rb').read() for p in (os.path.abspath(__file__), os.path.join(D, 'std7_panel.py'),
                                                               os.path.join(D, 'p3s3_astrom.py')))).hexdigest()[:16]
def fnum(x):
    try: return float(x)
    except (TypeError, ValueError): return float('nan')
rows = list(csv.DictReader(open(SURV)))
rows.sort(key=lambda r: -abs(fnum(r['snr' if os.environ.get('P3_SORT_SNR') == '1' else 'peak_jy'])))
only = set(open(os.environ['P3_PAGES_ONLY_FILE']).read().split()) if os.environ.get('P3_PAGES_ONLY_FILE') else None
for i, r in enumerate(rows):
    r['_rank'] = i + 1
    j = r['_sid']
    r['_sid'] = '%s_%s_%s_%s' % (j, r['lst'], r['date'], r['band']) if j.startswith('J') else 'i14_%04d_%s_%s_%s' % (i + 1, r['lst'], r['date'], r['band'])
K = re.search(r'pages_input_([A-Za-z]+_[a-z]+)\.csv$', SURV).group(1)
mem = {}
for mp in glob.glob('%s/source_catalogs_%s/*_source_members.csv' % (RUN, K)):
    for m in csv.DictReader(open(mp)):
        mem.setdefault((m['source_id'], m['band']), []).append(m)
jobs = []
for r in rows:
    if only is not None and r['_sid'] not in only:
        continue
    keys = [(r['lst'], r['date'])]
    for m in mem.get((r['_sid'].rsplit('_', 3)[0], r['band']), []):
        lst = m['cand_id'].split('_')[1]
        if (lst, m['det_date']) != (r['lst'], r['date']):
            keys.append((lst, m['det_date']))
    for lst, date in keys:
        jobs.append((r, lst, date))
t0 = float(os.environ.get('P3S3_PASS_T0', '0') or 0)
rend = kept = 0
for n, (r, lst, date) in enumerate(jobs):
    if n % N != SHARD:
        continue
    band = r['band']
    ddir = '%s/candidates/I/%s' % (RUN, r['_sid'])
    os.makedirs(ddir, exist_ok=True)
    png = '%s/rank%04d_%s_%s_%s.png' % (ddir, r['_rank'], lst, date, band)
    fp = hashlib.sha1(json.dumps({k: v for k, v in r.items() if k != '_rank'}, sort_keys=True).encode() + lst.encode() + date.encode()).hexdigest()
    reuse = None
    for old in glob.glob('%s/rank*_%s_%s_%s.png' % (ddir, lst, date, band)):
        try:
            if json.load(open(old[:-4] + '.page.json')).get('fp') == fp:
                reuse = old; break
        except (OSError, ValueError):
            pass
    if reuse:
        if reuse != png:
            os.replace(reuse, png); os.remove(reuse[:-4] + '.page.json')
        os.utime(png, None); kept += 1
    else:
        Image.new('RGBA', (1705, 968), (255, 255, 255, 255)).save(png); rend += 1
    json.dump(dict(fp=fp, code=CODE, ctx_lines=['hours searched el>25d: 1 of 1'], rendered=not reuse), open(png[:-4] + '.page.json', 'w'))
    for old in glob.glob('%s/rank*_%s_%s_%s.png' % (ddir, lst, date, band)):
        if old != png and (not t0 or os.path.getmtime(old) < t0):
            os.remove(old)
            if os.path.exists(old[:-4] + '.page.json'): os.remove(old[:-4] + '.page.json')
if SHARD == 0 and only is None:
    stk = K if K.split('_')[-1] not in ('wb', 'sb') else K[0]
    for b in sorted({r['band'] for r in rows}):
        with open('%s/source_catalogs/%s_pages_index_%s.csv' % (RUN, b, stk), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(@@COLS@@)
            for r in rows:
                if r['band'] == b:
                    w.writerow([r['_sid'], b, r['_rank'], 'candidates/I/' + r['_sid'], 'I14', r['date'], r['ra'], r['dec'], r['peak_jy'], '', '', '', '', '', ''])
    os.makedirs(RUN + '/judgements', exist_ok=True)
    with open('%s/judgements/%s' % (RUN, os.environ.get('P3S3_QUEUE_NAME', 'queue_i14.txt')), 'w') as f:
        f.write('# queue_name: i14_posthoc_std7\n# selection: stub\n')
        for r in rows: f.write(r['_sid'] + '\n')
print('DONE shard %d/%d (%d pages: %d rendered, %d unchanged and kept) -> %s' % (SHARD, N, rend + kept, rend, kept, RUN))
'''.replace('@@COLS@@', repr(INDEX_COLS))

STUB_TESS = r'''#!/usr/bin/env python3
import csv, sys, time
run = sys.argv[sys.argv.index('--run') + 1]
rows = [r for r in csv.DictReader(open(run + '/master_catalog.csv')) if r['stokes'] in ('I', 'V')]
with open(run + '/tess_coverage.csv', 'w', newline='') as f:
    f.write('# tess_coverage.py %s; orbit table cached; stub\n' % time.strftime('%Y-%m-%dT%H:%M:%SZ'))
    w = csv.DictWriter(f, fieldnames=['cand_id', 'stokes', 'status'], extrasaction='ignore'); w.writeheader()
    for r in rows: w.writerow(dict(cand_id=r['cand_id'], stokes=r['stokes'], status='not observed'))
print('stub tess', len(rows))
# the tool's summary line (tess_coverage.py:286-290), whose counts the TESS stage tests the file against
print('%s/tess_coverage.csv: %d detections (frame times stub); orbit table cached; written %d (left out, page says not '
      'computed: 0)' % (run, len(rows), len(rows)))
print('a line after the summary')
'''


def sh(cmd, env=None):
    p = subprocess.run(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return p.returncode, p.stdout


def write_csv(path, rows, cols=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = cols or list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def make_stub_root():
    root = os.path.join(T, 'code', 'exopipe_ops')
    os.makedirs(os.path.join(root, 'tess'), exist_ok=True)
    open(os.path.join(root, 'build_i14_pages_std7.py'), 'w').write(STUB_BUILDER)
    open(os.path.join(root, 'std7_panel.py'), 'w').write('# stub\n')
    open(os.path.join(root, 'p3s3_astrom.py'), 'w').write('# stub\n')
    open(os.path.join(root, 'tess', 'tess_coverage.py'), 'w').write(STUB_TESS)
    for f in ('p3s3_tier_pages_input.py', 'p3s3_merge_review_dir.py', 'classify_transients.py', 'p3s3_stale_panels.py'):
        os.symlink(os.path.join(OPS, f), os.path.join(root, f))
    return root


def make_run(U):
    """A small deep run: V_wb (2 sources, one with a second epoch), V_fwb (1 source), I_wb (1 source)."""
    surv = {'V_wb': [dict(source_id='J0101+0101', best_cand_id='Vn_04h_2025-10-14_Full_0001', best_date='2025-10-14', band='Full',
                          ra='15.3', dec='1.02', best_snr='-9.5', peak_jy_best='0.5', n_det='2', identity_id='J0101+0101',
                          xm_best='', stokes='V'),
                     dict(source_id='J0202+0202', best_cand_id='Vn_05h_2025-10-15_Full_0002', best_date='2025-10-15', band='Full',
                          ra='30.5', dec='2.03', best_snr='7.0', peak_jy_best='0.3', n_det='1', identity_id='J0202+0202',
                          xm_best='', stokes='V')],
            'V_fwb': [dict(source_id='J0101+0101', best_cand_id='Vn_04h_2025-10-14_Full_0001', best_date='2025-10-14', band='Full',
                           ra='15.3', dec='1.02', best_snr='-9.5', peak_jy_best='0.5', n_det='2', identity_id='J0101+0101',
                           xm_best='', stokes='V')],
            'I_wb': [dict(source_id='J0303+0303', best_cand_id='In_06h_2025-10-16_Red_0003', best_date='2025-10-16', band='Red',
                          ra='45.7', dec='3.04', best_snr='12.0', peak_jy_best='1.1', n_det='1', identity_id='J0303+0303',
                          xm_best='', stokes='I')]}
    for K, rows in surv.items():
        write_csv(f'{U}/source_catalogs_{K}/{rows[0]["band"]}_sources_survivors.csv', [{k: v for k, v in r.items() if k != 'stokes'} for r in rows])
    write_csv(f'{U}/source_catalogs_V_wb/Full_source_members.csv',
              [dict(source_id='J0101+0101', band='Full', cand_id='Vn_04h_2025-10-14_Full_0001', det_date='2025-10-14',
                    det_ra='15.3', det_dec='1.02', det_snr='-9.5'),
               dict(source_id='J0101+0101', band='Full', cand_id='Vn_07h_2025-10-20_Full_0009', det_date='2025-10-20',
                    det_ra='15.31', det_dec='1.01', det_snr='-6.1')])
    write_csv(f'{U}/master_catalog.csv',
              [dict(cand_id='Vn_04h_2025-10-14_Full_0001', fp_prediction='not-FP', stokes='V', lst='04h', band='Full',
                    date='2025-10-14', ra='15.3', dec='1.02', size_beams='1.1', size_flag='', axis_ratio='1.2', conform_note=''),
               dict(cand_id='Vn_05h_2025-10-15_Full_0002', fp_prediction='marginal', stokes='V', lst='05h', band='Full',
                    date='2025-10-15', ra='30.5', dec='2.03', size_beams='', size_flag='', axis_ratio='',
                    conform_note='table-exempt: pulsar parent|other'),
               dict(cand_id='In_06h_2025-10-16_Red_0003', fp_prediction='', stokes='I', lst='06h', band='Red', date='2025-10-16',
                    ra='45.7', dec='3.04', size_beams='', size_flag='', axis_ratio='', conform_note='')])
    union = [dict(r, stokes=K[0]) for K in ('V_wb', 'I_wb') for r in surv[K]]
    write_csv(f'{U}/source_catalogs/Full_sources_survivors.csv', [r for r in union if r['band'] == 'Full'])
    write_csv(f'{U}/source_catalogs/Red_sources_survivors.csv', [r for r in union if r['band'] == 'Red'])
    write_csv(f'{U}/source_catalogs/localizations.csv', [dict(identity_id='J0101+0101', ra='15.3', dec='1.02', err_arcsec='20.0', n_det='2')])
    write_csv(f'{U}/source_catalogs/localization_offsets.csv',
              [dict(cand_id='Vn_04h_2025-10-14_Full_0001', identity_id='J0101+0101', sep_arcsec='3.0', sep_beams='0.1', offset_pct='20')])
    write_csv(f'{U}/frame_times.csv', [dict(stokes='V', lst='04h', band='Full', date='2025-10-14', date_obs='2025-10-14T04:00:00',
                                            date_end='2025-10-14T05:00:00')])
    os.makedirs(f'{U}/localization_figs', exist_ok=True)
    from PIL import Image
    Image.new('RGBA', (600, 400)).save(f'{U}/localization_figs/J0101+0101.png')


def cli(out, *extra, env=None):
    stub = os.path.join(T, 'code', 'exopipe_ops')
    cmd = [PY, '-m', 'exopipe.phase3', 'pages', '--tier', 'deep', '--run', 'T1', '--out', out, '--cores', 'none',
           '--legacy-root', f'ops={stub}', '--deep-parent-dir', os.path.join(T, 'parents'), '--shards', '2',
           '--set', 'pages.MIRROR_CHECK=False'] + list(extra)
    return sh(cmd, env=env)


def rec(out, unit):
    p = os.path.join(out, '_records', 'pages', f'{unit}.json')
    return json.load(open(p)) if os.path.exists(p) else None


# ---------------------------------------------------------------------------------------------------------------------

def test_heredoc_port_byte_identical():
    """lib/pages/pages_input.singles == the production heredoc of p3s3_pass.sh:137-169 on the same run, byte for byte."""
    from exopipe.phase3.lib.pages import pages_input as PI
    src = open(os.path.join(OPS, 'p3s3_pass.sh')).read()
    body = src.split("<<'PYP'", 1)[1].split('\nPYP\n', 1)[0].split('\n', 1)[1]
    body = re.sub(r'import os; U=f"/data07/gh/phase3/transients/Run_\{os\.environ\.get\(\'P3S_LABEL\',\'P3S3\'\)\}"',
                  'import os; U=os.environ["TEST_U"]', body)
    assert 'TEST_U' in body, 'heredoc U line not found - the production heredoc changed: re-port'
    a, b = os.path.join(T, 'hd_a', 'Run_T1'), os.path.join(T, 'hd_b', 'Run_T1')
    make_run(a)
    shutil.copytree(a, b)
    hd = os.path.join(T, 'heredoc.py')
    open(hd, 'w').write(body)
    env = dict(os.environ, TEST_U=a, P3S_LABEL='T1')
    r = subprocess.run([PY, hd], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert r.returncode == 0, r.stdout
    PI.singles(b, 'T1')
    for K in PI.SINGLES_SETS:
        fa, fb = f'{a}/source_catalogs/pages_input_{K}.csv', f'{b}/source_catalogs/pages_input_{K}.csv'
        assert open(fa, 'rb').read() == open(fb, 'rb').read(), f'{K}: port differs from the heredoc'
    print('PASS heredoc port byte-identical (4 sets)')


def test_deep_chain_cli():
    from exopipe.phase3.core import validate
    out = os.path.join(T, 'out')
    U = os.path.join(out, 'Run_T1')
    make_run(U)
    os.makedirs(os.path.join(T, 'parents'), exist_ok=True)
    env = dict(os.environ, P3S3_TIERS='V_wb', P3S_MERGE_STOKES_KEY='1', P3S_LABEL='WRONG')   # strays the step must scrub
    rc, o = cli(out, '--stages', 'tess,input,build,merge', '--sets', 'V_wb,I_wb,V_fwb', env=env)
    assert rc == 0, o
    for unit in ('T1:tess', 'T1:input:V_wb', 'T1:input:I_wb', 'T1:input:V_fwb', 'T1:build:V_wb', 'T1:build:I_wb',
                 'T1:build:V_fwb', 'T1:merge'):
        r = rec(out, unit)
        assert r and r['status'] == 'done', (unit, r and (r['status'], r['reason']))
    t = rec(out, 'T1:tess')      # the tool's own counts (its summary line, not the log's last), tested against the file
    rows = [x for x in open(f'{U}/tess_coverage.csv') if not x.startswith('#')][1:]
    assert rows and t['meta']['tess_coverage'] == {'written': len(rows), 'left_out': 0}, t['meta']
    b = rec(out, 'T1:build:V_wb')
    assert b['meta']['rendered'] == 3 and b['meta']['kept_unchanged'] == 0, b['meta']
    assert len(b['planned']) == 3 + 1 + 1, b['planned']          # 3 panels (one member epoch), 1 index, 1 queue
    envs = [json.load(open(p)) for p in glob.glob(f'{U}/_stub_env_pages_input_V_wb.csv_*.json')]
    assert envs and all(e.get('P3S_LABEL') == 'T1' and 'P3S3_TIERS' not in e and 'P3S_MERGE_STOKES_KEY' not in e
                        and e.get('P3_SORT_SNR') == '1' and e.get('P3_CADENCE') == 'deep' and e.get('P3S3_PASS_T0')
                        and e.get('P3_PARENT_DIR') for e in envs), envs
    assert os.path.exists(f'{U}/judgements/queue_p3s3_V_wb.txt') and not os.path.exists(f'{U}/judgements/queue_i14.txt')
    assert os.path.exists(f'{U}/judgements/queue_p3s3_V_fwb_raw.txt')
    assert os.path.exists(f'{U}/source_catalogs/Full_pages_index_V_fwb.csv')
    fork = list(csv.DictReader(open(f'{U}/source_catalogs/pages_input_V_fwb.csv')))
    assert fork and fork[0]['label'] == 'multiples fork' and fork[0]['run'] == 'T1' and fork[0]['identity_tiers'] == 'V_fwb'
    merged = {r['source_id']: r['review_dir'] for r in csv.DictReader(open(f'{U}/source_catalogs/Full_sources_survivors.csv'))}
    assert merged['J0101+0101'].startswith('candidates/I/J0101+0101_04h_2025-10-14_Full'), merged
    m = rec(out, 'T1:merge')
    assert all(t['passed'] for t in m['tests']), [t for t in m['tests'] if not t['passed']]
    # every recorded test of every unit passed (content tests ran on every output)
    for p in glob.glob(f'{out}/_records/pages/*.json'):
        r = json.load(open(p))
        assert not [t for t in r.get('tests', []) if not t['passed'] and not t.get('waived')], (p, r['tests'])
    # M14 in the shared layout (production behaviour): the V_fwb page of J0101+0101 has the same page id and rank as its
    # V_wb page, so the V_fwb build overwrote the V_wb panel file; the next V_wb build renders that one page again
    rc, o = cli(out, '--stages', 'input,build', '--sets', 'V_wb')
    assert rc == 0, o
    assert rec(out, 'T1:build:V_wb')['meta']['rendered'] == 1, rec(out, 'T1:build:V_wb')['meta']
    # incremental: nothing changed -> 0 rendered, 3 kept
    rc, o = cli(out, '--stages', 'input,build', '--sets', 'V_wb')
    assert rc == 0, o
    b2 = rec(out, 'T1:build:V_wb')
    assert b2['meta']['rendered'] == 0 and b2['meta']['kept_unchanged'] == 3, b2['meta']
    # one row changes -> exactly that page re-renders
    p = f'{U}/source_catalogs_V_wb/Full_sources_survivors.csv'
    rows = list(csv.DictReader(open(p)))
    rows[1]['peak_jy_best'] = '0.31'
    write_csv(p, rows)
    rc, o = cli(out, '--stages', 'input,build', '--sets', 'V_wb')
    assert rc == 0, o
    b3 = rec(out, 'T1:build:V_wb')
    assert b3['meta']['rendered'] == 1 and b3['meta']['kept_unchanged'] == 2, b3['meta']
    # --resume with nothing changed: the units are kept - unless the worktree is dirty (core/record: a record written from a
    # dirty tree is never resumed; other agents edit the shared worktree during the window)
    rc, o = cli(out, '--stages', 'input,build', '--sets', 'V_wb', '--resume')
    if DIRTY:
        assert rc == 0 and 'skipped-valid' not in o, o
        print('  (worktree dirty: core never resumes a dirty-tree record - checked that nothing was kept)')
    else:
        assert rc == 0 and 'skipped-valid 2' in o, o
    # --full: every page renders
    rc, o = cli(out, '--stages', 'build', '--sets', 'V_wb', '--full')
    assert rc == 0, o
    assert rec(out, 'T1:build:V_wb')['meta']['rendered'] == 3
    # --epochs (an added night) is the overlay's (tests/test_deep_added_nights.py): it narrows no stage of the run's own pages
    rc, o = cli(out, '--stages', 'build', '--sets', 'V_wb', '--epochs', '07h_2025-10-20', '--fresh')
    assert rc == 2 and 'do not give --stages, --sets' in o, o
    print('PASS deep chain through the CLI (tess, input, build, merge; incremental 0 / 1 / full / resume; env scrub)')
    return out


def test_dry_run_and_refusals(out):
    U = os.path.join(out, 'Run_T1')
    before = sorted(os.listdir(os.path.join(out, '_records', 'pages')))
    rc, o = cli(out, '--dry-run', '--sets', 'V_wb')
    assert rc == 0 and 'DRY RUN' in o and 'planned panels' in o, o
    assert sorted(os.listdir(os.path.join(out, '_records', 'pages'))) == before
    # P1: no --run
    rc, o = sh([PY, '-m', 'exopipe.phase3', 'pages', '--tier', 'deep', '--out', out, '--cores', 'none'])
    assert rc == 2 and 'P1' in o, o
    # protected (mirror) key
    rc, o = cli(out, '--stages', 'build', '--set', 'pages.PNG_DPI=100')
    assert rc == 2 and 'PROTECTED' in o, o
    # P4: localization tables missing
    lo = f'{U}/source_catalogs/localizations.csv'
    os.rename(lo, lo + '.x')
    rc, o = cli(out, '--stages', 'build', '--sets', 'V_wb')
    os.rename(lo + '.x', lo)
    assert rc == 2 and 'P4' in json.dumps(rec(out, 'T1:build:V_wb')), o
    # P2: build of a set whose input record does not exist
    out2 = os.path.join(T, 'out2')
    make_run(os.path.join(out2, 'Run_T1'))
    rc, o = cli(out2, '--stages', 'build', '--sets', 'V_wb')
    assert rc == 2 and 'P2' in rec(out2, 'T1:build:V_wb')['reason'], o
    print('PASS dry run writes nothing; P1, protected key, P4, P2 refuse (exit 2)')


def test_review_fixes_resume_identity(src_out):
    """Review fixes 2026-10-13: (1) shared layout - under --resume the build units are kept all together or not at all (one
    P3S3_PASS_T0 for every set rendered; build_i14:978-987 deletes older same-key panels); (2) the build environment
    (P3_PARENT_DIR) is resume identity; (3) a partial (--cells) record never stands for the full set; (4) a --dry-run with
    --from-run plans from the source run (no false P6 / P4)."""
    from exopipe.phase3.lib.pages import tier_deep as TD, common as CM
    out = os.path.join(T, 'out_resume')
    U = os.path.join(out, 'Run_T1')
    make_run(U)
    rc, o = cli(out, '--stages', 'input,build', '--sets', 'V_wb,V_fwb')
    assert rc == 0, o
    assert rec(out, 'T1:build:V_wb')['meta']['build_env']['P3_PARENT_DIR'] == os.path.join(T, 'parents')
    # the decision logic in process (the core part of resume - record done, inputs, code, config, outputs - is stubbed, so
    # the test does not depend on a clean worktree): a stub context of the CLI run above
    c = TD.Ctx()
    c.U, c.label, c.sets, c.layout, c.full, c.only, c.cells = U, 'T1', ['V_wb', 'V_fwb'], 'shared', False, None, None
    c.t0, c.parent, c.roots_map, c.coadd_root = int(time.time()), os.path.join(T, 'parents'), CM.CFG().pages.MASTER_ROOTS_MAP, None

    class _Run:
        resume, fresh, out_root = True, False, out
    keep_core = {'T1:build:V_wb', 'T1:build:V_fwb'}
    real = CM.resume_skip
    CM.resume_skip = lambda run, name, enabled=None: ((True, 'core ok') if (run.resume if enabled is None else enabled)
                                                      and name in keep_core else (False, 'core says no'))
    try:
        # nothing changed: both sets kept, no withholding
        TD.shared_resume_guard(c, _Run())
        assert c.build_resume is None and TD.build_resume(c, _Run(), 'V_wb')[0] and TD.build_resume(c, _Run(), 'V_fwb')[0]
        # (1) V_fwb must render (its core resume fails) -> resume withheld for every build unit, V_wb rebuilt too
        keep_core.discard('T1:build:V_fwb')
        TD.shared_resume_guard(c, _Run())
        assert c.build_resume is False and 'V_fwb must render' in c.resume_withheld, c.resume_withheld
        assert not TD.build_resume(c, _Run(), 'V_wb')[0]
        # ... but not in the per-set layout (no shared directories)
        c.layout = 'per-set'
        TD.shared_resume_guard(c, _Run())
        assert c.build_resume is None and TD.build_resume(c, _Run(), 'V_wb')[0]
        c.layout = 'shared'
        # a set that would not render (no pages-input row: NO-INPUT) does not withhold the others
        pin = f'{U}/source_catalogs/pages_input_V_fwb.csv'
        os.rename(pin, pin + '.x')
        TD.shared_resume_guard(c, _Run())
        os.rename(pin + '.x', pin)
        assert c.build_resume is None, c.resume_withheld
        keep_core.add('T1:build:V_fwb')
        # (2) a new parent snapshot (P3_PARENT_DIR) is not resumed
        c.build_resume = None
        c.parent = os.path.join(T, 'parents2')
        ok, why = TD.build_resume(c, _Run(), 'V_wb')
        assert not ok and 'environment' in why, why
        c.parent = os.path.join(T, 'parents')
        # --full and partial runs never resume
        c.full = True
        assert not TD.build_resume(c, _Run(), 'V_wb')[0]
        c.full = False
    finally:
        CM.resume_skip = real
    # (3) a partial re-render (--cells) record does not stand for the full set
    rc, o = cli(out, '--stages', 'build', '--sets', 'V_wb', '--cells', '05h_Full')
    assert rc == 0 and rec(out, 'T1:build:V_wb')['meta']['partial'] is True, o
    CM.resume_skip = lambda run, name, enabled=None: (True, 'core ok')
    try:
        ok, why = TD.build_resume(c, _Run(), 'V_wb')
        assert not ok and 'partial' in why, why
    finally:
        CM.resume_skip = real
    # (4) dry run with --from-run: planned from the source run, no false refusal, nothing written
    out4 = os.path.join(T, 'out_dry_from')
    rc, o = cli(out4, '--dry-run', '--from-run', os.path.join(src_out, 'Run_T1'), '--sets', 'V_wb')
    assert rc == 0 and 'inputs planned from the --from-run source' in o and 'WOULD REFUSE' not in o, o
    assert not os.path.exists(out4), 'dry run wrote under --out'
    print('PASS review fixes: shared-layout resume all-or-nothing, build env + partial records not resumed, dry run '
          'from --from-run')


def test_review_fixes_sublst_gates():
    """Review fixes 2026-10-13: P16 frozen-tree manifest parsed as `sha256sum -c` (no properly formatted line refuses; the
    binary '*' marker verifies; a changed file refuses); P17 place target from the site REVIEW_HOST only."""
    import hashlib
    from exopipe.phase3.lib.pages import tier_sublst as TS
    tree = os.path.join(T, 'frz', '14h_X')
    for d in ('exopipe_ops', 'clv15'):
        os.makedirs(os.path.join(tree, d))
    f = os.path.join(tree, 'exopipe_ops', 'a.py')
    open(f, 'w').write('x = 1\n')
    open(os.path.join(tree, 'FROZEN.ok'), 'w').write('ok\n')
    roots = {'ops': os.path.join(tree, 'exopipe_ops'), 'clv15': os.path.join(tree, 'clv15')}
    man = os.path.join(tree, 'MANIFEST.sha256')
    h = hashlib.sha256(b'x = 1\n').hexdigest()
    for text, ok in (('', False), ('not a checksum line\n', False), (f'{h}  exopipe_ops/a.py\n', True),
                     (f'{h} *exopipe_ops/a.py\n', True), (f'{"0" * 64}  exopipe_ops/a.py\n', False)):
        open(man, 'w').write(text)
        t, why = TS.frozen_tree(roots)
        assert bool(t) == ok, (text, t, why)
    from exopipe.phase3.config import CFG

    class _C:
        place_target = None
    had = 'REVIEW_HOST' in vars(CFG.site)
    old = getattr(CFG.site, 'REVIEW_HOST', None)
    try:
        if had:
            delattr(CFG.site, 'REVIEW_HOST')
        tgt, why = TS.place_target(_C(), '/x/Run_SLST14B')
        assert tgt is None and 'REVIEW_HOST' in why, (tgt, why)
        CFG.site.REVIEW_HOST = 'reviewhost'
        tgt, why = TS.place_target(_C(), '/x/Run_SLST14B')
        assert tgt == 'reviewhost:/data07/gh/phase3/transients/Run_SLST14B/', tgt
    finally:
        if had:
            CFG.site.REVIEW_HOST = old
        elif 'REVIEW_HOST' in vars(CFG.site):
            delattr(CFG.site, 'REVIEW_HOST')
    assert not hasattr(CFG.pages_sublst, 'REVIEW_HOST'), 'host name back in config'
    print('PASS review fixes: P16 manifest as sha256sum -c (empty / malformed / changed refuse, * marker verifies); P17 '
          'target from the site REVIEW_HOST')


def test_m14_per_set():
    out = os.path.join(T, 'out_m14')
    U = os.path.join(out, 'Run_T1')
    make_run(U)
    rc, o = cli(out, '--stages', 'input,build,merge', '--sets', 'V_wb,I_wb,V_fwb', '--set', 'pages.PANEL_DIR_LAYOUT=per-set',
                '--set', 'pages.DEEP_MERGE=keyed')
    assert rc == 0, o
    assert glob.glob(f'{U}/candidates/V_wb/J0101+0101_*/*.png') and glob.glob(f'{U}/candidates/V_fwb/J0101+0101_*/*.png')
    assert not glob.glob(f'{U}/candidates/I/*'), 'per-set layout wrote into candidates/I'
    idx = list(csv.DictReader(open(f'{U}/source_catalogs/Full_pages_index_V.csv')))
    assert all(r['review_dir'].startswith('candidates/V_wb/') for r in idx), idx
    merged = {(r['source_id'], r['stokes']): r['review_dir'] for r in csv.DictReader(open(f'{U}/source_catalogs/Full_sources_survivors.csv'))}
    assert merged[('J0101+0101', 'V')].startswith('candidates/V_wb/'), merged
    print('PASS M14 per-set layout (candidates/<K>/), index rewritten, keyed merge, fork index kept apart')


def test_fork_rows_equal_real_script():
    from exopipe.phase3.lib.pages import pages_input as PI
    U = os.path.join(T, 'out', 'Run_T1')
    got = list(csv.DictReader(open(f'{U}/source_catalogs/pages_input_V_fwb.csv')))
    exp, _ = PI.fork_rows(U, 'V_fwb', 'multiples fork', 'T1')
    assert [dict(r) for r in got] == [{k: str(v) for k, v in r.items()} for r in exp]
    print('PASS fork rows recomputed = real p3s3_tier_pages_input.py output')


def test_mirror_drift():
    from exopipe.phase3.lib.pages import mirror, common
    d = os.path.join(T, 'drift', 'exopipe_ops')
    os.makedirs(d)
    src = open(os.path.join(OPS, 'build_i14_pages_std7.py')).read()
    assert 'dpi=110' in src
    open(os.path.join(d, 'build_i14_pages_std7.py'), 'w').write(src.replace('fig.savefig(_png, dpi=110)', 'fig.savefig(_png, dpi=100)'))
    res = mirror.check({'ops': d, 'clv15': '/lustre/gh/main/clv15'}, ['build_i14_pages_std7.py'])
    bad = [r for r in res if not r['ok']]
    assert any(r['key'] == 'pages.PNG_DPI' for r in bad), bad
    live = mirror.check(common.legacy_roots())
    assert all(r['ok'] for r in live), [r for r in live if not r['ok']]
    print(f'PASS mirror drift detected; {len(live)} live anchors agree with config')


def test_negative_content_tests():
    from exopipe.phase3.core import validate
    from PIL import Image
    d = os.path.join(T, 'neg', 'Run_X', 'candidates', 'I', 'J0000+0000_04h_2025-10-14_Full')
    os.makedirs(d)
    p = os.path.join(d, 'rank0001_04h_2025-10-14_Full.png')
    Image.new('RGBA', (100, 100)).save(p)
    res = {r['name']: r for r in validate.run('review_page', p, tier='deep')}
    assert not res['review_page.decodes']['passed'] and not res['review_page.sidecar']['passed']
    q = os.path.join(T, 'neg', 'q.txt')
    open(q, 'w').write('J1\nJ2\n')
    assert not all(r['passed'] for r in validate.run('review_queue', q))
    s = os.path.join(T, 'neg', 'Run_X', 'source_catalogs', 'Full_sources_survivors.csv')
    write_csv(s, [dict(source_id='J0000+0000', band='Full', best_date='2025-10-14', ra='1', review_dir='')])
    from exopipe.phase3.lib.pages import common
    pre = common.digest_without(s, 'review_dir')
    write_csv(s, [dict(source_id='J0000+0000', band='Full', best_date='2025-10-14', ra='2',
                       review_dir='candidates/I/J0000+0000_04h_2025-10-14_Full')])
    r = validate.run('survivors_review_dir', s, pre_digest=pre)
    assert not r[0]['passed'] and 'other than review_dir' in r[0]['detail'], r
    print('PASS negative content tests (wrong panel size, missing sidecar, queue without header, survivors column changed)')


def test_snapshot_views_rule():
    """snapshot_page_run's per-(Stokes, tier) views rule on a synthetic batch: production writes n_det = every detection of the
    identity in that Stokes and tier and n_det_tier = its panelled ones (clv15 phase3_snapshot_pages.py:604, :614, :722), so a
    view row with n_det > n_det_tier passes (the old rule n_det = n_det_tier refused it); n_det < n_det_tier, or an n_det_tier
    other than the identity's detections.csv rows in its page directories of the view, fails."""
    from exopipe.phase3.core import validate
    R = os.path.join(T, 'views', 'Run_SNAPBTEST_20261102')
    os.makedirs(R)
    open(os.path.join(R, 'missing_panels.csv'), 'w').close()
    dcols = ['lst', 'date', 'cand_id', 'ra', 'dec', 'pos_err_stat_arcsec', 'pos_err_arcsec']
    for band, n in (('23MHz', 3), ('27MHz', 2)):                    # 5 panelled detections of J0001+0001 in the V 10-s view
        write_csv(os.path.join(R, 'candidates', 'V', f'J0001+0001_{band}', 'detections.csv'),
                  [dict(lst='04h', date='2025-01-01', cand_id=f'c{band}{i}', ra='10.0', dec='1.0', pos_err_stat_arcsec='30',
                        pos_err_arcsec='60') for i in range(n)], dcols)
    view = os.path.join(R, 'source_catalogs_V_10s')

    def views(n_det, n_det_tier):
        for band in ('23MHz', '27MHz'):
            write_csv(os.path.join(view, f'{band}_sources_survivors.csv'),
                      [dict(identity_id='J0001+0001', review_dir=f'candidates/V/J0001+0001_{band}', ra='10.0',
                            n_det=str(n_det), n_det_tier=str(n_det_tier))])
        return validate.run('snapshot_page_run', R)[0]
    r = views(12, 5)
    assert r['passed'], r
    r = views(4, 5)
    assert not r['passed'] and 'n_det < n_det_tier' in r['detail'], r
    r = views(12, 6)
    assert not r['passed'] and 'differs from the detections.csv rows' in r['detail'], r
    print('PASS snapshot_page_run views: n_det >= n_det_tier and n_det_tier = the panelled detections (12 >= 5 passes; '
          '4 < 5 and 6 != 5 panelled fail)')


SNAP_REVIEW = '/data07/gh/phase3/snapshot_search/review'


def current_snapshot_runs():
    """(combined view, batch run, a page of the view) the review hub serves now for the snapshot tier (read only): the hub
    registry's Stokes V 10-sec run (status.REGISTRY_FILE under serve.HUB_DIR, status.REGISTRY_KEYS) and, when it is a combined
    view (combined_view_summary.json), the one of its 'batches' with the smallest master catalogue (the cheapest to read whole -
    a batch tree is read whole); a served run that is no combined view is the batch, with no view. A registry without that run,
    or a view naming no batch here, FAILS (AssertionError, never skipped); a file removed or rewritten while it is read is
    tried once more, then fails clearly."""
    last = None
    for attempt in (1, 2):
        try:
            return _snapshot_runs_now()
        except (OSError, ValueError) as e:
            last = e
            time.sleep(1)
    raise AssertionError(f'the served snapshot products could not be resolved, twice (a file removed or rewritten while read?): '
                         f'{type(last).__name__}: {last}')


def _snapshot_runs_now():
    from exopipe.phase3.config import CFG
    reg_p = CFG.status.REGISTRY_FILE.format(hub=CFG.serve.HUB_DIR)
    with open(reg_p) as fh:
        reg = json.load(fh)
    from exopipe.phase3.lib.status.steps_common import served_row
    key, row = served_row(reg, 'V', CFG.status.REGISTRY_KEYS['snapshot'][-1])   # the '-comb' row when live, as the hub serves
    try:
        run = row['run']
    except (KeyError, TypeError):
        raise AssertionError(f'{reg_p} names no Stokes V {key!r} run: the served snapshot products cannot be sampled')
    view = os.path.join(SNAP_REVIEW, run)
    if not os.path.isdir(view):
        raise AssertionError(f'the registry\'s Stokes V {key} run {view} does not exist')
    summ = os.path.join(view, 'combined_view_summary.json')
    if not os.path.isfile(summ):
        return None, view, None
    with open(summ) as fh:
        tags = json.load(fh).get('batches', [])
    runs = []
    for tag in tags:
        hit = [d for d in glob.glob(os.path.join(SNAP_REVIEW, f'Run_SNAP{tag}_*'))
               if re.fullmatch(rf'Run_SNAP{re.escape(tag)}_\d{{8}}', os.path.basename(d))
               and os.path.isfile(os.path.join(d, 'master_catalog.csv'))]
        if len(hit) == 1:                      # the view names a batch by its tag (Run_SNAP<tag>_<date>); two dates: not sampled
            runs.append(hit[0])
    if not runs:
        raise AssertionError(f'{summ} names no batch run under {SNAP_REVIEW} ({len(tags)} tags)')
    batch = min(runs, key=lambda d: (os.path.getsize(os.path.join(d, 'master_catalog.csv')), d))
    page = None                                # one page of the view, from its own catalogue (review_dir, as the server reads it)
    for p in sorted(glob.glob(os.path.join(view, 'source_catalogs_V_10s', '*_sources_survivors.csv')), key=os.path.getsize)[:1]:
        with open(p, newline='') as fh:
            row = next(csv.DictReader(fh), None)
        if row and row.get('review_dir'):
            page = (sorted(glob.glob(os.path.join(view, glob.escape(row['review_dir']), 'rank*.png'))) or [None])[0]
    return view, batch, page


# Known conditions of the production products sampled below: a FAIL is expected only when its (content test, product path
# relative to /data07/gh/phase3 - a prefix, detail pattern) is listed here with its defect id; any other FAIL fails the
# test. A listed entry that no longer fails is printed (XPASS) for removal. Ids without a ledger row are marked.
EXPECTED_FAILURES = (
    # the combined view built 2026-10-26: page directories hold both tiers (the 1-min pass wrote into the 10-s directories);
    # fixed in the builder for the next view (5b8b8ff); clv15 fix_ledger.csv
    ('DEFECT-SNAPCOMB-PAGE-DIRS-HOLD-BOTH-TIERS-20261031', 'review_page.name_parses',
     'snapshot_search/review/Run_SNAPCOMB_20261026/', r'panel token \S+1min vs directory band'),
    # NO LEDGER ROW (proposed id): page folders of the 2026-10-14 pass that no current catalogue of Run_P3S5 references (the
    # identity J0832+2918 is J0832+2920 now) keep their panels of page code aa88d1b8ab021b15 - the stale-panel stage cleans
    # only folders a build wrote; the served pages (sampled below from the page indexes) carry the current code
    ('FINDING-P3S5-UNREFERENCED-PAGE-FOLDERS-OF-20261014-KEPT', 'review_page.sidecar',
     'transients/Run_P3S5/candidates/I/J2215+5136_00h_2025-09-06_Full/', r'\(stale page\)'),
    ('FINDING-P3S5-UNREFERENCED-PAGE-FOLDERS-OF-20261014-KEPT', 'review_page.sidecar',
     'transients/Run_P3S5/candidates/I/J0832+2918_08h_2025-01-10_Full/', r'\(stale page\)'),
    # NO LEDGER ROW (proposed id): p8791 / p8792 still serve the stratified judging queues of 2026-10-08; the deep views
    # were rebuilt since (2026-10-31), and 53 of the 66 Stokes V queue ids are no page of the current view
    ('FINDING-P3S5-STRAT-QUEUES-OF-20261008-PREDATE-THE-VIEWS', 'strat_queue.strat_rows',
     'transients/Run_P3S5/judgements/queue_strat_V.txt', r'ids not pages of the Stokes V view'),
)


def _expected_failure(name, rel, detail):
    """The index of the EXPECTED_FAILURES entry that covers this FAIL, or None."""
    for i, (_id, test, prefix, pat) in enumerate(EXPECTED_FAILURES):
        if name == test and rel.startswith(prefix) and re.search(pat, detail):
            return i
    return None


def prepped_from(U):
    """(the catalog directory prep read for the version the sub-LST page run pointer ``U`` serves, the record that
    names it): the cat_dir (tier_sublst.catalog_read) of the sublst_page_run output of the done place unit record whose
    run_version output is that version's VERSION.json, under the out roots a place writes its records in
    (pages.PRODUCTION_OUT['sublst'], the pages of a night's NIGHT_OUT); (None, why) when no record names the version."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.pages import tier_sublst as TS
    unit = re.search(r'Run_SLST(\d\d)', os.path.basename(U.rstrip('/'))).group(1) + 'h:place'
    vj = os.path.join(os.path.dirname(os.path.realpath(U)), 'VERSION.json')
    for out in (CFG.pages.PRODUCTION_OUT['sublst'], TS.night_root()):
        rec = record.load_record(out, 'pages', unit) or {}
        outs = [o for o in rec.get('outputs') or [] if isinstance(o, dict)]
        if rec.get('status') == 'done' and any(o.get('class') == 'run_version'
                                               and os.path.realpath(o.get('path') or '/') == vj for o in outs):
            cats = {(o.get('ctx') or {}).get('cat_dir') for o in outs if o.get('class') == 'sublst_page_run'}
            if len(cats) == 1 and None not in cats:
                return cats.pop(), record.record_path(out, 'pages', unit)
            return None, f'{record.record_path(out, "pages", unit)} names {sorted(map(str, cats))} as its catalog'
    return None, f'no done {unit} record under {CFG.pages.PRODUCTION_OUT["sublst"]} or {TS.night_root()} names {vj}'


def test_real_products_read_only():
    """The content tests on existing production products (read only). Results printed; every FAIL must be a known defect
    listed in EXPECTED_FAILURES (keyed by its defect id) - any other FAIL, or a test that raised, fails."""
    from exopipe.phase3.core import validate
    P5 = '/data07/gh/phase3/transients/Run_P3S5'
    items = []
    if os.path.isdir(P5):
        d = f'{P5}/candidates/I/J2215+5136_00h_2025-09-06_Full'
        items += [('review_page', f'{d}/rank0005_00h_2025-09-06_Full.png'), ('review_page', f'{d}/rank0007_00h_2025-09-06_Full.png')]
        items += [('review_page', p) for p in sorted(glob.glob(f'{P5}/candidates/I/J0832+2918_08h_2025-01-10_Full/rank*.png'))[:1]]
        items += [('page_index', f'{P5}/source_catalogs/Full_pages_index_V.csv'),
                  ('page_index', f'{P5}/source_catalogs/Full_pages_index_V_fwb.csv'),
                  ('review_queue', f'{P5}/judgements/queue_p3s3_V_fwb_raw.txt'),
                  ('review_queue', f'{P5}/judgements/queue_p3s3_V_wb.txt'),
                  ('pages_input', f'{P5}/source_catalogs/pages_input_V_fwb.csv'),
                  ('pages_input', f'{P5}/source_catalogs/pages_input_V_wb.csv'),
                  ('survivors_review_dir', f'{P5}/source_catalogs/Full_sources_survivors.csv'),
                  ('tess_coverage', f'{P5}/tess_coverage.csv'),
                  ('strat_queue', f'{P5}/judgements/queue_strat_V.txt')]
        items += [('astrometry_figure', p) for p in sorted(glob.glob(f'{P5}/localization_figs/*.png'))[:1]]
        for idx in ('Full_pages_index_I.csv', 'Full_pages_index_V.csv'):       # a SERVED page of each view (its index's review_dir)
            if os.path.exists(f'{P5}/source_catalogs/{idx}'):
                with open(f'{P5}/source_catalogs/{idx}', newline='') as fh:
                    row = next(csv.DictReader(fh), None)
                if row and row.get('review_dir'):
                    items += [('review_page', p) for p in sorted(glob.glob(f'{P5}/{glob.escape(row["review_dir"])}/rank*.png'))[:1]]
    S14 = '/data07/gh/phase3/transients/Run_SLST14B'
    raised, unexpected, seen = [], [], set()
    if os.path.isdir(S14):
        # its copies compared with the catalog prep read for the served version (the review of #286: it was prepped
        # from a frozen catalog, not the hour's catalog under paths.SUBLST_ROOT the content test falls back to)
        cat, how = prepped_from(S14)
        print(f'  {os.path.basename(S14)} served version prepped from: {cat} ({how})' if cat else
              f'  FAIL {os.path.basename(S14)}: the catalog its served version was prepped from is unknown: {how}')
        if cat:
            items.append(('sublst_page_run', S14, dict(cat_dir=cat)))
        else:
            unexpected.append(('sublst_page_run', S14, how))
        items += [('review_queue', f'{S14}/judgements/queue_p3s3_V_sb.txt')]
        items += [('review_page', p) for p in sorted(glob.glob(f'{S14}/candidates/I/*/rank*.png'))[:1]]
        items += [('page_index', p) for p in sorted(glob.glob(f'{S14}/source_catalogs/*_pages_index_V.csv'))[:1]]
    # the snapshot products served NOW (2026-11-02: the fixed sample Run_SNAPB1R_20261004, built 2026-10-06 before the own-error
    # columns and the RA wrap, failed R2 and R7 as an old product): the combined view (queue and a page; its tree is too big to
    # read whole) and one of its batches (every test)
    comb, SN, comb_page = current_snapshot_runs()
    if comb:
        items += [('review_queue', f'{comb}/queue_V_10s.txt')] + ([('review_page', comb_page)] if comb_page else [])
    if SN:
        items += [('snapshot_page_run', SN), ('filter_catalog', f'{SN}/master_catalog.csv'), ('review_queue', f'{SN}/queue_V_10s.txt')]
        items += [('review_page', p) for p in sorted(glob.glob(f'{SN}/candidates/V/*/rank*.png'))[:1]]
    print(f'  snapshot products sampled: combined view {comb and os.path.basename(comb)}, batch {SN and os.path.basename(SN)}')
    for cls, p, *ctx in items:
        if not os.path.exists(p):
            print(f'  SKIP {cls} {p} (absent)')
            continue
        t = time.time()
        rel = os.path.relpath(p, '/data07/gh/phase3')
        for r in validate.run(cls, p, **(ctx[0] if ctx else {})):
            k = None if r['passed'] else _expected_failure(r['name'], rel, str(r['detail']))
            print(f"  {'PASS' if r['passed'] else ('XFAIL' if k is not None else 'FAIL')} {r['name']:36s} "
                  f"{str(r['value'])[:14]:>14} {rel}  {str(r['detail'])[:150]}  ({time.time() - t:.1f}s)"
                  + (f'  [known: {EXPECTED_FAILURES[k][0]}]' if k is not None else ''))
            if 'test raised' in str(r['detail']):
                raised.append((cls, p, r['detail']))
            elif k is not None:
                seen.add(k)
            elif not r['passed']:
                unexpected.append((r['name'], rel, str(r['detail'])[:200]))
    for i, e in enumerate(EXPECTED_FAILURES):
        if i not in seen:
            print(f'  XPASS {e[0]}: {e[1]} on {e[2]} did not fail (fixed, or no longer sampled) - remove the entry once fixed')
    assert not raised, raised
    assert not unexpected, f'{len(unexpected)} content-test FAIL(s) not listed in EXPECTED_FAILURES: {unexpected}'
    print(f'PASS content tests ran on {len(items)} production products; every FAIL is a listed known defect '
          f'({len(seen)} of {len(EXPECTED_FAILURES)} listed entries failed as expected)')


def test_stale_panels(out):
    """exopipe_ops 8826836 mirrored (deep stage 'stale', ops/p3s3_stale_panels.py in place): in the page folders the builds
    wrote, panels older than the EARLIEST recorded build start are moved aside - never deleted - with a sha256 manifest; a
    folder no build wrote is left as it is; a later invocation that runs only the stage uses the recorded build starts, not
    its own; a set with pages but no done build refuses the stage."""
    U = os.path.join(out, 'Run_T1')
    rc, o = cli(out, '--stages', 'input,build', '--sets', 'V_wb,I_wb,V_fwb', '--fresh')
    assert rc == 0, o[-600:]
    time.sleep(1.2)                                    # the next build starts in a later second
    rc, o = cli(out, '--stages', 'build', '--sets', 'I_wb', '--fresh')
    assert rc == 0, o[-600:]
    t0s = {K: rec(out, f'T1:build:{K}')['meta']['pass_t0'] for K in ('V_wb', 'I_wb', 'V_fwb')}
    assert t0s['I_wb'] > t0s['V_wb'] == t0s['V_fwb'], t0s
    folder = next(d for d in sorted(glob.glob(f'{U}/candidates/I/J0101+0101_*/'))
                  if glob.glob(f'{d}rank*.png'))                   # written by the V_wb / V_fwb builds (the earlier start)
    current = sorted(glob.glob(f'{folder}rank*.png'))
    old = time.time() - 86400
    stale = os.path.join(folder, 'rank0099_21h_2025-08-06_Full')
    for ext in ('.png', '.page.json'):
        open(stale + ext, 'w').write('old pass')
        os.utime(stale + ext, (old, old))
    lone = f'{U}/candidates/I/J9999+9999_01h_2025-01-01_Red'
    os.makedirs(lone)
    open(f'{lone}/rank0001_01h_2025-01-01_Red.png', 'w').write('no build wrote this folder')
    os.utime(f'{lone}/rank0001_01h_2025-01-01_Red.png', (old, old))
    rc, o = cli(out, '--stages', 'stale')
    r = rec(out, 'T1:stale')
    assert rc == 0 and r['status'] == 'done', (rc, r and (r['status'], r['reason']), o[-600:])
    T0 = min(t0s.values())
    assert r['meta']['pass_t0'] == T0 and r['meta']['build_pass_t0'] == t0s, r['meta']
    Q = os.path.join(U, 'stale_panels_' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(T0)))
    rel = os.path.relpath(stale, U)
    assert not os.path.exists(stale + '.png') and not os.path.exists(stale + '.page.json'), os.listdir(folder)
    assert os.path.exists(os.path.join(Q, rel + '.png')) and os.path.exists(os.path.join(Q, rel + '.page.json'))
    man = open(os.path.join(Q, 'MANIFEST.sha256')).read().splitlines()
    assert sorted(l.split('  ', 1)[1] for l in man) == sorted([rel + '.png', rel + '.page.json']), man
    assert sorted(glob.glob(f'{folder}rank*.png')) == current, 'a current panel was moved'
    assert os.path.exists(f'{lone}/rank0001_01h_2025-01-01_Red.png'), 'a folder no build wrote was touched'
    assert r['outputs'] and r['outputs'][0]['class'] == 'stale_panels_manifest' and all(t['passed'] for t in r['tests']), r
    from exopipe.phase3.core import validate
    shutil.copy2(os.path.join(Q, rel + '.png'), stale + '.png')                   # a moved panel back in the run ...
    try:
        res = validate.run('stale_panels_manifest', os.path.join(Q, 'MANIFEST.sha256'), run=U)
        assert not all(t['passed'] for t in res) and 'back in the run' in ' '.join(t['detail'] for t in res), res
    finally:
        os.remove(stale + '.png')
    open(os.path.join(Q, rel + '.page.json'), 'a').write('x')                    # ... or a quarantined file changed
    res = validate.run('stale_panels_manifest', os.path.join(Q, 'MANIFEST.sha256'), run=U)
    assert not all(t['passed'] for t in res) and 'sha256 differs' in ' '.join(t['detail'] for t in res), res
    # a set with pages (catalogue folder + pages input) but no build record refuses the stage
    os.makedirs(f'{U}/source_catalogs_I_fwb', exist_ok=True)
    shutil.copy(f'{U}/source_catalogs/pages_input_V_fwb.csv', f'{U}/source_catalogs/pages_input_I_fwb.csv')
    try:
        rc, o = cli(out, '--stages', 'stale')
        r = rec(out, 'T1:stale')
        assert rc == 2 and r['status'] == 'refused' and 'I_fwb (no record)' in r['reason'], (rc, r and r['reason'])
    finally:
        os.remove(f'{U}/source_catalogs/pages_input_I_fwb.csv')
        os.rmdir(f'{U}/source_catalogs_I_fwb')
    print('PASS stale panels (exopipe_ops 8826836): an old panel and its sidecar moved aside under a manifest at the earliest '
          'build start; current panels and a folder no build wrote untouched; a later stage-only invocation uses the recorded '
          'starts; a set with pages and no build refuses')


def test_b30_page_failures():
    """B-30 (a): a missing astrometry figure refuses the deep build (pages_deep.FIGURE_FAILURE 'refuse', ruled) and is
    recorded under the production value 'record'; failed sub-LST page shards likewise (pages_sublst.SHARD_FAILURE)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.pages import tier_sublst as TS
    out = os.path.join(T, 'out_b30')
    U = os.path.join(out, 'Run_T1')
    make_run(U)
    os.remove(f'{U}/localization_figs/J0101+0101.png')            # the one identity with n_det 2 has no figure
    rc, o = cli(out, '--stages', 'tess,input,build', '--sets', 'V_wb')
    b = rec(out, 'T1:build:V_wb')
    assert rc == 2 and b['status'] == 'refused' and 'astrometry figures missing' in b['reason'], (rc, b and b['reason'], o[-400:])
    rc, o = cli(out, '--stages', 'build', '--sets', 'V_wb', '--set', 'pages_deep.FIGURE_FAILURE=record')
    b = rec(out, 'T1:build:V_wb')
    assert rc == 0 and b['status'] == 'done' and b['meta']['figures']['missing'] == 1, (rc, b and b['status'], o[-400:])
    run = record.Run('pages', ['test'], os.path.join(T, 'out_b30_shards'), CFG, dry_run=True)
    bad = [('I_sb', 0, 'build_tenmin_pages.py: exit 1')]
    with run.unit('shards-ruled') as u:
        try:
            TS.shard_failures(u, bad)
            refused = 'no refusal'
        except record.Refusal as e:
            refused = 'page shard(s) failed' in str(e)
    assert refused is True, refused
    CFG.authorize([], out=T)
    CFG.set('pages_sublst.SHARD_FAILURE', 'record')
    try:
        with run.unit('shards-production') as u2:
            TS.shard_failures(u2, bad)
            TS.shard_failures(u2, [])
        # not refused, the failure recorded (this synthetic unit has no outputs, so it ends no-input, not done)
        assert u2.status != 'refused' and any('page shard(s) failed' in n for n in u2.notes), (u2.status, u2.notes)
    finally:
        CFG.reset()
    print('PASS B-30 page failures: a missing astrometry figure / a failed page shard refuses under the ruled value, '
          'recorded under the production value')


def main():
    t0 = time.time()
    if os.path.exists(T):
        shutil.rmtree(T)
    os.makedirs(T)
    failed, ran = [], []

    def run(f, *a):
        """Each test runs whatever an earlier one did (the review of #286: one failure hid the two after it); its
        failure is printed and counted, and the step exits 1 at the end."""
        ran.append(f.__name__)
        try:
            return f(*a)
        except Exception:
            traceback.print_exc()
            print(f'FAIL {f.__name__}')
            failed.append(f.__name__)

    def needs_out(f):                                   # a test of the run test_deep_chain_cli made
        if out is None:
            ran.append(f.__name__)
            print(f'FAIL {f.__name__}: not run, test_deep_chain_cli made no run')
            failed.append(f'{f.__name__} (not run)')
        else:
            run(f, out)
    try:
        make_stub_root()
        run(test_heredoc_port_byte_identical)
        out = run(test_deep_chain_cli)
        run(test_fork_rows_equal_real_script)
        needs_out(test_dry_run_and_refusals)
        needs_out(test_review_fixes_resume_identity)
        run(test_review_fixes_sublst_gates)
        run(test_m14_per_set)
        run(test_mirror_drift)
        run(test_negative_content_tests)
        run(test_snapshot_views_rule)
        run(test_real_products_read_only)
        needs_out(test_stale_panels)
        run(test_b30_page_failures)
    finally:
        shutil.rmtree(T, ignore_errors=True) if not os.environ.get("KEEP_T") else None
    if failed:
        print(f'FAILED {len(failed)} of {len(ran)} tests: {failed} ({time.time() - t0:.0f} s)')
        sys.exit(1)
    print(f'ALL PASS ({len(ran)} tests) in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
