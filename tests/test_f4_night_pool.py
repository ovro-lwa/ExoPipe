#!/usr/bin/env python3
"""F4 (fitted rows on a pixel centre) of a sub-LST PER-HOUR NIGHT PASS at the LST pool, production's F4 scope.

Production had no night pass: its sublst_fit_positions.py fitted the pooled LST catalog, every night at once, and ran
F4 on that pool (:246-250). v2's night pass fits one night's rows, so the module's own F4 (no one-row allowance) would
refuse a night of 36 fitted rows with one chance row on a pixel centre. The night pass now runs the module through
lib/catalog/wraps/fit_positions_night.py (its F4 threshold infinite in that process only, F1-F3 unchanged) into
master_catalog.csv.part, and lib/catalog/tier_sublst.night_fit_pool runs F4 on the fit records of the LST-wide pass, of
every other night appended to it and of this night before the .part replaces master_catalog.csv.

  test_census                 the wrapper's check that the module reads ON_CENTRE_MAX_FRAC as a module global at call
                              time: production's form passes; a second binding, a binding in a function, a global
                              statement, a parameter, a default argument and a main() that does not read it refuse.
                              Where production's module is on this node: the census passes it, and its F4 lines are
                              the stand-in module's
  test_wrapper                through the wrapper the 1-of-36 night passes the module (alone it refuses at F4), the
                              .part is written and master_catalog.csv is untouched; F1 and F3 still refuse; no --out,
                              or --out the module's own input, refuses before the module runs; the module file is
                              unchanged. The module must be pinned (its path-normalized sha1 among the pins; a frozen
                              tree's copy is the live module); --out given twice, or a prefix --o/--ou as well,
                              refuses; the done line carries the module's own ON_CENTRE_PX. Where production's module
                              is on this node: it is pinned in config, and F1 refuses through the wrapper
  test_pool                   night_fit_pool: the 15h 2025-04-08-style case (1 of 36 alone; pool 6 of 4,007) passes, and
                              a 2-of-36 night passes only with the LST-wide pass in the pool; a pooled excess refuses;
                              a missing earlier-night or LST-wide record refuses (meta names it); a stale record, a
                              cand_id in two records or twice in one, and a malformed record (a truncated or long row,
                              a fit_frac_px that is no finite number, no cand_id, not text) refuse; a row exactly
                              ON_CENTRE_PX from a pixel centre is not on it; another pass's record that is not the fit
                              record of its own catalog, or without master_catalog.csv beside it, refuses. The appended
                              nights come from the item's gate record <U>/frozen_state.json, never the grouping
                              directory: a missing, unreadable or other pass's record, or one another run's gate
                              wrote (run_id), refuses; another LST's nights and the night itself (when already grouped)
                              are not pooled twice; a regroup mid-swap (the grouping refused by recorded_inputs) passes
  test_stage_night            st_fitpos of a night pass: the wrapper is called with --out <U>/master_catalog.csv.part,
                              the pins of config; a passing pool replaces master_catalog.csv with the .part and is
                              recorded (meta, note, inputs, the content test's pool records); a refused pool, an error
                              reading the pool and a failed module leave master_catalog.csv untouched and remove the
                              .part and the module's .part.part; the module's px must be catalog_fitpos.ON_CENTRE_PX;
                              the search's px and threshold are not used; the dry form plans the wrapper and the pool
  test_stage_lst_wide         st_fitpos of the LST-wide pass calls the module itself with exactly the arguments it
                              had before (no wrapper, no --out, no record pool)
  test_content_test           the fitted_catalog content test counts F4 on the pool's records when the night pass gives
                              them, on the night's own summary otherwise; as the stage counts (a nan, infinite,
                              truncated or long row fails it; a row at exactly ON_CENTRE_PX is not on a centre)

Data-free (the production-module checks are skipped where the module is absent); scratch under TMPDIR (tempfile):
main() or, under pytest, a module fixture makes and removes it.
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.core import record  # noqa: E402
from exopipe.phase3.lib.catalog import tier_sublst as CS  # noqa: E402
from exopipe.phase3.lib.catalog import grouping_stage as GS  # noqa: E402
from exopipe.phase3.lib.catalog import tests as CT  # noqa: E402
from exopipe.phase3.lib.catalog.wraps import fit_positions_night as W  # noqa: E402

TMP = None
LABEL = 'SLST15B'
PROD = '/lustre/gh/main/exopipe_ops/sublst_fit_positions.py'   # production's module, where this node has it
WRAP = CS.fit_positions_night_runner()

try:
    import pytest
except ImportError:         # run as a script
    pytest = None
if pytest is not None:
    @pytest.fixture(autouse=True, scope='module')
    def _scratch():
        global TMP
        TMP = tempfile.mkdtemp(prefix='test_f4_night_pool_')
        try:
            yield
        finally:
            shutil.rmtree(TMP, ignore_errors=True)


def refuses(fn, *words):
    try:
        fn()
    except record.Refusal as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError(f'no refusal (wanted {words})')


# ---- a data-free stand-in of sublst_fit_positions.py: its constants, arguments, F1/F3 refusals, F4 lines, outputs --
STANDIN = '''#!/usr/bin/env python3
"""stand-in of exopipe_ops sublst_fit_positions.py (tests/test_f4_night_pool.py): the fit is read from each row's
columns frame (missing: F1), kind (F3) and frac (fit_frac_px, '' = not fitted)"""
import argparse, csv, json, os, sys
from multiprocessing import Pool
ON_CENTRE_PX, ON_CENTRE_MAX_FRAC = 0.01, 0.01


def fit_row(r):
    return dict(cand_id=r['cand_id'], pos_kind=r['kind'], fit_frac_px=r['frac'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('U'); ap.add_argument('--search-root', required=True); ap.add_argument('--label', required=True)
    ap.add_argument('--k', action='append'); ap.add_argument('--nproc', type=int, default=16); ap.add_argument('--out')
    a = ap.parse_args()
    U = a.U.rstrip('/')
    src = f'{U}/master_catalog.csv'
    OUT = a.out or src
    with open(src, newline='') as f:
        rows = list(csv.DictReader(f))
    bad_f = [r['cand_id'] for r in rows if r['frame'] == 'missing']
    if bad_f:
        print(f'REFUSED: {len(bad_f)} detection(s) without the frame their search read, e.g.', flush=True)
        sys.exit(1)
    with Pool(2) as pool:
        res = dict(enumerate(pool.map(fit_row, rows)))
    bad = []
    f3 = [res[i]['cand_id'] for i in res if res[i]['pos_kind'] not in ('gaussian', 'template', 'peak')]
    if f3:
        bad.append(f'F3: {len(f3)} row(s), e.g. {f3[:3]}')
    fp = [float(res[i]['fit_frac_px']) for i in res if res[i]['fit_frac_px'] != '']
    on_ctr = sum(1 for x in fp if x < ON_CENTRE_PX)
    frac_on = on_ctr / len(fp) if fp else 0.0
    if fp and frac_on > ON_CENTRE_MAX_FRAC:
        bad.append(f'F4: {on_ctr} of {len(fp)} fitted rows')
    summ = dict(rows=len(rows), fitted_rows=len(fp), fitted_on_pixel_centre=on_ctr, out=OUT, refused=bad)
    print(json.dumps(summ), flush=True)
    if bad:
        print('FIT-POSITIONS-CONTENT-TEST FAIL - catalogue untouched: ' + '; '.join(bad), flush=True)
        sys.exit(1)
    with open(f'{U}/fit_positions_record.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['cand_id', 'fit_frac_px', 'pos_kind'])
        wr.writeheader()
        wr.writerows(res[i] for i in sorted(res))
    with open(f'{U}/fit_positions_summary.json', 'w') as f:
        json.dump(summ, f)
    with open(OUT + '.part', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(list(rows[0]) + ['pos_kind'])
        wr.writerows(list(r.values()) + [res[i]['pos_kind']] for i, r in enumerate(rows))
    os.replace(OUT + '.part', OUT)
    print(f'FIT-POSITIONS-OK {len(rows)} detections -> {OUT}; {len(fp)} fitted, {on_ctr} within {ON_CENTRE_PX} px',
          flush=True)


if __name__ == '__main__':
    main()
'''
F4_LINES = ('    on_ctr = sum(1 for x in fp if x < ON_CENTRE_PX)\n',
            '    frac_on = on_ctr / len(fp) if fp else 0.0\n',
            '    if fp and frac_on > ON_CENTRE_MAX_FRAC:\n')


def standin():
    d = os.path.join(TMP, 'ops')
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, 'sublst_fit_positions.py')
    with open(p, 'w') as f:
        f.write(STANDIN)
    return p


def night_catalog(U, n=36, on=1, kind='gaussian', frame='ok', night='2025-04-08'):
    """A night's master_catalog.csv of n rows, the first ``on`` of them fitted within 0.01 px of a pixel centre."""
    os.makedirs(U, exist_ok=True)
    with open(os.path.join(U, 'master_catalog.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['cand_id', 'lst', 'date', 'frame', 'kind', 'frac'])
        for i in range(n):
            wr.writerow([f'V1_15h_{night}T00_36MHz_{i:04d}', '15h', f'{night}T00', frame if i == 0 else 'ok',
                         kind if i == 0 else 'gaussian', '0.004' if i < on else '0.31'])
    return os.path.join(U, 'master_catalog.csv')


def run_module(target, args, pins=None):
    """``target`` run with ``args``; ``pins``: the wrapper's accepted module sha1s (default: the stand-in's)."""
    env = dict(os.environ)
    env.pop('EXOPIPE3_SITE', None)
    env[W.PINS] = ','.join(pins) if pins is not None else hashlib.sha1(STANDIN.encode()).hexdigest()
    r = subprocess.run([sys.executable, target] + args, capture_output=True, text=True, env=env, timeout=300)
    return r.returncode, r.stdout + r.stderr


def sha1(p):
    with open(p, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()


# ---- the census ----------------------------------------------------------------------------------------------------
def test_census():
    base = 'X = 1\nON_CENTRE_PX, ON_CENTRE_MAX_FRAC = 0.01, 0.01\n\n\ndef main():\n    return 3 > ON_CENTRE_MAX_FRAC\n'
    assert W.census(base) == 2
    assert W.census(STANDIN) == 6
    bad = {
        'bound twice': base + 'ON_CENTRE_MAX_FRAC = 0.02\n',
        'bound in a function': base + 'def f():\n    ON_CENTRE_MAX_FRAC = 0.5\n',
        'a global statement': base + 'def f():\n    global ON_CENTRE_MAX_FRAC\n',
        'a parameter': base + 'def f(ON_CENTRE_MAX_FRAC):\n    pass\n',
        'a default argument': base + 'def f(x=ON_CENTRE_MAX_FRAC):\n    return x\n',
        'a keyword-only default': base + 'def f(*, x=ON_CENTRE_MAX_FRAC):\n    return x\n',
        'main does not read it': base.replace('3 > ON_CENTRE_MAX_FRAC', '3 > 2'),
        'not bound at all': base.replace('ON_CENTRE_PX, ON_CENTRE_MAX_FRAC = 0.01, 0.01', 'ON_CENTRE_PX = 0.01'),
    }
    for what, src in bad.items():
        try:
            W.census(src)
        except W.Refused:
            continue
        raise AssertionError(f'census passed {what}')
    for ln in F4_LINES:
        assert ln in STANDIN, ln
    if os.path.isfile(PROD):
        with open(PROD) as f:
            prod = f.read()
        assert W.census(prod) > 0
        missing = [ln for ln in F4_LINES if ln not in prod]
        assert not missing, f'production\'s F4 lines changed: {missing}'
        print(f'census: production\'s module {PROD} passes (sha1 {sha1(PROD)[:12]}); its F4 lines are the stand-in\'s')
    else:
        print(f'census: {PROD} absent on this node - its check skipped')
    print('census: the module global read at call time passes; every other binding refuses')


# ---- the wrapper ---------------------------------------------------------------------------------------------------
def test_wrapper():
    mod = standin()
    before = sha1(mod)
    U = os.path.join(TMP, 'wrap_night')
    cat = night_catalog(U, 36, 1)
    cat_sha = sha1(cat)
    part = cat + '.part'
    args = [U, '--search-root', TMP, '--label', LABEL, '--k', 'I=0.464,0.450', '--k', 'V=0.599,0.602']
    # the module alone (production's call, an LST-wide pass) refuses the night's 1 of 36 at its own F4
    rc, out = run_module(mod, args + ['--out', part])
    assert rc == 1 and 'F4: 1 of 36 fitted rows' in out and not os.path.exists(part), (rc, out)
    assert sha1(cat) == cat_sha
    # through the wrapper: F4 off in that process; the .part written, master_catalog.csv untouched
    rc, out = run_module(WRAP, [mod] + args + ['--out', part])
    assert rc == 0 and 'FIT-POSITIONS-OK 36 detections' in out, (rc, out)
    assert 'ON_CENTRE_MAX_FRAC 0.01 (line 6) -> inf in this process' in out, out
    done = [ln for ln in out.splitlines() if ln.startswith('FIT-POSITIONS-NIGHT done')]
    assert done and ' ON_CENTRE_PX 0.01;' in done[0] and done[0].endswith(f'--out {part}'), out
    assert os.path.isfile(part) and sha1(cat) == cat_sha
    with open(os.path.join(U, 'fit_positions_record.csv')) as f:
        assert sum(1 for _ in f) == 37
    assert sha1(mod) == before                              # the module file is never changed
    # F1 and F3 still refuse through the wrapper, master_catalog.csv untouched, no .part
    for what, kw, words in (('F1', dict(frame='missing'), 'REFUSED: 1 detection(s) without the frame'),
                            ('F3', dict(kind='bogus'), 'FIT-POSITIONS-CONTENT-TEST FAIL - catalogue untouched: F3')):
        V = os.path.join(TMP, f'wrap_{what}')
        c = night_catalog(V, 36, 1, **kw)
        h = sha1(c)
        rc, out = run_module(WRAP, [mod, V] + args[1:] + ['--out', c + '.part'])
        assert rc == 1 and words in out and 'FIT-POSITIONS-NIGHT done' not in out, (what, rc, out)
        assert sha1(c) == h and not os.path.exists(c + '.part'), what
    # no --out, or --out the module's own input: refused before the module runs (exit 2)
    for extra, words in (([], 'no --out'), (['--out', cat], 'is the catalog the module reads'),
                         ([f'--out={U}/master_catalog.csv'], 'is the catalog the module reads')):
        rc, out = run_module(WRAP, [mod] + args + extra)
        assert rc == 2 and 'FIT-POSITIONS-NIGHT REFUSING: ' in out and words in out \
            and 'FIT-POSITIONS-OK' not in out, (extra, rc, out)
        assert sha1(cat) == cat_sha
    # the --out=<path> form is the module's too (argparse): taken as the .part
    os.remove(part)
    rc, out = run_module(WRAP, [mod] + args + [f'--out={part}'])
    assert rc == 0 and f'; --out {part}' in out and os.path.isfile(part) and sha1(cat) == cat_sha, (rc, out)
    # a module that binds the threshold in a function: refused before it runs
    odd = os.path.join(TMP, 'ops_odd', 'sublst_fit_positions.py')
    os.makedirs(os.path.dirname(odd))
    with open(odd, 'w') as f:
        f.write(STANDIN.replace('def fit_row(r):', 'def fit_row(r, lim=ON_CENTRE_MAX_FRAC):'))
    rc, out = run_module(WRAP, [odd] + args + ['--out', part], pins=[sha1(odd)])
    assert rc == 2 and 'inside a function' in out, (rc, out)
    # THE MODULE PINNED (review of #280; config catalog_fitpos.NIGHT_MODULE_SHA1, as pages_sublst.PREP_SHA1): a module
    # not among the pins, or no pins, refuses before it runs; a frozen tree's copy (its own root rewritten in its text)
    # is the live module by its path-normalized sha1
    for pins, words in (([sha1(odd)], 'is not one this wrapper was checked on'), ([], 'is empty'), ([''], 'is empty')):
        rc, out = run_module(WRAP, [mod] + args + ['--out', part], pins=pins)
        assert rc == 2 and words in out and 'FIT-POSITIONS-OK' not in out, (pins, rc, out)
    live = STANDIN.replace('import argparse,', '_ROOT = "/lustre/gh/main/exopipe_ops"\nimport argparse,')
    frz = os.path.join(TMP, 'frozen_tree', 'exopipe_ops', 'sublst_fit_positions.py')
    os.makedirs(os.path.dirname(frz))
    with open(frz, 'w') as f:
        f.write(live.replace('/lustre/gh/main/', os.path.join(TMP, 'frozen_tree') + '/'))
    norm = hashlib.sha1(live.encode()).hexdigest()
    assert sha1(frz) != norm and W.normalized_sha1(frz, open(frz).read()) == norm
    os.remove(part)
    rc, out = run_module(WRAP, [frz] + args + ['--out', part], pins=[norm])
    assert rc == 0 and f'(path-normalized {norm}, pinned)' in out and os.path.isfile(part), (rc, out)
    # ONE --out, read as argparse reads it (review of #280): given twice, or with a prefix --o / --ou as well, refuses;
    # a prefix alone is --out (the module's input refused through it too); an --out without its value refuses
    for extra, words in ((['--out', part, '--out', part + '2'], '--out is given 2 times'),
                         (['--out', part, '--o', cat], '--out is given 2 times'),
                         ([f'--ou={part}', f'--out={cat}'], '--out is given 2 times'),
                         (['--ou', cat], 'is the catalog the module reads'),
                         (['--out'], '--out has no value')):
        rc, out = run_module(WRAP, [mod] + args + extra)
        assert rc == 2 and words in out and 'FIT-POSITIONS-OK' not in out, (extra, rc, out)
        assert sha1(cat) == cat_sha
    os.remove(part)
    rc, out = run_module(WRAP, [mod] + args + ['--o', part])
    assert rc == 0 and f'; --out {part}' in out and os.path.isfile(part), (rc, out)
    # the done line carries the MODULE's ON_CENTRE_PX, never a fixed 0.01 (review of #280): a stand-in at 0.02
    px2 = os.path.join(TMP, 'ops_px2', 'sublst_fit_positions.py')
    os.makedirs(os.path.dirname(px2))
    with open(px2, 'w') as f:
        f.write(STANDIN.replace('ON_CENTRE_PX, ON_CENTRE_MAX_FRAC = 0.01, 0.01',
                                'ON_CENTRE_PX, ON_CENTRE_MAX_FRAC = 0.02, 0.01'))
    os.remove(part)
    rc, out = run_module(WRAP, [px2] + args + ['--out', part], pins=[sha1(px2)])
    done = [ln for ln in out.splitlines() if ln.startswith('FIT-POSITIONS-NIGHT done')]
    assert rc == 0 and done and ' ON_CENTRE_PX 0.02;' in done[0] and ' 0.01;' not in done[0], (rc, out)
    if os.path.isfile(PROD):
        P = os.path.join(TMP, 'wrap_prod')
        os.makedirs(P)
        c = os.path.join(P, 'master_catalog.csv')
        with open(c, 'w', newline='') as f:                 # the module's columns; no frame under P
            wr = csv.writer(f)
            wr.writerow(['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'snr'])
            wr.writerows([f'V1_15h_2025-04-08T00_36MHz_{i:04d}', '15h', '2025-04-08T00', '36MHz', 'V', '10.0', '20.0',
                          '7.5'] for i in range(3))
        h = sha1(c)
        from exopipe.phase3.config import CFG
        pins = CFG.catalog_fitpos.NIGHT_MODULE_SHA1
        with open(PROD) as f:
            norm = W.normalized_sha1(PROD, f.read())
        assert norm in pins, f'production\'s module {PROD} (path-normalized sha1 {norm}) is not one of ' \
            f'catalog_fitpos.NIGHT_MODULE_SHA1 {pins}: check the wrapper\'s census and F4 lines on it, then pin it'
        rc, out = run_module(WRAP, [PROD, P, '--search-root', os.path.join(TMP, 'nosearch'), '--label', LABEL, '--k',
                                    'I=0.464,0.450', '--k', 'V=0.599,0.602', '--nproc', '1', '--out', c + '.part'],
                             pins=pins)
        assert rc == 1 and 'REFUSED: 3 detection(s) without the frame their search read' in out, (rc, out[-2000:])
        assert sha1(c) == h and not os.path.exists(c + '.part')
        print(f'wrapper: production\'s module (path-normalized sha1 {norm[:12]}, pinned) refuses F1 through the '
              'wrapper')
    else:
        print(f'wrapper: {PROD} absent on this node - production\'s F1 check skipped')
    print('wrapper: the night\'s 1 of 36 passes the module only through the wrapper; F1/F3 refuse; --out required')


# ---- the pool ------------------------------------------------------------------------------------------------------
def write_record(path, n, on, unfitted=0, prefix=None):
    """A fit record of n fitted rows (the first ``on`` within 0.01 px of a pixel centre) and ``unfitted`` peak rows."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prefix = prefix or os.path.basename(os.path.dirname(path))
    with open(path, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['cand_id', 'stokes', 'fit_frac_px', 'pos_kind'])
        for i in range(n):
            wr.writerow([f'{prefix}_{i:05d}', 'V', '0.0040' if i < on else '0.2700', 'gaussian'])
        for i in range(unfitted):
            wr.writerow([f'{prefix}_p{i:04d}', 'V', '', 'peak'])
    return path


def write_part(U, rec):
    """The night's .part: the cand_ids of its record, in order."""
    with open(rec, newline='') as f:
        ids = [r['cand_id'] for r in csv.DictReader(f)]
    p = os.path.join(U, 'master_catalog.csv.part')
    with open(p, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['cand_id', 'snr', 'cand_id'])                        # a repeated name, as master_catalog.csv
        wr.writerows([c, '7.1', 'x'] for c in ids)
    return p


class World:
    """An LST-wide pass F, earlier nights of 15h appended to it, this night U, and the item's gate record
    <U>/frozen_state.json of them (the state the gate read under the items' lock: the nights the pool takes;
    ``state`` None = no record)."""

    def __init__(self, name, f=(3941, 5), nights=((30, 0),), mine=(36, 1)):
        self.d = os.path.join(TMP, name)
        self.F = os.path.join(self.d, 'catalog_15h_B')
        self.U = os.path.join(self.d, 'nights', '15h_B', '2025-04-08')
        write_record(os.path.join(self.F, 'fit_positions_record.csv'), *f, unfitted=34, prefix='F')
        self.N = []
        for k, (n, on) in enumerate(nights):
            D = os.path.join(self.d, 'nights', '15h_B', f'2025-03-{10 + k:02d}')
            write_record(os.path.join(D, 'fit_positions_record.csv'), n, on)
            self.N.append(D)
        self.other = os.path.join(self.d, 'nights', '16h_B', '2025-03-10')       # another LST's night
        write_record(os.path.join(self.other, 'fit_positions_record.csv'), 50, 50, prefix='other')
        rec = write_record(os.path.join(self.U, 'fit_positions_record.csv'), *mine, prefix='U')
        self.part = write_part(self.U, rec)
        g = os.path.join(self.d, 'g')
        R = os.path.realpath
        self.run_id, self.no_catalog = 'catalog_20261218T000000Z_testhost_1', set()
        self.state = dict(version=1, run_id=self.run_id, lst='15h', arm='B', night='2025-04-08', night_dir=R(self.U),
                          grouping_dir=R(g),
                          frozen_from=R(self.F),
                          hours={'15h': R(self.F), '16h': R(os.path.join(self.d, 'catalog_16h_B'))},
                          nights_before=[['15h', R(D)] for D in self.N] + [['16h', R(self.other)]])
        self.ctx = types.SimpleNamespace(U=self.U, frozen_from=self.F, lst='15h', grouping_dir=g, night='2025-04-08',
                                         run=types.SimpleNamespace(run_id=self.run_id))

    def write_catalogs(self):
        """The other passes' own catalogs beside their fit records (pass_catalog), where none is written yet and the
        record is readable - except for the directories in ``no_catalog``."""
        for D in [self.F] + self.N:
            if D in self.no_catalog or os.path.exists(os.path.join(D, 'master_catalog.csv')):
                continue
            try:
                pass_catalog(D)
            except (OSError, csv.Error, UnicodeDecodeError, KeyError):
                pass                                   # a malformed record: it refuses before its catalog is read

    def write_state(self):
        p = os.path.join(self.U, 'frozen_state.json')
        if self.state is None:
            if os.path.exists(p):
                os.remove(p)
            return
        with open(p, 'w') as f:
            f.write(self.state if isinstance(self.state, str) else json.dumps(self.state))

    def pool(self, px=0.01, max_frac=0.01):
        """night_fit_pool with grouping_stage.recorded_inputs made to fail: the pool never reads the grouping
        directory (review of #280), only the gate's record."""
        self.write_state()
        self.write_catalogs()
        keep = GS.recorded_inputs
        GS.recorded_inputs = no_grouping_read
        meta = {}
        try:
            return CS.night_fit_pool(self.ctx, self.part, px, max_frac, meta), meta
        except record.Refusal as e:
            return e, meta
        finally:
            GS.recorded_inputs = keep


def no_grouping_read(*a, **k):
    raise AssertionError('the night pass read the grouping directory outside the items\' lock')


def pass_catalog(D, removed=(0, 0), extra=(), drop=0):
    """The pass's own catalog beside its fit record: master_catalog.csv of the record's cand_ids less the first
    removed[0] (the elevation floor's, master_catalog_elevation_floor_fitted.csv) and the next removed[1] (the
    ghost-track gate's, master_catalog_ghost_removed.csv), plus ``extra`` cand_ids, less the last ``drop``."""
    with open(os.path.join(D, 'fit_positions_record.csv'), newline='') as f:
        ids = [r['cand_id'] for r in csv.DictReader(f)]
    e, g = ids[:removed[0]], ids[removed[0]:sum(removed)]
    keep = ids[sum(removed):len(ids) - drop] + list(extra)
    for n, rows, hdr in (('master_catalog.csv', keep, ['cand_id', 'snr', 'cand_id']),
                         ('master_catalog_elevation_floor_fitted.csv', e, ['cand_id', 'snr', 'cand_id', 'elev']),
                         ('master_catalog_ghost_removed.csv', g, ['cand_id', 'parent', 'offset_arcmin'])):
        with open(os.path.join(D, n), 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(hdr)
            wr.writerows([c, '7', 'x', '1'][:len(hdr)] for c in rows)


def real_grouping(w, nights):
    """A real 10-minute grouping directory at w.ctx.grouping_dir: one done group record of Stokes I and V naming its
    tables (by sha1), the all-nights directories and the appended ``nights`` - as a grouping run writes it."""
    g = w.ctx.grouping_dir
    tables = {}
    for st in ('I', 'V'):
        t = os.path.join(g, f'grouping_{st}', GS.DETECTIONS)
        os.makedirs(os.path.dirname(t), exist_ok=True)
        with open(t, 'w') as f:
            f.write('cand_id,group\nF_00000,1\n')
        tables[st] = dict(path=t, sha1=GS.table_digest(t))
    os.makedirs(os.path.join(g, '_records', 'catalog'), exist_ok=True)
    with open(os.path.join(g, '_records', 'catalog', '15h_B.group.json'), 'w') as f:
        json.dump(dict(status='done', finished='2026-12-18T10:00:00Z',
                       meta=dict(stage=GS.STAGE, stokes=['I', 'V'], input=w.state['hours'],
                                 input_nights=[list(x) for x in nights], tables=tables)), f)
    return tables


def test_pool():
    # the 15h 2025-04-08-style case: 1 of 36 alone; the pool 5 of 3,941 + 0 of 30 + 1 of 36 = 6 of 4,007 passes
    w = World('pool_15h')
    got, meta = w.pool()
    assert got is meta and (meta['on'], meta['fitted']) == (6, 4007), meta
    assert [(x['kind'], x['record'], x['on'], x['fitted'], x['rows']) for x in meta['sources']] == [
        ('frozen', os.path.join(w.F, 'fit_positions_record.csv'), 5, 3941, 3975),
        ('night', os.path.join(w.N[0], 'fit_positions_record.csv'), 0, 30, 30),
        ('this night', os.path.join(w.U, 'fit_positions_record.csv'), 1, 36, 36)], meta['sources']
    assert meta['missing'] == [] and meta['px'] == 0.01 and meta['max_frac'] == 0.01
    assert '6 of 4007 fitted rows' in meta['detail'] and 'the LST-wide pass 5 of 3941' in meta['detail'] \
        and '1 other appended night(s) 0 of 30' in meta['detail'] and 'this night 1 of 36' in meta['detail'], meta
    # 2 of 36 refuses alone (core.fitting.on_centre_excess) and passes in the pool with the LST-wide pass: 6 of 4,007
    got, meta = World('pool_2of36', f=(3941, 4), mine=(36, 2)).pool()
    assert got is meta and (meta['on'], meta['fitted']) == (6, 4007), (got, meta)
    from exopipe.phase3.core import fitting
    assert fitting.on_centre_excess(2, 36, 0.01) and fitting.on_centre_excess(2, 66, 0.01)
    # a pooled excess refuses: an earlier night of 40 of 40 makes 46 of 4,047 (without it, 6 of 4,007 passes)
    got, meta = World('pool_excess', nights=((30, 0), (40, 40))).pool()
    assert isinstance(got, record.Refusal) and 'S-G14 F4 at the night\'s LST pool: 46 of 4047 fitted rows' in str(got) \
        and 'REFUSED' in str(got), got
    assert (meta['on'], meta['fitted']) == (46, 4047) and len(meta['sources']) == 4, meta
    # the threshold is the one passed (catalog_fitpos.ON_CENTRE_MAX_FRAC at the stage): 46 of 4,047 passes at 2 per cent
    got, meta = World('pool_excess2', nights=((30, 0), (40, 40))).pool(max_frac=0.02)
    assert got is meta, got
    # the px is the one passed: at 0.005 px the 0.004 rows count, at 0.003 none
    got, meta = World('pool_px', nights=((30, 0), (40, 40))).pool(px=0.003)
    assert got is meta and meta['on'] == 0, (got, meta)
    # a missing earlier-night record refuses, naming it (never a partial pool); so does a missing LST-wide record
    w = World('pool_missing_night', nights=((30, 0), (20, 0)))
    os.remove(os.path.join(w.N[1], 'fit_positions_record.csv'))
    got, meta = w.pool()
    assert isinstance(got, record.Refusal) and '1 fit record(s) missing' in str(got) and 'never a partial pool' \
        in str(got), got
    assert meta['missing'] == [os.path.join(w.N[1], 'fit_positions_record.csv')] and meta['sources'] == [], meta
    w = World('pool_missing_frozen')
    os.remove(os.path.join(w.F, 'fit_positions_record.csv'))
    got, meta = w.pool()
    assert isinstance(got, record.Refusal) and meta['missing'] == [os.path.join(w.F, 'fit_positions_record.csv')], got
    w = World('pool_missing_mine')
    os.remove(os.path.join(w.U, 'fit_positions_record.csv'))
    got, meta = w.pool()
    assert isinstance(got, record.Refusal) and meta['missing'] == [os.path.join(w.U, 'fit_positions_record.csv')], got
    # this night's record must list the .part's cand_ids in order (a stale record refuses)
    w = World('pool_stale')
    write_record(os.path.join(w.U, 'fit_positions_record.csv'), 35, 1, prefix='U')
    got, meta = w.pool()
    assert isinstance(got, record.Refusal) and 'a stale fit record' in str(got), got
    # a cand_id in two records (a night counted twice) refuses
    w = World('pool_dup')
    write_record(os.path.join(w.N[0], 'fit_positions_record.csv'), 30, 0, prefix='U')
    got, meta = w.pool()
    assert isinstance(got, record.Refusal) and 'a night counted twice' in str(got), got
    # a malformed record refuses
    w = World('pool_malformed')
    with open(os.path.join(w.N[0], 'fit_positions_record.csv'), 'a') as f:
        f.write('bad_00001,V,nan,gaussian\n')
    got, meta = w.pool()
    assert isinstance(got, record.Refusal) and 'no number' in str(got), got
    # malformed rows refuse, never counted (review of #280): a truncated row (fit_frac_px None), a row with more
    # fields than the header, an infinite fit_frac_px, an empty cand_id, a record that is not text (csv.Error,
    # UnicodeDecodeError)
    for what, text, words in (('truncated', 'bad_00001,V\n', 'fewer fields than the header'),
                              ('long', 'bad_00001,V,0.27,gaussian,extra\n', 'more fields than the header'),
                              ('inf', 'bad_00001,V,inf,gaussian\n', 'no number'),
                              ('no cand_id', ',V,0.27,gaussian\n', 'no cand_id'),
                              ('NUL', 'bad\0_00001,V,0.27,gaussian\n', 'cannot be read (Error'),
                              ('not UTF-8', b'bad_\xff\xfe,V,0.27,gaussian\n', 'cannot be read (UnicodeDecodeError')):
        w = World('pool_row_' + what.replace(' ', '_').replace('-', '_'))
        with open(os.path.join(w.N[0], 'fit_positions_record.csv'), 'ab' if isinstance(text, bytes) else 'a') as f:
            f.write(text)
        got, _ = w.pool()
        assert isinstance(got, record.Refusal) and words in str(got) and 'REFUSED' in str(got), (what, got)
    # a cand_id repeated within one record refuses (a row counted twice)
    w = World('pool_repeat')
    with open(os.path.join(w.N[0], 'fit_positions_record.csv'), 'a') as f:
        f.write('2025-03-10_00003,V,0.2700,gaussian\n')
    got, _ = w.pool()
    assert isinstance(got, record.Refusal) and '1 cand_id(s) repeat in' in str(got), got
    # a row exactly ON_CENTRE_PX from a pixel centre is not on it (production: x < ON_CENTRE_PX): 40 such rows of an
    # earlier night leave the pool at 6 of 4,047 (passes); counted, they would make 46 (refuses)
    w = World('pool_edge')
    with open(os.path.join(w.N[0], 'fit_positions_record.csv'), 'a') as f:
        f.writelines(f'edge_{i:03d},V,0.0100,gaussian\n' for i in range(40))
    got, meta = w.pool()
    assert got is meta and (meta['on'], meta['fitted']) == (6, 4047), (got, meta)
    # another pass's record against its own catalog, where it is at hand (review of #280): the catalog's cand_ids plus
    # the rows the gates after the fit removed are the record's - passes; an extra catalog row, a catalog row the record
    # lacks, or a removal file absent while rows were removed refuses; so does a record without master_catalog.csv
    # beside it (review of #282: nothing could be compared)
    w = World('pool_catalog')
    pass_catalog(w.F, removed=(2, 1))
    pass_catalog(w.N[0])
    got, meta = w.pool()
    assert got is meta and (meta['on'], meta['fitted']) == (6, 4007), (got, meta)
    for what, D, kw, words in (('catalog row not fitted', 'F', dict(extra=['F_new']),
                                '1 of the catalog\'s are not in it'),
                               ('record row not catalogued', 'N', dict(drop=1), '1 of its cand_ids are neither'),
                               ('removal file absent', 'F', dict(removed=(0, 2)), 'absent beside it: '
                                                                                  'master_catalog_ghost_removed.csv')):
        w = World('pool_catalog_' + what.replace(' ', '_'))
        target = w.F if D == 'F' else w.N[0]
        pass_catalog(target, **kw)
        if what == 'removal file absent':
            os.remove(os.path.join(target, 'master_catalog_ghost_removed.csv'))
        got, _ = w.pool()
        assert isinstance(got, record.Refusal) and words in str(got) \
            and 'is not the fit record of its pass' in str(got) \
            and os.path.join(target, 'master_catalog.csv') in str(got), (what, got)
    for which in ('F', 'N'):
        w = World('pool_nocatalog_' + which)
        target = w.F if which == 'F' else w.N[0]
        w.no_catalog = {target}
        got, _ = w.pool()
        assert isinstance(got, record.Refusal) and 'no master_catalog.csv beside ' + os.path.join(
            target, 'fit_positions_record.csv') in str(got) and 'REFUSED' in str(got), (which, got)
    # the appended nights come from the gate's record <U>/frozen_state.json, never from the grouping directory (no read:
    # World.pool makes grouping_stage.recorded_inputs fail); a missing or unreadable record refuses, and so does a
    # record of another pass (its hour, night, night directory, all-nights directory, grouping directory, or the
    # grouping's all-nights directory of the hour)
    w = World('pool_nostate')
    w.state = None
    got, _ = w.pool()
    assert isinstance(got, record.Refusal) and 'frozen_state.json cannot be read (FileNotFoundError' in str(got), got
    w = World('pool_badstate')
    w.state = '{"lst": "15h"'
    got, _ = w.pool()
    assert isinstance(got, record.Refusal) and 'cannot be read (JSONDecodeError' in str(got), got
    w = World('pool_badkey')
    del w.state['nights_before']
    got, _ = w.pool()
    assert isinstance(got, record.Refusal) and 'cannot be read (KeyError' in str(got), got
    for key, val, words in (('lst', '16h', 'hour \'16h\''), ('night', '2025-04-09', 'night \'2025-04-09\''),
                            ('night_dir', '/elsewhere/night', 'night_dir'),
                            ('frozen_from', '/elsewhere/F', 'frozen_from'),
                            ('grouping_dir', '/elsewhere/g', 'grouping_dir'),
                            ('hours', {'15h': '/elsewhere/F', '16h': '/x'}, 'grouping_hour'),
                            ('run_id', 'catalog_20261217T000000Z_testhost_9', 'run \'catalog_20261217T000000Z_')):
        w = World('pool_state_' + key)
        w.state[key] = val
        got, _ = w.pool()
        assert isinstance(got, record.Refusal) and 'is not this night pass\'s' in str(got) and words in str(got), \
            (key, got)
    # the record is tied to the run whose gate wrote it (review of #282): one without a run_id (an older gate's), or a
    # run without an id, refuses - a night pass run by hand never reuses an older gate's list of nights
    w = World('pool_state_norun')
    del w.state['run_id']
    got, _ = w.pool()
    assert isinstance(got, record.Refusal) and 'is not this night pass\'s: run None' in str(got) \
        and 'a night pass run by hand' in str(got), got
    w = World('pool_run_noid')
    w.ctx.run = types.SimpleNamespace(dry_run=False)
    got, _ = w.pool()
    assert isinstance(got, record.Refusal) and 'this run has no run id' in str(got), got
    # another LST's nights are not pooled; this night, already grouped (a pass run again), is pooled once, from U
    w = World('pool_regroup')
    w.state['nights_before'].append(['15h', w.U + '/'])
    got, meta = w.pool()
    assert got is meta and (meta['on'], meta['fitted']) == (6, 4007) and len(meta['sources']) == 3, (got, meta)
    # A REGROUP MID-SWAP (review of #280, SHOULD): another item's grouping run has replaced the Stokes I table and not
    # yet written its record. grouping_stage.recorded_inputs - what the pool read before, outside the items' lock -
    # refuses the grouping now; the pool, from the gate's record (read under the lock), pools the same nights and passes
    w = World('pool_midswap', nights=((30, 0), (20, 0)))
    tables = real_grouping(w, w.state['nights_before'])
    runs, nd = GS.recorded_inputs(w.ctx.grouping_dir, 'I')
    assert runs == w.state['hours'] and [list(x) for x in nd] == w.state['nights_before'], (runs, nd)
    with open(tables['I']['path'], 'a') as f:
        f.write('U_00000,2\n')                                 # the regroup's new table, its record not yet written
    try:
        GS.recorded_inputs(w.ctx.grouping_dir, 'I')
        raise AssertionError('recorded_inputs read a grouping mid-swap')
    except GS.StageRefusal as e:
        assert 'changed since its grouping run recorded it' in str(e), e
    got, meta = w.pool()
    assert got is meta and (meta["on"], meta["fitted"]) == (6, 4027), (got, meta)
    assert [x['record'] for x in meta['sources']] == [os.path.join(x, 'fit_positions_record.csv')
                                                       for x in [w.F] + w.N + [w.U]], meta['sources']
    print('pool: 6 of 4,007 passes (1 of 36 alone); excess, missing/stale/duplicate/malformed records, a record '
          'not of its catalog and a gate record not of this pass refuse; a regroup mid-swap does not')


# ---- the stage -----------------------------------------------------------------------------------------------------
def _stage_ctx(w, dry=False):
    os.makedirs(os.path.join(w.U, '_side'), exist_ok=True)
    said = []
    jobs = os.path.join(w.d, 'jobs')
    os.makedirs(jobs, exist_ok=True)
    o = types.SimpleNamespace(run=types.SimpleNamespace(run_id=w.run_id, dry_run=dry),
                              U=w.U, src=os.path.join(w.U, '_side', 'night_view'), jobs_src=jobs, lst='15h',
                              label=LABEL, dry=dry, night=w.ctx.night, frozen_from=w.F, grouping_dir=w.ctx.grouping_dir,
                              py={'default': 'python3'}, c=types.SimpleNamespace(ELEV_FLOOR_DEG=20.0), clv=TMP,
                              ops=os.path.join(TMP, 'ops'), opsc=lambda n: os.path.join(TMP, 'ops', n),
                              env=lambda **e: dict(SUBLST_LST='15h', **e),
                              log=types.SimpleNamespace(say=said.append, path=os.path.join(w.U, 'catalogs.log')))
    o.search_jobs = lambda: CS.Ctx.search_jobs(o)
    st = types.SimpleNamespace(inputs=[], notes=[], meta={}, outputs=[], code=[])
    s = types.SimpleNamespace(inp=st.inputs.append, code=lambda *a: st.code.append(a),
                              out=lambda p, c, **k: st.outputs.append((p, c, k)), keep_stage_copy=lambda: None,
                              u=types.SimpleNamespace(meta=st.meta, note=st.notes.append))
    return o, s, st, said


def run_stage(w, o, s, module_px='0.01', fail=None, pool=None, envs=None):
    """st_fitpos with the module's call stubbed: a wrapper call writes this night's record and .part (as the module
    does) and ends with the module's OK line and the wrapper's done line; the in-process gates after it (the elevation
    floor, the ghost-track gate) are stubbed, so the stage runs to its outputs. ``fail``: the call fails with this
    tail, after the module wrote its own <out>.part (stopped mid-write). ``pool``: stands in for night_fit_pool.
    ``envs``: a list the calls' environments are appended to."""
    calls = []
    w.write_state()
    w.write_catalogs()

    def fake_call(ctx, s_, target, args, **k):
        calls.append((target, list(args)))
        if envs is not None:
            envs.append(k.get('env'))
        if fail:
            if '--out' in args:
                with open(args[args.index('--out') + 1] + '.part', 'w') as f:
                    f.write('half')
            return types.SimpleNamespace(ok=False, rc=1, tail=fail)
        out = args[args.index('--out') + 1] if '--out' in args else None
        if out:
            rec = os.path.join(w.U, 'fit_positions_record.csv')
            shutil.copy2(w.part, out) if os.path.exists(w.part) else write_part(w.U, rec)
        done = (f'FIT-POSITIONS-NIGHT done: module sha1 x; ON_CENTRE_MAX_FRAC inf; ON_CENTRE_PX {module_px}; '
                f'--out {out}\n')
        tail = 'FIT-POSITIONS-OK 36 detections -> x\n' + (done if out else '')
        return types.SimpleNamespace(ok=True, rc=0, tail=tail)

    keep = (CS.call, CS.elevation_floor_fitted, CS.ghost_gate_fitted, CS.fit_on_centre_pool, GS.recorded_inputs,
            CS.night_fit_pool)
    CS.call, GS.recorded_inputs = fake_call, no_grouping_read
    if pool is not None:
        CS.night_fit_pool = pool
    CS.elevation_floor_fitted = lambda *a, **k: 'S-G10 elevation floor stubbed'
    CS.ghost_gate_fitted = lambda *a, **k: 'S-G26 ghost-track gate stubbed'
    CS.fit_on_centre_pool = lambda *a, **k: dict(on=0, fitted=0, units=0, without={}, uncovered_rows=0, partial=False,
                                                 summaries=[], detail='jobs pool stubbed')
    plan = []
    try:
        CS.st_fitpos(o, s, plan)
        return 'returned', calls, plan
    except record.Refusal as e:
        return e, calls, plan
    finally:
        (CS.call, CS.elevation_floor_fitted, CS.ghost_gate_fitted, CS.fit_on_centre_pool, GS.recorded_inputs,
         CS.night_fit_pool) = keep


def _catalog(w, text='cand_id,snr\nOLD,1\n'):
    p = os.path.join(w.U, 'master_catalog.csv')
    with open(p, 'w') as f:
        f.write(text)
    return p, sha1(p)


def test_stage_night():
    script = os.path.join(TMP, 'ops', 'sublst_fit_positions.py')
    # passes: the wrapper called with --out <U>/master_catalog.csv.part; the .part replaces master_catalog.csv
    w = World('stage_pass')
    cat, _h = _catalog(w)
    part_text = open(w.part).read()
    with open(w.part + '.part', 'w') as f:
        f.write('an earlier attempt\'s')                    # the module's own <out>.part of a refused attempt
    o, s, st, said = _stage_ctx(w)
    envs = []
    how, calls, _plan = run_stage(w, o, s, envs=envs)
    assert how == 'returned', how
    assert not os.path.exists(w.part + '.part'), 'an earlier attempt\'s .part.part kept'
    # the wrapper is handed the pinned module sha1s of config (catalog_fitpos.NIGHT_MODULE_SHA1; review of #280)
    from exopipe.phase3.config import CFG
    assert len(envs) == 1 and envs[0][CS.FIT_NIGHT_SHA1_ENV] == ','.join(CFG.catalog_fitpos.NIGHT_MODULE_SHA1) \
        and envs[0]['SUBLST_LST'] == '15h', envs
    a = [w.U, '--search-root', o.src, '--label', LABEL] + CS.k_arg() + ['--nproc', str(CS.shared('catalog_fitpos',
                                                                                                  'NPROC', 'sublst'))]
    assert calls == [(WRAP, [script] + a + ['--out', os.path.join(w.U, 'master_catalog.csv.part')])], calls
    assert len(st.code) == 1 and st.code[0][:2] == (WRAP, script), st.code      # the wrapper's hash recorded too
    assert open(cat).read() == part_text and not os.path.exists(w.part)
    m = st.meta['f4_night_pool']
    assert (m['on'], m['fitted'], [x['kind'] for x in m['sources']], m['missing']) == (
        6, 4007, ['frozen', 'night', 'this night'], []), m
    assert os.path.join(w.F, 'fit_positions_record.csv') in st.inputs \
        and os.path.join(w.N[0], 'fit_positions_record.csv') in st.inputs, st.inputs
    assert any('6 of 4007 fitted rows' in n for n in st.notes) and any('6 of 4007' in x for x in said), st.notes
    # the content test is handed the pool's records (it recounts F4 on them, on --resume and verify too)
    recs = [os.path.join(x, 'fit_positions_record.csv') for x in (w.F, w.N[0], w.U)]
    assert (cat, 'fitted_catalog', {'f4_pool_records': recs}) in st.outputs, st.outputs
    # a pooled excess refuses: master_catalog.csv untouched, the .part removed, the counts recorded
    w = World('stage_excess', nights=((30, 0), (40, 40)))
    cat, h = _catalog(w)
    o, s, st, said = _stage_ctx(w)
    how, calls, _plan = run_stage(w, o, s)
    assert isinstance(how, record.Refusal) and '46 of 4047' in str(how), how
    assert sha1(cat) == h and not os.path.exists(w.part), 'master_catalog.csv replaced or the .part kept'
    assert (st.meta['f4_night_pool']['on'], st.meta['f4_night_pool']['fitted']) == (46, 4047), st.meta
    assert any('master_catalog.csv untouched' in x for x in said), said
    # a missing earlier-night record refuses before any replacement, recorded as missing
    w = World('stage_missing', nights=((30, 0), (20, 0)))
    os.remove(os.path.join(w.N[1], 'fit_positions_record.csv'))
    cat, h = _catalog(w)
    o, s, st, _said = _stage_ctx(w)
    how, _calls, _plan = run_stage(w, o, s)
    assert isinstance(how, record.Refusal) and 'missing' in str(how) and sha1(cat) == h and not os.path.exists(w.part)
    assert st.meta['f4_night_pool']['missing'] == [os.path.join(w.N[1], 'fit_positions_record.csv')], st.meta
    # the threshold is catalog_fitpos.ON_CENTRE_MAX_FRAC, never the search's FIT_ON_CENTRE_MAX_FRAC (review of #280):
    # 46 of 4,047 (1.1 per cent) passes at 2 per cent and refuses at 1 per cent, whatever the search key says
    keep = CFG.catalog_fitpos.ON_CENTRE_MAX_FRAC, CFG.search_sublst.FIT_ON_CENTRE_MAX_FRAC
    try:
        for cat_frac, search_frac, passes in ((0.02, 0.01, True), (0.01, 0.02, False)):
            CFG.catalog_fitpos.ON_CENTRE_MAX_FRAC, CFG.search_sublst.FIT_ON_CENTRE_MAX_FRAC = cat_frac, search_frac
            w = World(f'stage_frac_{cat_frac}', nights=((30, 0), (40, 40)))
            _catalog(w)
            o, s, st, _said = _stage_ctx(w)
            how, _calls, _plan = run_stage(w, o, s)
            assert (how == 'returned') == passes and st.meta['f4_night_pool']['max_frac'] == cat_frac, (cat_frac, how)
    finally:
        CFG.catalog_fitpos.ON_CENTRE_MAX_FRAC, CFG.search_sublst.FIT_ON_CENTRE_MAX_FRAC = keep
    # an error reading the pool that is no refusal (an OSError, a csv.Error) still removes the .part and the module's
    # .part.part, master_catalog.csv untouched (review of #280), and propagates
    for err in (OSError('stand-in: the record cannot be read'), csv.Error('stand-in: line contains NUL')):
        w = World(f'stage_pool_{type(err).__name__}')
        cat, h = _catalog(w)
        o, s, st, said = _stage_ctx(w)

        def bad_pool(*a, err=err, **k):
            with open(w.part + '.part', 'w') as f:
                f.write('x')
            raise err
        try:
            run_stage(w, o, s, pool=bad_pool)
            raise AssertionError('the pool error did not propagate')
        except type(err) as e:
            assert e is err, e
        assert sha1(cat) == h and not os.path.exists(w.part) and not os.path.exists(w.part + '.part'), err
        assert any('REFUSING: the pool failed' in x and 'master_catalog.csv untouched' in x for x in said), said
    # the module's px must be catalog_fitpos.ON_CENTRE_PX; the search's px is not used
    w = World('stage_px')
    cat, h = _catalog(w)
    o, s, st, _said = _stage_ctx(w)
    how, _calls, _plan = run_stage(w, o, s, module_px='0.02')
    assert isinstance(how, record.Refusal) and 'is not catalog_fitpos.ON_CENTRE_PX' in str(how) and sha1(cat) == h \
        and not os.path.exists(w.part), how
    keep = CFG.search_sublst.FIT_ON_CENTRE_PX
    try:
        CFG.search_sublst.FIT_ON_CENTRE_PX = 0.003                      # would count none of the 0.004 rows
        w = World('stage_search_px', nights=((30, 0), (40, 40)))
        o, s, st, _said = _stage_ctx(w)
        how, _calls, _plan = run_stage(w, o, s)
        assert isinstance(how, record.Refusal) and '46 of 4047' in str(how), how
    finally:
        CFG.search_sublst.FIT_ON_CENTRE_PX = keep
    # the module refusing (F1-F3) refuses the stage, master_catalog.csv untouched
    w = World('stage_f1')
    cat, h = _catalog(w)
    o, s, st, _said = _stage_ctx(w)
    how, _calls, _plan = run_stage(w, o, s, fail='REFUSED: 1 detection(s) without the frame their search read, e.g.\n')
    assert isinstance(how, record.Refusal) and 'REFUSED: 1 detection(s)' in str(how) and sha1(cat) == h, how
    assert not os.path.exists(w.part) and not os.path.exists(w.part + '.part'), 'a .part of the failed call kept'
    assert 'f4_night_pool' not in st.meta
    # the dry form plans the wrapper and the pool, and runs nothing
    w = World('stage_dry')
    o, s, st, _said = _stage_ctx(w, dry=True)
    how, calls, plan = run_stage(w, o, s)
    assert how == 'returned' and calls == [] and st.meta == {}, (how, calls, st.meta)
    assert any(p.startswith(f'fitted positions (night pass): python3 {WRAP} {script} ') and
               p.split('   >>')[0].endswith('--out ' + os.path.join(w.U, 'master_catalog.csv.part'))
               for p in plan), plan
    assert any('F4 at the night\'s LST pool (S-G14 scope)' in p and w.F in p and 'frozen_state.json' in p
               for p in plan), plan
    assert any(p.startswith('fitted positions (night pass)') and 'catalog_fitpos.NIGHT_MODULE_SHA1, given in '
               f'{CS.FIT_NIGHT_SHA1_ENV}' in p for p in plan), plan
    print('stage (night): the wrapper with --out .part; the pool passes and replaces, or refuses with the catalog '
          'untouched')


def test_stage_lst_wide():
    w = World('stage_lst')
    U = os.path.join(w.d, 'catalog_lst')
    os.makedirs(U)
    o, s, st, _said = _stage_ctx(w)
    o.U, o.night, o.frozen_from, o.src = U, None, None, os.path.join(w.d, 'jobs')
    o.log.path = os.path.join(U, 'catalogs.log')
    _catalog(types.SimpleNamespace(U=U))
    keep = CS.night_fit_pool
    CS.night_fit_pool = lambda *a, **k: (_ for _ in ()).throw(AssertionError('the record pool ran in an LST-wide pass'))
    try:
        how, calls, plan = run_stage(w, o, s)
    finally:
        CS.night_fit_pool = keep
    script = os.path.join(TMP, 'ops', 'sublst_fit_positions.py')
    nproc = str(CS.shared('catalog_fitpos', 'NPROC', 'sublst'))
    a = [U, '--search-root', o.src, '--label', LABEL] + CS.k_arg() + ['--nproc', nproc]
    assert how == 'returned' and calls == [(script, a)], (how, calls)
    assert (os.path.join(U, 'master_catalog.csv'), 'fitted_catalog', {}) in st.outputs, st.outputs
    assert 'f4_night_pool' not in st.meta and not any('night pass' in p for p in plan), (st.meta, plan)
    # the plan line and the code fingerprint are the base's (be305a7b), word for word
    assert f'fitted positions: python3 {script} ' + ' '.join(a) + '   >> catalogs.log (S-G14: F1-F4 in the module)' \
        in plan, plan
    assert len(st.code) == 1 and st.code[0][0] == script and WRAP not in st.code[0], st.code
    print('stage (LST-wide): the module itself, with exactly its arguments; no wrapper, no record pool')


# ---- the content test ----------------------------------------------------------------------------------------------
def _fitted_catalog(d, n=36, on=2):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, 'master_catalog.csv')
    with open(p, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['cand_id', 'ra', 'dec'] + list(CT.DET_COLS))
        for i in range(n):
            wr.writerow([f'U_{i:05d}', '10.0', '20.0', 'gaussian', '10.0', '20.0', '', '', '0.0', '3.0', '2.5', '',
                         '8.0', '0.5', '', '10.0', '20.0'])
    with open(os.path.join(d, 'fit_positions_summary.json'), 'w') as f:
        json.dump(dict(rows=n, fitted_rows=n, fitted_on_pixel_centre=on, refused=[]), f)
    return p


def test_content_test():
    w = World('content', mine=(36, 2), f=(3941, 4))
    p = _fitted_catalog(w.U, 36, 2)
    recs = [os.path.join(x, 'fit_positions_record.csv') for x in (w.F, w.N[0], w.U)]
    alone = CT.fitted_positions(p)
    assert alone[0] is False and '2 of 36 fitted rows on a pixel centre' in alone[2], alone
    pooled = CT.fitted_positions(p, f4_pool_records=recs)
    assert pooled[0] is True, pooled
    w2 = World('content_excess', nights=((30, 0), (40, 40)))
    p2 = _fitted_catalog(w2.U, 36, 1)
    recs2 = [os.path.join(w2.F, 'fit_positions_record.csv')] + [os.path.join(x, 'fit_positions_record.csv')
                                                                 for x in w2.N + [w2.U]]
    bad = CT.fitted_positions(p2, f4_pool_records=recs2)
    assert bad[0] is False and '46 of 4047 fitted rows of the LST pool (4 fit records) on a pixel centre' in bad[2], bad
    gone = CT.fitted_positions(p, f4_pool_records=recs + [os.path.join(w.d, 'nowhere.csv')])
    assert gone[0] is False and 'missing or unreadable' in gone[2], gone
    # as the stage counts (review of #280): a nan, an infinite or a truncated row makes the record unreadable, never a
    # fitted or an unfitted row; a row exactly ON_CENTRE_PX from a pixel centre is not on it (x < px)
    for what, text in (('nan', 'bad_00001,V,nan,gaussian\n'), ('inf', 'bad_00001,V,-inf,gaussian\n'),
                       ('truncated', 'bad_00001,V\n'), ('long', 'bad_00001,V,0.27,gaussian,x\n')):
        w3 = World('content_' + what)
        p3 = _fitted_catalog(w3.U, 36, 1)
        with open(os.path.join(w3.N[0], 'fit_positions_record.csv'), 'a') as f:
            f.write(text)
        r3 = [os.path.join(x, 'fit_positions_record.csv') for x in (w3.F, w3.N[0], w3.U)]
        got = CT.fitted_positions(p3, f4_pool_records=r3)
        assert got[0] is False and 'missing or unreadable' in got[2] and w3.N[0] in got[2], (what, got)
    w4 = World('content_edge', mine=(36, 2), f=(3941, 4))
    with open(os.path.join(w4.N[0], 'fit_positions_record.csv'), 'a') as f:
        f.writelines(f'edge_{i:03d},V,0.0100,gaussian\n' for i in range(40))
    p4 = _fitted_catalog(w4.U, 36, 2)
    edge = CT.fitted_positions(p4, f4_pool_records=[os.path.join(x, 'fit_positions_record.csv')
                                                    for x in (w4.F, w4.N[0], w4.U)])
    assert edge[0] is True, edge
    print('content test: F4 on the pool\'s records when given, on the night\'s summary otherwise')


TESTS = [test_census, test_wrapper, test_pool, test_stage_night, test_stage_lst_wide, test_content_test]


def main():
    global TMP
    TMP = tempfile.mkdtemp(prefix='test_f4_night_pool_')
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f'PASS  {t.__name__}', flush=True)
            except Exception as e:                 # noqa: BLE001
                failed += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
