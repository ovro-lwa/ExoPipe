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
                              unchanged. Where production's module is on this node: F1 refuses through the wrapper
  test_pool                   night_fit_pool: the 15h 2025-04-08-style case (1 of 36 alone; pool 6 of 4,007) passes, and
                              a 2-of-36 night passes only with the LST-wide pass in the pool; a pooled excess refuses;
                              a missing earlier-night or LST-wide record refuses (meta names it); a stale record, a
                              cand_id in two records, a grouping of another all-nights pass, I and V groupings that
                              disagree and an unreadable grouping refuse; another LST's nights and the night itself
                              (when already grouped) are not pooled twice
  test_stage_night            st_fitpos of a night pass: the wrapper is called with --out <U>/master_catalog.csv.part; a
                              passing pool replaces master_catalog.csv with the .part and is recorded (meta, note,
                              inputs, the content test's pool records); a refused pool leaves master_catalog.csv
                              untouched and removes the .part; the module's px must be catalog_fitpos.ON_CENTRE_PX; the
                              search's px is not used; the dry form plans the wrapper and the pool
  test_stage_lst_wide         st_fitpos of the LST-wide pass calls the module itself with exactly the arguments it
                              had before (no wrapper, no --out, no record pool)
  test_content_test           the fitted_catalog content test counts F4 on the pool's records when the night pass gives
                              them, on the night's own summary otherwise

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


def run_module(target, args):
    env = dict(os.environ)
    env.pop('EXOPIPE3_SITE', None)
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
    rc, out = run_module(WRAP, [odd] + args + ['--out', part])
    assert rc == 2 and 'inside a function' in out, (rc, out)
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
        rc, out = run_module(WRAP, [PROD, P, '--search-root', os.path.join(TMP, 'nosearch'), '--label', LABEL, '--k',
                                    'I=0.464,0.450', '--k', 'V=0.599,0.602', '--nproc', '1', '--out', c + '.part'])
        assert rc == 1 and 'REFUSED: 3 detection(s) without the frame their search read' in out, (rc, out[-2000:])
        assert sha1(c) == h and not os.path.exists(c + '.part')
        print('wrapper: production\'s module refuses F1 through the wrapper')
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
    """An LST-wide pass F, earlier nights of 15h appended to it, this night U, and the grouping's record of them
    (grouping_stage.recorded_inputs stubbed: {Stokes: (runs, nights)} or an exception)."""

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
        nd = [('15h', D) for D in self.N] + [('16h', self.other)]
        self.grouping = {st: ({'15h': self.F, '16h': os.path.join(self.d, 'catalog_16h_B')}, list(nd))
                         for st in ('I', 'V')}
        self.ctx = types.SimpleNamespace(U=self.U, frozen_from=self.F, lst='15h',
                                         grouping_dir=os.path.join(self.d, 'g'),
                                         night='2025-04-08')

    def recorded(self, grouping_dir, stokes):
        assert grouping_dir == self.ctx.grouping_dir
        g = self.grouping[stokes]
        if isinstance(g, Exception):
            raise g
        return g

    def pool(self, px=0.01, max_frac=0.01):
        keep = GS.recorded_inputs
        GS.recorded_inputs = self.recorded
        meta = {}
        try:
            return CS.night_fit_pool(self.ctx, self.part, px, max_frac, meta), meta
        except record.Refusal as e:
            return e, meta
        finally:
            GS.recorded_inputs = keep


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
    # the grouping: of another all-nights pass, I and V disagreeing, or unreadable - each refuses
    w = World('pool_other_pass')
    w.grouping['V'] = ({'15h': os.path.join(w.d, 'elsewhere')}, w.grouping['V'][1])
    got, _ = w.pool()
    assert isinstance(got, record.Refusal) and 'not from --sublst-frozen-from' in str(got), got
    w = World('pool_iv', nights=((30, 0), (20, 0)))
    w.grouping['V'] = (w.grouping['V'][0], w.grouping['V'][1][:1])
    got, _ = w.pool()
    assert isinstance(got, record.Refusal) and 'Stokes I and V groupings name different nights' in str(got), got
    w = World('pool_nogroup')
    w.grouping['I'] = GS.StageRefusal('no record of a 10-minute grouping run of Stokes I')
    got, _ = w.pool()
    assert isinstance(got, record.Refusal) and 'cannot be read' in str(got), got
    # another LST's nights are not pooled; this night, already grouped (a pass run again), is pooled once, from U
    w = World('pool_regroup')
    for st in ('I', 'V'):
        w.grouping[st][1].append(('15h', w.U + '/'))
    got, meta = w.pool()
    assert got is meta and (meta['on'], meta['fitted']) == (6, 4007) and len(meta['sources']) == 3, (got, meta)
    print('pool: 6 of 4,007 passes (1 of 36 alone); excess, missing/stale/duplicate records and bad groupings refuse')


# ---- the stage -----------------------------------------------------------------------------------------------------
def _stage_ctx(w, dry=False):
    os.makedirs(os.path.join(w.U, '_side'), exist_ok=True)
    said = []
    jobs = os.path.join(w.d, 'jobs')
    os.makedirs(jobs, exist_ok=True)
    o = types.SimpleNamespace(U=w.U, src=os.path.join(w.U, '_side', 'night_view'), jobs_src=jobs, lst='15h',
                              label=LABEL, dry=dry, night=w.ctx.night, frozen_from=w.F, grouping_dir=w.ctx.grouping_dir,
                              py={'default': 'python3'}, c=types.SimpleNamespace(ELEV_FLOOR_DEG=20.0), clv=TMP,
                              ops=os.path.join(TMP, 'ops'), opsc=lambda n: os.path.join(TMP, 'ops', n), env=lambda: {},
                              log=types.SimpleNamespace(say=said.append, path=os.path.join(w.U, 'catalogs.log')))
    o.search_jobs = lambda: CS.Ctx.search_jobs(o)
    st = types.SimpleNamespace(inputs=[], notes=[], meta={}, outputs=[], code=[])
    s = types.SimpleNamespace(inp=st.inputs.append, code=lambda *a: st.code.append(a),
                              out=lambda p, c, **k: st.outputs.append((p, c, k)), keep_stage_copy=lambda: None,
                              u=types.SimpleNamespace(meta=st.meta, note=st.notes.append))
    return o, s, st, said


def run_stage(w, o, s, module_px='0.01', fail=None):
    """st_fitpos with the module's call stubbed: a wrapper call writes this night's record and .part (as the module
    does) and ends with the module's OK line and the wrapper's done line; the in-process gates after it (the elevation
    floor, the ghost-track gate) are stubbed, so the stage runs to its outputs."""
    calls = []

    def fake_call(ctx, s_, target, args, **k):
        calls.append((target, list(args)))
        if fail:
            return types.SimpleNamespace(ok=False, rc=1, tail=fail)
        out = args[args.index('--out') + 1] if '--out' in args else None
        if out:
            rec = os.path.join(w.U, 'fit_positions_record.csv')
            shutil.copy2(w.part, out) if os.path.exists(w.part) else write_part(w.U, rec)
        done = (f'FIT-POSITIONS-NIGHT done: module sha1 x; ON_CENTRE_MAX_FRAC inf; ON_CENTRE_PX {module_px}; '
                f'--out {out}\n')
        tail = 'FIT-POSITIONS-OK 36 detections -> x\n' + (done if out else '')
        return types.SimpleNamespace(ok=True, rc=0, tail=tail)

    keep = CS.call, CS.elevation_floor_fitted, CS.ghost_gate_fitted, CS.fit_on_centre_pool, GS.recorded_inputs
    CS.call, GS.recorded_inputs = fake_call, w.recorded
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
        CS.call, CS.elevation_floor_fitted, CS.ghost_gate_fitted, CS.fit_on_centre_pool, GS.recorded_inputs = keep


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
    o, s, st, said = _stage_ctx(w)
    how, calls, _plan = run_stage(w, o, s)
    assert how == 'returned', how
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
    # the module's px must be catalog_fitpos.ON_CENTRE_PX; the search's px is not used
    from exopipe.phase3.config import CFG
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
    assert 'f4_night_pool' not in st.meta
    # the dry form plans the wrapper and the pool, and runs nothing
    w = World('stage_dry')
    o, s, st, _said = _stage_ctx(w, dry=True)
    how, calls, plan = run_stage(w, o, s)
    assert how == 'returned' and calls == [] and st.meta == {}, (how, calls, st.meta)
    assert any(p.startswith(f'fitted positions (night pass): python3 {WRAP} {script} ') and
               p.split('   >>')[0].endswith('--out ' + os.path.join(w.U, 'master_catalog.csv.part'))
               for p in plan), plan
    assert any('F4 at the night\'s LST pool (S-G14 scope)' in p and w.F in p for p in plan), plan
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
