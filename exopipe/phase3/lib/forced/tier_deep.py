"""exopipe3 forced --tier deep: family B (stage catflux: forced flux at each served source's catalogue position on the run's
own search frame, p3s3_forced_phot.py in place, p3s3_pass.sh:100-101) and the family-A page stage (stage panels: review pages
of the deep HWJ / 10 pc forced measurements, deep_forced_panels.py in place on the rows of photometry's evaluation).

The deep family-A MEASUREMENT (frame list, staging, 32 shards, evaluation) is `exopipe3 photometry --tier deep` (refactor
chat decision 6, 2026-10-13); this module reads its evaluate record.

--out is the directory the stage writes into (its records go to <out>/_records/forced/):
  catflux  the deep run directory whose catalogues it completes - the catalog step's --out (default
           <paths.TRANSIENTS_ROOT>/Run_<LABEL>), so the catalog's D-G22 gate finds this record beside its own;
           with --epochs <LST>_<night> (ONE item, the per-hour chain): the night's own directory, where `catalog --tier deep
           --incremental` wrote its delta catalogs (lib/catalog/incremental_deep.py). The same script measures those (the all-
           nights catalogs keep their values: a function of frame and position), in a run-shaped directory of links to the
           PUBLISHED search attempts of every cell their rows name (the shared resolver, photometry's published_frame_dirs), so
           no link of the run directory is read or made. Before the first all-nights pass it refuses in words; a night that
           the catalog step did not add ends no-input;
  panels   the isolated page run directory (default <paths.TRANSIENTS_ROOT>/<--deep-panels-run>).
"""
import csv
import glob
import os
import re
import shutil

from exopipe.phase3.core.record import Refusal, NoInput
from exopipe.phase3.lib.forced import common as K


def add_arguments(p):
    g = p.add_argument_group('deep tier (catflux: forced flux at the catalogue position, family B; panels: pages of the '
                             'photometry step\'s deep HWJ / 10 pc evaluation)')
    g.add_argument('--deep-panels-run', metavar='NAME',
                   help='panels: the isolated page run directory under paths.TRANSIENTS_ROOT (run 3: Run_P3S4_forced3); '
                        'not needed with --out (= the page run directory); refused when it holds products unless --fresh')
    g.add_argument('--deep-eval-run', metavar='DIR',
                   help='panels: the photometry step\'s deep run directory (its --out); the rows are the '
                        'targets_above_threshold.csv its evaluate record lists (forced_panels.EVAL_RECORD)')
    g.add_argument('--deep-targets-csv', metavar='FILE',
                   help='panels: render these rows instead (production passes the eval file explicitly; runs 1-3 have no '
                        'photometry record)')


def default_out(args, stages):
    """The production directory of the selected deep stage (see the module docstring)."""
    c = K.cfg()
    if 'panels' in stages:
        return os.path.join(c.paths.TRANSIENTS_ROOT, args.deep_panels_run or '_forced_panels_run_not_given')
    if getattr(args, 'epochs', None) and args.run_label:
        from exopipe.phase3.lib.catalog import incremental_deep as ID
        return ID.default_out(_item_args(args))
    return os.path.join(c.paths.TRANSIENTS_ROOT, 'Run_%s' % _label(args)) if args.run_label else \
        '/tmp/exopipe3_forced_no_run_label'


def _label(args):
    lab = args.run_label or ''
    return lab[4:] if lab.startswith('Run_') else lab


def _item_args(args):
    """The arguments as the per-hour catalog item reads them (its run label is without `Run_`)."""
    import copy
    a = copy.copy(args)
    a.run_label = _label(args)
    return a


def run(args, run):
    stages = K.selected_stages(args, 'deep')
    if len(stages) > 1:
        raise Refusal('catflux and panels write into different directories (--out is the catalog run dir for catflux, the '
                      'page run dir for panels): run them as two invocations')
    if args.cells:
        raise Refusal('the deep forced stages take no --cells: catflux completes every catalogue of the run directory, panels '
                      'renders every row of the evaluation (the photometry step selects cells)')
    if not args.run_label:
        raise Refusal('G1 searched run required: --run LABEL (e.g. P3S5) - no default (D7, '
                      'FIX-REFACTOR-DEFECTS-D2-D6-D7-D9-D10-AND-RULINGS-D1-D5-D8-20261013)')
    if getattr(args, 'epochs', None) and stages == ['catflux']:
        return night_catflux(args, run)
    src = os.path.join(K.cfg().paths.TRANSIENTS_ROOT, 'Run_%s' % _label(args))
    from exopipe.phase3.lib.serve import versions
    src = versions.reads(src)            # a versioned run: its work directory (the catalog's own products), never a version
    {'catflux': stage_catflux, 'panels': stage_panels}[stages[0]](args, run, src)
    return None


# ---------------------------------------------------------------------------------------------------------------------
# stage catflux (family B)
# ---------------------------------------------------------------------------------------------------------------------

def stage_catflux(args, run, src):
    c = K.cfg()
    cf = c.forced_catflux
    U = os.path.abspath(run.out_root)
    files = sorted(p for d in sorted(glob.glob(os.path.join(U, cf.CATALOG_GLOB)))
                   for p in glob.glob(os.path.join(d, cf.SURVIVORS_GLOB)))
    K.plan('[catflux] p3s3_forced_phot.py %s in place: %d survivors catalogues in %s (P3S2_ROOTS_CSV=%s)'
           % (U, len(files), cf.CATALOG_GLOB, cf.ROOTS_CSV))
    if run.dry_run:
        for what, p in (('run directory', U), ('its vresid/', os.path.join(U, 'vresid')),
                        ('its iresid/', os.path.join(U, 'iresid')), ('Stokes I fallback root', c.paths.COADD_SB_ROOT)):
            h = K.host_of(p)
            K.plan('[catflux]   input %s %s: %s%s' % (what, p, 'found' if os.path.exists(p) else 'MISSING',
                                                     '' if h in (None, K.hostname()) else ' (on %s: run there)' % h))
        return
    name = 'catflux'
    if K.resumed(run, name, None, tier='deep', stage='catflux'):
        return
    with run.unit(name, tier='deep', stage='catflux', family='B', run_dir=U, src_run=src) as u:
        K.require_host(U, 'the run directory')
        for sub in ('vresid', 'iresid'):
            if not os.path.isdir(os.path.join(U, sub)):
                u.refuse('G21 %s/%s missing: the forced flux is measured on the run\'s OWN search frames only '
                         '(p3s3_forced_phot.py:26-31)' % (U, sub))
        K.require_host(c.paths.COADD_SB_ROOT, 'the Stokes I fallback frames (p3s2_frames.isub_path)')
        if not files:
            raise NoInput('no %s/%s in %s' % (cf.CATALOG_GLOB, cf.SURVIVORS_GLOB, U))
        for p in files:
            u.plan(p, 'catalog_forced_columns')
        res = K.call(u, K.script('catflux'), [U], c.forced.PYTHON_KEY['catflux'], K.records_log(run, name),
                     env={'P3S2_ROOTS_CSV': cf.ROOTS_CSV}, cwd=U, stage='catflux')
        m = re.search(cf.DONE_RE, res.text)
        if res.rc != 0 or not m:
            u.refuse('G21 p3s3_forced_phot failed (exit %d; the publish chain stops, D10): %s' % (res.rc, res.why()))
        u.meta['measured'], u.meta['without_frame'] = int(m.group(1)), int(m.group(2))
        # inputs = the catalogues as catflux left them (it rewrites its own inputs): --resume skips only while nobody
        # changed them since
        for p in files:
            u.add_input(p)
            u.add_output(p, 'catalog_forced_columns', run_dir=U)


# ---------------------------------------------------------------------------------------------------------------------
# stage catflux of one night (--epochs): the night's delta catalogs, on the published attempts
# ---------------------------------------------------------------------------------------------------------------------

NIGHT_RUN = os.path.join('_side', 'forced_run')      # in the night directory: the run-shaped directory the script reads


def night_catflux(args, run):
    """`forced --tier deep --run <label> --epochs <LST>_<night>` (module text): the forced flux columns of the night's delta
    catalogs, written into them. One unit `catflux` under the night directory."""
    from exopipe.phase3.lib.catalog import incremental_deep as ID
    ep = K.epochs(args)
    if len(ep) != 1:
        raise Refusal('forced --tier deep --epochs takes ONE item <LST>_<YYYY-MM-DD> per invocation (got %d): it completes the '
                      'catalogs of that night\'s own directory' % len(ep))
    (lst, night), a = ep[0], _item_args(args)
    label = a.run_label
    F = ID.frozen_dir(a)                                # the run's work directory
    # judged before the writer lock is taken: another hour's live commit is waited for (incremental_deep LOCKS)
    got = ID.standing(F, label, wait_s=0 if run.dry_run else K.cfg().catalog_incremental.DEEP_NIGHT_LOCK_WAIT_S)
    out = ID.standing_item(got, lst, night)
    if not run.dry_run:
        ID.hold_writer(a, F)
    if ID._real(run.out_root) != ID._real(out):
        raise Refusal('--out %s: the night %s of %s was added from %s, and its catalogs are completed there'
                      % (run.out_root, night, lst, out))
    doc, sha = delta_doc(out)
    cats = {S: k['catalog'] for S, k in sorted(doc['keys'].items())}
    own = {(L, n) for L, n, _d in got['nights']}
    K.plan('[catflux] night %s of %s: p3s3_forced_phot.py on the delta catalogs %s of %s, frames from the published attempts'
           % (night, lst, ', '.join(cats) or '(none)', out))
    if run.dry_run:
        return None
    name = 'catflux'
    dirs, notes = frame_dirs(label, F, wanted_cells(cats), {lst})
    ident = dict(delta_sha1=sha, frames=_named(dirs))
    run.resume = not run.fresh              # the chain's item again: kept when its catalogs, frames, code and config are the same
    if K.resumed(run, name, None, identity=ident, tier='deep', stage='catflux', night=night, lst=lst):
        return None
    with run.unit(name, tier='deep', stage='catflux', family='B', run_dir=out, night=night, lst=lst, **ident) as u:
        for x in notes:
            u.note(x)
        if not any(_survivors(d) for d in cats.values()):
            raise NoInput('the deltas of %s_%s hold no survivors catalogue' % (lst, night))
        measure(u, os.path.join(out, NIGHT_RUN), cats, dirs, own, K.records_log(run, name))
    return None


def delta_doc(d):
    """(the night directory's delta record, its sha1)."""
    import json
    from exopipe.phase3.lib.catalog import incremental_deep as ID
    p = os.path.join(d, ID.DELTA)
    with open(p) as f:
        return json.load(f), ID._sha1(p)


def night_owes(label):
    """incremental_deep.standing's ``ready`` for the steps that read the night's catalogs WITH their flux columns: '' when the
    night's catflux record is done for this delta record and every row of its survivors catalogs carries the columns."""
    def ready(d, doc):
        from exopipe.phase3.core import record
        rec = record.load_record(d, 'forced', 'catflux') or {}
        run_it = 'run `exopipe3 forced --tier deep --run %s --epochs %s_%s`' % (label, doc.get('lst'), doc.get('night'))
        cats = [k['catalog'] for k in doc['keys'].values()]
        if not any(_rows(p) for c in cats for p in _survivors(c)):
            return ''
        if rec.get('status') != 'done' or (rec.get('meta') or {}).get('delta_sha1') != delta_doc(d)[1]:
            return 'its forced flux is not measured (forced record: %s) - %s' % (rec.get('status') or 'none', run_it)
        lacks = [p for c in cats for p in _survivors(c) if not has_columns(p)]
        return '%s lacks the forced flux columns - %s' % (lacks[0], run_it) if lacks else ''
    return ready


def has_columns(path):
    """Every row of a survivors file carries the forced columns (their method named: a value or the words for none)."""
    cols = K.cfg().forced_catflux.COLUMNS
    return all(all(c in r for c in cols) and r['forced_method'] for r in _rows(path))


def _rows(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def _survivors(d):
    return sorted(glob.glob(os.path.join(d, K.cfg().forced_catflux.SURVIVORS_GLOB)))


def _named(dirs):
    return {'%s|%s' % k: v for k, v in sorted(dirs.items())}


def wanted_cells(cats):
    """{(cell, Stokes)} of the best detections of the catalogs' rows ({key: directory}): the frames the script reads."""
    from exopipe.phase3.lib.forced import tests as T
    out = set()
    for key, d in cats.items():
        for p in _survivors(d):
            for r in _rows(p):
                lst, band, _date = T._cat_frame(r)
                out.add(('%s_%s' % (lst, band), key[0]))
    return out


def frame_dirs(label, F, want, own):
    """({(cell, Stokes): directory of its searched frames}, [notes]) of the cells ``want``: the published attempt of each by
    the shared resolver (photometry steps_deep.published_frame_dirs). A cell of an LST of ``own`` (the hours of the added
    nights being shown) must have one: Refusal. Of another LST, whose rows are the all-nights pass's, a cell without a
    published attempt is read where the all-nights pass read it (the run directory's own link), with a note."""
    from exopipe.phase3.lib.photometry import steps_deep as SD
    sub = K.cfg().photometry_frames.FRAME_SUBDIR
    dirs, notes = {}, []
    for lst in sorted({c.split('_', 1)[0] for c, _S in want}):
        cells = {c for c, _S in want if c.split('_', 1)[0] == lst}
        try:
            got = SD.published_frame_dirs(label, {lst: None}, cells)[0]
        except (Refusal, NoInput) as e:
            if lst in own:
                raise
            got = {}
            notes.append('%s: no published attempts by the resolver (%s)' % (lst, str(e)[:200]))
        for k in sorted(x for x in want if x[0] in cells):
            d = got.get(k)
            if d and os.path.isdir(d):
                dirs[k] = d
                continue
            if lst in own:
                raise Refusal('G21 %s Stokes %s: %s - the forced flux of the added night is measured on its published search '
                              'frames only' % (k + (('its published attempt holds no frames at %s' % d) if d else
                                                    'no published attempt',)))
            d = os.path.realpath(os.path.join(F, sub[k[1]], k[0]))
            if os.path.isdir(d):
                dirs[k] = d
                notes.append('%s Stokes %s: no published attempt; frames where the all-nights pass read them (%s)' % (k + (d,)))
            else:
                notes.append('%s Stokes %s: no frames (no published attempt, no link of the all-nights pass)' % k)
    return dirs, notes


def link_frames(run_dir, dirs):
    """The run-shaped links <run_dir>/{vresid,iresid}/<cell> -> each cell's searched frames; earlier links are replaced."""
    sub = K.cfg().photometry_frames.FRAME_SUBDIR
    for S in ('V', 'I'):
        d = os.path.join(run_dir, sub[S])
        os.makedirs(d, exist_ok=True)
        want = {c: t for (c, s), t in dirs.items() if s == S}
        for n in os.listdir(d):
            p = os.path.join(d, n)
            if not os.path.islink(p):
                raise Refusal('%s is no link: %s holds only links to the searched frames' % (p, d))
            if want.get(n) != os.readlink(p):
                os.unlink(p)
        for c, t in want.items():
            if not os.path.islink(os.path.join(d, c)):
                os.symlink(t, os.path.join(d, c))


def measure(u, run_dir, cats, dirs, own, log):
    """p3s3_forced_phot.py on copies of the survivors catalogs ``cats`` ({key: directory}) in ``run_dir``, whose frames are
    the links to ``dirs`` (frame_dirs); each measured file then takes its place in its catalog directory (atomically, and
    only where its bytes differ). Refuses (G21) a failed script, and a row whose best detection is of an added night
    (``own``: {(lst, night)}) when that night's frame is not in the published attempt."""
    from exopipe.phase3.core import placement
    from exopipe.phase3.lib.forced import tests as T
    cf = K.cfg().forced_catflux
    sub = K.cfg().photometry_frames.FRAME_SUBDIR
    K.require_host(K.cfg().paths.COADD_SB_ROOT, 'the Stokes I fallback frames (p3s2_frames.isub_path)')
    os.makedirs(run_dir, exist_ok=True)
    link_frames(run_dir, dirs)
    pairs, lost = [], []
    for key, d in sorted(cats.items()):
        c = os.path.join(run_dir, 'source_catalogs_%s' % key)
        if os.path.lexists(c):
            shutil.rmtree(c)
        os.makedirs(c)
        for p in _survivors(d):
            u.plan(p, 'catalog_forced_columns')
            pairs.append((os.path.join(c, os.path.basename(p)), p))
            shutil.copyfile(p, pairs[-1][0])
            for r in _rows(p):
                lst, band, date = T._cat_frame(r)
                f = os.path.join(run_dir, sub[key[0]], '%s_%s' % (lst, band),
                                 '%s_%s_redo_resid_%s.fits' % (date, key[0], band))
                if (lst, date[:10]) in own and not os.path.isfile(f):
                    lost.append('%s %s (%s)' % (key, r.get('source_id'), os.path.basename(f)))
    if lost:
        u.refuse('G21 %d row(s) of an added night without its searched frame in the published attempt, e.g. %s'
                 % (len(lost), lost[:3]))
    res = K.call(u, K.script('catflux'), [run_dir], K.cfg().forced.PYTHON_KEY['catflux'], log,
                 env={'P3S2_ROOTS_CSV': cf.ROOTS_CSV}, cwd=run_dir, stage='catflux')
    m = re.search(cf.DONE_RE, res.text)
    if res.rc != 0 or not m:
        u.refuse('G21 p3s3_forced_phot failed (exit %d; the publish chain stops, D10): %s' % (res.rc, res.why()))
    u.meta['measured'], u.meta['without_frame'] = int(m.group(1)), int(m.group(2))
    bad = [q for q, _p in pairs if not has_columns(q)]
    if bad:
        u.refuse('G21 p3s3_forced_phot left %d file(s) without the forced columns, e.g. %s' % (len(bad), bad[0]))
    placed = 0
    for q, p in pairs:
        with open(q, 'rb') as a, open(p, 'rb') as b:
            same = a.read() == b.read()
        if not same:
            placement.copy(q, p)
            placed += 1
        u.add_input(p)
        u.add_output(p, 'catalog_forced_columns', run_dir=run_dir)
    u.meta['files_placed'] = placed
    for key in cats:                        # the copies; the links stay (the content test of a --resume reads them)
        shutil.rmtree(os.path.join(run_dir, 'source_catalogs_%s' % key))


# ---------------------------------------------------------------------------------------------------------------------
# stage panels (family A pages)
# ---------------------------------------------------------------------------------------------------------------------

def _targets(args, run):
    """(targets csv, where it came from)."""
    pc = K.cfg().forced_panels
    if args.deep_targets_csv:
        return os.path.abspath(args.deep_targets_csv), 'given (--deep-targets-csv)'
    if not args.deep_eval_run:
        raise Refusal('panels needs the rows: --deep-eval-run DIR (the photometry step\'s deep run, its evaluate record) or '
                      '--deep-targets-csv FILE')
    step, unit = pc.EVAL_RECORD
    if run.dry_run and not os.path.exists(os.path.join(args.deep_eval_run, '_records', step, unit + '.json')):
        return os.path.join(args.deep_eval_run, 'out', 'eval', pc.EVAL_TARGETS), 'photometry record not yet written'
    rec = K.load_done(args.deep_eval_run, step, unit, 'the photometry evaluation')
    hits = K.outputs_of(rec, basename=pc.EVAL_TARGETS)
    if len(hits) != 1:
        raise Refusal('photometry evaluate record lists %d %s' % (len(hits), pc.EVAL_TARGETS))
    return hits[0], 'photometry record %s' % os.path.join(args.deep_eval_run, '_records', step, unit + '.json')


def stage_panels(args, run, src):
    c = K.cfg()
    pc = c.forced_panels
    P = os.path.abspath(run.out_root)
    tcsv, origin = _targets(args, run)
    K.plan('[panels] deep_forced_panels.py %s %s, then --verify (DEEP_FORCED_SRC_RUN=%s; rows: %s; %s only when the '
           'content test passes)' % (tcsv, P, src, origin, pc.QUEUE))
    if run.dry_run:
        K.plan('[panels]   gate page run directory: %s' % ('HOLDS PRODUCTS (refused without --fresh)'
                                                           if K.nonrecord_entries(P) else 'new'))
        h = K.host_of(src)
        K.plan('[panels]   gate searched run %s: %s%s' % (src, 'found' if os.path.exists(src) else 'MISSING (G1)',
                                                         '' if h in (None, K.hostname()) else ' (on %s: run there)' % h))
        return
    name = 'panels'
    if K.resumed(run, name, None, tier='deep', stage='panels'):
        return
    with run.unit(name, tier='deep', stage='panels', family='A', panels_run=P, targets_csv=tcsv, src_run=src,
                  rows_from=origin) as u:
        K.require_host(src, 'G1 the searched run (the page run links its frames)')
        if K.nonrecord_entries(P) and not run.fresh:
            u.refuse('%s holds products: a page run name is used once (a new --deep-panels-run, or --fresh)' % P)
        if not os.path.exists(tcsv):
            u.refuse('rows %s not found' % tcsv)
        u.add_input(tcsv)
        for fn in c.forced.SAMPLE_FILES.values():
            u.add_input(os.path.join(c.paths.CLV15_ROOT, fn))
        q = os.path.join(P, pc.QUEUE)
        u.plan(q, 'forced_pages')
        os.makedirs(P, exist_ok=True)
        tess = c.site.PYTHON.get(c.forced.PYTHON_KEY['tess'])
        if not tess:
            u.refuse('the site file has no PYTHON[%r] (deep_forced_panels.py runs the TESS coverage with it)'
                     % c.forced.PYTHON_KEY['tess'])
        res = K.call(u, K.script('panels'), [tcsv, P], c.forced.PYTHON_KEY['panels'], K.records_log(run, name),
                     env={'DEEP_FORCED_SRC_RUN': src, 'TESS_PY': tess}, cwd=P, stage='panels')
        if res.rc != 0:
            if res.refused:
                u.refuse('G17-G20 deep_forced_panels: %s' % res.why())
            raise RuntimeError('deep_forced_panels.py exit %d: %s' % (res.rc, res.why()))
        u.meta['tess'] = 'written' if pc.TESS_OK in res.text else 'FAILED (annotation, never a refusal; ledger 1756)'
        u.add_output(q, 'forced_pages', targets_csv=tcsv, src_run=src)
