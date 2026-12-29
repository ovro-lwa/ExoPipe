"""`exopipe3 photometry --tier deep`: target photometry of the deep samples (photometry.SAMPLES_MEASURED['deep']: HWJ, 10 pc)
on the SEARCHED deep frames of a run.

Stages (photometry.STAGES['deep']): frames -> stage -> measure -> evaluate. Each stage reads ONLY the files the previous
stage's record lists (DESIGN 11.5). The deep TIER cutouts and their forced measurement (cutouts, cutmeasure: one cube per
object over every night of an LST hour, photometry_tier_cutouts_20261025.py / photometry_tier_forced_20261026.py in place) run
only when named; lib/photometry/steps_cutouts.py. Engines in place (core/legacy.run): deep_forced_frames.py,
deep_forced_phot.py (one child per shard), deep_forced_eval.py. Shell logic of run_deep_forced_20260928.sh ported here:
frame-list presence (M-CHAIN), the /data07 path rewrite + stage list (:14-26), the copy (:27-29), the staging completeness
check (:30-31, now per file), 32 shards one BLAS thread each (:33), success by exit code + content tests instead of grepping
logs (:34), evaluation (:36).

Units (records <out>/_records/photometry/): frames, stage, measure.shard_NN, evaluate. --out is the RUN directory
(production /fast/gh/main/phase3/deep_forced/run1..run3).

Per hour (--epochs <LST>_<date>): the frames stage reads the frames of the hour's PUBLISHED deep search attempts (the
shared resolver, lib/catalog/incremental_deep.hour_attempts, as the per-hour deep catalog's night view), through a
temporary view of links handed to deep_forced_frames.py as its searched run; the searched run's own iresid/ vresid/
links name the attempts of the all-nights search and never gain a new night. Production has no per-hour photometry: a
departure, flagged. The night's rows are kept; the Stokes V noise gate is decided over the attempt's full night list.
After measure, every (cell, Stokes) of the hour is accounted for by name (hour_account.py, unit hour); a cell that is neither
measured nor explained by a verdict on the night is a refused unit hour.<cell>.
"""
import contextlib
import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import tempfile
from astropy.io import fits
from exopipe.phase3.core.runner import UnitPool

from exopipe.phase3.core import cells as C
from exopipe.phase3.core import placement, record
from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.catalog import deep_records
from exopipe.phase3.lib.masters import pb_apply
from exopipe.phase3.lib.photometry import beam_map, hour_account
from exopipe.phase3.lib.photometry import steps_common as K


# ---------------------------------------------------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------------------------------------------------

def roots_cells():
    """{cell: cell root} of photometry_frames.ROOTS_CSV (the table deep_forced_frames.py reads, :21)."""
    out = {}
    for line in open(K.cfg().photometry_frames.ROOTS_CSV):
        if line.strip():
            q = line.strip().split(',')
            out[q[0]] = q[2]
    return out


def epochs_of(args):
    """{lst: set(dates)} of --epochs (per-hour items <LST>_<date>), or {}."""
    out = {}
    for it in C.expand_epochs(getattr(args, 'epochs', None)):
        lst, date = C.parse_epoch(it)
        out.setdefault(lst, set()).add(date)
    return out


def select_cells(args, roots):
    universe = sorted(roots)
    eps = epochs_of(args)
    if args.cells:
        cells = C.expand(args.cells, universe=universe, kind='cell')
        for c in cells:
            C.parse_cell(c)
        unknown = [c for c in cells if c not in roots]
        if unknown:
            raise ValueError('cells not in %s: %s' % (K.cfg().photometry_frames.ROOTS_CSV, unknown))
    else:
        cells = list(universe)
    if eps:
        cells = [c for c in cells if c.split('_', 1)[0] in eps]
    if args.scopes:
        sc = {s.strip() for s in args.scopes.split(',') if s.strip()}
        cells = [c for c in cells if c.split('_', 1)[1] in sc]
    if args.exclude_cells:
        ex = set(C.expand(args.exclude_cells, universe=universe, kind='cell'))
        cells = [c for c in cells if c not in ex]
    return sorted(cells), eps


def src_run(args):
    """The deep run photometry reads; a versioned run (lib/serve/versions.py): its work directory, never a served version
    (versions.reads, as the catalog's and the forced step's deep readers)."""
    from exopipe.phase3.lib.serve import versions
    c = K.cfg()
    if args.src_run:
        s = os.path.abspath(args.src_run)
    elif args.run_label:
        s = os.path.join(c.paths.TRANSIENTS_ROOT, c.photometry_frames.SRC_RUN_DIR.format(label=args.run_label))
    else:
        s = c.photometry_frames.SRC_RUN
    return versions.reads(s) if s else s


def epoch_label(args, src):
    """The deep run label whose published attempts a per-hour (--epochs) frame list reads: --run, else the name
    Run_<label> of the searched run (--src-run); None when neither names one."""
    if args.run_label:
        return args.run_label
    b = os.path.basename((src or '').rstrip('/'))
    return b[4:] if b.startswith('Run_') and len(b) > 4 else None


def hour_attempts(label, lst):
    """[{cell, stokes, node, att, dir}]: the hour's published deep search attempts by THE shared resolver
    (lib/catalog/incremental_deep.hour_attempts: deep_chain.DeepRun.published_by_resolver), the attempts the per-hour
    deep catalog's night view reads; raises record.Refusal on an attempt the resolver does not settle. The tests
    replace it."""
    from exopipe.phase3.lib.catalog import incremental_deep
    return incremental_deep.hour_attempts(label, lst, K.cfg())


def published_frame_dirs(label, eps, cells):
    """({(cell, S): <attempt>/Run_<label>/<FRAME_SUBDIR[S]>/<cell>}, [the attempts]) of the selected ``cells`` of
    the LSTs of --epochs ``eps``: where each cell's frames are in its published attempt (lib/search/deep_step: an
    attempt holds the searched frames of every night it searched under Run_<label>/). A cell with no published attempt
    has no entry."""
    f = K.cfg().photometry_frames
    want, run_dir = set(cells), f.SRC_RUN_DIR.format(label=label)
    dirs, atts = {}, []
    for lst in sorted(eps):
        for a in hour_attempts(label, lst):
            if a['cell'] in want:
                d = os.path.join(a['dir'], run_dir, f.FRAME_SUBDIR[a['stokes']], a['cell'])
                dirs[(a['cell'], a['stokes'])] = d
                atts.append(dict(a, frames=d))
    return dirs, atts


def build_frames_view(view, dirs):
    """A searched-run layout of links for deep_forced_frames.py (DEEP_FORCED_SRC_RUN=<view>):
    <view>/<FRAME_SUBDIR[S]>/<cell> -> the published attempt's frame directory. The engine lists <view>/<sub>/<cell>/*
    and writes each frame's REAL path (deep_forced_frames.py:38-42), so the frame list names the attempts' files, never
    the view."""
    f = K.cfg().photometry_frames
    for (cell, S), d in sorted(dirs.items()):
        p = os.path.join(view, f.FRAME_SUBDIR[S])
        os.makedirs(p, exist_ok=True)
        os.symlink(d, os.path.join(p, cell))


def remove_frames_view(view):
    """Remove a view of build_frames_view: its links (os.unlink: a link, never its target; a real directory or file
    there raises), its subdirectories and itself."""
    f = K.cfg().photometry_frames
    for sub in sorted(set(f.FRAME_SUBDIR.values())):
        p = os.path.join(view, sub)
        if os.path.isdir(p) and not os.path.islink(p):
            for n in sorted(os.listdir(p)):
                q = os.path.join(p, n)
                if not os.path.islink(q):
                    raise RuntimeError('frames view %s holds %s, which is not a link: left in place' % (view, q))
                os.unlink(q)
            os.rmdir(p)
    os.rmdir(view)


def default_out(args):
    c = K.cfg()
    s = src_run(args)
    label = os.path.basename(s.rstrip('/')) if s else 'Run_UNSET'
    base = os.path.join(c.photometry.OUT_ROOT['deep'], label)
    eps = getattr(args, 'epochs', None)
    if eps:
        items = C.expand(eps, kind='epoch')
        return os.path.join(base, 'epoch_' + items[0] if len(items) == 1 else 'epochs_%d_%s' % (
            len(items), hashlib.sha1(','.join(items).encode()).hexdigest()[:8]))
    return base


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------

def read_rows(path):
    with open(path, newline='') as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)


def write_rows(path, cols, rows):
    """csv.DictWriter with its default CRLF terminator - the engines' own writer (deep_forced_frames.py:57,
    run_deep_forced_20260928.sh:24-25); placed with the existing file's group, mode and ACL, or the directory's rule for a new
    file (core/placement.atomic)."""
    with placement.atomic(path) as tmp:
        write_rows_into(tmp, cols, rows)
    return path


def write_rows_into(path, cols, rows):
    """The same CSV written straight into ``path``: for a caller that holds its own temporary file (inside
    placement.atomic)."""
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def v_noise_bad(rows):
    """{(lst, band): dates} failing the Stokes V 3x noise gate over the FULL night list of each cell (deep_forced_phot.py
    :241-242: THERMNOI > NOISE_GATE_X x the cell median, with >= NOISE_GATE_MIN_NIGHTS values). Per-hour lists keep one
    night, where the engine would skip the gate; the step applies it over the full list instead."""
    import numpy as np
    m = K.cfg().photometry_measure
    by = {}
    for r in rows:
        if r['stokes'] == 'V' and r['thermnoi'] not in ('', '0', '0.0'):
            by.setdefault((r['lst'], r['band']), {})[r['date']] = float(r['thermnoi'])
    bad = {}
    for k, tn in by.items():
        if len(tn) >= m.NOISE_GATE_MIN_NIGHTS['deep']:
            med = float(np.median(list(tn.values())))
            bad[k] = {d for d, v in tn.items() if v > m.NOISE_GATE_X['deep'] * med}
    return bad


def under(p, roots):
    return any(p == r or p.startswith(r.rstrip('/') + '/') for r in roots)


def holder_of(path):
    """The host whose site NODE_LOCAL_ROOTS hold ``path`` (None when no host is named; core/env.node_local_holder)."""
    from exopipe.phase3.core import env
    return env.node_local_holder(path)


def needs_staging(rows):
    """Inputs under photometry_frames.STAGE_PREFIX_ROOTS that this host cannot read (the measuring host's view)."""
    f = K.cfg().photometry_frames
    return sorted({r[k] for r in rows for k in f.STAGE_COLUMNS
                   if r[k] and under(r[k], f.STAGE_PREFIX_ROOTS) and not os.path.exists(r[k])})


def stage_root(args):
    from exopipe.phase3.core import fitsio
    if args.stage_root:
        return os.path.abspath(args.stage_root)
    return os.path.join(fitsio.scratch_root(args.work), K.cfg().photometry_frames.STAGE_SUBDIR)


def stage_write_refusal(stg):
    """The refusal text when the stage root ``stg`` (stage_root: --stage-root, else --work or the site SCRATCH_ROOT,
    plus photometry_frames.STAGE_SUBDIR) lies under a production root (paths.PRODUCTION_ROOTS) that neither
    paths.PRODUCTION_WRITES nor this run's allowance key opens (CFG.run_writes_allowed), else None. The stage writes
    there (os.makedirs, rsync -aL of the inputs) outside --out, so the --out guard never saw it: a --work under a
    production root wrote production unguarded."""
    c = K.cfg()
    root = c.production_root_of(stg)
    if root is None or c.run_writes_allowed(stg):
        return None
    return ('S-ROOT: the stage root %s is under the production root %s, which paths.PRODUCTION_WRITES (False) and this '
            'run\'s allowance key (%s) do not open: the stage copies go to node-local scratch (--work or the site '
            'SCRATCH_ROOT) - nothing staged' % (stg, root, c.allow_key or 'none'))


def unit_names(nsh, shards):
    return ['measure.shard_%02d' % s for s in shards]


def owned_shards(rows, nsh):
    from exopipe.phase3.lib.photometry.tests import shard_cells
    return [s for s in range(nsh) if shard_cells(rows, s, nsh)]


# ---------------------------------------------------------------------------------------------------------------------
# stage frames
# ---------------------------------------------------------------------------------------------------------------------

def frame_inputs(cells, roots, par, src, dirs, eps):
    """([files and directories the frame list is made from], [the files whose presence alone decides]) of the ``cells``: the
    parent catalogue and its digest, the R075 master, the frame directories; and the beam maps and weights.csv, which
    the engine names in the list without reading them. Whether each exists is not looked at here."""
    f = K.cfg().photometry_frames
    read, named = [], []
    for x in cells:
        lst, band = x.split('_', 1)
        p, d = os.path.join(par or '', f.PARENT_NAME.format(lst=lst, band=band)), os.path.join(roots[x], x, 'coadd_final')
        read += [p, p + '.gen.json', os.path.join(d, f.MASTER_NAME.format(band=band))]
        read += [q for q in (dirs.get((x, S)) if eps else os.path.join(src or '', f.FRAME_SUBDIR[S], x) for S in ('I', 'V'))
                 if q]
        named += [os.path.join(d, n) for n in sorted({v.format(band=band) for v in f.PB_NAME.values()} | {f.WEIGHTS_NAME}
                                                     | {pb_apply.deep_pb_name(band, 'R0', 'V')}       # a cell with the empirical beam
                                                     | {pb_apply.peak_pb_name(band, r) for r in ('R0', 'R075')})]
    return read, named


def frames_identity(args, cells, roots, par, src, dirs, atts, eps):
    """What a --resume of the frames unit compares with its record (K.run_resume_ok), besides the recorded inputs. Those name
    only what the EARLIER run read: a cell whose attempt, parent catalogue or beam map appeared since then was in none of
    them, and the unit was skipped with its outdated list (until 2026-12-22). Three digests, so that the reason names the
    kind of change: the selection and roots, the inputs that exist now, and per hour each published attempt with its real
    directory and the night's frames in it (path, size, time)."""
    read, named = frame_inputs(cells, roots, par, src, dirs, eps)
    att = [(a['cell'], a['stokes'], a['att'], os.path.realpath(a['frames']),
            [(p, os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in night_frames(a['frames'], a['cell'], a['stokes'], eps)])
           for a in atts]
    sha = lambda v: hashlib.sha1(json.dumps(v, sort_keys=True).encode()).hexdigest()       # noqa: E731
    return {'identity_selection': sha([cells, sorted((l, sorted(d)) for l, d in eps.items()), args.stokes, src, par,
                                       K.cfg().paths.COADD_SB_ROOT, sorted((x, roots[x]) for x in cells)]),
            'identity_attempts': sha(sorted(att)),          # before the files, which hold the attempts' directories too
            'identity_files': sha([q for q in read + named if os.path.exists(q)])}


def stage_frames(run, args):
    c = K.cfg()
    f = c.photometry_frames
    out = run.out_root
    roots = roots_cells()
    cells, eps = select_cells(args, roots)
    src = src_run(args)
    # --parent-dir pass (catalog.PARENT_FROM_PASS; the per-hour chain): the snapshot of the searched run's latest finished
    # table pass (deep_records.pass_parent_dir, gate P-PASS) - what production exports as P3_PARENT_DIR to that pass
    par, par_how, par_why = deep_records.resolve_parent_arg(args.parent_dir or f.PARENT_DIR, src, args.run_label, c)
    coadd = c.paths.COADD_SB_ROOT
    fl = os.path.join(out, f.FRAMES_FILE)
    K.plan(run, '[frames] %d cells%s -> %s  (deep_forced_frames.py in place: DEEP_FORCED_SRC_RUN=%s P3_PARENT_DIR=%s '
                'P3_COADD_ROOT=%s)' % (len(cells), ' (LSTs of epochs %s)' % sorted('%s_%s' % (l, d) for l, ds in eps.items()
                                                                                   for d in ds) if eps else '',
                                       fl, src if not eps else 'a view of links to the hour\'s published attempts',
                                       par, coadd))
    if not cells:
        raise NoInput('no deep cell selected (roots table %s, --cells/--epochs/--scopes/--exclude-cells)' % f.ROOTS_CSV)
    if eps:
        up = hour_account.chain_refused(cells)
        if up:
            K.plan(run, '[frames]   refused by an earlier step of this chain item, not listed: %s' % sorted(up))
            cells = [x for x in cells if x not in up]
            if not cells:
                return []
    # per hour (--epochs): the frames are the hour's PUBLISHED search attempts' (the shared resolver, as the per-hour
    # deep catalog's night view reads them), not the searched run's links, which name the attempts of the all-nights
    # search and never gain a new night (a departure from production, which has no per-hour photometry: flagged)
    dirs, atts, pub_why = {}, [], None
    if eps:
        label = epoch_label(args, src)
        if not label:
            pub_why = ('F-PUBLISHED: no deep run label (--run, or a --src-run named Run_<label>: %s) names the '
                       'published attempts a per-hour frame list reads' % (src or 'not given'))
        else:
            try:
                dirs, atts = published_frame_dirs(label, eps, cells)
            except Refusal as e:
                pub_why = 'F-PUBLISHED: the shared resolver does not settle the published attempts of %s: %s' % (
                    sorted(eps), e)
    if run.dry_run:
        if par_how:
            K.plan(run, '[frames]   parent catalogues from %s' % par_how)
        if par_why:
            K.would_refuse(run, 'frames', par_why)
        if pub_why:
            K.would_refuse(run, 'frames', pub_why)
        elif eps:
            held = [k for k, p in dirs.items() if night_frames(p, k[0], k[1], eps)]
            K.plan(run, '[frames]   frames from the hour\'s published attempts (shared resolver): %d (cell, Stokes) '
                        'of %d cells, %d of them hold a frame of the night; no published attempt: %s'
                   % (len(dirs), len(cells), len(held), sorted(set(cells) - {x for x, _S in dirs}) or 'none'))
            lack = ['%s_%s' % (x, S) for x in cells for S in ('I', 'V') if S in (args.stokes or 'I,V') and (x, S) not in held]
            if lack:
                K.plan(run, '[frames]   no frame of the night as of now: %s; after measure %s says why for each (exit 2 when '
                            'the cell was refused or nothing explains it)' % (lack, hour_account.FILE))
        for what, p in (('searched run (F-SRCRUN)', src), ('parent catalogues (F-PARENTDIR)', par),
                        ('roots table', f.ROOTS_CSV)):
            if p and os.path.isdir(p) or (what == 'roots table' and p and os.path.exists(p)):
                K.plan(run, '[frames]   %s: %s found' % (what, p))
            else:
                K.would_refuse(run, 'frames', '%s: %s missing (required, no default)' % (what, p or 'not given'))
        rr = sorted({roots[x] for x in cells})
        unread = [r_ for r_ in rr if not os.path.isdir(r_)]
        K.plan(run, '[frames]   cell roots %s readable here (%s): %s' % (rr, K.hostname(), not unread))
        if unread:
            K.would_refuse(run, 'frames', 'cell roots %s not readable on %s (run the frames stage on %s)'
                           % (unread, K.hostname(), sorted({str(holder_of(r_)) for r_ in unread})))
        npar = sum(1 for x in cells if par and os.path.exists(os.path.join(par, f.PARENT_NAME.format(
            lst=x.split('_', 1)[0], band=x.split('_', 1)[1]))))
        K.plan(run, '[frames]   parent catalogues present for %d of %d cells (F-PARENTS refuses the others)' % (npar, len(cells)))
        if args.stokes:
            K.plan(run, '[frames]   --stokes %s: rows of the other Stokes dropped (changes every shard\'s blank-sky sequence)'
                   % args.stokes)
        K.plan(run, '[frames]   unit frames -> output %s (photometry_frame_list)' % fl)
        return []
    ident = {} if par_why or pub_why else frames_identity(args, cells, roots, par, src, dirs, atts, eps)
    if ident and K.run_resume_ok(run, 'frames', None, ident):
        return run.units[-1:]
    with run.unit('frames', tier='deep', stage='frames', src_run=src, parent_dir=par, cells=len(cells), **ident) as u:
        if not src or not os.path.isdir(src):
            u.refuse('F-SRCRUN: the searched deep run is required (--src-run DIR or --run LABEL; no default, D7): %s'
                     % (src or 'not given'))
        if par_why:
            u.refuse(par_why)
        if pub_why:
            u.refuse(pub_why)
        if par_how:
            u.meta['parent_dir_from'] = par_how
        if not par or not os.path.isdir(par):
            u.refuse('F-PARENTDIR: the parent catalogue directory the deep table pass used is required (--parent-dir; '
                     'gate_inputs.py would fall back to the stale Run_P3S4 catalogues): %s' % (par or 'not given'))
        for r_ in sorted({roots[x] for x in cells}):
            if not os.path.isdir(r_):
                u.refuse('cell root %s is not readable on %s: run the frames stage on the host that holds it (site '
                         'NODE_LOCAL_ROOTS: %s)' % (r_, K.hostname(), holder_of(r_) or 'unknown'))
        u.add_input(f.ROOTS_CSV)
        for q in frame_inputs(cells, roots, par, src, dirs, eps)[0]:
            if os.path.exists(q):
                u.add_input(q)
        if eps:
            u.meta.update(frames_from='the hour\'s published attempts (shared resolver)', published_attempts=atts,
                          cells_without_published_attempt=sorted(set(cells) - {x for x, _S in dirs}),
                          without_night_frame=sorted('%s_%s' % k for k, d in dirs.items()
                                                     if not night_frames(d, k[0], k[1], eps)))
        os.makedirs(out, exist_ok=True)
        u.plan(fl, 'photometry_frame_list')
        # the engine writes the list to a temporary file beside it, placed with the existing file's group, mode and ACL, or
        # the directory's rule for a new file; any exception or refusal removes it (core/placement.atomic)
        with frames_source(out, src, dirs, eps) as fsrc, placement.atomic(fl) as tmp:
            res, text = K.call(u, 'frames', [tmp] + cells, 'deep', 'deep_frames', run, 'frames.log',
                               env_extra={'DEEP_FORCED_SRC_RUN': fsrc, 'P3_PARENT_DIR': par, 'P3_COADD_ROOT': coadd},
                               threads=args.threads)
            refused = [(m.group(1), m.group(2)) for m in (re.match(f.REFUSED_RE, ln) for ln in text.splitlines()) if m]
            u.meta['refused_cells'] = refused
            if res.rc != 0:
                if 'IndexError' in text:
                    # deep_forced_frames.py:57 indexes rows[0]: every selected cell gave no row, and the engine crashed BEFORE
                    # printing its per-cell refusals (:59-61). No input only when no selected cell has a search frame at all;
                    # otherwise the cells were refused by the frame-list gates (F-PARENTS / F-PB) - a refusal, not exit 3.
                    with_frames = [x for x in cells if searched_frames(fsrc, x)]
                    if not with_frames:
                        raise NoInput('F-NOFRAMES: no search frame of the %d selected cells under %s (deep_forced_frames.py:57 '
                                      'IndexError)' % (len(cells), 'their published attempts' if eps else src))
                    u.refuse('F-PARENTS/F-PB: every one of the %d selected cells was refused by the frame-list gates '
                             'although %d have search frames (e.g. %s); deep_forced_frames.py crashed at :57 before listing '
                             'the reasons - check the parent catalogues (gate_inputs.parents) and PB maps of these cells'
                             % (len(cells), len(with_frames), with_frames[:3]))
                if 'DEEP_FORCED_SRC_RUN' in text:
                    u.refuse('F-SRCRUN: deep_forced_frames refused (%s)' % res.reason)
                raise RuntimeError('deep_forced_frames.py exit %d: %s' % (res.rc, res.tail[-800:]))
            cols, rows = read_rows(tmp)
            n_engine = len(rows)
            keep, noise = rows, []
            if eps:
                bad = v_noise_bad(rows)
                keep = []
                for r in rows:
                    if r['date'] not in eps.get(r['lst'], ()):
                        continue
                    if r['stokes'] == 'V' and r['date'] in bad.get((r['lst'], r['band']), ()):
                        u.refuse_item(r['path'], 'M-NOISE: Stokes V THERMNOI over %g x the cell median of the full night list '
                                      '(deep_forced_phot.py:241-242; applied here because the per-hour list holds one night)'
                                      % c.photometry_measure.NOISE_GATE_X['deep'], gate='M-NOISE')
                        noise.append(['%s_%s' % (r['lst'], r['band']), r['stokes'], r['date'], r['path']])
                        continue
                    keep.append(r)
                u.meta['noise_refused'] = noise
            if args.stokes:
                ss = {s.strip() for s in args.stokes.split(',')}
                keep = [r for r in keep if r['stokes'] in ss]
            if keep is not rows:
                if not keep:
                    raise NoInput('F-NOFRAMES: no frame of epochs %s / Stokes %s in the frame list (%d engine rows)'
                                  % (sorted(eps), args.stokes, n_engine))
                write_rows_into(tmp, cols, keep)      # the kept rows replace the engine's list in the temporary file
        # deep_forced_frames.py refuses a WHOLE cell (parents :34, no PB_deep map :36, no search frames :55: the cell loop
        # continues) or, without the cell's Robust -0.75 PB map, each Stokes I FRAME (:50-51: the frame loop continues, the V
        # rows of the cell stay listed) - FL6 checks the two kinds separately (one line per frame: recorded once per cell)
        def i_pb(cl, why):
            return why == 'no %s map' % f.PB_NAME['I'].format(band=cl.split('_', 1)[1])
        i_frame = {cl for cl, why in refused if i_pb(cl, why)}
        whole = sorted({cl for cl, why in refused if not i_pb(cl, why)})
        for cell, why in sorted(set(refused), key=refused.index):
            u.refuse_item('%s#cell=%s' % (fl, cell), why + (' (every Stokes I frame of the cell; its V frames listed)'
                                                            if cell in i_frame else ''), gate=_gate_of(why))
        listed = {'%s_%s' % (r['lst'], r['band']) for r in keep}
        silent = [x for x in cells if x not in listed and x not in {cl for cl, _ in refused}
                  and not (eps or args.stokes)]
        if eps:         # per hour the engine's own list is short on purpose; what it may not leave out is a night's frame
            ss = {s.strip() for s in (args.stokes or 'I,V').split(',')}
            listed = {('%s_%s' % (r['lst'], r['band']), r['stokes'], r['date']) for r in keep} | {tuple(q[:3]) for q in noise}
            silent = ['%s_%s_%s' % (x, S, n) for (x, S), d in sorted(dirs.items()) for n in sorted(eps[x.split('_', 1)[0]])
                      if S in ss and x not in whole and not (S == 'I' and x in i_frame) and (x, S, n) not in listed
                      and night_frames(d, x, S, {x.split('_', 1)[0]: {n}})]
        u.check('frames.cells_listed_or_refused', not silent, len(silent),
                'neither listed nor refused: %s' % silent[:10] if silent else
                ('every frame of the night' if eps else 'every selected cell') + ' listed or refused')
        u.meta.update(frame_list_sha1=K.sha1_file(fl), n_rows=len(keep), n_engine_rows=n_engine)
        u.add_output(fl, 'photometry_frame_list', refused_cells=whole, refused_stokes_i_cells=sorted(i_frame))
    return run.units[-1:]


@contextlib.contextmanager
def frames_source(out, src, dirs, eps):
    """The DEEP_FORCED_SRC_RUN of the frames engine: the searched run ``src``, or per hour (--epochs ``eps``) a
    temporary view of the published attempts' frame directories ``dirs`` under --out (build_frames_view), removed when
    the engine is done."""
    if not eps:
        yield src
        return
    view = tempfile.mkdtemp(prefix='.published_frames_view.', dir=out)
    try:
        build_frames_view(view, dirs)
        yield view
    finally:
        remove_frames_view(view)


def night_frames(d, cell, S, eps):
    """The frames of the nights of --epochs ``eps`` of (cell, Stokes S) in its frame directory ``d`` (named as the
    engine globs them, deep_forced_frames.py:38-42)."""
    band = cell.split('_', 1)[1]
    return [p for p in (os.path.join(d, '%s_%s_redo_resid_%s.fits' % (n, S, band))
                        for n in sorted(eps.get(cell.split('_', 1)[0], ()))) if os.path.exists(p)]


def searched_frames(src, cell):
    """The search frames of one cell in the searched run (the engine's own glob, deep_forced_frames.py:38-42)."""
    f = K.cfg().photometry_frames
    lst, band = cell.split('_', 1)
    rx = re.compile(f.FRAME_NAME_RE)
    out = []
    for S, sub in sorted(f.FRAME_SUBDIR.items()):
        out += [p for p in glob.glob(os.path.join(src, sub, cell, '*_%s_redo_resid_%s.fits' % (S, band)))
                if rx.match(os.path.basename(p))]
    return out


def _gate_of(why):
    if why.startswith('parents'):
        return 'F-PARENTS'
    if why.startswith('no PB'):
        return 'F-PB'
    if why.startswith('no search frames'):
        return 'F-NOFRAMES'
    return 'deep_forced_frames'


def record_resumed(run, name, admitted=None):
    return K.resumed(run, name, admitted=admitted, tier='deep')


# ---------------------------------------------------------------------------------------------------------------------
# stage stage (run_deep_forced_20260928.sh:14-31)
# ---------------------------------------------------------------------------------------------------------------------

def frame_list_for(run, args, stage):
    """(path, sha1 expected or None, where it came from) of the frame list a stage reads.

    --frames FILE wins. Otherwise the frames record's frame list; for measure, the stage record's staged list instead
    when that record is done AND was made from the frame list the frames record names now (its source_list_sha1 equals
    the frames record's frame_list_sha1) - a staged list of an earlier frame list is never read. In a --dry-run whose
    frames (or stage) stage runs earlier in this invocation, the list is the one that stage would write."""
    f = K.cfg().photometry_frames
    if args.frames:
        return os.path.abspath(args.frames), None, '--frames'
    fl = os.path.join(run.out_root, f.FRAMES_FILE)
    if run.dry_run and K.earlier_in_this_run(args, 'frames', stage):
        return fl, None, 'frames stage of this run'
    if run.dry_run and not os.path.exists(record.record_path(run.out_root, run.step, 'frames')):
        return fl, None, 'frames stage (not run yet)'
    rec = K.prev_record(run, 'frames', 'frames')
    p = K.outputs_of(rec, 'photometry_frame_list')
    if len(p) != 1:
        raise Refusal('M-CHAIN: the frames record lists %d frame lists' % len(p))
    fsha = (rec.get('meta') or {}).get('frame_list_sha1')
    if stage == 'measure':
        srec = record.load_record(run.out_root, run.step, 'stage')
        if srec and srec.get('status') == 'done' and (srec.get('meta') or {}).get('source_list_sha1') == fsha:
            sp = K.outputs_of(srec, 'photometry_frame_list')
            if len(sp) != 1:
                raise Refusal('M-CHAIN: the stage record lists %d frame lists' % len(sp))
            return sp[0], (srec.get('meta') or {}).get('frame_list_sha1'), 'stage record'
    return p[0], fsha, 'frames record'


def check_list(path, sha1):
    if not os.path.exists(path):
        raise Refusal('M-CHAIN: frame list %s missing' % path)
    if sha1 and K.sha1_file(path) != sha1:
        raise Refusal('M-CHAIN: frame list %s changed since its record was written (sha1)' % path)


def stage_stage(run, args):
    c = K.cfg()
    f = c.photometry_frames
    src, sha, how = frame_list_for(run, args, 'stage')
    if run.dry_run and (how.endswith('of this run') or not os.path.exists(src)):
        K.plan(run, '[stage] frame list %s from the %s: staging decided when it exists (inputs under %s this host cannot '
                    'read are copied)' % (src, how, f.STAGE_PREFIX_ROOTS))
        return []
    check_list(src, sha)
    cols, rows = read_rows(src)
    need = needs_staging(rows)
    if not need:
        K.plan(run, '[stage] not needed on %s: every input of %s is readable here (no unit)' % (K.hostname(), src))
        return []
    stg = stage_root(args)
    alln = sorted({r[k] for r in rows for k in f.STAGE_COLUMNS if r[k] and under(r[k], f.STAGE_PREFIX_ROOTS)})
    hosts = {}          # every prefix path is rewritten (the heredoc's rule), so every one is copied: from here when readable
    for p in alln:
        hosts.setdefault(K.hostname() if os.path.exists(p) else holder_of(p), []).append(p)
    K.plan(run, '[stage] %d inputs under %s not readable on %s -> %s (from %s); outputs %s, %s'
           % (len(need), f.STAGE_PREFIX_ROOTS, K.hostname(), stg, sorted(map(str, hosts)),
              f.STAGED_FRAMES_FILE, f.STAGE_LIST_FILE))
    why = stage_write_refusal(stg)
    if run.dry_run:
        if why:
            K.would_refuse(run, 'stage', why)
        return []
    if record_resumed(run, 'stage'):
        return run.units[-1:]
    out09 = os.path.join(run.out_root, f.STAGED_FRAMES_FILE)
    sl = os.path.join(run.out_root, f.STAGE_LIST_FILE)
    with run.unit('stage', tier='deep', stage='stage', stage_root=stg, frame_list=src) as u:
        if why:
            u.refuse(why)
        if None in hosts:
            u.refuse('S-STAGE: no host in the site NODE_LOCAL_ROOTS holds %s' % hosts[None][:3])
        u.add_input(src)
        u.plan(out09, 'photometry_frame_list')
        u.plan(sl, 'photometry_stage_list')
        for r in rows:          # the heredoc of run_deep_forced_20260928.sh:14-26: every prefix path rewritten
            for k in f.STAGE_COLUMNS:
                if r[k] and under(r[k], f.STAGE_PREFIX_ROOTS):
                    r[k] = stg + r[k]
        K.write_text_atomic(sl, '\n'.join(alln) + '\n')
        os.makedirs(stg, exist_ok=True)
        for h, ps in sorted(hosts.items()):
            lst = os.path.join(K.logs_dir(run), 'stage_files_%s.txt' % h)
            os.makedirs(os.path.dirname(lst), exist_ok=True)
            K.write_text_atomic(lst, '\n'.join(sorted(ps)) + '\n')
            copy_from(h, lst, stg, u, run)
        miss = [p for p in alln if not os.path.exists(stg + p)]
        if miss:
            u.refuse('S-STAGE: %d of %d listed inputs not staged under %s (e.g. %s)' % (len(miss), len(alln), stg, miss[:3]))
        stage_with_beam_maps(hosts, rows, stg, u, run)
        write_rows(out09, cols, rows)
        u.meta.update(frame_list_sha1=K.sha1_file(out09), n_staged=len(alln), source_list_sha1=K.sha1_file(src))
        u.add_output(sl, 'photometry_stage_list')
        u.add_output(out09, 'photometry_frame_list')
    return run.units[-1:]


def stage_with_beam_maps(hosts, rows, stg, u, run):
    """Copy what a staged map of the empirical beam is read with (beam_map.companions: other files of its folder, which only its
    header tells and no row names) from the host of the map; listed in the record (with_beam_maps). ``rows`` name staged paths."""
    maps = {r['pb_path'][len(stg):] for r in rows if r['pb_path'].startswith(stg + '/')}
    for h, ps in sorted(hosts.items()):
        more = sorted({x for p in maps & set(ps) for x in beam_map.companions(p, fits.getheader(stg + p))} - set(ps))
        if not more:
            continue
        lst = os.path.join(K.logs_dir(run), 'stage_files_%s_with_beam_maps.txt' % h)
        K.write_text_atomic(lst, '\n'.join(more) + '\n')
        copy_from(h, lst, stg, u, run)
        miss = [p for p in more if not os.path.exists(stg + p)]
        if miss:
            u.refuse('S-STAGE: %d of %d files read with a beam map not staged under %s (e.g. %s)' % (len(miss), len(more), stg, miss[:3]))
        u.meta.setdefault('with_beam_maps', []).extend(more)


def copy_from(host, listfile, dst, u, run):
    """rsync -aL --files-from=<list> <host>:/ <dst>/ (the copy of run_deep_forced_20260928.sh:27, pulled by the measuring
    host instead of pushed); the ssh environment from runner.SSH_PREFIX_ENV."""
    c = K.cfg()
    if host == K.hostname():
        argv = list(c.photometry_frames.RSYNC) + ['--files-from=%s' % listfile, '/', dst + '/']
    else:
        argv = list(c.photometry_frames.RSYNC) + ['--files-from=%s' % listfile, '%s:/' % host, dst + '/']
    env = dict(os.environ)
    env.update(c.runner.SSH_PREFIX_ENV)
    log = os.path.join(K.logs_dir(run), 'stage.log')
    with open(log, 'a') as lf:
        p = subprocess.run(argv, stdout=lf, stderr=subprocess.STDOUT, env=env)
    u.meta.setdefault('copies', []).append({'argv': argv, 'rc': p.returncode})
    if p.returncode != 0:
        raise Refusal('S-STAGE: copy from %s failed (rsync exit %d; %s)' % (host, p.returncode, log))


# ---------------------------------------------------------------------------------------------------------------------
# stage measure (deep_forced_phot.py, one child per shard)
# ---------------------------------------------------------------------------------------------------------------------

ENGINE_FLOOR_DEG = {'I': 20.0, 'V': 19.5}      # deep_forced_phot.py:57 MIN_EL, what the engine alone measures with


def measure_call(args):
    """(engine key, its arguments) of one shard's measurement: the engine under photometry_measure.MIN_ELEVATION_DEG at the
    exact elevation and the Sun limits in every band (wraps/deep_phot_elevation.py), or, ELEVATION_FUNCTION 'formula' (parity),
    the engine alone - with its own limits only, for it has no argument for others, and its own twilight rule."""
    m = K.cfg().photometry_measure
    floor, how = m.MIN_ELEVATION_DEG['deep'], m.ELEVATION_FUNCTION['deep']
    if how == 'exact-altaz':
        return 'measure_deep_elevation', [K.engine('measure_deep'), repr(float(floor['I'])), repr(float(floor['V'])),
                                          K.cfg().catalog_conform.SUN_HOUR_PARTLY_OUTSIDE] + list(args)
    if how != 'formula' or floor != ENGINE_FLOOR_DEG:
        raise Refusal('M-ELEVATION: photometry_measure.ELEVATION_FUNCTION[deep] = %r with MIN_ELEVATION_DEG[deep] = %r: '
                      "'exact-altaz' with any limits, or 'formula' with the engine's own %r" % (how, floor, ENGINE_FLOOR_DEG))
    return 'measure_deep', list(args)


def stage_measure(run, args):
    c = K.cfg()
    m = c.photometry_measure
    path, sha, how = frame_list_for(run, args, 'measure')
    nsh = args.shards or m.SHARDS['deep']
    outd = os.path.join(run.out_root, 'out')
    measure_call([])                               # M-ELEVATION before anything is read
    if run.dry_run and (how.endswith('of this run') or not os.path.exists(path)):
        K.plan(run, '[measure] frame list %s from the %s%s; %d shards (deep_forced_phot.py in place, one BLAS thread each) '
                    '-> %s/forced_NNN.csv.gz, blank_NNN.csv, frames_NNN.csv'
               % (path, how, ' (or the staged list of the stage stage of this run, when staging is needed)'
                  if K.earlier_in_this_run(args, 'stage', 'measure') else '', nsh, outd))
        return []
    check_list(path, sha)
    _, rows = read_rows(path)
    if not rows:
        raise NoInput('M-CHAIN: frame list %s has no row' % path)
    need = needs_staging(rows)
    from exopipe.phase3.lib.photometry.tests import shard_cells
    shards = owned_shards(rows, nsh)
    K.plan(run, '[measure] frame list %s (%s; %d frames, %d cells); %d of %d shards own cells; out %s'
           % (path, how, len(rows), len({(r['lst'], r['band']) for r in rows}), len(shards), nsh, outd))
    if need:
        msg = 'M-CHAIN: %d inputs of %s are not readable on %s (e.g. %s): run --stages stage first' % (
            len(need), path, K.hostname(), need[:2])
        if run.dry_run:
            if K.earlier_in_this_run(args, 'stage', 'measure'):
                K.plan(run, '[measure]   %d inputs not readable here: the stage stage of this run copies them and measure '
                            'reads its staged list' % len(need))
            else:
                K.would_refuse(run, 'measure', msg)
            return []
        raise Refusal(msg)
    # every per-cell input and an evenly spaced sample of frames must be readable here (the engine would crash on a
    # missing one; a stat of every frame costs minutes on a loaded Lustre metadata server)
    percell = sorted({r[k] for r in rows for k in ('pb_path', 'weights_path', 'parent_path') if r[k]})
    step = max(1, len(rows) // 50)
    miss = [p for p in percell + [r['path'] for r in rows[::step]] if not os.path.exists(p)]
    if miss:
        msg = 'M-INPUTS: %d inputs of %s missing on %s (e.g. %s)' % (len(miss), path, K.hostname(), miss[:2])
        if run.dry_run:
            K.would_refuse(run, 'measure', msg)
            return []
        raise Refusal(msg)
    if run.dry_run:
        for s in shards[:4]:
            K.plan(run, '[measure]   unit measure.shard_%02d: cells %s' % (s, ['%s_%s' % x for x in shard_cells(rows, s, nsh)]))
        if len(shards) > 4:
            K.plan(run, '[measure]   ... %d more shard units' % (len(shards) - 4))
        return []
    if epochs_of(args):
        of = {x: s for s in shards for x in shard_cells(rows, s, nsh)}
        owner = {s: set() for s in shards}
        for r in rows:
            owner[of[(r['lst'], r['band'])]].add(('%s_%s' % (r['lst'], r['band']), r['stokes']))
        hour_account.clear_strays(run, owner)
    os.makedirs(outd, exist_ok=True)
    samples = list(K.sample_paths('deep').values())
    pinned = [m.PARENT_TABLES['deep'], m.SOLAR_AUDIT['deep'], c.paths.DATA_DECISIONS]

    def one(s):
        name = 'measure.shard_%02d' % s
        mine = set(shard_cells(rows, s, nsh))
        my = [r for r in rows if (r['lst'], r['band']) in mine]
        try:
            adm = K.admitted_epochs(my)
            if K.run_resume_ok(run, name, adm, {'nshards': nsh}):
                return
        except Exception:       # noqa: BLE001 - never lose a shard silently: record the error as the shard's unit
            try:
                with run.unit(name, tier='deep', stage='measure', shard=s, nshards=nsh, frame_list=path):
                    raise
            except Exception:   # noqa: BLE001 - recorded (status error) by the unit's __exit__
                pass
            return
        try:
            with run.unit(name, tier='deep', stage='measure', shard=s, nshards=nsh, frame_list=path,
                          frame_list_sha1=K.sha1_file(path), cells=sorted('%s_%s' % x for x in mine)) as u:
                for p in [path, K.engine('measure_deep')] + samples + pinned:
                    u.add_input(p)
                for p in sorted({r[k] for r in my for k in ('weights_path', 'parent_path') if r[k]}):
                    u.add_input(p)
                # frames (9-39 MB FITS, no DATASUM): size + mtime + processing cards, never a full sha1 of every frame (spec
                # blocker 8: 16,697 frames per run). The beam maps, with what is read with them, with their sha1, taken before the engine
                # reads them: T7 divides by the same bytes
                pb = {}
                for p in sorted({r['path'] for r in my}):
                    u.inputs[os.path.abspath(p)] = record.fingerprint(p, hash_limit_bytes=0)
                for p in sorted({r['pb_path'] for r in my if r['pb_path']}):
                    for q in [p] + beam_map.companions(p, fits.getheader(p)):
                        u.inputs[os.path.abspath(q)] = record.fingerprint(q, hash_limit_bytes=os.path.getsize(q))
                        pb[q] = u.inputs[os.path.abspath(q)]['sha1']
                u.set_admitted(adm)
                fo = os.path.join(outd, 'forced_%03d.csv.gz' % s)
                bo = os.path.join(outd, 'blank_%03d.csv' % s)
                ao = os.path.join(outd, 'frames_%03d.csv' % s)
                for p, cls in ((fo, 'photometry_table'), (bo, 'photometry_blank_null'), (ao, 'photometry_admission')):
                    u.plan(p, cls)
                res, text = K.call(u, *measure_call([path, s, nsh, outd]), 'deep', 'deep_measure', run,
                                   'measure_shard_%02d.log' % s, threads=args.threads)
                if res.refused:
                    u.refuse('deep_forced_phot shard %d: %s' % (s, res.reason))
                if res.rc != 0:
                    raise RuntimeError('deep_forced_phot.py shard %d exit %d: %s' % (s, res.rc, res.tail[-800:]))
                ctx = dict(frames_csv=path, shard=s, nshards=nsh)
                u.add_output(ao, 'photometry_admission', **ctx)
                u.add_output(bo, 'photometry_blank_null', **ctx)
                u.add_output(fo, 'photometry_table', pb_sha1=pb, **ctx)
        except Exception:       # noqa: BLE001 - recorded as the unit's error by the unit's own __exit__
            pass
    workers = args.workers or min(len(shards), max(1, len(os.sched_getaffinity(0))))
    n0 = len(run.units)
    with K.one_blas_thread(), UnitPool(max_workers=max(1, workers)) as ex:
        list(ex.map(one, shards))
    return run.units[n0:]


# ---------------------------------------------------------------------------------------------------------------------
# stage evaluate (deep_forced_eval.py)
# ---------------------------------------------------------------------------------------------------------------------

def shard_records(run):
    out = []
    for p in sorted(glob.glob(os.path.join(run.out_root, '_records', run.step, 'measure.shard_*.json'))):
        with open(p) as f:
            out.append(json.load(f))
    return out


def stage_evaluate(run, args):
    outd = os.path.join(run.out_root, 'out')
    ev = os.path.join(outd, 'eval')
    if run.dry_run and K.earlier_in_this_run(args, 'measure', 'evaluate'):
        # the shard records this evaluation reads are written by the measure stage of THIS invocation (nothing on disk
        # yet in a dry run); the real run checks them (M-CHAIN) when measure has finished
        K.plan(run, '[evaluate] shard records from the measure stage of this run (one done record per shard that owns '
                    'cells, read after measure finishes); deep_forced_eval.py in place -> %s (photometry_eval)' % ev)
        return []
    recs = shard_records(run)
    K.plan(run, '[evaluate] %d shard records under %s; deep_forced_eval.py in place -> %s (photometry_eval)'
           % (len(recs), run.out_root, ev))
    if run.dry_run:
        bad = [r['unit'] for r in recs if r.get('status') != 'done']
        if not recs or bad:
            K.would_refuse(run, 'evaluate', 'M-CHAIN: %s' % ('no shard record under %s (run --stages measure first)'
                                                             % run.out_root if not recs else 'not done: %s' % bad))
        return []
    if not recs:
        raise Refusal('M-CHAIN: no measure record under %s (run --stages measure first)' % run.out_root)
    lists = {((r.get('meta') or {}).get('frame_list'), (r.get('meta') or {}).get('frame_list_sha1'),
              (r.get('meta') or {}).get('nshards')) for r in recs}
    if len(lists) != 1:
        raise Refusal('M-CHAIN: the shard records were measured from different frame lists / shard counts: %s' % lists)
    path, sha, nsh = next(iter(lists))
    check_list(path, sha)
    _, rows = read_rows(path)
    want = set(owned_shards(rows, nsh))
    have = {(r.get('meta') or {}).get('shard'): r for r in recs}
    miss = sorted(want - set(have))
    notdone = sorted(s for s, r in have.items() if r.get('status') != 'done')
    if miss or notdone:
        raise Refusal('M-CHAIN: shards without a done record: missing %s, not done %s' % (miss, notdone))
    listed = {p for r in recs for p in K.outputs_of(r, 'photometry_table')}
    blanks = {p for r in recs for p in K.outputs_of(r, 'photometry_blank_null')}
    # the evaluation globs forced_*.csv.gz AND blank_*.csv (deep_forced_eval.py:74, :124, :133): a file no shard record
    # lists (e.g. left by an earlier run with more shards) would enter the thresholds / blank-sky rows
    stray = sorted((set(glob.glob(os.path.join(outd, 'forced_*.csv.gz'))) - listed)
                   | (set(glob.glob(os.path.join(outd, 'blank_*.csv'))) - blanks))
    if stray:
        raise Refusal('M-CHAIN: files in %s that no shard record lists (the evaluation globs forced_*.csv.gz and '
                      'blank_*.csv): %s' % (outd, [os.path.basename(p) for p in stray[:5]]))
    adm = sorted({a for r in recs for a in (r.get('admitted') or [])})
    if record_resumed(run, 'evaluate', admitted=adm):
        return run.units[-1:]
    with run.unit('evaluate', tier='deep', stage='evaluate', frame_list=path, nshards=nsh) as u:
        for p in sorted(listed) + sorted(blanks):
            u.add_input(p)
        u.set_admitted(adm)
        u.plan(ev, 'photometry_eval')
        res, text = K.call(u, 'evaluate_deep', [outd], 'deep', 'deep_evaluate', run, 'evaluate.log', threads=args.threads)
        if res.refused:
            u.refuse('E-ORDER/E-POSCOLS/E-RADIO: deep_forced_eval refused (%s)' % res.reason)
        if res.rc != 0:
            raise RuntimeError('deep_forced_eval.py exit %d: %s' % (res.rc, res.tail[-800:]))
        u.add_output(ev, 'photometry_eval')
    return run.units[-1:]


def _stage_cutouts(run, args):
    from exopipe.phase3.lib.photometry import steps_cutouts as SC
    return SC.stage_tier_cutouts(run, args)


def _stage_cutmeasure(run, args):
    from exopipe.phase3.lib.photometry import steps_cutouts as SC
    return SC.stage_tier_cutmeasure(run, args)


STAGE_FUNCS = {'cutouts': _stage_cutouts, 'cutmeasure': _stage_cutmeasure, 'frames': stage_frames, 'stage': stage_stage,
               'measure': stage_measure, 'evaluate': stage_evaluate}


def run_tier(run, args, stages):
    args.photometry_stages = list(stages)      # a dry run plans a stage from an earlier stage of this invocation
    own = set(stages) - {'cutouts', 'cutmeasure'}       # the stages that write or read the frame list and shards of --out
    with hour_account.out_lock(run.out_root) if own and not run.dry_run else contextlib.nullcontext():
        why = hour_account.other_hour(run, epochs_of(args)) if own and epochs_of(args) else None
        if why and not run.dry_run:
            raise Refusal(why)
        if why:
            K.would_refuse(run, 'photometry', why)
        return run_stages(run, args, stages)


def run_stages(run, args, stages):
    hour = bool(epochs_of(args)) and 'measure' in stages and not run.dry_run
    for st in stages:
        units = STAGE_FUNCS[st](run, args)
        if run.dry_run:
            continue
        stop = K.stop_after(args, st, units) or (st == 'frames' and not units)     # no unit: every cell refused upstream
        if hour and (st == 'measure' or stop):
            hour_account.account(run, args)
            hour = False
        if stop:
            K.say('photometry deep: stage %s did not complete (%s) - later stages not run'
                  % (st, ', '.join('%s %s' % (u.name, u.status) for u in units if u.status not in ('done', 'skipped-valid'))
                     or 'every selected cell was refused by an earlier step'))
            break
    return None
