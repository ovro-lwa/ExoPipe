"""`exopipe3 masters --tier deep`: the deep tier (INTERMITTENT, DESIGN 12.2; never per hour) - stages stage-in, build, pbmaps,
vclean, fluxscale, verify, and after `dewarp` + `install`: sources; optional variants; on demand build-stats (the population
record of a cell built without one, D-ADMIT) and provisional-identity (the identity record of the provisional masters of a
cell built without one). Unit of a run record: one cell per
stage, ``<stage>_<cell>`` (e.g. build_23h_23MHz); item kind: deep cell (core.cells.parse_cell). Interface of a masters tier
module: add_arguments(p) (tier-unique flags, prefixed --deep-...), default_out(args) and run(args, run).

Chain 'deep-build-cell' (runner.CHAINS, refactor decision 8): `masters --stages stage-in` -> `flow --tier deep` (stage-in of
the stored flows, prep, solve on the GPU, check) -> `masters` (default stages build,pbmaps,vclean,fluxscale,verify). The
flow step reads <out>/_records/masters/stage-in_<cell>.json; build reads <out>/_records/flow/<cell>.json.

Each stage reads only what the previous stage's run record lists as done (a stage refuses without a done record of the
stage before it, unless that stage ran earlier in the same invocation), calls the in-place production code
(lib/masters/*.py moved by pure git mv; exopipe_ops/p3s5_parents.py) exactly as the production launchers do
(rebuild_cell.sh, install_cell.sh:26), maps the in-place outcome (return value None / status string / exception) to
done / refused / no-input, and registers every product it wrote with its product class so its content tests run now.
Products keep production's names and layout (DESIGN 11.1): <out>/<cell>/{coadd_final,coadd_final_ref,coadd_provisional,
subtracted,flow,gen_shflux}/..., <out>/shflux_table.csv, <out>/parent_catalogs/.
"""
import contextlib
import csv
import glob
import json
import os
import re
import shutil
import sys
import traceback

from exopipe.phase3.core import placement, record
from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.masters import constituents
from exopipe.phase3.lib.masters.pb_qa import pb_qa_gate, pb_qa_inputs, pb_qa_missing   # noqa: F401 (B-30; also the dewarp apply)

STAGE_ORDER = ('stage-in', 'build', 'pbmaps', 'vclean', 'fluxscale', 'verify', 'sources', 'variants',
               'provisional-identity', 'build-stats', 'admit-prep', 'admit', 'striation')
ADMIT_STAGES = ('admit-prep', 'admit')   # D-ADMIT: on demand, per night (--epochs allowed); lib/masters/admit_stages.py
# the stage whose done record a stage requires (spec 1.2); sources requires the install step's record instead
REQUIRES = {'build': 'stage-in', 'pbmaps': 'build', 'vclean': 'pbmaps', 'fluxscale': 'vclean', 'verify': 'fluxscale',
            'variants': 'build'}
# stages whose products derive from the build's master: they refuse when a night the build admitted is excluded NOW
# (DESIGN 5 / deep requirement (d): an exclusion change invalidates every result built on the old admitted set)
BUILD_DERIVED = ('pbmaps', 'vclean', 'fluxscale', 'verify', 'variants')
# what a cell directory may hold when the build starts: stage-in's reference + carried epoch-gate record, the flow step's
# flow/ and its prep-stage caches (coadd.process_lst_freq). Anything a build writes means an earlier build ran here.
BUILD_PRODUCT_PATHS = ('coadd_final/weights.csv', 'coadd_final/.done', 'coadd_final/loo', 'coadd_final/stage2_verdict.csv',
                       'coadd_final/night_image_gate.csv', 'coadd_provisional', 'residuals_provisional.csv', 'subtracted',
                       'prep_final', 'refusals_input.csv',   # refusals_input.csv: B-03 same-state, written only by a build
                       'coadd_final/build_stats.json',       # D-ADMIT slice 1
                       'coadd_final/scale2.csv')             # D-ADMIT: the second-pass DC record (masters_build.SCALE2_RECORD)
WAIVE_REFERENCE = 'masters.reference'                 # --waive masters.reference --ruling "..." for --reference path:/night:
WAIVE_INSTALL_RECORD = 'masters.sources.install_record'   # window: installed cells have no install-step record yet


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def add_arguments(p):
    g = p.add_argument_group('deep tier (--tier deep)')
    g.add_argument('--deep-variants', dest='deep_variants', metavar='LIST',
                   help='variants stage: which I variants rebuild_variants_from_record rebuilds (default '
                        'masters_build.VARIANTS_ONLY = Taper_R0,NoTaper_R0)')
    g.add_argument('--deep-installed-root', dest='deep_installed_root', metavar='DIR',
                   help='sources: the installed working tree holding <cell>/coadd_final/; build-stats, provisional-identity: '
                        'the cell tree whose records it reads and beside which it writes the record (default paths.COADD_SB_ROOT)')
    g.add_argument('--deep-install-records', dest='deep_install_records', metavar='OUT',
                   help="sources: product root whose _records/install/ holds the cell's install record (default --out)")


def default_out(args):
    """Deep product root: --out, else the site file's MASTERS_GEN_ROOT for this host, else masters.DEEP_GEN_ROOT (production
    scratch generation root - writes refused while paths.PRODUCTION_WRITES is False)."""
    from exopipe.phase3.core import env
    c = _cfg()
    by_host = getattr(c.site, 'MASTERS_GEN_ROOT', None) or {}
    return by_host.get(env.host()) or c.masters.DEEP_GEN_ROOT


# =====================================================================================================================
# selection, records
# =====================================================================================================================

def _admission_cells(args, cells, out):
    """With --epochs, (the cells a named night concerns, {cell: why each named night does not}): for admit-prep a named
    night that qualifies now (admit_stages.nights), for admit alone a named night of the stage's own work list
    (admit_stages.admit_inputs: prepared by the done admit-prep record and still qualifying - seventh review: a night excluded
    since admit-prep no longer selects the cell). A cell whose nights cannot be computed stays selected when a named night
    concerns it (its stage records the refusal); a cell without a done admit-prep record prepared nothing (admit)."""
    AS = _admit_stages()
    stages = set(getattr(args, 'stages_resolved', ()) or ())
    keep, why = [], {}
    for c in cells:
        want = set(AS.epochs_of(args, c.split('_', 1)[0]) or [])
        try:
            if 'admit-prep' in stages:
                take, why_ = AS.nights(c, args, inplace(out)[0]['coadd'])
                hit = {d for d, _sd, _img in take} & want
                why[c] = {d: why_.get(d, '') for d in sorted(want - hit)}
            else:
                prep = done_record(out, 'admit-prep', c)
                prepared = {r['date'] for r in ((prep or {}).get('meta') or {}).get('admit', {}).get('dates', [])}
                if not prepared & want:
                    hit = set()
                    why[c] = {d: 'not prepared by a done admit-prep record' for d in sorted(want)}
                else:
                    try:
                        todo = AS.admit_inputs(c, args, inplace(out)[0]['coadd'], out)[0]
                        hit = {d for d, _sd, _img in todo} & want
                        why[c] = {d: ('not prepared by the done admit-prep record' if d not in prepared else
                                      'admitted or refused already, or no longer qualifying') for d in sorted(want - hit)}
                    except (Refusal, NoInput):
                        hit = prepared & want                  # the named night concerns the cell: its unit records why
                        why[c] = {}
        except (Refusal, NoInput) as e:
            hit = {None}
            why[c] = {'': str(e)[:200]}
        if hit:
            keep.append(c)
    return keep, why


def select_cells(args, out=None):
    from exopipe.phase3.core import cells as C
    stages = set(getattr(args, 'stages_resolved', ()) or ())
    if getattr(args, 'epochs', None) and not (stages and stages <= set(ADMIT_STAGES)):
        raise Refusal('--epochs is refused for --tier deep: masters are rebuilt intermittently (DESIGN 12.2); the per-hour '
                      'chain reads the installed masters (frames, search, ...) - except the admission stages '
                      f'({", ".join(ADMIT_STAGES)}), which admit those nights alone')
    if getattr(args, 'nights', None):
        raise Refusal('--nights is refused for --tier deep: a deep master is built from every admitted night of the cell '
                      '(exclusions are data_decisions.csv rows, never a command-line subset)')
    derived = epochs_only(args)
    if args.cells:
        cells = C.expand_cells(args.cells)
    elif getattr(args, 'lsts', None) or getattr(args, 'scopes', None):
        lsts = C.expand(args.lsts, universe=C.LSTS, kind='LST') if args.lsts else list(C.LSTS)
        scs = C.expand(args.scopes, universe=C.scopes(), kind='scope') if args.scopes else list(C.scopes())
        cells = [f'{l}_{s}' for l in lsts for s in scs]
    elif derived:                                      # the per-hour form: --epochs alone,
        lsts = C.epoch_lsts(args.epochs)               # every cell of the named LSTs (as `search --tier deep --epochs`)
        cells = [x for x in C.all_cells() if x.split('_', 1)[0] in lsts]
    else:
        raise SystemExit('masters --tier deep: give --cells (e.g. 23h_23MHz, 04h_*, @list) or --lsts/--scopes')
    if getattr(args, 'exclude_cells', None):
        drop = set(C.expand_cells(args.exclude_cells))
        cells = [x for x in cells if x not in drop]
    if getattr(args, 'epochs', None):                  # admission stages only (refused above otherwise): the cells a
        lsts = C.epoch_lsts(args.epochs)               # named night concerns - another cell's record is never replaced
        cells = [x for x in cells if x.split('_', 1)[0] in lsts]     # by 'no input' (fifth, sixth review)
        cells, why = _admission_cells(args, cells, out or default_out(args))
        if not cells:
            told = '; '.join(f'{c} {d}: {w}' for c, ws in sorted(why.items()) for d, w in ws.items())
            msg = (f'--epochs names no night that a selected cell has to admit (it names {sorted(lsts)}'
                   + (f'; {told[:600]}' if told else '') + '): no cell selected, no record changed')
            if derived:                                # per-hour chain: a night no cell of its LST has to admit (a member,
                raise NoInput(msg)                     # excluded, already admitted, no Phase-2 image) is nothing to do here
            raise Refusal(msg)
    for x in cells:
        C.parse_cell(x)
    return cells


def epochs_only(args):
    """True when --epochs is the only cell selector (no --cells, --lsts, --scopes): the per-hour form (`--epochs
    <LST>_<date>` alone, as runner.CHAINS['epoch'] gives its steps). The admission stages then take every cell of the named
    LSTs, and a night that no cell has to admit ends no-input (a chain goes on) instead of refused."""
    return bool(getattr(args, 'epochs', None)) and not (getattr(args, 'cells', None) or getattr(args, 'lsts', None)
                                                       or getattr(args, 'scopes', None))


def done_record(out, stage, cell):
    rec = record.load_record(out, 'masters', f'{stage}_{cell}')
    return rec if rec and rec.get('status') == 'done' else None


def exclusion_stale(out, cell):
    """Nights the cell's done build record admitted that data_decisions.csv excludes NOW ([] = still current, or no done
    build record). Exclusions are absolute: a product derived from such a build is never extended or resumed."""
    rec = done_record(out, 'build', cell)
    if not rec or not rec.get('admitted'):
        return []
    from exopipe.phase3.core import exclusions
    lst, sc = cell.split('_', 1)
    ex = exclusions.load()
    return [d for d in rec['admitted'] if ex.is_excluded(lst, sc, d)]


def require_stage(out, stage, cell, ran_now):
    """Refuse unless the stage this one depends on is done for the cell (its record), or ran done in this invocation.
    A record from an earlier invocation must still be current (DESIGN 11.5: the chain of records): every output it lists
    still exists (a --fresh --supersede stage-in moves the cell away), and - for the stages derived from the build - no
    night the build admitted is excluded now."""
    need = REQUIRES.get(stage)
    if not need:
        return None
    if ran_now.get((need, cell)) == 'done':
        rec = record.load_record(out, 'masters', f'{need}_{cell}')
    else:
        rec = done_record(out, need, cell)
        if rec is None:
            got = record.load_record(out, 'masters', f'{need}_{cell}')
            raise Refusal(f'{stage}: the {need} stage of {cell} is not done under {out} (record status '
                          f'{got.get("status") if got else "missing"}) - run --stages {need} first (spec 1.2)')
        gone = [o['path'] for o in rec.get('outputs') or [] if not os.path.exists(o['path'])]
        if gone:
            raise Refusal(f'{stage}: {len(gone)} output(s) of the done {need} record of {cell} are gone (e.g. {gone[0]}) - '
                          f'the cell was superseded or removed; re-run --stages {need} (DESIGN 11.5)')
    if stage in BUILD_DERIVED and ran_now.get(('build', cell)) != 'done':
        stale = exclusion_stale(out, cell)
        if stale:
            raise Refusal(f'{stage}: the build of {cell} admitted night(s) {stale} that data_decisions.csv excludes now - '
                          f'rebuild from stage-in (--fresh --supersede TAG); exclusions are absolute (G-M01, DESIGN 5 (d))')
    return rec


def _epoch_gate_carry():
    v = _cfg().masters_stagein.EPOCH_GATE_CARRY
    if v not in ('none', 'carry'):
        raise Refusal(f'masters_stagein.EPOCH_GATE_CARRY {v!r}: none (B-05 a) or carry (production)')
    return v


def _epoch_gate_source():
    v = _cfg().masters_build.EPOCH_GATE_SOURCE
    if v not in ('own-master', 'carried-record'):
        raise Refusal(f'masters_build.EPOCH_GATE_SOURCE {v!r}: own-master (B-05 a) or carried-record (production)')
    return v


def build_clean_start(cell_dir, sc):
    """[reasons] why the cell directory is not as stage-in (+ the flow step) left it: a product of an earlier build, or a
    stage-in reference that no longer equals its coadd_final_ref/ copy. The in-place co-add takes coadd_final/
    I_deep_Taper_R075_<scope>.fits as its alignment and flux reference (coadd._select_reference): after a build that file is
    the NEW master, so a second build in the same directory aligns to it (or moves the flows aside when its CONSTDIG
    differs). Production never meets this: a rebuild always starts from a clean scratch cell (rebuild_cell.sh:34) and a
    content-tested cell is never rebuilt in place (chain_cell.sh:23)."""
    from exopipe.phase3.lib.masters import deep_inplace as IP
    why = []
    for p in BUILD_PRODUCT_PATHS:              # an empty directory (a stage that refused before writing) is not a product
        q = os.path.join(cell_dir, p)
        if os.path.isdir(q) and not os.path.islink(q):
            if any(True for _ in os.scandir(q)):
                why.append(p + '/')
        elif os.path.lexists(q):
            why.append(p)
    for var in ('I_deep_Taper_R075', 'V_deep_Taper_R0'):
        ref = os.path.join(cell_dir, 'coadd_final_ref', f'{var}_{sc}.fits')
        cur = os.path.join(cell_dir, 'coadd_final', f'{var}_{sc}.fits')
        if os.path.exists(ref) and (not os.path.exists(cur) or IP.sha1_file(cur) != IP.sha1_file(ref)):
            why.append(f'coadd_final/{var}_{sc}.fits != the stage-in reference coadd_final_ref/{var}_{sc}.fits')
    return why


def not_here(path, what, stage):
    """Refuse when ``path`` is node-local to ANOTHER host (site NODE_LOCAL_ROOTS): the same path here is another disk or
    absent - chain_cell.sh:17 runs only on the host holding the working tree; a site check, never a host name in code."""
    from exopipe.phase3.core import env
    if not env.readable_here(path):
        raise Refusal(f'{stage}: {what} {path} is node-local to {env.node_local_holder(path)}, not this host '
                      f'({env.host()}) - run the {stage} there (chain_cell.sh:17)')


def free_space_gate(out):
    floor = (_cfg().masters.FREE_FLOOR_GB or {}).get('deep')
    if not floor:
        return None
    p = os.path.abspath(out)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    free = shutil.disk_usage(p).free / 2 ** 30
    if free < floor:
        raise Refusal(f'{p} has {free:.0f} GB free (< {floor}) - not started (chain_cell.sh:19-20; G-M27)')
    return free


def parse_reference(text):
    t = (text or 'previous-master').strip()
    if t == 'previous-master':
        return ('previous-master', None)
    if t.startswith('path:'):
        return ('path', t[5:])
    if t.startswith('night:'):
        from exopipe.phase3.core import cells as C
        return ('night', C.parse_date(t[6:]))
    if t.startswith('constdig:'):
        raise SystemExit('--reference constdig:D is not implemented for the deep tier (spec 2: previous-master | path:P | '
                         'night:YYYY-MM-DD)')
    raise SystemExit(f'--reference {t!r}: expected previous-master, path:P or night:YYYY-MM-DD')


def _freq(scope):
    return scope[:-3] if scope.endswith('MHz') else scope


def _log(out, cell, name):
    """Log of an in-place call: outside the cell layout (install takes the cell directories as they are)."""
    return os.path.join(out, '_records', 'masters', 'logs', f'{name}_{cell}.log')


# =====================================================================================================================
# in-place setup (once per process)
# =====================================================================================================================

_SETUP = {}


def inplace(out):
    """Import the in-place masters modules once, with config applied (env-import keys before pb_apply's first import)."""
    from exopipe.phase3.lib.masters import deep_inplace as IP
    if 'mods' not in _SETUP:
        _SETUP['cleared_p3'] = IP.clear_inherited_p3()
        IP.set_import_env()
        from exopipe.phase3.lib.masters import coadd, membership, night_image_gate, epoch_gate   # noqa: F401
        _SETUP['mods'] = dict(coadd=coadd, membership=membership, night_image_gate=night_image_gate, epoch_gate=epoch_gate)
    co = _SETUP['mods']['coadd']
    co._update_workdir(out)
    co.DECISIONS_CSV = _cfg().paths.DATA_DECISIONS          # protected path (C-09, U-1c), set explicitly
    applied = IP.apply_attrs('masters_build') + IP.apply_attrs('masters_verify') + IP.apply_attrs('masters_fluxscale',
                                                                                                    only_modules=('membership',))
    IP.check_mirrors(modules=('coadd',))
    from exopipe.phase3.lib.masters import input_resolver        # B-03 (a): the finders through core.inputs, same-state
    b = _cfg().masters_build
    input_resolver.check_grid_values(b)
    _admit().scale2_record_policy(b.SCALE2_RECORD)               # D-ADMIT (ninth review): a typo never builds without it
    if b.HEADER_STANDARD not in co.HEADER_STANDARDS:             # WAVE2 OUTPUT: a typo never builds production's headers
        raise Refusal(f'masters_build.HEADER_STANDARD = {b.HEADER_STANDARD!r} is not one of {co.HEADER_STANDARDS}')
    applied.append(('coadd finders', input_resolver.install(co, b.INPUT_RESOLVER, b.RAW_INPUT_FLOW_RULE)))
    return _SETUP['mods'], applied


def pin_build_tables():
    from exopipe.phase3.lib.masters import deep_inplace as IP
    b = _cfg().masters_build
    return {'solar audit': IP.sha1_pin(b.SOLAR_AUDIT, b.SOLAR_AUDIT_SHA1, 'solar contamination audit (G-M11)'),
            'named out of master': IP.sha1_pin(b.NAMED_OUT_OF_MASTER, b.NAMED_OUT_OF_MASTER_SHA1,
                                               'named_out_of_master.csv (G-M12)'),
            'variant band medians': IP.sha1_pin(b.VARIANT_BAND_MEDIANS, b.VARIANT_BAND_MEDIANS_SHA1,
                                                'variant_band_medians.json (G-M17)')}


# =====================================================================================================================
# stage: stage-in
# =====================================================================================================================

def stage_in(cell, args, run, out, ran_now):
    from exopipe.phase3.lib.masters import deep_inplace as IP, deep_stagein as DS
    lst, sc = cell.split('_', 1)
    cell_dir = os.path.join(out, cell)
    mode, val = parse_reference(args.reference)
    with run.unit(f'stage-in_{cell}', tier='deep', stage='stage-in', cell=cell,
                  reference=f'{mode}:{val}' if val else mode) as u:
        free_space_gate(out)
        if os.path.exists(cell_dir):
            if args.fresh and getattr(args, 'supersede', None):
                u.note(f'earlier cell directory moved aside: {DS.supersede(cell_dir, out, args.supersede)}')
            else:
                u.refuse(f'{cell_dir} exists - a rebuild always starts from a clean cell directory (rebuild_cell.sh:34; '
                         f'G-M25); pass --fresh --supersede TAG to move it aside with a sha1 manifest')
        ov = DS.working_root_table()
        tables = DS.reference_tables()
        for t in (_cfg().masters_stagein.REF_OVERRIDE_TABLE, _cfg().masters_stagein.REF_OVERRIDE_I_TABLE,
                  _cfg().masters_stagein.REF_PREVGEN_TABLE):
            if t and os.path.exists(t):
                u.add_input(t)
        C = DS.working_cell(cell, ov)
        u.note(f'working cell {C}' + (' (ref_override.csv)' if cell in ov else ''))
        not_here(C, 'the working cell', 'stage-in')
        if mode == 'previous-master':
            entries = DS.resolve_reference(cell, C, tables=tables)
        else:
            ruling = run.waived(WAIVE_REFERENCE)
            if not ruling:
                u.refuse(f'--reference {mode}:{val} needs Gregg\'s ruling: --waive {WAIVE_REFERENCE} --ruling "<words, UTC, '
                         f'ledger ID>" (B-12, B-61)')
            u.check(WAIVE_REFERENCE, False, value=f'{mode}:{val}', detail=f'reference chosen by argument, not the '
                                                                          f'previous master (ruling recorded)')
            entries = DS.reference_from_path(val) if mode == 'path' else []
            if mode == 'night':
                u.note(f'--reference night:{val}: no reference master written; the build takes the fixed-table night {val}')
        for e in entries:
            if e['source']:
                u.add_input(e['source'])
        for st, var, _ in DS.REF_VARS:
            p = f'{C}/coadd_final/{var}_{sc}.fits'
            if os.path.exists(p):
                u.add_input(p)
        u.note('reference: ' + DS.describe(entries))
        carry = _epoch_gate_carry()
        egc = DS.epoch_gate_source(cell, C) if carry == 'carry' else None
        if carry == 'none':
            u.note('no epoch-gate record carried in (B-05 a: masters_stagein.EPOCH_GATE_CARRY none) - the build tests every '
                   'night against its own master')
        os.makedirs(os.path.join(cell_dir, 'coadd_final'), exist_ok=True)
        if egc:
            u.add_input(egc)
            dst = os.path.join(cell_dir, 'coadd_final', 'epoch_gate.csv')
            shutil.copy(egc, dst)                                    # cp (rebuild_cell.sh:42)
            fails = [r['date'] for r in csv.DictReader(open(dst)) if r.get('verdict') == 'FAIL']
            u.check('epoch_gate_carried', IP.sha1_file(dst) == IP.sha1_file(egc), value=len(fails),
                    detail=f'epoch-gate record carried in from {egc}: FAIL {fails}')
        elif carry == 'carry':
            u.note('no epoch-gate record to carry (rebuild_cell.sh:42 skips)')
        u.note(f'next: exopipe3 flow --tier deep --cells {cell} --out {out} (copies the stored flows of {C}/flow and '
               f'computes the stale ones against this reference), then masters --stages build,...')
        for e in entries:
            if e['data'] is None and e['none_reason']:
                u.note(e['none_reason'])
        written = DS.write_reference(cell_dir, sc, entries)
        for (st, p, q, hist), e in zip(written, [e for e in entries if e['data'] is not None]):
            u.note(f'reference {e["var"]}: {e["src"]}; CONSTDIG {e["constdig"]} NCOADD {e["ncoadd"]}')
            prev = f'{C}/coadd_final/{e["var"]}_{sc}.fits' if mode == 'previous-master' else None
            u.add_output(q, 'reference_master', source=e['source'], factor=e['factor'], previous=prev,
                         generation=e.get('generation'))
        if not written and mode != 'night':
            u.refuse('no reference master written (G-M04)')
        if egc:          # the carried record (the co-add final stage reads it: G-M10)
            u.add_output(os.path.join(cell_dir, 'coadd_final', 'epoch_gate.csv'), 'csv_table',
                         required_columns=('date', 'i_ratio', 'verdict', 'master_md5'), min_rows=1)
        elif mode == 'night' and carry == 'carry':
            raise NoInput('--reference night: nothing written for the cell (no reference, no epoch-gate record)')
        elif mode == 'night':
            u.check('stage-in.nothing_to_stage', True, value=0,
                    detail='--reference night: no reference master (the build takes the fixed-table night) and no carried '
                           'epoch-gate record (B-05 a) - the cell directory is ready for the flow step')


# =====================================================================================================================
# stage: build (provisional + final co-add)
# =====================================================================================================================

def _refuse_or_noinput(u, tee, stage, noinput=('No images for',), refuse=('REFUSING', 'Only', 'Too few', 'Reference',
                                                                            'No flow/', 'No provisional', 'REJECTED')):
    """The in-place co-add returned None: choose NoInput (no Phase-2 image) or Refusal and copy its printed reason. The
    verdict came from the return value; the captured lines only name the reason."""
    line = tee.find(*noinput)
    if line:
        raise NoInput(f'{stage}: {line}')
    line = tee.find(*refuse)
    raise Refusal(f'{stage} returned no product: {line or "(no reason printed)"}')


def _build_outputs(cell_dir, sc):
    out = []
    fd = os.path.join(cell_dir, 'coadd_final')
    for v in ('I_deep_Taper_R075', 'V_deep_Taper_R0', 'I_deep_Taper_R0', 'I_deep_NoTaper_R0', 'I_deep_NoTaper_R075'):
        p = os.path.join(fd, f'{v}_{sc}.fits')
        if os.path.exists(p):
            out.append((p, 'master'))
    for p in sorted(glob.glob(os.path.join(fd, 'loo', f'*_loo_*_{sc}.fits'))):
        out.append((p, 'loo_master'))
    for p in (os.path.join(fd, 'weights.csv'), os.path.join(cell_dir, 'residuals_provisional.csv')):
        if os.path.exists(p):
            out.append((p, 'weights_table'))
    if os.path.exists(os.path.join(fd, 'stage2_verdict.csv')):
        out.append((os.path.join(fd, 'stage2_verdict.csv'), 'membership_record'))
    for p in sorted(glob.glob(os.path.join(cell_dir, 'subtracted', f'*_{sc}.fits'))):
        out.append((p, 'coadd_epoch'))
    return out


def build_nights(cell, out):
    """(coadd module, Phase-2 dates, core Exclusions, co-add exclusion state, admitted nights) of a deep cell: the co-add's
    own finder and BOTH exclusion readers (G-M01). Used by the build and by its --resume decision (admitted set now)."""
    from exopipe.phase3.lib.masters import deep_inplace as IP
    lst, sc = cell.split('_', 1)
    mods, _ = inplace(out)
    co = mods['coadd']
    dates = co.discover_dates(lst, _freq(sc))
    nights = [d for d, _, _ in dates]
    ex, excl = IP.exclusion_readers_agree(lst, sc, nights, co) if nights else (None, None)
    return co, dates, ex, excl, (ex.admitted(lst, sc, nights) if nights else [])


def build(cell, args, run, out, ran_now):
    from exopipe.phase3.lib.masters import deep_inplace as IP
    lst, sc = cell.split('_', 1)
    freq = _freq(sc)
    cell_dir = os.path.join(out, cell)
    with run.unit(f'build_{cell}', tier='deep', stage='build', cell=cell) as u:
        prev = require_stage(out, 'build', cell, ran_now)
        flow_note = flow_gate(out, cell, u)          # cheap gates first: G-M05 at record level
        dirty = build_clean_start(cell_dir, sc)
        if dirty:
            u.refuse(f'{cell_dir} is not as stage-in left it ({"; ".join(dirty[:4])}): a build runs once on a clean cell '
                     f'(rebuild_cell.sh:34; G-M25) - its reference would be the earlier build\'s master. Re-run '
                     f'`masters --stages stage-in --fresh --supersede TAG`, the flow step, then the build')
        own = _epoch_gate_source() == 'own-master'
        carried = os.path.join(cell_dir, 'coadd_final', 'epoch_gate.csv')
        if own and os.path.exists(carried):
            u.refuse(f'{carried} exists: masters_build.EPOCH_GATE_SOURCE own-master builds without a carried record (B-05 a) - '
                     f'the co-add would drop its FAIL nights before the gate. Re-run `masters --stages stage-in --fresh '
                     f'--supersede TAG` with masters_stagein.EPOCH_GATE_CARRY none, the flow step, then the build')
        free_space_gate(out)
        mods, applied = inplace(out)
        co = mods['coadd']
        pins = pin_build_tables()
        if _SETUP.get('cleared_p3'):
            u.note(f'inherited P3_* variables removed before the in-place import: {sorted(_SETUP["cleared_p3"])}')
        u.note(f'in-place attributes: {", ".join(f"{k}={v!r}" for k, v in applied)[:2000]}')
        u.note(f'pinned tables: {pins}')
        for p in (_cfg().masters_build.SOLAR_AUDIT, _cfg().masters_build.NAMED_OUT_OF_MASTER,
                  _cfg().masters_build.VARIANT_BAND_MEDIANS, _cfg().masters_build.VLSSR_PEAKS, _cfg().paths.DATA_DECISIONS):
            if not os.path.exists(p):
                u.refuse(f'input table {p} missing')
            if p != _cfg().paths.DATA_DECISIONS:   # the exclusion state is the ADMITTED set (set_admitted), not the file
                u.add_input(p)
        u.note(f'data_decisions.csv sha1 {IP.sha1_file(_cfg().paths.DATA_DECISIONS)} (the admitted set below is its effect '
               f'on this cell; --resume compares the admitted set)')
        reference = (prev or {}).get('meta', {}).get('reference', 'previous-master')
        _co, dates, ex, excl, admitted = build_nights(cell, out)
        if not dates:
            raise NoInput(f'No Phase-2 images for {lst} {sc} under {co.PHASE2_ROOT}')
        nights = [d for d, _, _ in dates]
        u.set_admitted(admitted)
        u.note(f'{len(nights)} Phase-2 nights, {len(admitted)} admitted; excluded {sorted(set(nights) - set(admitted))}')
        if not admitted:
            raise NoInput(f'every Phase-2 night of {lst} {sc} is excluded in data_decisions.csv')
        from exopipe.phase3.lib.masters import input_resolver
        why = input_resolver.wrong_grid_refusal(lst, sc, [x for x in dates if x[0] in set(admitted)], co.CUTOVER_DATE)
        if why:                                                        # B-03 (a): an admitted night off the cell's grid
            u.refuse(why)
        from exopipe.phase3.core import inputs as I                     # B-03 (a): the night's V / I-variant images are inputs too
        for d, _sd, img in dates:                                        # (a changed one changes the night's state: resume sees it)
            if d in admitted:
                u.add_input(img)
                for prod in ('V', 'Taper_R0', 'NoTaper_R0', 'NoTaper_R075'):
                    pimg = I.product_image(_sd, freq, prod)
                    if pimg:
                        u.add_input(pimg)
                if co.HEADER_STANDARD == 'full':                         # WAVE2 OUTPUT: the V images its THERMNOI may be
                    from exopipe.phase3.lib.masters import thermnoi as TN   # measured on (writers step 1)
                    for p in TN.candidates(_sd, sc):
                        u.add_input(p)
        # identity of what stage-in and the flow step left: the flows, the reference COPIES (coadd_final/{I,V} are the same
        # bytes - build_clean_start - but the build overwrites them with the new masters) and the carried epoch-gate record
        for p in (sorted(glob.glob(os.path.join(cell_dir, 'flow', '*'))) + sorted(glob.glob(os.path.join(cell_dir, 'coadd_final_ref', '*')))
                  + [os.path.join(cell_dir, 'coadd_final', 'epoch_gate.csv')]):
            if os.path.isfile(p):
                u.add_input(p)
        u.note(f'flow step: {flow_note}')
        factor = None
        if own:                 # the gate evaluates in the frame of the baked generation (verify T6, install)
            factor, what = bake_factor(lst, sc)
            for p in (_cfg().masters_fluxscale.SCALE_TABLE, _cfg().masters_fluxscale.FLUXCORR_TABLE):
                u.add_input(p)
            u.note(f'B-05 epoch gate frame: x{factor:.5f} ({what})' if factor else
                   f'B-05 epoch gate frame: unbaked products - {what} (the fluxscale stage refuses the cell)')
        extra = {}
        if reference.startswith('night:'):
            co.REFERENCE_DATES = dict(co.REFERENCE_DATES, **{lst: reference.split(':', 1)[1]})
            u.note(f'reference night from stage-in: {reference}')
        del co.THERMNOI_RECORD[:]
        with IP.call_env(['masters', 'masters_build'], extra=extra) as env, \
                IP.capture_stdout(_log(out, cell, 'build')) as tee, regrid_watch(co) as watched:
            u.note(f'call environment: {env}')
            try:
                prov = co.run_provisional_lst_freq(lst, freq, excl)
                if prov is None:
                    _refuse_or_noinput(u, tee, 'co-add provisional')
                fin = co.run_final_lst_freq(lst, freq, excl)
                if fin is None:
                    _refuse_or_noinput(u, tee, 'co-add final')
                if fin.get('status') == 'skipped':
                    u.refuse('co-add skipped the build (.done + current COADDOP) - FORCE_REBUILD not applied')
                if own:                                      # B-05 (a): gate on this build's master, bounded passes
                    from exopipe.phase3.lib.masters import epoch_gate_passes as EGP

                    def _rerun():
                        r = co.run_final_lst_freq(lst, freq, excl)
                        if r is None:
                            _refuse_or_noinput(u, tee, 'co-add final (B-05 rebuild pass)')
                        if r.get('status') == 'skipped':
                            u.refuse('co-add skipped a B-05 rebuild pass (.done + current COADDOP)')
                        return r
                    fin = EGP.run_passes(u, _rerun, cell_dir, sc, out, fin, run.run_id,
                                         lambda: _admit().verify(cell_dir, excl, mb=mods['membership'])[0], factor=factor)
            except RuntimeError as e:                 # every in-place gate that raises (G-M02/04/05/09/16/19)
                u.refuse(str(e)[:1500])
        _admit_stages().note_thermnoi(u, co, f'{cell} build')  # WAVE2 OUTPUT: the nights the build gave no THERMNOI
        u.note(f'co-add final: {fin.get("n_good")}/{fin.get("n_total")} nights in the master')
        grid = os.path.join(cell_dir, 'refusals_grid.csv')
        if os.path.exists(grid):
            u.note('grid refusals (G-M03): ' + ' | '.join(l.strip() for l in open(grid))[:1000])
        from exopipe.phase3.lib.masters import input_resolver
        refused_inputs = input_resolver.read_refusals(cell_dir)
        if refused_inputs:                     # B-03 same-state: the night's V / variant image not in its survey image's state
            by = {}
            for r in refused_inputs:
                by.setdefault(r['product'], []).append(r['date'])
            u.meta['input_refusals'] = {k: sorted(v) for k, v in by.items()}
            u.note(f'input refusals (B-03 same-state, {input_resolver.REFUSALS_FILE}): '
                   + '; '.join(f'{k} {len(v)} night(s) {sorted(v)}' for k, v in sorted(by.items()))[:1500])
            u.add_output(input_resolver.refusals_path(cell_dir), 'input_refusals', cell=cell)
            short = input_resolver.masters_below_minimum(cell_dir, sc, by, co.MIN_DATES_FOR_COADD, co.MIN_DATES_FOR_VARIANT)
            if short:                          # the master is not built: say why before its absence fails the content tests
                u.refuse('B-03 same-state: ' + '; '.join(short) + ' - the cell keeps its installed generation until it has '
                         'enough nights in that state (what such a cell should do is Gregg\'s: DECISIONS_PENDING.md)')
        if _cfg().masters_build.WRITE_BUILD_STATS:       # D-ADMIT (a): the population the later admitted nights are judged by
            from exopipe.phase3.lib.masters import build_stats as BS
            bs = BS.write(cell_dir, BS.compute(cell_dir, lst, sc, co, _cfg(), 'build'))
            u.add_output(bs, 'build_stats', cell=cell)
        # the identity of the provisional masters the stage-2 values above were measured against (the admission's gate reads it)
        from exopipe.phase3.lib.masters import provisional as PV
        try:
            ident = PV.compute(cell_dir, 'build', 'co-added by this build, which measured its stage-2 values against it',
                               run_id=run.run_id, commit=run.commit)
        except PV.NoIdentity as e:
            u.refuse(f'{cell}: the provisional masters and the stage-2 record of this build do not agree: {e}')
        record.atomic_write_json(PV.path_of(cell_dir), ident, place=True)
        u.add_output(PV.path_of(cell_dir), 'provisional_identity', cell=cell)
        s2 = os.path.join(cell_dir, 'coadd_final', _admit().SCALE2)   # D-ADMIT: the second-pass DCs and the guard's median
        if os.path.exists(s2):
            u.add_output(s2, 'scale2_record', cell=cell)
        register_build_outputs(u, cell, cell_dir, sc, regrid_failed=watched['failed'])


def register_build_outputs(u, cell, cell_dir, sc, regrid_failed=None):
    """Every product the build wrote, with its class (its content tests run now). The master outputs carry the build's record
    of the member nights it left out without another record - no Phase 2 image of the product (record_missing_images) and an
    image that could not be regridded (``regrid_failed``, {stem: {night: source image}} from regrid_watch;
    record_regrid_failures) - as the context of their content test master.members_equal_constituents, which compares each
    master's constituents with the recorded members. The context is kept with the output and passed again by --resume
    (resume_check); `exopipe3 verify` passes none (the test then re-derives the no-image nights: constituents.py, KNOWN
    LIMITS)."""
    noimg = record_missing_images(u, cell_dir, sc)
    failed = record_regrid_failures(u, sc, regrid_failed or {})
    for p, cls in _build_outputs(cell_dir, sc):
        ctx = {'cell': cell}
        if cls == 'master':
            stem = constituents.stem_of(p)[0]
            ctx['no_image'] = noimg.get(stem, [])
            if failed.get(stem):
                ctx['build_refused'] = failed[stem]
        u.add_output(p, cls, **ctx)


def record_missing_images(u, cell_dir, sc):
    """A MEMBER NIGHT WITH NO PHASE 2 IMAGE OF A PRODUCT IS A RECORDED REFUSAL, never a silent drop (FOLD_IN 2026-10-26, the
    deep chat's 'SILENT DROP' findings): the in-place final stage leaves such a night out of the V master or an I variant with
    no record (coadd.run_final_lst_freq: `if not img: continue`). After the co-add the build looks the member nights' images up
    again with the co-add's finder choice (core.inputs.product_image; lib/masters/constituents.py) and records the nights
    without one in its unit record (meta 'no_image' and one note per master, naming PB-corrected-only images). A member night
    without a readable Science directory cannot be judged: refused (so is a stale finder copy). Returns {stem: [nights]}."""
    try:
        noimg, unjudged = constituents.missing_images_cell(cell_dir, sc)
    except RuntimeError as e:
        u.refuse(str(e))
    bad = {k: v for k, v in unjudged.items() if v}
    if bad:
        u.refuse(f'member night(s) without a readable Science directory in weights.csv, so their V / I-variant images cannot '
                 f'be looked up: {bad}')
    u.meta['no_image'] = {k: v for k, v in sorted(noimg.items()) if v}
    mem = constituents.members(cell_dir) or {}
    for stem in constituents.NON_SURVEY:
        if noimg.get(stem):
            why = '; '.join(f'{d}: {constituents.no_image_reason(mem.get(d), sc, constituents.PRODUCT_OF[stem])}'
                            for d in noimg[stem])
            u.note(f'NO IMAGE (recorded refusal): {stem}_{sc} leaves out member night(s) {noimg[stem]} ({why}; the co-add '
                   f'finds none; lib/masters/constituents.py)')
    return noimg


# The final stage's per-night product files (coadd.run_final_lst_freq: <cell>/prep_final/<night>_<kind>.fits) and their masters
_PREP_PRODUCT = re.compile(r'^(\d{4}-\d\d-\d\d)_(V|I_R0|NoTaper_R0|NoTaper_R075)\.fits$')
_PREP_STEM = {'V': 'V_deep_Taper_R0', 'I_R0': 'I_deep_Taper_R0', 'NoTaper_R0': 'I_deep_NoTaper_R0',
              'NoTaper_R075': 'I_deep_NoTaper_R075'}


@contextlib.contextmanager
def regrid_watch(co):
    """WHICH NIGHTS THE FINAL STAGE DROPS ON A FAILED REGRID (the 2026-11-02 masters review): coadd.process_variant_image returns
    False when an input on another grid cannot be regridded (coadd.py:1335), and run_final_lst_freq then leaves the night out
    of the V master or the I variant with no record (`if ok and os.path.exists(out)`). Production does the same; the build
    keeps that behavior and records the nights instead. Inside this block the in-place module's process_variant_image and
    run_final_lst_freq are wrappers that call the originals with the same arguments and return their values unchanged (no
    product can differ): every False return for a final-stage product file is noted, and each final-stage pass (B-05 reruns
    the stage) starts the list afresh - the last pass decides. Yields {'passes': n, 'failed': {stem: {night: source image}}};
    the originals are restored on exit."""
    state = {'passes': 0, 'failed': {}}
    orig_pvi, orig_final = co.process_variant_image, co.run_final_lst_freq

    def process_variant_image(*a, **k):
        ok = orig_pvi(*a, **k)
        out = a[5] if len(a) > 5 else k.get('out_path')
        m = _PREP_PRODUCT.match(os.path.basename(str(out)))
        if not ok and m and os.path.basename(os.path.dirname(str(out))) == 'prep_final':
            src = a[0] if a else k.get('src_path')
            state['failed'].setdefault(_PREP_STEM[m.group(2)], {})[m.group(1)] = os.path.basename(str(src))
        return ok

    def run_final_lst_freq(*a, **k):
        state['passes'] += 1
        state['failed'] = {}
        return orig_final(*a, **k)

    co.process_variant_image, co.run_final_lst_freq = process_variant_image, run_final_lst_freq
    try:
        yield state
    finally:
        co.process_variant_image, co.run_final_lst_freq = orig_pvi, orig_final


def record_regrid_failures(u, sc, failed):
    """A NIGHT DROPPED BECAUSE ITS IMAGE COULD NOT BE REGRIDDED IS A RECORDED REFUSAL (regrid_watch): meta 'regrid_failed' and
    one note per master; the night stays out of the master, as production leaves it. Returns {stem: {night: reason}}."""
    out = {}
    for stem, nights in sorted(failed.items()):
        out[stem] = {d: f'regrid failed: {src} could not be regridded onto the master grid (process_variant_image returned '
                        f'False; dropped as production drops it)' for d, src in sorted(nights.items())}
        u.note(f'REGRID FAILED (recorded refusal): {stem}_{sc} leaves out night(s) {sorted(nights)} - their image could not '
               f'be regridded onto the master grid (coadd.process_variant_image returned False; production drops them '
               f'silently)')
    u.meta['regrid_failed'] = {stem: sorted(n) for stem, n in sorted(failed.items())}
    return out


def flow_record_path(out, cell):
    """The flow step's record of a deep cell (one unit per cell, cumulative over its stages; lib/flow/steps_deep.py)."""
    return os.path.join(out, '_records', 'flow', f'{cell}.json')


def flow_gate(out, cell, u=None):
    """G-M05 at record level: the cell's flow/ directory must exist under --out (the flow step's stage-in wrote it) and the
    flow step's record, when present, must be done. Without a record (window: flows staged by other means) the in-place
    freshness gate of the provisional stage decides (missing or stale flow -> the co-add refuses the cell)."""
    fdir = os.path.join(out, cell, 'flow')
    if not os.path.isdir(fdir):
        raise Refusal(f'no {fdir}: run `exopipe3 flow --tier deep --cells {cell} --out {out}` after masters stage-in '
                      f'(the flows are the flow step\'s; G-M05)')
    p = flow_record_path(out, cell)
    if not os.path.exists(p):
        return f'no record {p} - the in-place freshness gate decides (window)'
    try:
        rec = json.load(open(p))
    except (OSError, ValueError) as e:
        raise Refusal(f'flow record {p} unreadable ({e}) - G-M05')
    if rec.get('status') != 'done':
        raise Refusal(f'flow record {p} status {rec.get("status")!r} ({rec.get("reason", "")[:200]}) - G-M05')
    if u is not None:
        u.add_input(p)
    return f'record done ({p}; stages {rec.get("meta", {}).get("stages")})'


# =====================================================================================================================
# stage: pbmaps
# =====================================================================================================================

def siblings_expected(fd, sc):
    """pbcorr siblings pbmaps must leave: the five I/V variants (masters_pbmaps.SIBLINGS_AFTER_PBMAPS), + the cleaned V when
    pbmaps runs again after vclean (do_cell regenerates its sibling too: V_deep_Taper_R0_clean is in PB_VARIANTS)."""
    return (_cfg().masters_pbmaps.SIBLINGS_AFTER_PBMAPS
            + int(os.path.exists(os.path.join(fd, f'V_deep_Taper_R0_clean_{sc}.fits'))))


def pbmaps(cell, args, run, out, ran_now):
    from astropy.io import fits
    from exopipe.phase3.lib.masters import deep_inplace as IP
    lst, sc = cell.split('_', 1)
    fd = os.path.join(out, cell, 'coadd_final')
    s = _cfg().masters_pbmaps
    with run.unit(f'pbmaps_{cell}', tier='deep', stage='pbmaps', cell=cell) as u:
        require_stage(out, 'pbmaps', cell, ran_now)
        inplace(out)
        from exopipe.phase3.lib.masters import pbcorr_masters, pb_apply
        IP.check_import_env()
        IP.apply_attrs('masters_pbmaps')
        IP.check_mirrors(modules=('pb_apply',))
        bsrc = os.path.join(fd, f'I_deep_Taper_R075_{sc}.fits')
        if os.path.exists(bsrc) and fits.getheader(bsrc).get('MDWARP'):
            u.refuse('master-dewarped cell: its PB maps carry the dewarp screen and are made by the dewarp install, not '
                     'here (G-M21; B-65 default)')
        plains = [v for v in s.PB_VARIANTS if os.path.exists(os.path.join(fd, f'{v}_{sc}.fits'))]
        if not plains:
            raise NoInput(f'no master variant in {fd}')
        for v in plains:
            u.add_input(os.path.join(fd, f'{v}_{sc}.fits'))
        for p in [s.PB_RESIDUAL_V2_TABLE] + sorted(glob.glob(os.path.join(s.PB_LIBRARY, 'PB_*_deep.fits'))):
            u.add_input(p)
        maps = [n.format(scope=sc) for n in s.PB_MAP_NAMES.values()]
        if pb_apply.EMPIRICAL_TABLE:                                      # P3_PB_EMPIRICAL: the empirical beam (Gregg 2026-12-29)
            u.add_input(pb_apply.EMPIRICAL_TABLE)
            maps += [pb_apply.deep_pb_name(sc, 'R0', 'V')] + [pb_apply.peak_pb_name(sc, r) for r in ('R0', 'R075')]
        for name in maps:
            u.plan(os.path.join(fd, name), 'pb_map')
        for v in plains:
            u.plan(os.path.join(fd, f'{v}_pbcorr_{sc}.fits'), 'pbcorr_sibling')
        pre = pb_qa_inputs(fd, lst, sc)                                   # WAVE2 B-30: before anything is written
        pb_qa_gate(u, cell, sc, pre, s.PB_QA_MISSING_MAX_FRAC)
        with IP.capture_stdout(_log(out, cell, 'pbmaps')):
            n_ok, n_skip, errs = pbcorr_masters.do_cell(out, cell)
            print('do_cell', (n_ok, n_skip, errs))
        u.note(f'do_cell ({n_ok}, {n_skip}, {errs})')
        if errs or n_skip:
            u.refuse(f'pbcorr_masters.do_cell: {n_skip} corrupt variant(s) skipped, errors {errs[:4]} (G-M21)')
        for name in maps:
            u.add_output(os.path.join(fd, name), 'pb_map', cell=cell)
        for v in plains:
            u.add_output(os.path.join(fd, f'{v}_pbcorr_{sc}.fits'), 'pbcorr_sibling', cell=cell)
        cards = dict((v, (nd, nm)) for v, nd, nm in pb_qa_missing(fd, sc, plains))      # WAVE2 B-30: the cards cross-check
        for v, nd, nm in pre:
            if v in cards and cards[v] != (nd, nm):
                u.note(f'PB weights: {v} sibling cards PBNDATE/PBMISS {cards[v]} differ from the pre-check {(nd, nm)} '
                       f'(the Phase-2 QA tree changed during the stage?)')
        nsib = len(glob.glob(os.path.join(fd, f'*_pbcorr_{sc}.fits')))
        want = siblings_expected(fd, sc)
        u.check('masters_pbmaps.siblings_after_pbmaps', nsib == want, value=nsib,
                detail=f'{nsib} siblings after pbmaps ({want} expected: the five I/V variants'
                       f'{" + the cleaned V" if want > s.SIBLINGS_AFTER_PBMAPS else ""}; check_rebuild.py T4 expects 6 '
                       f'once the cleaned V exists)')


# =====================================================================================================================
# stage: vclean
# =====================================================================================================================

def vclean(cell, args, run, out, ran_now):
    from exopipe.phase3.core import fitsio
    from exopipe.phase3.lib.masters import deep_inplace as IP
    lst, sc = cell.split('_', 1)
    fd = os.path.join(out, cell, 'coadd_final')
    with run.unit(f'vclean_{cell}', tier='deep', stage='vclean', cell=cell) as u:
        require_stage(out, 'vclean', cell, ran_now)
        inplace(out)
        from exopipe.phase3.lib.masters import vclean_masters
        IP.check_import_env()
        IP.apply_attrs('masters_vclean')
        for v in ('V_deep_Taper_R0', 'I_deep_Taper_R075', 'I_deep_Taper_R0', 'PB_deep'):
            p = os.path.join(fd, f'{v}_{sc}.fits')
            if os.path.exists(p):
                u.add_input(p)
        u.add_input(vclean_masters.SV2_SCRIPT)
        tmp = fitsio.scratch_dir(f'vclean_{cell}', args.work)
        u.plan(os.path.join(fd, f'V_deep_Taper_R0_clean_{sc}.fits'), 'vclean_master')
        u.plan(os.path.join(fd, f'V_deep_Taper_R0_clean_pbcorr_{sc}.fits'), 'pbcorr_sibling')
        try:
            with IP.capture_stdout(_log(out, cell, 'vclean')):
                r = vclean_masters.build_vclean_cell(out, cell, tmp_root=tmp, skip_existing=False)
                print(r)
        finally:
            fitsio.cleanup(tmp)
        u.note(f'build_vclean_cell -> {r}')
        if r[1] != 'OK':
            u.refuse(f'vclean: {r[1]} (G-M22)')
        u.add_output(os.path.join(fd, f'V_deep_Taper_R0_clean_{sc}.fits'), 'vclean_master', cell=cell)
        u.add_output(os.path.join(fd, f'V_deep_Taper_R0_clean_pbcorr_{sc}.fits'), 'pbcorr_sibling', cell=cell)


# =====================================================================================================================
# stage: fluxscale
# =====================================================================================================================

SHFLUX_COLUMNS = ['lst', 'scope', 'status', 'scale', 'err', 'nsrc', 'srcs', 'freq_hz', 'freq_src', 'rms_jy', 'n_written',
                  'detail', 'measured_at']     # phase3_master_shflux.py main() cols


def scale_row(lst, scope):
    """The shflux_table row production builds from the scale table (phase3_master_shflux.py main(), scale-table branch)."""
    s = _cfg().masters_fluxscale
    tab = {r['lst']: r for r in csv.DictReader(open(s.SCALE_TABLE))}
    t = tab.get(lst)
    return dict(lst=lst, scope=scope, status='OK' if t else 'REFUSED no factor for this LST in the scale table',
                scale=(t['scale'] if t else ''), err=(t['err'] if t else ''), nsrc=(t['nsrc'] if t else 0),
                srcs=(f"VLSSr {t['window']}" if t else ''), freq_hz=s.SCALE_MODEL_FREQ_HZ,
                freq_src=(t.get('ref', 'VLSSr 73 MHz subband, one factor per LST') if t else ''), rms_jy='',
                detail=f'scale table {os.path.basename(s.SCALE_TABLE)}', measured_at=(t['measured_at'] if t else ''))


def bake_factor(lst, scope):
    """(factor, what): SHSCALE[lst] x FLUXCORR[scope] as the fluxscale stage will bake it into the pixels (shflux.apply:
    float32(scale x corr)), from the same pinned tables (refuses on a pin mismatch, as the fluxscale stage does); (None, why)
    when the fluxscale stage would refuse the cell."""
    from exopipe.phase3.lib.masters import deep_inplace as IP, flux_correction as FC
    s = _cfg().masters_fluxscale
    IP.sha1_pin(s.SCALE_TABLE, s.SCALE_TABLE_SHA1, 'scale table v4 (G-M23)')
    IP.sha1_pin(s.FLUXCORR_TABLE, s.FLUXCORR_TABLE_SHA1, 'flux correction table v2 (G-M23)')
    row = scale_row(lst, scope)
    corr_t = FC.load_table(s.FLUXCORR_TABLE)
    if row['status'] != 'OK':
        return None, row['status']
    if scope not in corr_t:
        return None, f'no flux-correction row for {scope} in {s.FLUXCORR_TABLE}'
    return float(row['scale']) * float(corr_t[scope]['corr']), f"SHSCALE {row['scale']} x FLUXCORR {corr_t[scope]['corr']}"


def append_shflux_row(table, row):
    new = not os.path.exists(table)
    with open(table, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=SHFLUX_COLUMNS, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow(row)


def already_scaled(cell_dir):
    """Defect D4 (pure): a product of coadd_final/ or subtracted/ that already carries SHSCALE or FLUXBAKE would be scaled
    twice by shflux.apply - list them (PB maps excepted)."""
    from exopipe.phase3.core.record import fits_primary_cards
    s = _cfg().masters_fluxscale
    bad = []
    for sub in s.SCALED_DIRS:
        for p in glob.glob(os.path.join(cell_dir, sub, '**', '*.fits'), recursive=True):
            if os.path.basename(p).startswith(tuple(s.UNSCALED_PREFIX)):
                continue
            cards = fits_primary_cards(p)
            if cards.get('SHSCALE') is not None or cards.get('FLUXBAKE'):
                bad.append(os.path.relpath(p, cell_dir))
    return bad


def fluxscale(cell, args, run, out, ran_now):
    from exopipe.phase3.lib.masters import deep_inplace as IP
    lst, sc = cell.split('_', 1)
    cell_dir = os.path.join(out, cell)
    s = _cfg().masters_fluxscale
    with run.unit(f'fluxscale_{cell}', tier='deep', stage='fluxscale', cell=cell) as u:
        require_stage(out, 'fluxscale', cell, ran_now)
        inplace(out)
        from exopipe.phase3.lib.masters import shflux, flux_correction as FC
        IP.apply_attrs('masters_fluxscale')
        IP.sha1_pin(s.SCALE_TABLE, s.SCALE_TABLE_SHA1, 'scale table v4 (G-M23)')
        IP.sha1_pin(s.FLUXCORR_TABLE, s.FLUXCORR_TABLE_SHA1, 'flux correction table v2 (G-M23)')
        u.add_input(s.SCALE_TABLE)
        u.add_input(s.FLUXCORR_TABLE)
        corr_t = FC.load_table(s.FLUXCORR_TABLE)
        if sc not in corr_t:
            u.refuse(f'no flux-correction row for {sc} in {s.FLUXCORR_TABLE} (G-M23)')
        twice = already_scaled(cell_dir)
        if twice:
            u.refuse(f'{len(twice)} source product(s) already carry SHSCALE/FLUXBAKE (would be scaled twice; defect D4): {twice[:4]}')
        for sub in s.SCALED_DIRS:
            for p in sorted(glob.glob(os.path.join(cell_dir, sub, '**', '*.fits'), recursive=True)):
                u.add_input(p)
        row = scale_row(lst, sc)
        row['n_written'] = 0
        table = os.path.join(out, 'shflux_table.csv')
        with IP.capture_stdout(_log(out, cell, 'fluxscale')):
            if row['status'] == 'OK':
                row['n_written'] = shflux.apply(lst, sc, out, row, s.OUTGEN, corr_t)
            append_shflux_row(table, row)
            print(f"{lst} {sc}: {row['status']} scale {row['scale']} +- {row['err']} (N {row['nsrc']} {row['srcs']}; "
                  f"{row['freq_src']}; written {row['n_written']}) | {row['detail'][:200]}", flush=True)
        u.note(f"shflux row: {row['status']} scale {row['scale']} written {row['n_written']} -> {table}")
        if row['status'] != 'OK':
            u.refuse(f"flux apply: {row['status']} (G-M23)")
        if not row['n_written']:
            u.refuse('flux apply wrote 0 files')
        u.add_output(os.path.join(cell_dir, s.OUTGEN), 'master_generation', cell=cell)


# =====================================================================================================================
# stage: verify (T1-T8 alone; replaces REBUILD_CONTENT_OK)
# =====================================================================================================================

def verify(cell, args, run, out, ran_now):
    from exopipe.phase3.lib.masters import deep_inplace as IP
    lst, sc = cell.split('_', 1)
    cell_dir = os.path.join(out, cell)
    gen = os.path.join(cell_dir, _cfg().masters_fluxscale.OUTGEN)
    v = _cfg().masters_verify
    with run.unit(f'verify_{cell}', tier='deep', stage='verify', cell=cell) as u:
        require_stage(out, 'verify', cell, ran_now)
        inplace(out)
        got = IP.sha1_file(v.DEWARP_SCREEN_RECORD) if os.path.exists(v.DEWARP_SCREEN_RECORD) else None
        u.add_input(v.DEWARP_SCREEN_RECORD)
        u.note(f'screen record {v.DEWARP_SCREEN_RECORD} sha1 {got} (pin {v.DEWARP_SCREEN_RECORD_SHA1}'
               + ('' if got == v.DEWARP_SCREEN_RECORD_SHA1 else '; CHANGED since the pin - recorded, the record moves at '
                                                                 'every dewarp install') + ')')
        for p in glob.glob(os.path.join(gen, '**', '*.fits'), recursive=True):
            u.add_input(p)
        for name in ('weights.csv', 'night_image_gate.csv'):
            u.add_input(os.path.join(cell_dir, 'coadd_final', name))
        u.add_input(os.path.join(cell_dir, 'residuals_provisional.csv'))
        u.add_output(gen, 'master_generation', cell=cell)
        from exopipe.phase3.lib.masters.tests import _integrity
        for p in sorted(glob.glob(os.path.join(gen, 'coadd_final', '*_deep_*_shflux_*.fits'))):
            if '_pbcorr_' in os.path.basename(p):
                continue
            ok, val, det = _integrity(p)
            u.check('masters_verify.integrity', ok, value=val, detail=f'{os.path.basename(p)}: {det}', path=p)


# =====================================================================================================================
# stage: sources (after dewarp + install)
# =====================================================================================================================

def _install_records(root, cell):
    """The install step's record of the cell: <root>/_records/install/<cell>.json (one unit per cell for its stages
    plan..verify; install spec section 1). [] when absent or unreadable."""
    p = os.path.join(root, '_records', 'install', f'{cell}.json')
    try:
        return [json.load(open(p))]
    except (OSError, ValueError):
        return []


def p3s5_parents():
    """exopipe_ops/p3s5_parents.py imported IN PROCESS (spec 7.2; crosscheck group 8: masters `sources` is the only builder).
    Not a core/legacy.run child: the script hard-codes ROOT (the installed tree) and TMP (/fast/gh/main/phase3/..., a
    production root on lwacalim07) and takes neither from argv or the environment - in process the step sets P.ROOT,
    P.COLLECT and P.TMP. Its old-name imports (exopipe.phase3.phase3_deep, phase3_tenmin) resolve to the branch's modules
    through core/_shim's finder; the module's sha1 enters the record's code fingerprint (it lives under a legacy root)."""
    from exopipe.phase3.core.env import legacy_root
    from exopipe.phase3.lib.masters import deep_inplace as IP
    want = os.path.join(legacy_root('exopipe_ops'), 'p3s5_parents.py')
    with IP.saved_sys_path():
        import p3s5_parents as P
    if os.path.realpath(P.__file__) != os.path.realpath(want):
        raise Refusal(f'p3s5_parents imported from {P.__file__}, not the legacy root {want}')
    return P


def installed_cell_violations(installed, cell, reports=None):
    """membership.verify + membership.verify_products of the INSTALLED cell - production's `python -m exopipe.phase3.membership
    verify /data07/.../<cell>` (install_cell.sh:70-71), which stops the chain before the parent catalogue is built. Run here
    on every sources unit (also when the install record is waived during the window, and after an exclusion added since the
    install: a catalogue is never built on a master holding an excluded constituent). A night admitted into the master is
    not a violation (D-ADMIT), nor, under search_detect.MASTER_HELD_18MHZ 'keep' (ruled), a night held only for its excluded
    18 MHz, kept until the master's next rebuild (Gregg 2026-10-17 "enforce going forward, no rebuild now"): the deep search's
    own verdict on the master (lib/search/admitted.verify_master, gate E3), since the catalogue is the search's parent list - a
    master the search accepts is never refused its catalogue here (2026-11-16: 12h Red 2025-01-08 was). ``reports``: a list
    the kept / admitted nights are added to."""
    from exopipe.phase3.lib.masters import membership as MB
    from exopipe.phase3.lib.search import admitted as SA
    cd = os.path.join(installed, cell)
    v, rep = SA.verify_master(cd, held_18=SA.step_held_18(_cfg().search_detect.MASTER_HELD_18MHZ))
    if reports is not None:
        reports.extend(rep)
    return list(v) + list(MB.verify_products(cd))


PATCH_NOTE = 'P3S5 patch path: rebuilt on the final master (p3s5_parents.py 2026-10-04)'   # p3s5_parents.py:48


def own_note(side, run):
    """The parent writer's sidecar (<catalogue>.gen.json) says 'P3S5 patch path', production's Run_P3S4 -> Run_P3S5 route that
    the new code does not have (B-01 b). Its note gets this build's provenance in place of that sentence (appended when the
    sentence is absent); every other key is kept. Written to a temporary file and placed (core/placement.atomic: the
    rewritten sidecar keeps its group, mode and ACL; a refusal - PlacementRefusal - renames nothing and removes the temporary
    file; the sources stage records it as the unit's refusal). A killed earlier write's temporary file is removed first
    (placement.sweep). Returns the new note."""
    j = json.load(open(side))
    own = f'built by exopipe3 masters --tier deep --stages sources (run {run.run_id}) on the installed master'
    note = j.get('note', '')
    j['note'] = note.replace(PATCH_NOTE, own) if PATCH_NOTE in note else (f'{note}; {own}' if note else own)
    placement.sweep([side])
    with placement.atomic(side) as tmp, open(tmp, 'w') as f:      # indent 1, keys in their order (not atomic_write_json's)
        json.dump(j, f, indent=1)
    return j['note']


def sources(cell, args, run, out, ran_now):
    from astropy.io import fits
    from exopipe.phase3.core import fitsio
    from exopipe.phase3.lib.masters import deep_inplace as IP, membership as MB
    lst, sc = cell.split('_', 1)
    s = _cfg().masters_sources
    installed = args.deep_installed_root or _cfg().paths.COADD_SB_ROOT
    dest = args.out or s.DEEP_COLLECT
    with run.unit(f'sources_{cell}', tier='deep', stage='sources', cell=cell) as u:
        IP.refuse_production_write(os.path.join(dest, 'parent_catalogs'), 'sources')
        recs = _install_records(args.deep_install_records or out, cell)
        done = [r for r in recs if r.get('status') == 'done']
        if not done:
            if not run.waived(WAIVE_INSTALL_RECORD):
                u.refuse(f'no done install record for {cell} under {args.deep_install_records or out}/_records/install '
                         f'(G-M26: the master catalogue is built from the INSTALLED, dewarped master). During the window '
                         f'cells installed by production have no install-step record: --waive {WAIVE_INSTALL_RECORD} '
                         f'--ruling "<words>" to accept the installed tree as it is')
            u.check(WAIVE_INSTALL_RECORD, False, detail=f'{len(recs)} install record(s), none done; the installed tree '
                                                        f'{installed} accepted by ruling')
        master = os.path.join(installed, cell, 'coadd_final', f'I_deep_Taper_R075_{sc}.fits')
        not_here(master, 'the installed master', 'sources')
        if not os.path.exists(master):
            u.refuse(f'installed master {master} missing')
        u.add_input(master)
        h = fits.getheader(master)
        inplace(out)                       # the co-add's exclusion reader and membership's config values for the check below
        rep = []
        viol = installed_cell_violations(installed, cell, rep)
        u.check('masters_sources.installed_cell_membership', not viol, value=len(viol),
                detail=('; '.join(viol[:3]) if viol else f'membership.verify + verify_products of {installed}/{cell}: PASS'))
        for r in rep:
            u.note(r)
        if viol:                           # a gate, not a content test: never waivable (an excluded constituent)
            u.refuse(f'the installed cell fails membership.verify / verify_products ({len(viol)}: {viol[0][:300]}) - no '
                     f'parent catalogue on it (install_cell.sh:70-71 stops the chain before p3s5_parents; G-M26)')
        if s.REQUIRE_DEWARP_SCREEN:
            rec = _cfg().masters_verify.DEWARP_SCREEN_RECORD
            rows = MB._rcsv(rec)
            if not rows:
                u.refuse(f'screen record {rec} unreadable')
            u.add_input(rec)
            applied = (lst, sc) in {(r['lst'], r['scope']) for r in rows if r.get('applied', '1') == '1'}
            if applied and not h.get('MDWARP'):
                u.refuse(f'the screen record says the RBF master dewarp was applied to {cell} but the installed master '
                         f'carries no MDWARP (G-M26; DESIGN 11.2: sources after dewarp + install)')
            u.note(f'screen record: applied={applied}; master MDWARP {h.get("MDWARP")!r}')
        tmp = fitsio.scratch_dir(f'parents_{cell}', args.work)
        out_csv = os.path.join(dest, 'parent_catalogs', f'master_R075_{cell}.gaul.csv')
        u.plan(out_csv, 'master_catalog')
        try:
            P = p3s5_parents()
            P.ROOT, P.COLLECT, P.TMP = installed, dest, tmp
            u.add_input(P.__file__)
            with IP.call_env(['masters_sources']), IP.capture_stdout(_log(out, cell, 'sources')):
                try:
                    msg = P.one(cell)
                    print(msg, flush=True)
                    u.note('sidecar note: ' + own_note(out_csv + '.gen.json', run))
                except placement.PlacementRefusal:           # the sidecar not placed: the unit's refusal, with its own text
                    raise
                except Exception as e:                       # p3s5_parents prints FAILED and exits 0 (install_cell.sh:26)
                    u.refuse(f'P3S5-PARENT-FAILED {cell}: {type(e).__name__}: {e} (G-M26)')
            u.note(msg)
        finally:
            fitsio.cleanup(tmp)
        u.add_output(out_csv, 'master_catalog', master=master, installed_root=installed)


# =====================================================================================================================
# stage: variants (optional)
# =====================================================================================================================

# the I variants the variants stage rebuilds (coadd.rebuild_variants_from_record: the non-survey Stokes I variants); the survey
# variant Taper_R075 is the build's, and an unknown name would be rebuilt from whatever the finder matches
VARIANT_NAMES = tuple(p for p in constituents.PRODUCT_OF.values() if p not in (None, 'V'))


def variant_names(args):
    """(--deep-variants or masters_build.VARIANTS_ONLY, the names among them that are not VARIANT_NAMES)."""
    vks = tuple(v for v in (args.deep_variants.split(',') if args.deep_variants else _cfg().masters_build.VARIANTS_ONLY) if v)
    return vks, [v for v in vks if v not in VARIANT_NAMES]


def variants(cell, args, run, out, ran_now):
    from exopipe.phase3.lib.masters import deep_inplace as IP
    lst, sc = cell.split('_', 1)
    freq = _freq(sc)
    vks, unknown = variant_names(args)
    with run.unit(f'variants_{cell}', tier='deep', stage='variants', cell=cell, variants=list(vks)) as u:
        if unknown:
            u.refuse(f'--deep-variants {unknown}: not a variant this stage rebuilds (one of {VARIANT_NAMES}; the survey '
                     f'variant Taper_R075 is built by the build stage)')
        require_stage(out, 'variants', cell, ran_now)
        mods, _ = inplace(out)
        co = mods['coadd']
        pin_build_tables()
        fd = os.path.join(out, cell, 'coadd_final')
        for p in (os.path.join(fd, f'I_deep_Taper_R075_{sc}.fits'), os.path.join(fd, 'weights.csv')):
            u.add_input(p)
        with IP.call_env(['masters', 'masters_build'], extra={'P3_VARIANTS_ONLY': ','.join(vks)}), \
                IP.capture_stdout(_log(out, cell, 'variants')):
            try:
                res = co.rebuild_variants_from_record(lst, freq, variants=vks)
            except RuntimeError as e:
                u.refuse(str(e)[:1500])
        # every member night the variant-only rebuild left out, with its reason (core/record); the rebuild also stamps each
        # in the variant's HISTORY ('VARIANT-GATE refused <date>: ... (no <variant> input)'), B-03 refusals excepted
        # (refusals_input.csv) - so no further no-image night is recorded for its outputs (no_image=[])
        u.meta['variant_refused'] = {vk: [[d, why] for d, why in refused] for vk, (_p, _n, refused) in sorted(res.items())}
        for vk, (p, n, refused) in sorted(res.items()):
            if p:
                u.add_output(p, 'master', cell=cell, no_image=[])
            else:
                u.note(f'{vk}: NOT WRITTEN ({n} constituents < MIN_DATES_FOR_VARIANT; {len(refused)} refused)')


# =====================================================================================================================
# stage: striation (on demand; hybrid spec PR-6a; lib/masters/striation.py)
# =====================================================================================================================

_STRIATION_BANDS = {}   # (installed root, band, variant, cache dir) -> striation.Band: one per invocation, shared by its cells


def striation_selection():
    """{(lst, band): [variant, ...]} of hybrid.STRIATION_SELECTION; refuses unless its md5 equals hybrid.STRIATION_SELECTION_MD5."""
    from exopipe.phase3.lib.install.steps_common import md5
    H = _cfg().hybrid
    try:
        got = md5(H.STRIATION_SELECTION)
    except OSError:
        got = None
    if got != H.STRIATION_SELECTION_MD5:
        raise Refusal(f'the striation selection {H.STRIATION_SELECTION} has md5 {got}, not the pinned hybrid.STRIATION_SELECTION_MD5 '
                      f'{H.STRIATION_SELECTION_MD5}')
    sel = {}
    with open(H.STRIATION_SELECTION, newline='') as f:
        for r in csv.DictReader(f):
            sel.setdefault((r['lst'], r['band']), []).append(r['variant'])
    return sel


def striation_paths(args, out, cell):
    """(installed root, archive run, out dir, pass-1 cache dir or None) of a striation unit."""
    from exopipe.phase3.core import fitsio
    c = _cfg()
    installed = args.deep_installed_root or c.paths.COADD_SB_ROOT
    archive_run = os.path.join(c.paths.PHASE3_ARCHIVE_ROOT, 'Coadd', c.paths.ARCHIVE_RUN)
    try:
        cache = os.path.join(fitsio.scratch_root(getattr(args, 'work', None)), c.masters_striation.CACHE_SUBDIR)
    except Refusal:
        cache = None
    return installed, archive_run, os.path.join(out, cell), cache


def _striation_parents(u, lst, sc):
    """The parents catalog the striation measures read: masters_striation.PARENTS (None = paths.PARENT_UNION), after the digest
    gate (core/manifest.gate_union on that one catalog; FINDING-20261118-PARENT-UNION-OTHER-STEPS-AND-NO-MANIFEST). Refuses."""
    from exopipe.phase3.core import manifest as MF
    from exopipe.phase3.lib.masters import striation as SR
    c = _cfg()
    pdir = MF.parent_union(c.masters_striation.PARENTS, c)
    pcsv = SR.parents_csv(pdir, lst, sc)
    try:
        gate = MF.gate_union(pdir, [os.path.basename(pcsv)], cfg=c)
    except MF.ManifestRefusal as e:
        u.refuse(f'parent union digest gate: {e}')
    u.meta['parents'] = {k: gate[k] for k in ('dir', 'union', 'manifest_md5')}
    return pcsv


def striation(cell, args, run, out, ran_now):
    """The selected variants of the cell's deep Stokes I master with the earth-fixed striations removed (sky restored from
    LSTs L+-1..3); products in <out>/<cell>/ named with masters_striation.TAG (production layout {out}/{lst}_{band}/).
    A refusal of any variant renames the products this unit already wrote to *.FAILED (no partial set is left to block a
    rerun; products of an earlier run are never touched)."""
    from exopipe.phase3.lib.masters import deep_inplace as IP, striation as SR
    lst, sc = cell.split('_', 1)
    s = _cfg().masters_striation
    with run.unit(f'striation_{cell}', tier='deep', stage='striation', cell=cell) as u:
        variants = striation_selection().get((lst, sc))
        if not variants:
            raise NoInput(f'{cell} is not in the striation selection {_cfg().hybrid.STRIATION_SELECTION} (its uncorrected master '
                          f'is the product)')
        installed, archive_run, dest, cache = striation_paths(args, out, cell)
        IP.refuse_production_write(dest, 'striation')
        pcsv = _striation_parents(u, lst, sc)
        info_all, mine = {}, []
        try:
            for v in variants:
                not_here(SR.master_path(installed, lst, sc, v), 'the installed master', 'striation')
                B = _striation_band(installed, sc, v, cache, s)
                try:
                    corr, model, cov = B.correct(lst)
                    B.trim(SR.nb(lst, k) for k in range(-4, 5))      # memory: the window this target read
                    c = B.cell(lst)
                    info = SR.measures(c, corr, model, cov, pcsv)
                    written = SR.write_products(c, corr, model, dest, info, archive_run, s.ARCHIVE_PBCORR_TOL, s.TAG,
                                                win=B.win, pass1_win=B.pass1_win)
                except SR.StriationRefusal as e:
                    u.refuse(f'{v}: {e}')
                mine += list(written.values())
                for k in range(-4, 5):                    # what the target read (pass 1 of L+-1..3 reads L+-4), cached or not
                    n = SR.nb(lst, k)
                    u.add_input(SR.master_path(installed, n, sc, v)); u.add_input(SR.pb_path(installed, n, sc, v))
                u.add_input(pcsv)
                fails = SR.content_test(c, written, info, s.REF_CEILING)
                info_all[v] = dict(info, pass1_from_cache=B.pass1_from_cache, content_test='FAIL' if fails else 'PASS')
                u.meta['striation'] = info_all
                if fails:
                    u.refuse(f'{v}: content test FAILED ({"; ".join(fails)}); products renamed *.FAILED')
                ctx = dict(cell=cell, master=c.path, pb=c.pb_path)
                n0 = len(u.failed_tests())
                u.add_output(written['model'], 'striation_model', **ctx)
                u.add_output(written['apparent'], 'striation_apparent', model=written['model'], **ctx)
                u.add_output(written['pbcorr'], 'striation_pbcorr', apparent=written['apparent'], **ctx)
                bad = u.failed_tests()[n0:]
                if bad:                                   # refused here so the products are renamed (below), not left in place
                    u.refuse(f'{v}: content test(s) FAILED: ' + '; '.join(f'{t["name"]}: {t["detail"]}' for t in bad)
                             + '; products renamed *.FAILED')
        except BaseException:
            for p in mine:
                if os.path.exists(p):
                    os.replace(p, p + '.FAILED')
            raise


def _striation_band(installed, band, variant, cache, s):
    """The striation.Band of (installed, band, variant), kept for the invocation's next cells: cells run LST-major (every band
    of an LST, then the next LST), so each kept Band slides by one LST per target; the stage trims it to the target's L-4..L+4
    after each correction, so memory stays at ~9 LSTs per (band, variant) whatever the number of targets."""
    from exopipe.phase3.lib.masters import striation as SR
    key = (installed, band, variant, cache)
    if key not in _STRIATION_BANDS:
        _STRIATION_BANDS[key] = SR.Band(installed, band, variant, cache_dir=cache, pass1_win=s.PASS1_WIN, win=s.WIN)
    return _STRIATION_BANDS[key]


# =====================================================================================================================
# stage: build-stats (on demand; D-ADMIT slice 1)
# =====================================================================================================================

def _build_stats_sources(cell_src):
    """The build records build_stats.compute reads from a cell directory, each once (stage-2 record, residuals_provisional.csv,
    weights.csv; for a build older than stage2_verdict.csv the stage-2 record IS residuals_provisional.csv)."""
    from exopipe.phase3.lib.masters import build_stats as BS
    return list(dict.fromkeys((BS.stage2_source(cell_src)[0], os.path.join(cell_src, BS.BUILD_NIGHTS),
                               os.path.join(cell_src, BS.WEIGHTS))))


def _build_stats_inputs(cell_src, cell, co):
    """Every input a build-stats record of this cell tree holds, as the stage records them: the build records and each
    population night's beam-gate image (build_stats.beam_images) - also the stage's --resume identity (2026-10-15 review:
    the records alone never equalled the recorded set, so the stage never resumed)."""
    from exopipe.phase3.lib.masters import build_stats as BS
    lst, sc = cell.split('_', 1)
    return list(dict.fromkeys(_build_stats_sources(cell_src) + BS.beam_images(cell_src, lst, sc, co)))


def build_stats_population(cell_src, cell):
    """(nights of the cell's build population - every night of residuals_provisional.csv, member or not -, those of them
    data_decisions.csv excludes NOW). A night excluded after the build stays in the population's statistics and is listed,
    never refused (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT: Gregg 2026-12-14, "Keep all 72 cells' statistics as built. Those nights are representative of
    conditions that we will see going forward."; it replaces DESIGN 5 (d)'s refusal). The exclusion stays absolute for what
    a night is part of: the rule exclusion_stale refuses a build whose admitted (co-added) set holds one."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.masters import build_stats as BS
    lst, sc = cell.split('_', 1)
    p = os.path.join(cell_src, BS.BUILD_NIGHTS)
    nights = sorted({r['date'] for r in csv.DictReader(open(p, newline=''))}) if os.path.exists(p) else []
    ex = exclusions.load()
    return nights, [d for d in nights if ex.is_excluded(lst, sc, d)]


def build_stats_stage(cell, args, run, out, ran_now):
    """D-ADMIT (a), slice 1: the population record (lib/masters/build_stats.py, basis 'stage') of a cell built without one -
    every cell production built (it writes none: masters_build.WRITE_BUILD_STATS False) - from that cell's own records, in
    the cell tree given (--deep-installed-root, default paths.COADD_SB_ROOT), written beside them:
    <cell>/coadd_final/build_stats.json (its sources are relative to the cell). A production root refuses while
    paths.PRODUCTION_WRITES is False, unless the run has the one-time backfill key 'masters:deep:build-stats' (cli.
    PERHOUR_BACKFILLS: this stage alone, without --fresh or another tree; entered 2026-12-14); otherwise until cutover the
    stage runs on a copy of the cell. --out holds the run records only.
    A night of the population excluded since the build is kept in the statistics and listed in the unit's record (check
    masters_build_stats.population_excluded_since, never a refusal; R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT). Refuses when the cell fails membership.verify, when its records give no
    record (another stage-2 metric, or not one generation: build_stats.NoRecord) and when the cell already has a record -
    --fresh replaces it, of either basis, the old one moved aside to coadd_final/build_stats.superseded_<UTC to the
    microsecond>_<pid>.json (_place_build_stats). The record is written to a temporary name, content-tested and only then
    renamed (a failing record never stays). No input without the records. The beam block says whether today's gate rule
    flags the nights the build flagged ('agree')."""
    from exopipe.phase3.lib.masters import build_stats as BS, deep_inplace as IP
    lst, sc = cell.split('_', 1)
    src = args.deep_installed_root or _cfg().paths.COADD_SB_ROOT
    cell_src = os.path.join(src, cell)
    dest = os.path.join(cell_src, 'coadd_final', BS.FILE)
    with run.unit(f'build-stats_{cell}', tier='deep', stage='build-stats', cell=cell) as u, contextlib.ExitStack() as hold:
        not_here(cell_src, 'the cell whose build records are read', 'build-stats')
        IP.refuse_production_write(os.path.join(cell_src, 'coadd_final'), 'build-stats')
        # held from the 'record exists' check to the placement (build_stats_lock); a tree without coadd_final has no record
        # and no build records (no input, below)
        if os.path.isdir(os.path.join(cell_src, 'coadd_final')):
            hold.enter_context(build_stats_lock(os.path.join(cell_src, 'coadd_final'), cell))
        if os.path.exists(dest) and not args.fresh:
            try:
                basis = (BS.read(cell_src) or {}).get('basis')
            except ValueError:
                basis = 'unreadable'
            u.refuse(f'{dest} exists (basis {basis!r}) - --fresh recomputes it (the old record is moved aside)')
        recs = _build_stats_sources(cell_src)
        missing = [p for p in recs if not os.path.exists(p)]
        if missing:
            raise NoInput(f'build-stats: {cell} has no build record(s) {missing}')
        nights, stale = build_stats_population(cell_src, cell)
        u.set_admitted([d for d in nights if d not in stale])      # --resume compares it now (_resume_ok), as for a build
        u.check('masters_build_stats.population_excluded_since', True, value=len(stale),
                detail=(f'kept in the statistics as built (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT): night(s) {stale} of the build population, excluded in '
                        f'data_decisions.csv since; in no co-add' if stale
                        else f'none of the {len(nights)} nights excluded'))
        if stale:
            u.note(f'{cell}: night(s) {stale} of the build population (residuals_provisional.csv) are excluded in '
                   f'data_decisions.csv now: kept in the statistics as built (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT)')
        mods, _ = inplace(out)
        with IP.capture_stdout(_log(out, cell, 'build-stats'), echo=False):   # the stage-2 rule's notes: in the stage's log
            try:
                held_18 = _build_stats_held_18()              # an unknown search_detect.MASTER_HELD_18MHZ refuses; nothing else
            except RuntimeError as e:                         # is caught here (a record fault is the unit's error)
                u.refuse(f'{cell}: {e}')
            viol = _build_stats_violations(cell_src, held_18)  # D-ADMIT + the 18 MHz carve-out: as the deep search judges it
            try:
                st = None if viol else BS.compute(cell_src, lst, sc, mods['coadd'], _cfg(), 'stage')
            except BS.NoRecord as e:
                u.refuse(f'{cell}: no population record from {cell_src}: {e}')
        u.check('masters_build_stats.cell_membership', not viol, value=len(viol),
                detail=('; '.join(viol[:3]) if viol else f'membership.verify of {cell_src}: PASS'))
        if viol:
            u.refuse(f'{cell_src} fails membership.verify ({len(viol)}: {viol[0][:300]}) - its build population is not one '
                     f'to judge an admitted night by')
        for p in _build_stats_inputs(cell_src, cell, mods['coadd']):
            u.add_input(p)
        old = _place_build_stats(u, cell, dest, st)
        if old:
            u.note(f'--fresh: the earlier record moved aside to {old}')
        p = dest
        bg = st['beam_gate']
        u.note(f'{cell}: stage 2 I n={st["stage2"]["I"]["n"]} V n={st["stage2"]["V"]["n"]}, beam gate n={bg["n"]}, sanity '
               f'n={st["sanity"]["n"]}, search tier I n={st["search_tier"]["I"]["n"]} V n={st["search_tier"]["V"]["n"]}; '
               + ('the beam gate rule of today flags the nights the build flagged' if bg['agree'] else
                  f'BEAM GATE DISAGREES with the build: today\'s rule flags {bg["outliers"]}, the build flagged '
                  f'{bg["recorded_outliers"]} (recorded; the image rule changed 2026-10-13, D1)'))
        u.meta['beam_gate_agree'] = bg['agree']
        u.add_output(p, 'build_stats', cell=cell)


def _superseded_path(coadd_dir, stem='build_stats'):
    """<coadd_final>/build_stats.superseded_<UTC to the microsecond>_<pid>.json: a new name for every move-aside (two --fresh
    reruns in the same second never share one). ``stem``: another record's name (provisional-identity: PROVENANCE)."""
    import datetime
    t = datetime.datetime.utcnow().strftime('%Y-%m-%dT%H%M%S.%fZ')
    return os.path.join(coadd_dir, f'{stem}.superseded_{t}_{os.getpid()}.json')


@contextlib.contextmanager
def build_stats_lock(d, cell, stage='build-stats'):
    """An exclusive flock on the cell's coadd_final directory itself (no file is created; never waited for), held by
    build-stats from its 'record exists' check to the placement: two runs on one cell never both pass the check, so a
    run without --fresh never moves aside or replaces a record another run placed (PR #237 review). ``stage``
    provisional-identity: the same on the cell's coadd_provisional directory."""
    import fcntl
    try:
        fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as e:
        raise Refusal(f'{cell}: {d} cannot be opened for the {stage} lock ({type(e).__name__}: {e})')
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refusal(f'{cell}: another {stage} run holds {d} - one per cell at a time')
        except OSError as e:
            raise Refusal(f'{cell}: {d}: the {stage} lock cannot be taken ({type(e).__name__}: {e})')
        yield
    finally:
        os.close(fd)


def _place_build_stats(u, cell, dest, st, cls='build_stats'):
    """Place the record ``st`` at ``dest`` (coadd_final/build_stats.json) after its own content test in the temporary file
    (core/placement.atomic; the bytes record.atomic_write_json writes). An earlier record is moved aside to _superseded_path
    inside the block - never over an existing file (that refuses) - and the new record takes its group, mode and ACL
    (like=); a new record gets the directory's rule. On any failure after the move, exactly the file moved goes back under
    its own name (the same device, inode, size and mtime - an inode number freed and reused by a new file is not the file
    moved). Returns the superseded path, or None when there was no earlier record. ``cls``: the product class whose content
    test the record gets (provisional-identity places PROVENANCE.json with it the same way)."""
    from exopipe.phase3.core import record as _R, validate
    old = _superseded_path(os.path.dirname(dest), os.path.splitext(os.path.basename(dest))[0]) if os.path.exists(dest) else None
    moved = None                                  # the earlier record's identity, set before this call moves it
    try:
        with placement.atomic(dest, like=old) as tmp:
            _R.write_json(tmp, st)
            bad = [t for t in validate.run(cls, tmp) if not t['passed']]
            if bad:
                u.refuse(f'{cell}: the record fails its own content test before it is placed ({bad[0]["detail"][:300]})')
            if old:
                if os.path.lexists(old):
                    u.refuse(f'{cell}: {old} exists - the earlier record is never moved over another file; nothing replaced')
                s0 = os.stat(dest)
                moved = (s0.st_dev, s0.st_ino, s0.st_size, s0.st_mtime_ns)
                os.replace(dest, old)
    except BaseException:
        if moved and not os.path.lexists(dest) and os.path.lexists(old):
            s1 = os.stat(old)
            if (s1.st_dev, s1.st_ino, s1.st_size, s1.st_mtime_ns) == moved:
                os.replace(old, dest)             # nothing placed: the earlier record back under its own name
        raise
    return old


# =====================================================================================================================
# stage: provisional-identity (on demand, once per cell built before builds wrote the record)
# =====================================================================================================================

def _provisional_identity_inputs(cell_src):
    """Every input an identity record of this cell tree is made from (also the stage's --resume identity): the evidence
    table, the provisional masters present and the stage-2 records."""
    from exopipe.phase3.lib.masters import provisional as PV
    return ([_cfg().masters_admit.PROVISIONAL_EVIDENCE] + [os.path.join(cell_src, PV.DIR, n) for _st, n in PV.files_of(cell_src)]
            + [os.path.join(cell_src, r) for r in PV.record_paths(cell_src) if os.path.exists(os.path.join(cell_src, r))])


def _provisional_identity_exists(dest):
    """The refusal of a cell that has a record, and what makes another one: --fresh is refused under a production root."""
    return (f'{dest} exists and is not replaced (nothing to do when the admission accepts it). To make it again: in a copy of the '
            f'cell --fresh, which moves the old record aside; under a production root, where --fresh is refused, rename the old '
            f'record by hand and run the stage again')


def _provisional_identity(cell_src, cell, run_id='', commit=''):
    """The identity record of a built cell from the pinned evidence table. Refuses when the table is not the pinned one, holds
    no row of the cell, or describes other files or stage-2 records than the ones on disk (provisional.from_evidence)."""
    from exopipe.phase3.lib.masters import deep_inplace as IP, provisional as PV
    c = _cfg().masters_admit
    sha1 = IP.sha1_pin(c.PROVISIONAL_EVIDENCE, c.PROVISIONAL_EVIDENCE_SHA1, 'provisional-identity')
    try:
        rows = PV.evidence_rows(c.PROVISIONAL_EVIDENCE, cell)
        if not rows:
            raise Refusal(f'{cell}: no row in {c.PROVISIONAL_EVIDENCE} - nothing says which nights its provisional masters hold '
                          f'(a cell built from now on gets {PV.FILE} from its build; a rebuild decides)')
        return PV.from_evidence(cell_src, rows, c.PROVISIONAL_EVIDENCE, sha1, run_id=run_id, commit=commit)
    except PV.NoIdentity as e:
        raise Refusal(f'{cell}: not the provisional masters or stage-2 records the evidence table describes: {e}')


def provisional_identity_stage(cell, args, run, out, ran_now):
    """The identity record (lib/masters/provisional.py, basis 'evidence') of the provisional masters of a cell built before
    builds wrote one, in the cell tree given (--deep-installed-root, default paths.COADD_SB_ROOT):
    <cell>/coadd_provisional/PROVENANCE.json. It changes no other file. The nights in each file and how it was made come from
    the pinned evidence table; the stage reads the files again and refuses when a sha256, an NCOADD or a stage-2 record's sha1
    is not the one the table states. A cell that has a record is refused; --fresh replaces it, the old one moved aside to
    coadd_provisional/PROVENANCE.superseded_<UTC to the microsecond>_<pid>.json. A production root refuses unless the run has
    the one-time backfill key 'masters:deep:provisional-identity' (cli.PERHOUR_BACKFILLS: this stage alone, never --fresh)."""
    from exopipe.phase3.lib.masters import deep_inplace as IP, provisional as PV
    cell_src = os.path.join(args.deep_installed_root or _cfg().paths.COADD_SB_ROOT, cell)
    d, dest = os.path.join(cell_src, PV.DIR), PV.path_of(cell_src)
    with run.unit(f'provisional-identity_{cell}', tier='deep', stage='provisional-identity', cell=cell) as u, \
            contextlib.ExitStack() as hold:
        not_here(cell_src, 'the cell whose provisional masters are identified', 'provisional-identity')
        IP.refuse_production_write(d, 'provisional-identity')
        if not PV.files_of(cell_src):
            raise NoInput(f'provisional-identity: {cell} has no provisional master in {d}')
        hold.enter_context(build_stats_lock(d, cell, 'provisional-identity'))      # from the check below to the placement
        if os.path.exists(dest) and not args.fresh:
            u.refuse(_provisional_identity_exists(dest))
        rec = _provisional_identity(cell_src, cell, run_id=run.run_id, commit=run.commit)
        for p in _provisional_identity_inputs(cell_src):
            u.add_input(p)
        old = _place_build_stats(u, cell, dest, rec, 'provisional_identity')
        if old:
            u.note(f'--fresh: the earlier record moved aside to {old}')
        u.note(f'{cell}: ' + '; '.join(f'{n} sha256 {e["sha256"][:12]}, {e["ncoadd"]} nights'
                                       + (f' (left out {e["nights_left_out"]})' if e['nights_left_out'] else '') + f', {e["made"]}'
                                       for n, e in sorted(rec['files'].items())))
        u.add_output(dest, 'provisional_identity', cell=cell)


STAGES = {'stage-in': stage_in, 'build': build, 'pbmaps': pbmaps, 'vclean': vclean, 'fluxscale': fluxscale,
          'verify': verify, 'sources': sources, 'variants': variants, 'build-stats': build_stats_stage,
          'provisional-identity': provisional_identity_stage,
          'admit-prep': lambda cell, args, run, out, ran_now: _admit_stages().admit_prep(cell, args, run, out, ran_now),
          'admit': lambda cell, args, run, out, ran_now: _admit_stages().admit_stage(cell, args, run, out, ran_now),
          'striation': striation}


def _build_stats_held_18():
    """The 18 MHz carve-out choice build-stats judges the installed master with: the deep search's own value (search_detect.
    MASTER_HELD_18MHZ, read and checked as the search step reads it - admitted.step_held_18), so a cell the search accepts is never
    refused here and the two can never be set apart. An unknown value raises RuntimeError (the stage refuses the cell)."""
    from exopipe.phase3.lib.search import admitted as ADS
    return ADS.step_held_18(_cfg().search_detect.MASTER_HELD_18MHZ)


def _build_stats_violations(cell_src, held_18):
    """The membership violations of the installed master of ``cell_src`` as the deep search judges it (lib/search/admitted.
    verify_master: a night admitted into the master is not a violation, and under ``held_18`` 'keep' a Red / Full night held only
    for its excluded 18 MHz is kept until the master's next rebuild). build-stats records the population an admitted night - and
    the per-hour search - is judged by."""
    from exopipe.phase3.lib.search import admitted as ADS
    return list(ADS.verify_master(cell_src, held_18=held_18)[0])


def _admit_stages():
    from exopipe.phase3.lib.masters import admit_stages
    return admit_stages


def _admit():
    from exopipe.phase3.lib.masters import admit
    return admit


# =====================================================================================================================
# dry run: the plan, per cell and stage (writes nothing)
# =====================================================================================================================

def _plan_stage_in(cell, args, out, planned):
    from exopipe.phase3.lib.masters import deep_stagein as DS
    lst, sc = cell.split('_', 1)
    lines, gates = [], []
    cell_dir = os.path.join(out, cell)
    if os.path.exists(cell_dir) and not (args.fresh and getattr(args, 'supersede', None)):
        gates.append(f'{cell_dir} exists (G-M25: --fresh --supersede TAG)')
    try:
        ov = DS.working_root_table()
    except Refusal as e:
        return lines, [str(e)]
    C = DS.working_cell(cell, ov)
    lines.append(f'working cell {C}' + (' (ref_override.csv)' if cell in ov else ''))
    try:
        not_here(C, 'the working cell', 'stage-in')
    except Refusal as e:
        return lines, [str(e)]
    mode, val = parse_reference(args.reference)
    try:
        if mode == 'previous-master':
            ents = DS.resolve_reference(cell, C, read_data=False)
        elif mode == 'path':
            ents = DS.reference_from_path(val, read_data=False)
        else:
            ents = []
        for e in ents:
            lines.append(f"reference {e['var']}: {e.get('generation')}, branch {e['branch']}; source {e['source']}; factor {e['factor']}; "
                         f"CONSTDIG {e['constdig']} NCOADD {e['ncoadd']}" + (f"; {e['none_reason']}" if e['none_reason'] else ''))
    except Refusal as e:
        gates.append(f'reference: {e}')
    if mode != 'previous-master' and WAIVE_REFERENCE not in (getattr(args, 'waive', None) or []):
        gates.append(f'--reference {mode}:{val} needs --waive {WAIVE_REFERENCE} --ruling "..."')
    egc = DS.epoch_gate_source(cell, C) if _epoch_gate_carry() == 'carry' else None
    lines.append(f'epoch-gate record: {egc or "none to carry"}' if _epoch_gate_carry() == 'carry' else
                 'epoch-gate record: none carried (B-05 a: the build gates every night on its own master)')
    fsrc = os.path.join(C, 'flow')
    nf = sum(len(fs) for _, _, fs in os.walk(fsrc)) if os.path.isdir(fsrc) else 0
    lines.append(f'outputs: {cell_dir}/coadd_final/{{I_deep_Taper_R075,V_deep_Taper_R0}}_{sc}.fits, coadd_final_ref/ copies '
                 f'[reference_master]' + (', coadd_final/epoch_gate.csv [csv_table]' if egc else ''))
    lines.append(f'next: flow --tier deep (copies the {nf} stored flow files of {fsrc}, computes the stale ones), then '
                 f'masters build')
    return lines, gates


def _plan_build(cell, args, out, planned):
    from exopipe.phase3.lib.masters import deep_inplace as IP
    lst, sc = cell.split('_', 1)
    lines, gates = [], []
    mods, _ = inplace(out)
    co = mods['coadd']
    try:
        pins = pin_build_tables()
        lines.append(f'pinned tables ok: {", ".join(pins)}')
    except Refusal as e:
        gates.append(str(e))
    with IP.capture_stdout(None, echo=False) as tee:       # the finder's [failsafe] lines: counted, not echoed
        dates = co.discover_dates(lst, _freq(sc))
    nraw = sum(1 for l in tee.lines if '[failsafe]' in l)
    if nraw:
        lines.append(f'{nraw} night(s) without a dewarped Phase-2 image: the RAW image is used and the flow dewarps it '
                     f'(coadd failsafe; RAW_INPUT_FLOW_RULE {_cfg().masters_build.RAW_INPUT_FLOW_RULE!r}, B-03)')
    if _cfg().masters_build.RAW_INPUT_FLOW_RULE == 'same-state':
        from exopipe.phase3.lib.masters import input_resolver
        pv = input_resolver.preview(lst, sc, dates)
        lines.append('B-03 same-state: ' + ('; '.join(f'{k} refused on {len(v)} night(s) {v}' for k, v in sorted(pv.items()))
                                            if pv else 'every V / variant image in its night\'s survey-image state')
                     + ' (excluded nights included)')
    nights = [d for d, _, _ in dates]
    try:
        ex, _ = IP.exclusion_readers_agree(lst, sc, nights, co)
        adm = ex.admitted(lst, sc, nights)
        lines.append(f'{len(nights)} Phase-2 nights; {len(adm)} admitted (exclusion readers agree); excluded '
                     f'{sorted(set(nights) - set(adm))}')
        if not adm:
            gates.append('no admitted night (NO-INPUT)')
        if _cfg().masters_build.RAW_INPUT_FLOW_RULE == 'same-state':
            from exopipe.phase3.lib.masters import input_resolver
            left = input_resolver.nights_left(lst, sc, [x for x in dates if x[0] in set(adm)])
            lines.append('B-03 same-state, admitted nights with an image in their survey image\'s state (the master needs '
                         f'{co.MIN_DATES_FOR_COADD} for V, {co.MIN_DATES_FOR_VARIANT} for a variant, after the stage-2 '
                         'and epoch checks): ' + ', '.join(f'{k} {v}' for k, v in sorted(left.items())))
            low = [k for k, v in left.items() if v < (co.MIN_DATES_FOR_COADD if k == 'V' else co.MIN_DATES_FOR_VARIANT)]
            if low:
                gates.append(f'B-03 same-state leaves {low} below the minimum before any check: no master of it')
        from exopipe.phase3.lib.masters import input_resolver
        why = input_resolver.wrong_grid_refusal(lst, sc, [x for x in dates if x[0] in set(adm)], co.CUTOVER_DATE)
        if why:                                                        # B-03 (a): an admitted night off the cell's grid
            gates.append(why)
    except Refusal as e:
        gates.append(str(e))
    if 'stage-in' not in planned and not done_record(out, 'stage-in', cell):
        gates.append('no done stage-in record (run --stages stage-in first)')
    try:
        lines.append('flow step: ' + flow_gate(out, cell))
    except Refusal as e:
        gates.append(str(e))
    dirty = build_clean_start(os.path.join(out, cell), sc) if 'stage-in' not in planned else []
    if dirty:
        gates.append(f'cell not as stage-in left it ({"; ".join(dirty[:3])}): stage-in --fresh --supersede TAG first (G-M25)')
    try:
        own = _epoch_gate_source() == 'own-master'
        lines.append('epoch gate: ' + ('on this build\'s own master after the final co-add, up to '
                                       f'{_cfg().masters_build.EPOCH_GATE_MAX_PASSES} final pass(es) without in-master FAIL '
                                       'nights (B-05 a); membership verified with the record; passes kept under '
                                       f'{out}/_epoch_gate_passes/{cell}/<run id>/' if own else
                                       'the carried record of stage-in (production; the install evaluates the new master)'))
        if own and os.path.exists(os.path.join(out, cell, 'coadd_final', 'epoch_gate.csv')) and 'stage-in' not in planned:
            gates.append('coadd_final/epoch_gate.csv exists (carried): own-master builds without one - stage-in --fresh '
                         '--supersede TAG with masters_stagein.EPOCH_GATE_CARRY none first (B-05 a)')
        if own:
            f, what = bake_factor(lst, sc)
            lines.append(f'epoch gate frame: x{f:.5f} ({what})' if f else f'epoch gate frame: unbaked - {what}')
    except Refusal as e:
        gates.append(str(e))
    lines.append(f'in place: coadd.run_provisional_lst_freq({lst!r}, {_freq(sc)!r}) then run_final_lst_freq; env '
                 f'{IP.call_env_values(["masters", "masters_build"])}')
    lines.append(f'outputs: {out}/{cell}/coadd_final/ 5 variants [master], loo/ [loo_master], weights.csv + '
                 f'residuals_provisional.csv [weights_table], stage2_verdict.csv [membership_record], subtracted/ per '
                 f'admitted night x I,V x epoch,sub,clean [coadd_epoch]')
    return lines, gates


def _plan_cell(lst, band, variant):
    """The (lst, band, variant) stand-in striation.product_names reads (no pixels loaded in a dry run)."""
    import types
    return types.SimpleNamespace(lst=lst, band=band, variant=variant)


def _plan_simple(stage):
    def f(cell, args, out, planned):
        lst, sc = cell.split('_', 1)
        lines, gates = [], []
        need = REQUIRES.get(stage)
        if need and need not in planned and not done_record(out, need, cell):
            gates.append(f'no done {need} record (run --stages {need} first)')
        if stage in BUILD_DERIVED and 'build' not in planned:
            stale = exclusion_stale(out, cell)
            if stale:
                gates.append(f'the build admitted night(s) {stale} excluded now (rebuild from stage-in; G-M01)')
        s = _cfg()
        if stage == 'pbmaps':
            lines.append(f'in place: pbcorr_masters.do_cell({out!r}, {cell!r}); PB library {s.masters_pbmaps.PB_LIBRARY}; '
                         f'outputs PB_deep_{sc}, PB_deep_R075_{sc} [pb_map] + a sibling per variant [pbcorr_sibling]')
        elif stage == 'vclean':
            try:
                from exopipe.phase3.core import fitsio
                lines.append(f'scratch root {fitsio.scratch_root(args.work)}')
            except Refusal as e:
                gates.append(str(e))
            lines.append(f'in place: vclean_masters.build_vclean_cell(skip_existing=False), timeout {s.masters_vclean.TIMEOUT_S} s; '
                         f'outputs V_deep_Taper_R0_clean_{sc} [vclean_master] + its sibling [pbcorr_sibling]')
        elif stage == 'fluxscale':
            row = scale_row(lst, sc)
            from exopipe.phase3.lib.masters import flux_correction as FC
            corr = FC.load_table(s.masters_fluxscale.FLUXCORR_TABLE)
            lines.append(f"scale row {row['status']} scale {row['scale']}; FLUXCORR[{sc}] "
                         f"{corr.get(sc, {}).get('corr')}; outputs {out}/{cell}/{s.masters_fluxscale.OUTGEN} "
                         f"[master_generation: T1-T8], a row in {out}/shflux_table.csv")
            if row['status'] != 'OK' or sc not in corr:
                gates.append('no scale/correction row (G-M23)')
        elif stage == 'verify':
            lines.append(f'content tests master_generation.T1-T8 on {out}/{cell}/{s.masters_fluxscale.OUTGEN}')
        elif stage == 'sources':
            installed = args.deep_installed_root or s.paths.COADD_SB_ROOT
            m = os.path.join(installed, cell, 'coadd_final', f'I_deep_Taper_R075_{sc}.fits')
            dest = args.out or s.masters_sources.DEEP_COLLECT
            lines.append(f'installed master {m} ({"present" if os.path.exists(m) else "MISSING"}); output '
                         f'{dest}/parent_catalogs/master_R075_{cell}.gaul.csv [master_catalog]')
            if not os.path.exists(m):
                gates.append('installed master missing')
            else:
                inplace(out)
                viol = installed_cell_violations(installed, cell)
                if viol:
                    gates.append(f'installed cell fails membership.verify / verify_products ({len(viol)}): {viol[0][:200]}')
                else:
                    lines.append('installed cell: membership.verify + verify_products PASS (install_cell.sh:70-71)')
            if not [r for r in _install_records(args.deep_install_records or out, cell) if r.get('status') == 'done']:
                if WAIVE_INSTALL_RECORD in (getattr(args, 'waive', None) or []):
                    lines.append(f'no done install record: accepted by --waive {WAIVE_INSTALL_RECORD} (ruling recorded)')
                else:
                    gates.append(f'no done install record (window: --waive {WAIVE_INSTALL_RECORD} --ruling "...")')
            from exopipe.phase3.lib.masters import deep_inplace as IP
            r = IP.is_production_path(os.path.join(dest, 'parent_catalogs'))
            if r and not s.paths.PRODUCTION_WRITES:
                gates.append(f'{dest} is under the production root {r} (pass --out)')
        elif stage == 'variants':
            vks, unknown = variant_names(args)
            if unknown:
                gates.append(f'--deep-variants {unknown}: not a variant this stage rebuilds (one of {VARIANT_NAMES})')
            lines.append(f'in place: coadd.rebuild_variants_from_record(variants={vks})')
        elif stage == 'striation':
            from exopipe.phase3.core import manifest as MF
            from exopipe.phase3.lib.masters import deep_inplace as IP, striation as SR
            ms = s.masters_striation
            try:
                variants = striation_selection().get((lst, sc))
            except Refusal as e:
                gates.append(str(e)); variants = None
            if variants is None and not gates:
                lines.append(f'no input: {cell} is not in the striation selection (its uncorrected master is the product)')
            for v in variants or ():
                installed, archive_run, dest, cache = striation_paths(args, out, cell)
                lines.append(f'{v}: pass 2 (window {ms.WIN} beams) on {SR.master_path(installed, lst, sc, v)}, sky from pass 1 '
                             f'(window {ms.PASS1_WIN}) of LSTs +-1..3 (reads +-4); pass-1 cache {cache}; products -> {dest}/ '
                             f'[striation_apparent, striation_pbcorr, striation_model]')
                r = IP.is_production_path(dest)
                if r and not s.paths.PRODUCTION_WRITES:
                    gates.append(f'{dest} is under the production root {r} (--out elsewhere)')
                for k in range(-4, 5):
                    n = SR.nb(lst, k)
                    for p in (SR.master_path(installed, n, sc, v), SR.pb_path(installed, n, sc, v)):
                        if not os.path.isfile(p):
                            gates.append(f'{v}: input {p} missing')
                pdir = MF.parent_union(ms.PARENTS, s)
                if not os.path.isfile(SR.parents_csv(pdir, lst, sc)):
                    gates.append(f'{v}: parents catalog {SR.parents_csv(pdir, lst, sc)} missing')
                else:
                    try:
                        MF.gate_union(pdir, [os.path.basename(SR.parents_csv(pdir, lst, sc))], cfg=s)
                    except MF.ManifestRefusal as e:
                        gates.append(f'{v}: parent union digest gate: {e}')
                try:
                    names = SR.product_names(_plan_cell(lst, sc, v), archive_run, ms.TAG)
                    ex = [n for n in names.values() if os.path.exists(os.path.join(dest, n))]
                    if ex:
                        gates.append(f'{v}: product(s) exist in {dest}: {ex} (no silent overwrite)')
                except SR.StriationRefusal as e:
                    gates.append(f'{v}: {e}')
        elif stage == 'provisional-identity':
            from exopipe.phase3.lib.masters import deep_inplace as IP, provisional as PV
            cs = os.path.join(args.deep_installed_root or s.paths.COADD_SB_ROOT, cell)
            dest = PV.path_of(cs)
            lines.append(f'evidence {s.masters_admit.PROVISIONAL_EVIDENCE}; output {dest} [provisional_identity]')
            r = IP.is_production_path(os.path.dirname(dest))
            if r and not s.paths.PRODUCTION_WRITES and not s.run_writes_allowed(os.path.dirname(dest)):
                gates.append(f'{cs} is under the production root {r} (run on a copy of the cell: --deep-installed-root)')
            if os.path.exists(dest) and not args.fresh:
                gates.append(_provisional_identity_exists(dest))
            if not PV.files_of(cs):
                gates.append(f'no provisional master in {os.path.dirname(dest)} (no input)')
            else:
                rec = _provisional_identity(cs, cell)          # reads the files; its refusal is the unit's
                lines += [f'{n}: {e["ncoadd"]} nights, left out {e["nights_left_out"]}; {e["made"]}'
                          for n, e in sorted(rec['files'].items())]
        elif stage == 'build-stats':
            from exopipe.phase3.lib.masters import build_stats as BS, deep_inplace as IP
            src = args.deep_installed_root or s.paths.COADD_SB_ROOT
            cs = os.path.join(src, cell)
            dest = os.path.join(cs, 'coadd_final', BS.FILE)
            recs = _build_stats_sources(cs)
            lines.append(f'build records {", ".join(recs)}; output {dest} [build_stats]')
            r = IP.is_production_path(os.path.join(cs, 'coadd_final'))
            if r and not s.paths.PRODUCTION_WRITES and not s.run_writes_allowed(os.path.join(cs, 'coadd_final')):
                gates.append(f'{cs} is under the production root {r} (run on a copy of the cell: --deep-installed-root)')
            if os.path.exists(dest):
                basis = (BS.read(cs) or {}).get('basis')
                if basis == 'build' or not args.fresh:
                    gates.append(f'{dest} exists (basis {basis!r}: ' + ('the build\'s own)' if basis == 'build' else '--fresh recomputes it)'))
            missing = [p for p in recs if not os.path.exists(p)]
            if missing:
                gates.append(f'build record(s) missing (no input): {missing}')
            else:
                _n, stale = build_stats_population(cs, cell)
                if stale:
                    lines.append(f'night(s) {stale} of the build population are excluded now: kept in the statistics as '
                                 f'built (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT)')
                inplace(out)
                try:
                    viol = _build_stats_violations(cs, _build_stats_held_18())   # as the stage reads it
                except RuntimeError as e:                     # only the value check maps to a plan refusal
                    if 'MASTER_HELD_18MHZ' not in str(e):
                        raise
                    viol = [str(e)]
                if viol:
                    gates.append(f'the cell fails membership.verify ({len(viol)}): {viol[0][:200]}')
        return lines, gates
    return f


PLANS = {'stage-in': _plan_stage_in, 'build': _plan_build,
         'admit-prep': lambda cell, args, out, planned: _admit_stages().plan_admit_prep(cell, args, out, planned),
         'admit': lambda cell, args, out, planned: _admit_stages().plan_admit(cell, args, out, planned)}


def dry_run(cells, stages, args, out):
    refused = 0
    for cell in cells:
        planned = set()
        for st in stages:
            fn = PLANS.get(st) or _plan_simple(st)
            try:
                lines, gates = fn(cell, args, out, planned)
            except (Refusal, NoInput) as e:
                lines, gates = [], [str(e)]
            print(f'== {st}_{cell}')
            for l in lines:
                print(f'   {l}')
            for g in gates:
                print(f'   GATE would refuse: {g}')
            if gates:
                refused += 1
            planned.add(st)
    print(f'plan: {len(cells)} cell(s) x stages {",".join(stages)}; {refused} unit(s) would be refused; nothing written')
    return record.EXIT_REFUSED if refused else record.EXIT_DONE


# =====================================================================================================================
# entry
# =====================================================================================================================

def _resume_ok(run, name, st, cell, out, args=None):
    """--resume: (skip?, why). The record must pass record.resume_check; the build's with the admitted night set computed
    NOW (data_decisions.csv is not a build input: its effect on the cell is the admitted set), build-stats' with its
    population's admitted nights computed now, admit-prep's with the nights the cell admits now (a new night, an exclusion
    or another --epochs re-runs it), and every stage derived from the build only while no night that build admitted is
    excluded now. build-stats and admit-prep compare the input SET their stage would record now (_build_stats_inputs,
    admit_stages.prep_inputs): another cell tree, a re-imaged night or another population record re-runs them."""
    admitted = None
    inputs = None
    if st in ADMIT_STAGES:
        AS = _admit_stages()
        held = (record.load_record(out, 'masters', name) or {}).get('admitted') or []   # the unit's own nights (seventh review:
        try:                                                # its rows made them 'admitted already' - its identity keeps them)
            co_ = inplace(out)[0]['coadd']                # inside the try: a refusal of the setup is this unit's (fifth review)
            why_pop = AS.population_problem(AS.cell_tree(args, cell), cell, co_)
            if why_pop:                                   # the stage's own gate, applied now (fourth review: an exclusion
                return False, f'the population record is not usable now: {why_pop[:240]}'    # changes no input file)
            if st == 'admit':
                take, inputs, _prep, _frec = AS.admit_inputs(cell, args, co_, out, held=held)
            else:
                take, _why, inputs = AS.prep_inputs(cell, args, co_, held=held)
        except Refusal as e:
            return False, f'nights to admit not computable now ({e})'
        admitted = [d for d, _sd, _img in take]
    if st == 'build-stats':
        src = (getattr(args, 'deep_installed_root', None) if args is not None else None) or _cfg().paths.COADD_SB_ROOT
        nights, stale = build_stats_population(os.path.join(src, cell), cell)
        admitted = [d for d in nights if d not in stale]
        try:
            inputs = _build_stats_inputs(os.path.join(src, cell), cell, inplace(out)[0]['coadd'])   # THIS cell tree's
        except (Refusal, NoInput) as e:
            return False, f'inputs not computable now ({e})'
    if st == 'provisional-identity':
        src = (getattr(args, 'deep_installed_root', None) if args is not None else None) or _cfg().paths.COADD_SB_ROOT
        inputs = _provisional_identity_inputs(os.path.join(src, cell))                                # THIS cell tree's
    if st == 'build':
        if not done_record(out, 'build', cell):
            return False, 'no done record'
        from exopipe.phase3.lib.masters import deep_inplace as IP
        try:
            with IP.capture_stdout(None, echo=False):       # the finder's [failsafe] lines belong to the build's log
                admitted = build_nights(cell, out)[4]
        except (Refusal, NoInput) as e:
            return False, f'admitted set not computable now ({e})'
    ok, why = run.resume_check(name, inputs=inputs, admitted=admitted)
    if ok and st in BUILD_DERIVED:
        stale = exclusion_stale(out, cell)
        if stale:
            return False, f'the build admitted night(s) {stale} excluded now'
    return ok, why


def run(args, run):
    from exopipe.phase3.lib.masters import deep_inplace as IP
    IP.refuse_forbidden_overrides()
    import contextlib
    from exopipe.phase3.lib.masters import input_resolver as IR
    out = args.out or default_out(args)
    stages = args.stages_resolved
    with IR.read_only():                        # only a build records a refused input (seventh review)
        cells = select_cells(args, out)
    parse_reference(args.reference)             # a malformed --reference stops before any unit
    if args.dry_run:
        with IR.read_only():                    # a dry run writes nothing
            return dry_run(cells, stages, args, out)
    if not _cfg().paths.PRODUCTION_WRITES:
        IP.refuse_production_write(out, 'masters --tier deep')
    ran_now = {}
    for cell in cells:
        for st in stages:
            name = f'{st}_{cell}'
            if args.resume and not args.fresh:
                with IR.read_only():            # a check, not a build
                    ok, why = _resume_ok(run, name, st, cell, out, args)
                if ok:
                    u = run.unit(name, tier='deep', stage=st, cell=cell)
                    u.status, u.reason = 'skipped-valid', why
                    ran_now[(st, cell)] = 'done'
                    print(f'{name}: skipped ({why})', file=sys.stderr)
                    continue
            n0 = len(run.units)
            try:
                with (IR.read_only() if st in ADMIT_STAGES else contextlib.nullcontext()):   # an admission is not a build
                    STAGES[st](cell, args, run, out, ran_now)
            except Exception as e:             # the unit's record says error (UnitRecord.__exit__); the next cell goes on
                if len(run.units) == n0:       # raised before its unit existed: record the outcome as that unit's
                    u = run.unit(name, tier='deep', stage=st, cell=cell)
                    u.status = ('refused' if isinstance(e, Refusal) else 'no-input' if isinstance(e, NoInput) else 'error')
                    u.reason = str(e) if isinstance(e, (Refusal, NoInput)) else f'{type(e).__name__}: {e}'
                    u.write()
                if not isinstance(e, (Refusal, NoInput)):
                    traceback.print_exc()
            u = run.units[-1]
            ran_now[(st, cell)] = u.status
            print(f'{name}: {u.status}' + (f' - {u.reason}' if u.reason else ''), file=sys.stderr)
            if u.status != 'done':
                rest = stages[stages.index(st) + 1:]
                if rest:
                    print(f'{cell}: stages {",".join(rest)} not attempted ({st} {u.status})', file=sys.stderr)
                break
    return None
