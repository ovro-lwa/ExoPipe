"""`archive push --class coadd`: a finished set of deep co-adds that was made outside the archive -> its own archive run.

Source: mosaic.INPUT_COADD_RUN, a tree <LST>/<scope>/<archive name> of links to the files of the set (lib/hybrid/rescale.names); target:
mosaic.INPUT_COADD_ARCHIVED, a run Coadd/Run_<date>_<time> of its own, the place the mosaics' PROVENANCE names. The run of the installed
co-adds (paths.ARCHIVE_RUN) is never a target, and no file of the target is ever replaced: a run is written once.

Units: push_coadd_<LST>_<scope> for each of the 24 LST hours x mosaic.SCOPES (--lsts narrows), then push_coadd_run (what belongs to the
whole set: tables/ and dewarp_fields/), then the README unit (lib/archive/readme.py; a new run opens with archive_push.README_FIRST).
A cell's files, all or none, of one folder (a cleaned Stokes V pair made again may lie in its own): the 12 images of IMAGES, the 5 beam maps
of MAPS, weights.csv and provenance_nights.csv; and for each pair of hybrid.STRIATION_SELECTION the striation-corrected co-add, plain and
beam-corrected, and its striation model, from hybrid.STRIATION_RESTORED (the mosaics read them, and their PROVENANCE names them beside the
co-add they correct).

Per file: publish, or keep when the file in the run is the one recorded. Each checksum is compared with the one the set's own lists hold
(archive_push.COADD_CHECKSUMS, sha256sum format), never with one made by this push: a dry run after the push (every installed file read
again) is therefore the test that the run is complete - every unit 'keep', nothing written.

Gates (a unit refuses whole, nothing of it is copied): the target a new run under Coadd/, not the installed one; exactly the files above,
each in a checksum list and with its checksum; an image under its PRODNAME, a name that build_name gives back, of this LST and scope, the
audit clean (push.audit_mosaic); a striation-corrected image and its model with every card key of the co-add and its THERMNOI; a beam map
of the Stokes, weighting and kind its name says, of this LST and scope; one version of the hour number, the flux scale and (Stokes V) the
leakage correction in the whole run (archive_push.COADD_VERSIONS); no night of weights.csv now excluded in data_decisions.csv; nothing
else in the target folder; G19 free space, for the whole push before its first copy; G2 production writes ('archive:coadd' is in no
allowance: a production apply refuses until a ruling adds it). Copies are verified (.part, checksum) before the first rename; content
audit after it: class coadd_archive_copy on every file written.
"""
import csv
import hashlib
import os
import re

from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.archive import common as K
from exopipe.phase3.lib.archive.mosaic_v5 import archived, header, header_problems, run_push

QUARANTINE_MANIFEST = 'MANIFEST_COADD_QUARANTINE.csv'          # of replaced READMEs: no other file of a run is ever replaced
IMAGES = tuple(f'I_{t}_{w}{p}' for t in ('Taper', 'NoTaper') for w in ('R0', 'R075') for p in ('', '_pbcorr')) + tuple(
    f'V_Taper_R0{c}{p}' for c in ('', '_vclean') for p in ('', '_pbcorr'))
MAPS = {'PB_deep': ('I', 0.0, False), 'PB_deep_R075': ('I', -0.75, False), 'PB_deep_V': ('V', 0.0, False),      # Stokes, Robust, and
        'PB_peak': ('I', 0.0, True), 'PB_peak_R075': ('I', -0.75, True)}                    # whether it holds the smearing loss of a peak
TABLES = {'weights.csv': ('date', 'weight', 'sci_dir', 'in_master'), 'provenance_nights.csv': ('date', 'P2RUN', 'FLUXREF')}
_WEIGHT = {0.0: 'R0', -0.75: 'R075'}
_MODEL = '_striationmodel.fits'


def _p():
    return K.sec('archive_push')


def installed_run():
    P = K.cfg().paths
    return os.path.join(P.PHASE3_ARCHIVE_ROOT, 'Coadd', P.ARCHIVE_RUN)


def target():
    """mosaic.INPUT_COADD_ARCHIVED after the target gate."""
    t = K.cfg().mosaic.INPUT_COADD_ARCHIVED
    if not t:
        raise Refusal('push --class coadd: mosaic.INPUT_COADD_ARCHIVED names no run: the co-adds of mosaic.INPUT_COADD_RUN are the '
                      'archive\'s own, nothing to push - REFUSED')
    t = os.path.normpath(t)
    if os.path.realpath(t) == os.path.realpath(installed_run()):
        raise Refusal(f'push --class coadd: {t} is the run of the installed co-adds (paths.ARCHIVE_RUN) - REFUSED')
    if os.path.dirname(t) != os.path.join(K.cfg().paths.PHASE3_ARCHIVE_ROOT, 'Coadd') or not re.match(r'Run_\d{8}_\d{6}$', os.path.basename(t)):
        raise Refusal(f'push --class coadd: {t} is not a run Coadd/Run_<YYYYMMDD>_<HHMMSS> of the archive - REFUSED')
    return t


def run_dir(ctx):
    return archived(ctx, target())


def quarantine_dir(ctx, rnd):
    return os.path.join(ctx.archive_root, f'{_p().COADD_QUARANTINE_PREFIX}{rnd}')


def set_root():
    """The folder of the set: the one whose tables/ holds the first checksum list."""
    return os.path.dirname(os.path.dirname(os.path.realpath(_p().COADD_CHECKSUMS[0])))


def recorded():
    """{real path: sha256} of the set's own checksum lists; a relative path is relative to the set's folder. Folders are resolved, not every
    file: 9,220 os.path.realpath calls on Lustre took over 8 minutes on a busy node (2026-12-31)."""
    out, root, folders = {}, set_root(), {}

    def real(p):
        d, name = os.path.split(p)
        if d not in folders:
            there = os.path.isdir(d)
            folders[d] = (os.path.realpath(d), {e.name for e in os.scandir(d) if e.is_symlink()} if there else None)
        at, links = folders[d]
        return os.path.realpath(p) if links is None or name in links else os.path.join(at, name)

    for lst in _p().COADD_CHECKSUMS:
        with open(lst) as f:
            for ln in f:
                m = re.match(r'([0-9a-f]{64}) [ *](.+)$', ln.rstrip('\n'))
                if not m:
                    raise Refusal(f'{lst}: not a line of sha256sum: {ln[:100]!r} - REFUSED')
                p = real(os.path.join(root, m.group(2)))
                if out.setdefault(p, m.group(1)) != m.group(1):
                    raise Refusal(f'{lst}: two checksums of {p} - REFUSED')
    return out


def sums(path):
    """{'sha256', 'md5'} of a file, read once."""
    h = {a: hashlib.new(a) for a in ('sha256', 'md5')}
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(int(K.sec().CHECKSUM_BLOCK_BYTES)), b''):
            for x in h.values():
                x.update(b)
    return {a: x.hexdigest() for a, x in h.items()}


def image_kind(name, lst, scope):
    """The key of IMAGES of an archive name of this cell, None for any other name."""
    from exopipe.phase3.core.products import build_name, parse_name
    try:
        q = parse_name(name)
        if q.get('grammar') != 'phase3' or build_name(**q) != name:
            return None
    except ValueError:
        return None
    proc = set(q['proc'])
    if (q['lst'], q['scope'], q['cadence']) != (lst, scope, 'deep') or not {'shflux', 'coadd'} <= proc or proc - {
            'shflux', 'coadd', 'dewarped', 'aligned', 'mdewarp', 'vclean', 'pbcorr'}:
        return None
    k = (f'{q["stokes"]}_{q["taper"]}_{_WEIGHT.get(q["robust"])}' + ('_vclean' if 'vclean' in proc else '')
         + ('_pbcorr' if 'pbcorr' in proc else ''))
    return k if k in IMAGES else None


def cell_files(lst, scope, selection):
    """{kind: (source, name)} of a cell; Refusal unless exactly the files of the module docstring are there."""
    C = K.cfg()
    d = os.path.join(C.mosaic.INPUT_COADD_RUN, lst, scope)
    if not os.path.isdir(d):
        raise NoInput(f'{d}: no such cell')
    out, other = {}, []
    maps = {f'{m}_{scope}.fits': m for m in MAPS}
    for n in sorted(os.listdir(d)):
        k = maps.get(n) or image_kind(n, lst, scope)
        if k is None or k in out:
            other.append(n)
        else:
            out[k] = (os.path.join(d, n), n)
    where = {k: os.path.dirname(os.path.realpath(p)) for k, (p, _n) in out.items()}
    folders = {d_ for k, d_ in where.items() if 'vclean' not in k}          # a cleaned Stokes V pair made again lies in a folder of its own
    twice = len({d_ for k, d_ in where.items() if 'vclean' in k}) > 1
    miss = sorted((set(IMAGES) | set(MAPS)) - set(out))
    if other or miss or len(folders) != 1 or twice:
        raise Refusal(f'{lst} {scope}: {len(miss)} file(s) missing {miss[:4]}, {len(other)} not of the set or twice {other[:3]}, in '
                      f'{len(folders)} folder(s){", the cleaned Stokes V pair in two" if twice else ""} - REFUSED')
    for n in TABLES:
        out[n] = (os.path.join(folders.copy().pop(), n), n)
    var = selection.get((lst, scope)) or ()
    if var:
        d = os.path.join(C.hybrid.STRIATION_RESTORED, f'{lst}_{scope}')
        have, want = set(os.listdir(d)) if os.path.isdir(d) else set(), {}
        for v in var:
            for p in ('', '_pbcorr'):
                n = _corrected_name(out[f'I_{v}{p}'][1])
                want[f'I_{v}{p}_striations_removed'] = n
            want[f'I_{v}_striation_model'] = _corrected_name(out[f'I_{v}'][1])[:-len('.fits')] + _MODEL
        if have != set(want.values()):
            raise Refusal(f'{lst} {scope}: {d} holds {len(have)} file(s), not the {len(want)} of {", ".join(var)} (hybrid.STRIATION_SELECTION): '
                          f'{sorted(have ^ set(want.values()))[:3]} - REFUSED')
        out.update({k: (os.path.join(d, n), n) for k, n in want.items()})
    gone = [p for p, _n in out.values() if not os.path.isfile(p)]
    if gone:
        raise Refusal(f'{lst} {scope}: {len(gone)} source(s) do not exist: {gone[:3]} - REFUSED')
    return out


def _corrected_name(name):
    from exopipe.phase3.core.products import build_name, parse_name
    q = parse_name(name)
    return build_name(**dict(q, proc=list(q['proc']) + [K.cfg().masters_striation.TAG]))


def file_problems(path, kind, lst, scope, name=None):
    """Why a file may not enter the run as this kind (empty = conformant)."""
    from exopipe.phase3.core.products import parse_name
    name = name or os.path.basename(path)
    if kind in TABLES:
        with open(path, newline='') as f:
            rd = csv.DictReader(f)
            n, miss = sum(1 for _ in rd), [c for c in TABLES[kind] if c not in (rd.fieldnames or ())]
        return [f'{kind}: {n} rows, without column(s) {miss}'] if miss or not n else []
    h, bad = header(path), []
    for card, want in _p().COADD_VERSIONS.items():
        if (card != 'LEAKVER' or kind.startswith('V_')) and (str(h.get(card) or '').split() or [''])[0] != want:
            bad.append(f'{card} {h.get(card)!r}, not {want}')
    model, pn = name.endswith(_MODEL), h.get('PRODNAME') or ''
    if model and pn != name:
        return bad + [f'PRODNAME {pn!r} is not the file name']
    try:
        q = parse_name(pn.replace(_MODEL, '.fits') if model else pn)
        if (q.get('lst'), q.get('scope')) != (lst, scope):
            bad.append(f'PRODNAME of {q.get("lst")} {q.get("scope")}')
    except ValueError:
        return bad + [f'PRODNAME {h.get("PRODNAME")!r} is no product name']
    if kind in MAPS:
        st, rob, peak = MAPS[kind]
        got = (h.get('PBSTOKES'), h.get('PBROBUST'), h.get('PBSMEAR'))
        if 'pbmap' not in q['proc'] or got[0] != st or got[1] is None or float(got[1]) != rob or got[2] is not peak or not h.get('PBRESID'):
            bad.append(f'{kind}: PBSTOKES, PBROBUST, PBSMEAR {got}, not {(st, rob, peak)}, or no empirical beam (PBRESID)')
        return bad
    return bad if model else bad + header_problems(path, name)


def missing_of_coadd(files):
    """[text] for each striation-corrected image or model that lacks a card key of the co-add it corrects."""
    from exopipe.phase3.lib.hybrid.tests_tilefill import missing_card_keys
    out = []
    for k, (p, _n) in files.items():
        for end in ('_striations_removed', '_striation_model'):
            if k.endswith(end):
                h, of = header(p), header(files[k[:-len(end)]][0])
                miss = missing_card_keys(h, of, ())
                out += [f'{k}: without {miss[:6]} of its co-add'] if miss else []
                out += [f'{k}: THERMNOI {h.get("THERMNOI")}, its co-add {of.get("THERMNOI")}'] if h.get('THERMNOI') != of.get('THERMNOI') else []
    return out


def _rows(ctx, unit, items, rec, checksum):
    """The plan rows of items [(kind, source, target)]. checksum False (a dry run): a source is not read, an installed file is."""
    rows = []
    for kind, src, dst in items:
        want = rec.get(os.path.realpath(src))
        if want is None:
            raise Refusal(f'{unit} {kind}: {src} is in no checksum list of the set (archive_push.COADD_CHECKSUMS) - REFUSED')
        keep = os.path.lexists(dst)
        s = sums(dst if keep else src) if keep or checksum else {'sha256': want, 'md5': ''}
        if s['sha256'] != want:
            raise Refusal(f'{unit} {kind}: {dst if keep else src} is not the file recorded when the set was made (sha256 {s["sha256"][:12]}, '
                          f'recorded {want[:12]}); a co-add run is written once - REFUSED')
        rows.append(dict(unit=unit, kind=kind, src=src, dst=dst, bytes=os.path.getsize(src), md5=s[ctx.algo] if checksum or keep else '',
                         action='keep' if keep else 'publish', replaces='', written_at=''))
    return rows


def _only(folder, names, what):
    other = sorted(set(os.listdir(folder)) - set(names)) if os.path.isdir(folder) else []
    if other:
        raise Refusal(f'{what}: {folder} holds {len(other)} file(s) that are not of the set: {other[:4]} - REFUSED')


def cell_plan(ctx, lst, scope, rec, selection, checksum=True):
    """(rows, reads) of one cell; Refusal on any gate (module docstring)."""
    from exopipe.phase3.core import exclusions
    files = cell_files(lst, scope, selection)
    bad = [f'{k}: {"; ".join(p[:3])}' for k, (src, n) in files.items() for p in [file_problems(src, k, lst, scope, n)] if p]
    bad += missing_of_coadd(files)
    if bad:
        raise Refusal(f'{lst} {scope}: {"; ".join(bad[:4])}' + (f' (+{len(bad) - 4} more)' if len(bad) > 4 else '') + ' - REFUSED')
    ex = exclusions.for_tier('deep', fresh=True)
    with open(files['weights.csv'][0], newline='') as f:
        nights = sorted({r['date'] for r in csv.DictReader(f) if str(r['in_master']).strip() == '1'})
    out = ex.excluded_constituents(lst, scope, nights)
    if out:
        raise Refusal(f'{lst} {scope}: night(s) {", ".join(out)} of the co-add are excluded in data_decisions.csv - REFUSED')
    dd = os.path.join(run_dir(ctx), lst, scope)
    _only(dd, [n for _s, n in files.values()], f'{lst} {scope}')
    rows = _rows(ctx, f'{lst}_{scope}', [(k, s, os.path.join(dd, n)) for k, (s, n) in files.items()], rec, checksum)
    return rows, [files['weights.csv'][0]] + ([ex.path] if getattr(ex, 'path', None) else [])


def run_files(rec):
    """{path relative to the run: source} of the files of the whole set: those of its folders archive_push.COADD_RUN_FOLDERS in the lists."""
    root = set_root()
    rel = {os.path.relpath(p, root): p for p in rec}
    return {r: p for r, p in sorted(rel.items()) if r.split(os.sep)[0] in _p().COADD_RUN_FOLDERS}


def run_plan(ctx, rec, checksum=True):
    files, rd = run_files(rec), run_dir(ctx)
    miss = [d for d in _p().COADD_RUN_FOLDERS if not any(r.startswith(d + os.sep) for r in files)]
    if miss:
        raise Refusal(f'run: no file of {miss} in the checksum lists - REFUSED')
    for d in sorted({os.path.dirname(r) for r in files}):
        _only(os.path.join(rd, d), [r[len(d) + 1:].split(os.sep)[0] for r in files if r.startswith(d + os.sep)], 'run')
    return _rows(ctx, 'run', [('run file', s, os.path.join(rd, r)) for r, s in files.items()], rec, checksum), list(_p().COADD_CHECKSUMS)


def run_coadd(ctx, args, run, unit_fn):
    import time
    from exopipe.phase3.lib.archive.hybrid import push_lsts
    from exopipe.phase3.lib.archive.readme import writes
    from exopipe.phase3.lib.mosaic import v3
    C = K.cfg()
    rd, src = run_dir(ctx), C.mosaic.INPUT_COADD_RUN
    args.staging_root = args.staging_root or src
    if os.path.realpath(args.staging_root) != os.path.realpath(src):
        raise Refusal(f'push --class coadd: --staging-root {args.staging_root} is not mosaic.INPUT_COADD_RUN {src} - REFUSED')
    rec, sel = recorded(), v3.striation_selection()
    cells = [(lst, sc) for lst in push_lsts(args) for sc in C.mosaic.SCOPES]
    if writes(ctx, args):                                         # G19 for the whole push before its first copy
        todo = [(p, os.path.join(rd, os.path.relpath(p, set_root()))) for p in run_files(rec).values()]
        for lst, sc in cells:
            todo += [(p, os.path.join(rd, lst, sc, n)) for p, n in cell_files(lst, sc, sel).values()]
        gb = sum(os.path.getsize(p) for p, dst in todo if not os.path.lexists(dst)) / 1e9
        ok, free = K.free_space_ok(ctx.archive_root, K.sec().FREE_SPACE_FLOOR_GB + gb)
        if not ok:
            raise Refusal(f'G19: {free} GB free, {gb:.0f} GB to copy, archive.FREE_SPACE_FLOOR_GB to stay free - REFUSED')

    def items():
        return [(f'{lst}_{sc}', dict(lst=lst, scope=sc), lambda checksum, lst=lst, sc=sc: cell_plan(ctx, lst, sc, rec, sel, checksum))
                for lst, sc in cells] + [('run', dict(scope='run'), lambda checksum: run_plan(ctx, rec, checksum))]
    rnd = args.round or time.strftime('%Y%m%d', time.gmtime())
    run_push(ctx, args, run, unit_fn, 'coadd', 'the deep co-adds', items, rd, quarantine_dir(ctx, rnd), QUARANTINE_MANIFEST)
