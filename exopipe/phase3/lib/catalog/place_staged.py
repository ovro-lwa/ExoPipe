"""The 10-minute switch's placing (docs/specs/tenmin_switch.md step 5; the refactor chat's conditions of 2026-12-23): the
finished staged all-nights build of one re-searched LST is copied to production's own places instead of being built again there
by the same code from the same inputs. `exopipe3 catalog --tier sublst --stages place --lsts <LST> --place-staged DIR
[--place-control CONTROL=STAGED]`, the stage alone; --dry-run makes the checks and writes nothing.

DIR is a build of the all-nights form (tier_sublst.ALLNIGHTS_KEY, stages preflight..veto) outside production, on this node. The
stage writes CAT_ROOT/catalog_<SFX>, collect_<SFX> and state_<SFX>, each only from absent (step 4 of the switch moved the earlier
generation into its quarantine Run), and its journal CAT_ROOT/_placing/<SFX>, which is its --out.

BEFORE ANY WRITE it refuses unless all of these hold:
  - DIR holds the nine unit records of that form and no other, each done, with no failed test, all of one --out;
  - CODE (code_problem): the nine stages were made by the code this process runs; or, for a build of an earlier commit, by the
    same code, stage by stage, as another staged build STAGED whose LST the present code built again whole (CONTROL) with a
    result that passes the content test 'staged_rebuild' against it here, now;
  - SETTINGS (settings_problems): no stage of DIR (or of the control pair) ran with a changed setting but the numbers of
    workers and shards (SPEED_SETTINGS), a waiver or injected sources: a record's code does not show any of them;
  - AS ITS STAGES LEFT IT (changed_since): each stage began after the one before it ended, and every file is the one that the
    last stage that wrote it recorded;
  - INPUTS (input_problems): every input the nine records name has the recorded content now. data_decisions.csv may differ in
    rows of other LSTs: every row that can concern this LST (core.exclusions.rows_concerning) is the same as in the recorded
    version, which is read from the git history of the file's repository;
  - CONTENT (build_problems): the content tests of the nine stages pass on DIR.
Then each file is copied (never linked or moved; DIR stays as it is) with the sha256 of the source and of the copy, read back;
the three directories are complete under the journal before the first of them is renamed into its place, the catalog last.

REWRITTEN, by name: the path columns of tests_sublst.STAGED_COLS, the path keys of STAGED_KEYS, the links into the build, and the
keys RECORD_MAPPED of the unit records. KEPT AS BUILT, by name: what a record says of the run that made it (RECORD_AS_BUILT), the
logs (STAGED_LOGS, _records/catalog/_runs), and the build's own chain log and parents check, which go to the journal. Any other
file, link or record key that holds the staging root's path refuses: every byte copied is searched. Each unit record says
"placed from <DIR>, built at <commit>, <time>" (its key 'placed').

AT THE PRODUCTION PATH the content tests and the comparison of the inputs run again (build_problems, input_problems), the
directory is compared with DIR ('staged_rebuild') and every file with the journal's manifest ('placed_build'). Until the
journal's record is done, the re-rate and the regroup refuse the directory (tier_sublst.placed_refusal). A run stopped at any
point is started again with the same command: it reads what is there, writes what is missing and refuses what it did not write
itself. A done record is never written over: the outcome of a later run, a refusal too, is a record of its own beside it
(<unit>.place.again_<UTC>). When the last of them found the production directories other than as placed, the re-rate and the
regroup refuse again. The way back is the quarantined earlier directory, as for a rebuild; nothing here removes a finished
file."""
import ast
import collections
import concurrent.futures
import csv
import glob
import hashlib
import io
import itertools
import json
import os
import re
import time

STAGE = 'place'
ALLOW_KEY = 'catalog:sublst:place'
KINDS = ('collect', 'state', 'catalog')                 # in the order of their renames: the catalog last
# unit records: the keys whose paths name the placed files ('{}': the paths that are a dict's keys), and those that tell of the
# run that made the build and stay as it wrote them. A staging path under any other key refuses.
RECORD_MAPPED = {'inputs.{}', 'outputs.path', 'outputs.ctx.run_dir', 'outputs.ctx.selected_dir', 'tests.path',
                 'meta.output_fingerprints.{}', 'meta.table_noise_frozen_from', 'run_dir'}
RECORD_AS_BUILT = {'argv', 'notes', 'plan', 'meta.plan', 'meta.legacy_calls.argv', 'meta.legacy_calls.log', 'meta.table_noise'}
# modules a catalog process loads that cannot change what a catalog stage computes: the command's entrance, the serving,
# archive and per-hour chain steps, and this stage. config/shared.py is judged without its two lists of allowance keys.
FREE_CODE = ('exopipe.phase3.cli', 'exopipe.phase3.lib.catalog.place_staged', 'exopipe.phase3.config.steps.serve',
             'exopipe.phase3.config.steps.archive', 'exopipe.phase3.config.steps.drive', 'exopipe.phase3.lib.serve.',
             'exopipe.phase3.lib.archive.')
KEY_LISTS = ('PRODUCTION_WRITES_ALLOWED', 'PRODUCTION_WRITES_ALLOWED_OPS_FILES')
# the settings a staged build may have changed on its command line: how many run side by side, never what they compute. Of
# runner.ENV_DEFAULTS these variables only
SPEED_SETTINGS = ('catalog_sublst.PERTIE_SHARDS', 'catalog_sublst.PERTIE_WORKERS', 'catalog_fitpos.NPROC[sublst]')
SPEED_ENV = ('NUMPY_MADVISE_HUGEPAGE', 'P3S3_MERGE_COPY_WORKERS')
# where a detection the deep omission keeps may be at the end of the nine stages: in exactly one of these
FINAL_LISTS = ('master_catalog.csv',) + tuple(f'master_catalog_{x}.csv' for x in (
    'removed', 'fluxscale_refused', 'elevation_floor', 'elevation_floor_fitted', 'ghost_removed', 'deepsearch_refused'))
READERS = 8                             # files or directories read at a time (local disk; a cold small one takes 30 ms)
MANIFEST_COLS = ('path', 'source', 'how', 'sha256_source', 'sha256', 'bytes', 'target')


def wants(args):
    st = getattr(args, 'stages', None)
    return (bool(st) and [s.strip() for s in str(st).split(',') if s.strip()] == [STAGE]
            and getattr(args, 'tier', None) == 'sublst')


def add_arguments(p):
    p.add_argument('--place-staged', metavar='DIR',
                   help='--stages place, tier sublst (the 10-minute switch, docs/specs/tenmin_switch.md step 5): the finished '
                        'staged all-nights build of the one LST of --lsts, copied to production\'s catalog directory')
    p.add_argument('--place-control', metavar='CONTROL=STAGED',
                   help='--stages place: the catalog directory CONTROL that the present code built of an LST, and that LST\'s '
                        'staged build STAGED by the code of --place-staged: they must be equal (needed when the staged builds '
                        'are of an earlier commit)')


def default_out(args):
    """The journal of the LST's placing (its unit record, plan, manifest and, until they are renamed, the copied trees)."""
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    return layout(TS.parse_lst(args))['J']


def layout(lst):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    from exopipe.phase3.lib.search import sublst_switch as SW
    arm, root = CFG.catalog_sublst.ARM, CFG.catalog_sublst.CAT_ROOT
    sfx = TS.sfx_of(lst, arm)
    J = os.path.join(root, '_placing', sfx)
    return dict(lst=lst, unit=f'{lst}_{arm}', sfx=sfx, root=root, J=J, built=os.path.join(J, 'as_built'),
                final={k: os.path.join(root, f'{k}_{sfx}') for k in KINDS},
                temp={k: os.path.join(J, 'tree', f'{k}_{sfx}') for k in KINDS},
                old=os.path.join(SW.layout()['CATQ'], f'catalog_{sfx}'),
                lock=os.path.join(os.path.dirname(root), 'sublst_heavy.lock'))


def refusal(msg):
    from exopipe.phase3.core.record import Refusal
    return Refusal(f'placing: {msg}')


# ---- the staged build's records --------------------------------------------------------------------------------------

def nine():
    from exopipe.phase3.lib.catalog.tier_sublst import STAGES
    return STAGES[:STAGES.index('veto') + 1]


def records(D, unit):
    """{stage: unit record} of the all-nights build in the catalog directory ``D``: the nine stages, no other, each done under
    the all-nights key with no failed test; refuses otherwise."""
    from exopipe.phase3.lib.catalog.tier_sublst import ALLNIGHTS_KEY
    names = {f'{unit}.{s}.json': s for s in nine()}
    have = {os.path.basename(p): p for p in glob.glob(os.path.join(D, '_records', 'catalog', '*.json'))}
    if set(have) != set(names):
        raise refusal(f'{D} does not hold exactly the unit records of the stages {", ".join(nine())} of {unit}: missing '
                      f'{sorted(set(names) - set(have))}, not of them {sorted(set(have) - set(names))}')
    out = {}
    for n, s in names.items():
        with open(have[n]) as f:
            r = out[s] = json.load(f)
        bad = [t['name'] for t in r.get('tests') or [] if not t.get('passed') and not t.get('waived')]
        if r.get('status') != 'done' or r.get('allow_key') != ALLNIGHTS_KEY or bad:
            raise refusal(f'{have[n]} is not a done all-nights stage: status {r.get("status")}, key {r.get("allow_key")!r}, '
                          f'failed tests {bad[:3]}')
    return out


def own_root(recs, default):
    """The one catalog directory the records' runs wrote (their --out; ``default`` for a run without it), which is where the
    build's paths point also when the directory was copied since."""
    outs = set()
    for r in recs.values():
        a = [str(x) for x in r.get('argv') or ()]
        given = [b for x, b in zip(a, a[1:]) if x == '--out'] + [x[len('--out='):] for x in a if x.startswith('--out=')]
        outs.add(os.path.abspath(given[-1]) if given else default)
    if len(outs) != 1:
        raise refusal(f'the nine stages were not built in one directory: {sorted(outs)}')
    return outs.pop()


def _under(p, root):
    return p == root or p.startswith(root.rstrip(os.sep) + os.sep)


# ---- condition: the code ---------------------------------------------------------------------------------------------

def _without_keys(path):
    """The source of config/shared.py as an ast text without its lists of allowance keys."""
    with open(path) as f:
        tree = ast.parse(f.read())
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef):
            n.body = [x for x in n.body if not (isinstance(x, ast.Assign) and getattr(x.targets[0], 'id', '') in KEY_LISTS)]
    return ast.dump(tree)


def not_current(rec):
    """Why the stage of the unit record ``rec`` was not made by the code this process runs ('' when it was): record.code_current
    without FREE_CODE, config/shared.py compared without its lists of allowance keys (a key enters after the builds were made;
    its recorded source must still be there to compare), and the same site file."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    code = {m: h for m, h in (rec.get('code') or {}).items()
            if not any(m == f or (f.endswith('.') and m.startswith(f)) for f in FREE_CODE)}
    m = 'exopipe.phase3.config.shared'
    if not code or m not in code:
        return 'the record names no code'
    f, now = (rec.get('code_files') or {}).get(m) or '', record.module_file(m)
    if os.path.isfile(f) and record._sha12(f) == code[m] and _without_keys(f) == _without_keys(now):
        del code[m]
    if rec.get('site_sha1') != getattr(CFG, 'site_sha1', None):
        return 'another site file'
    return record.code_current(dict(rec, code=code))[1]


def code_problem(recs, control, unit_of):
    """None when the build of the records ``recs`` stands for a build by the present code, else the reason: it is one
    (not_current is empty for all nine), or ``control`` = 'CONTROL=STAGED' shows that its code gives the same result."""
    from exopipe.phase3.core import validate
    old = {s: why for s, why in ((s, not_current(r)) for s, r in recs.items()) if why}
    if not old:
        return None
    s0 = sorted(old)[0]
    what = f'the staged build is not of the present code ({len(old)} of {len(recs)} stages; {s0}: {old[s0]})'
    if not control:
        return f'{what}, and no --place-control CONTROL=STAGED shows that both codes give the same catalog'
    c, sep, d = control.partition('=')
    if not sep or not c or not d:
        return f'--place-control {control!r}: CONTROL=STAGED'
    unit = unit_of(d)
    crecs, drecs = records(c, unit), records(d, unit)
    bad = [f'{x}: {w}' for x, r in ((c, crecs), (d, drecs)) for w in settings_problems(r)]
    if bad:
        return f'the control or its staged build shows nothing about a build by production\'s command: {bad[0]}'
    for s, r in crecs.items():
        why = not_current(r)
        if why:
            return f'the control {c} is not of the present code (stage {s}: {why}): build it again on this commit'
    for s, r in recs.items():
        diff = [k for k in ('commit', 'code', 'site_sha1') if r.get(k) != drecs[s].get(k)]
        if (r.get('meta') or {}).get('legacy_code') != (drecs[s].get('meta') or {}).get('legacy_code'):
            diff.append('legacy_code')
        if diff:
            return f'the stage {s} of the staged build and of {d} were not made by the same code: {", ".join(diff)} differ'
    bad = [t['detail'] for t in validate.run('staged_rebuild', c, staged=d) if not t['passed']]
    return f'{what}, and the control does not equal its staged build: {bad[0]}' if bad else None


# ---- condition: the settings, and the build as its stages left it ---------------------------------------------------------

def settings_problems(recs):
    """[what differs from production's command]: per stage a setting changed beside SPEED_SETTINGS (runner.ENV_DEFAULTS: beside
    SPEED_ENV), a waiver, injected sources. The recorded code is the same with and without each of them."""
    def changed(key, was, now):
        if key in SPEED_SETTINGS:
            return False
        if key != 'runner.ENV_DEFAULTS':
            return True
        a, b = (ast.literal_eval(x) for x in (was, now))
        return any(a.get(k) != b.get(k) for k in set(a) | set(b) if k not in SPEED_ENV)
    out = []
    for s, r in recs.items():
        if not isinstance(r.get('config_overrides'), list):
            out.append(f'{s}: its record does not say which settings were changed')
        out += [f'{s}: the setting {o[0]} was changed from {o[1]} to {o[2]}' for o in r.get('config_overrides') or ()
                if changed(o[0], o[1], o[2])]
        out += [f'{s}: {what}: {r[k]}' for k, what in (('waivers', 'a test was waived'), ('injected', 'an injected run'))
                if r.get(k)]
    return out


def changed_since(D, recs, own):
    """[what changed] since the nine stages wrote ``D``: a stage that began before the one before it ended (that one ran again
    after it: tier_sublst.out_of_order), and a file that is not the one its last writer recorded (meta.output_fingerprints)."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    names, last = nine(), {}
    bad = [f'{b}: {w}' for a, b in zip(names, names[1:]) for w in [TS.out_of_order(recs[a], recs[b])] if w]
    for s in names:
        last.update({p: (s, fp) for p, fp in ((recs[s].get('meta') or {}).get('output_fingerprints') or {}).items()})
    return bad + [f'{D + p[len(own):]} is not the file that the stage {s} wrote' for p, (s, fp) in sorted(last.items())
                  if _under(p, own) and not record.same_fingerprint(fp, record.fingerprint(D + p[len(own):]))]


# ---- condition: the inputs -------------------------------------------------------------------------------------------

def input_problems(recs, own, lay):
    """([what changed], [data_decisions.csv against each recorded version]) of every input the records name outside the build
    itself and its code tree (judged as code), by record.same_fingerprint now, and the exclusions: the GPU frame cells the
    same, data_decisions.csv the same in every row that can concern this LST (exclusions.against_recorded). The earlier
    generation's noise record is read where step 4 of the switch moved it (``lay['old']``)."""
    from exopipe.phase3.core import exclusions, record
    from exopipe.phase3.lib.catalog import tier_sublst as TS

    def but_rows(e):
        return {k: v for k, v in e.items() if k not in ('sha1', 'n_exclude_rows')}
    bad, now, excl, decisions = [], {}, TS._exclusions_fp(), {}
    for s, r in recs.items():
        was = (r.get('meta') or {}).get('exclusions') or {}
        if not was.get('sha1') or but_rows(was) != but_rows(excl):
            bad.append(f'{s}: the exclusions are {str(excl)[:200]}, recorded {str(was)[:200]}')
        elif was['sha1'] not in decisions:
            decisions[was['sha1']], rows = exclusions.against_recorded(lay['lst'], was['sha1'], was['path'])
            if rows:
                bad.append(f'{s}: {was["path"]}: {len(rows)} row(s) that can concern {lay["lst"]} differ: {"; ".join(rows[:20])}')
        mod = (r.get('code_files') or {}).get('exopipe.phase3.core.record') or ''
        tree = mod[:-len('/exopipe/phase3/core/record.py')] if mod.endswith('/exopipe/phase3/core/record.py') else None
        for p, fp in (r.get('inputs') or {}).items():
            if _under(p, own) or (tree and _under(p, tree)):
                continue
            q = lay['old'] + p[len(lay['final']['catalog']):] if _under(p, lay['final']['catalog']) else p
            if q not in now:
                now[q] = record.fingerprint(q)
            if not record.same_fingerprint(fp, now[q]):
                bad.append(f'{s}: {q} {"is missing" if now[q].get("missing") else "changed since the build read it"}')
    return bad, list(decisions.values())


# ---- condition: the content ------------------------------------------------------------------------------------------

def _rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def elevation_problems(D):
    """[what fails]: every row of the catalog at or above the 10-minute elevation floor by its exact elevation, at its catalog
    position and at its peak position, at the mid-time of its own window (frame_times.csv)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.catalog import tests_sublst as CT, tier_sublst as TS
    floor, times, out = CFG.catalog_sublst.ELEV_FLOOR_DEG, {}, []
    for r in _rows(os.path.join(D, 'frame_times.csv')):
        m = re.fullmatch(r'(\d{4}-\d\d-\d\d)T(\d+)', r['date'])
        times[(r['lst'], m.group(1), r['band'], r['stokes'], int(m.group(2)))] = (r['date_obs'], r['date_end'])
    rows = _rows(os.path.join(D, 'master_catalog.csv'))
    for a, b in (('ra', 'dec'), ('peak_ra', 'peak_dec')):
        el, miss = TS.window_exact_elevations(CT._legacy('exopipe_ops'), [
            (r['lst'], r['date'], r['band'], r['stokes'], r[a], r[b]) for r in rows], lambda *k: times.get(k))
        low = [r['cand_id'] for r, e in zip(rows, el) if not e >= floor]
        if low or len(miss):
            out.append(f'{len(low)} of {len(rows)} rows below {floor} deg at ({a}, {b}), {len(miss)} without a window time: '
                       f'{low[:3]}')
    return out


def build_problems(D, lay, recs, own):
    """([what fails], tests run): the content tests of the nine stages on the catalog directory ``D``, whose records name it
    ``own``. Each file by the class of the last stage that wrote it, and:
      - the list of detections kept by the deep omission against the catalog as that stage left it (master_catalog_asrun.csv:
        the conformance removes rows later), and each of them in exactly one of the FINAL_LISTS;
      - the band-key clamps and the recorded noise values (tier_sublst.clamp_record_refusal, noise_record_refusal);
      - the exact elevations (elevation_problems); rows of this LST alone, no detection name twice."""
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.catalog import tier_sublst as TS

    def here(v):
        return D + v[len(own):] if isinstance(v, str) and _under(v, own) else v
    last, bad, n = {}, [], 0
    for s in nine():
        for o in recs[s].get('outputs') or ():
            last[here(o['path'])] = (s, o)
    for p, (s, o) in last.items():
        ctx = {k: here(v) for k, v in (o.get('ctx') or {}).items()}
        if os.path.basename(p) == TS.RULE3_KEPT:
            ctx['asrun'] = True
        res = validate.run(o['class'], p, **ctx)
        n += len(res)
        bad += [f'{s}: {t["name"]} of {p}: {t["detail"]}' for t in res if not t['passed']]
    kept = os.path.join(D, TS.RULE3_KEPT)
    if os.path.exists(kept):
        at = collections.Counter(r['cand_id'] for f in FINAL_LISTS if os.path.exists(os.path.join(D, f))
                                 for r in _rows(os.path.join(D, f)))
        lost = [r['cand_id'] for r in _rows(kept) if at[r['cand_id']] != 1]
        if lost:
            bad.append(f'{len(lost)} detection(s) the deep omission keeps are not in exactly one of the catalog and its '
                       f'removal lists: {lost[:3]}')
    units = {f'{lay["unit"]}.{s}': r for s, r in recs.items()}
    bad += [w for w in (TS.clamp_record_refusal(D, units), TS.noise_record_refusal(D, units)) if w]
    rows = _rows(os.path.join(D, 'master_catalog.csv'))
    if not rows or {r['lst'] for r in rows} != {lay['lst']} or len({r['cand_id'] for r in rows}) != len(rows):
        bad.append(f'master_catalog.csv: {len(rows)} rows, LSTs {sorted({r["lst"] for r in rows})}, '
                   f'{len({r["cand_id"] for r in rows})} detection names')
    return bad + elevation_problems(D), n


# ---- the copy --------------------------------------------------------------------------------------------------------

def mapper(pairs):
    """A function giving a text with every path of ``pairs`` (or a path under it) replaced: [(old, new)], in one pass, the
    longest old path first; a longer name that only begins like an old path is left alone."""
    m = dict(pairs)
    pat = re.compile(r'(?<![\w.-])(' + '|'.join(re.escape(k) for k in sorted(m, key=len, reverse=True)) + r')(?![\w.-])')
    return lambda s: pat.sub(lambda x: m[x.group(1)], s)


class Copy:
    """What each entry of the staged build ``D`` (whose files name it ``own``) becomes in production."""

    def __init__(self, D, own, lay, placed):
        from exopipe.phase3.lib.catalog import tests_sublst as CT
        self.CT, self.D, self.own, self.lay, self.placed = CT, D, own, lay, placed
        self.side = {f'collect_{lay["sfx"]}': 'collect', f'state_{lay["sfx"]}': 'state'}
        self.logs = (f'sublst_catalog_chain_{lay["sfx"]}.log', f'sublst_parentcheck_{lay["lst"]}.txt')
        self.empty = (f'catalog_sublst_{lay["unit"]}_scratch', 'sublst_heavy.lock')
        side = os.path.join(own, '_side')
        pairs = [(own, lay['final']['catalog'])] + [(os.path.join(side, n), lay['final'][k]) for n, k in self.side.items()] \
            + [(os.path.join(side, n), os.path.join(lay['built'], n)) for n in self.logs] \
            + [(os.path.join(side, self.empty[0], 'sublst_pertie_scratch'),
                os.path.join(os.path.dirname(lay['root']), 'sublst_pertie_scratch'))]
        self.path = mapper(pairs)
        self.record_path = mapper(pairs + [(lay['final']['catalog'], lay['old'])])   # the earlier generation: moved by step 4
        self.roots = sorted({os.path.dirname(os.path.realpath(x)) + os.sep for x in (D, own)}
                            | {os.path.dirname(x) + os.sep for x in (D, own)})
        for r in self.roots:
            if r == os.sep or _under(lay['root'] + os.sep, r) or _under(r, lay['root']):
                raise refusal(f'the staging root {r} is not apart from production\'s {lay["root"]}')
        self.needle = re.compile(b'|'.join(re.escape(r.rstrip(os.sep).encode()) + rb'(?![\w.-])' for r in self.roots))
        self.fps = {}                       # {production path of a rewritten file: (its source's fingerprint, its own)}

    def entries(self):
        """[(kind or 'as_built', path in its tree, 'file' | 'dir' | 'link', source, link target)]: the unit records last."""
        out = []
        for rel, typ, target in listing(self.D):
            src, top = os.path.join(self.D, rel), rel.split(os.sep)
            kind = 'catalog'
            if top[0] == '_side':
                name = top[1] if len(top) > 1 else None
                if name is None or name in self.empty:
                    if typ != 'dir' and (len(top) > 2 or os.lstat(src).st_size):
                        raise refusal(f'{src} is not empty: not a finished build')
                    continue
                if name in self.side:
                    kind, rel = self.side[name], os.sep.join(top[2:])
                    if not rel:
                        continue
                elif name in self.logs and typ == 'file':
                    kind, rel = 'as_built', name
                else:
                    raise refusal(f'{src} has no place in production: not of a finished all-nights build')
            if typ == 'other':
                raise refusal(f'{src} is no file, directory or link')
            out.append((kind, rel, typ, src, target))
        return sorted(out, key=lambda e: (e[0] == 'catalog' and e[1].startswith('_records' + os.sep), KINDS.index(e[0])
                                          if e[0] in KINDS else -1, e[1]))

    def holds(self, b):
        return self.needle.search(b) is not None

    def content(self, kind, rel, src, b):
        """(the bytes placed, 'copied' | 'rewritten' | 'as built') of a file whose bytes are ``b``."""
        CT = self.CT
        if kind == 'as_built' or kind == 'catalog' and (rel in CT.STAGED_LOGS or rel.startswith('_records/catalog/_runs/')):
            return b, 'as built'
        if kind == 'catalog' and rel in CT.STAGED_COLS:
            new = self._table(rel, src, b)
        elif kind == 'catalog' and rel in CT.STAGED_KEYS:
            new = self.path(b.decode()).encode()
            old, now = json.loads(b), json.loads(new)
            other = [k for k in old if now.get(k) != old[k] and CT.STAGED_KEYS[rel].get(k) != 'path']
            if other or set(now) != set(old):
                raise refusal(f'{src} holds a staging path outside its path keys: {other}')
        elif kind == 'catalog' and rel.startswith('_records/catalog/') and rel.endswith('.json'):
            new = self._record(src, b)
            return new, 'rewritten' if new != b else 'as built' if self.holds(b) else 'copied'
        else:
            new = b
        if self.holds(new):
            raise refusal(f'{src} holds a path under {" or ".join(self.roots)} that no rule rewrites')
        return new, 'copied' if new == b else 'rewritten'

    def _table(self, rel, src, b):
        old = b.decode()
        new = self.path(old)
        a, c = (list(csv.reader(io.StringIO(x, newline=''))) for x in (old, new))
        paths = [i for i, h in enumerate(a[0]) if self.CT.STAGED_COLS[rel].get(h) == 'path']
        for x, y in zip(a, c):
            if len(x) != len(y) or any(p != q for i, (p, q) in enumerate(zip(x, y)) if i not in paths):
                raise refusal(f'{src} holds a staging path outside its path columns: {x} becomes {y}')
        return new.encode()

    def _record(self, src, b):
        """A unit record or one of its side files (preflight.json, stage_<name>/stage.json)."""
        def walk(o, k):
            if isinstance(o, dict):
                out = {}
                for a, v in o.items():
                    kk = (k + '.' if k else '') + ('{}' if os.sep in a else a)
                    out[text(a, kk) if os.sep in a else a] = walk(v, kk)
                return out
            if isinstance(o, list):
                return [walk(x, k) for x in o]
            return text(o, k) if isinstance(o, str) else o

        def text(s, k):
            if k in RECORD_AS_BUILT:
                return s
            new = self.record_path(s) if k in RECORD_MAPPED else s
            if self.holds(new.encode()):
                raise refusal(f'{src}: the key {k} holds a staging path that no rule rewrites: {new[:200]}')
            return new
        old = json.loads(b)
        new = walk(old, '')
        for fps in (new.get('inputs') or {}, (new.get('meta') or {}).get('output_fingerprints') or {}):
            for p, fp in fps.items():
                was, now = self.fps.get(p, (None, None))
                if was == fp:                       # the file as the build left it: now as it is placed
                    fps[p] = now
        if 'status' in old:                         # a unit record: it says where it comes from
            new['placed'] = dict(self.placed, commit=old.get('commit'), built_utc=old.get('finished'),
                                 text=f'placed from {self.D}, built at {old.get("commit")}, {old.get("finished")}')
        return b if new == old else json.dumps(new, indent=1, sort_keys=True).encode()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def put(dst, b, src, may_write):
    """Place the bytes ``b`` at ``dst`` with the times of ``src``; read back. An equal file stays; another one, or a missing one
    where nothing may be written any more, refuses. Returns the sha256 of the bytes read back."""
    from exopipe.phase3.core import placement
    from exopipe.phase3.lib.search.sublst_switch import sha256_file
    want, st = _sha(b), os.stat(src)
    if os.path.lexists(dst):
        if os.path.isfile(dst) and not os.path.islink(dst) and sha256_file(dst) == want \
                and os.stat(dst).st_mtime_ns == st.st_mtime_ns:
            return want
        raise refusal(f'{dst} is not what this stage places there: move it aside')
    if not may_write:
        raise refusal(f'{dst} is missing from a directory that was placed')
    with placement.atomic(dst) as tmp:
        with open(tmp, 'xb') as f:
            f.write(b)
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
    got = sha256_file(dst)
    if got != want:
        raise refusal(f'{dst} reads back with sha256 {got}, written {want}')
    return got


def listing(root):
    """[(path under ``root``, 'file' | 'dir' | 'link' | 'other', link target)] of every entry, links not followed, sorted: from
    the directories alone (READERS at a time), no file is asked for its size or times."""
    def one(rel):
        got = []
        with os.scandir(os.path.join(root, rel)) as it:
            for e in it:
                typ = ('link' if e.is_symlink() else 'dir' if e.is_dir(follow_symlinks=False)
                       else 'file' if e.is_file(follow_symlinks=False) else 'other')
                got.append((os.path.join(rel, e.name), typ, os.readlink(e.path) if typ == 'link' else ''))
        return got
    out, level = [], ['']
    with concurrent.futures.ThreadPoolExecutor(READERS) as ex:
        while level:
            found = [e for got in ex.map(one, level) for e in got]
            out += found
            level = [r for r, typ, _t in found if typ == 'dir']
    return sorted(out)


def read_ahead(entries):
    """(entry, its bytes or None for a directory or link) in the order given, READERS files read at a time, a few ahead."""
    def read(e):
        if e[2] == 'file':
            with open(e[3], 'rb') as f:
                return f.read()
    it, ahead = iter(entries), collections.deque()
    with concurrent.futures.ThreadPoolExecutor(READERS) as ex:
        for e in itertools.islice(it, 4 * READERS):
            ahead.append((e, ex.submit(read, e)))
        while ahead:
            e, b = ahead.popleft()
            for x in itertools.islice(it, 1):
                ahead.append((x, ex.submit(read, x)))
            yield e, b.result()


def copy_all(cp, moved):
    """Every entry of the build at its place (the journal's tree, or production once the directory was renamed); the manifest's
    rows. What a stopped run left under a temporary name is removed; any other extra entry refuses."""
    from exopipe.phase3.core import placement, record, tempnames
    lay, man, keep = cp.lay, [], collections.defaultdict(set)
    base = {k: lay['final' if moved[k] else 'temp'][k] for k in KINDS}
    base['as_built'] = lay['built']
    for k, d in base.items():
        if not moved.get(k):
            placement.make_dirs(d)
    for (kind, rel, typ, src, target), b in read_ahead(cp.entries()):
        dst, may_write = os.path.join(base[kind], rel), not moved.get(kind)
        row = dict(path=os.path.join(lay['final'].get(kind) or lay['built'], rel), source=src)
        keep[kind].add(rel)
        if typ == 'dir':
            if may_write:
                placement.make_dirs(dst)
            elif not os.path.isdir(dst):
                raise refusal(f'{dst} is missing from a directory that was placed')
            continue
        if typ == 'link':
            if not os.path.isabs(target):
                raise refusal(f'the link {src} points to {target}: a relative link leads elsewhere from production\'s three '
                              f'directories')
            t = cp.path(target)
            if cp.holds(t.encode()):
                raise refusal(f'the link {src} points to {target}: no rule re-points it')
            if not os.path.lexists(dst) and may_write:
                os.symlink(t, dst)
            if not os.path.islink(dst) or os.readlink(dst) != t:
                raise refusal(f'{dst} is not the link to {t} this stage places there')
            man.append(dict(row, how='link', target=t))
            continue
        new, how = cp.content(kind, rel, src, b)
        sha = put(dst, new, src, may_write)
        if how == 'rewritten':
            cp.fps[row['path']] = (record.fingerprint(src), record.fingerprint(dst))
        man.append(dict(row, how=how, sha256_source=_sha(b), sha256=sha, bytes=len(new)))
    for kind, d in base.items():
        for rel, typ, _t in listing(d):
            if rel in keep[kind]:
                continue
            if typ == 'file' and tempnames.tail().search(rel) and not moved.get(kind):
                os.remove(os.path.join(d, rel))
            else:
                raise refusal(f'{os.path.join(d, rel)} is not of the staged build')
    return man


# ---- the stage -------------------------------------------------------------------------------------------------------

def target_state(lay, D):
    """({kind: whether it is at its production place already}, the journal's plan or None). Refuses a production directory this
    journal did not place, one present at both places, and a journal of another staged build."""
    plan = None
    if os.path.exists(os.path.join(lay['J'], 'plan.json')):
        with open(os.path.join(lay['J'], 'plan.json')) as f:
            plan = json.load(f)
        if plan['staged'] != D:
            raise refusal(f'{lay["J"]} is the journal of {plan["staged"]}, not of {D}: move it aside first')
    moved = {k: os.path.lexists(lay['final'][k]) for k in KINDS}
    for k in KINDS:
        if moved[k] and (plan is None or os.path.lexists(lay['temp'][k])):
            raise refusal(f'{lay["final"][k]} exists and this stage did not place it: production is written only from absent '
                          f'(step 4 of docs/specs/tenmin_switch.md moves the earlier generation into its quarantine Run)')
    return moved, plan


def checks(lay, D, control):
    """(records, own root, data_decisions.csv against its recorded versions) of the staged build ``D``; refuses unless every
    condition holds (module docstring)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    if D is None or not os.path.isdir(D):
        raise refusal(f'--place-staged {D}: no directory')
    recs = records(D, lay['unit'])
    own = own_root(recs, lay['final']['catalog'])

    def unit_of(d):
        found = {os.path.basename(p).split('.')[0] for p in glob.glob(os.path.join(d, '_records', 'catalog', '*.json'))}
        if len(found) != 1:
            raise refusal(f'{d} holds the unit records of {sorted(found)}: one LST\'s build is needed')
        return found.pop()
    if lay['lst'] not in CFG.search_sublst.SWITCH_LSTS:
        raise refusal(f'{lay["lst"]} is not one of the LSTs of the switch ({", ".join(CFG.search_sublst.SWITCH_LSTS)})')
    why = code_problem(recs, control, unit_of)
    if why:
        raise refusal(why)
    bad = settings_problems(recs)
    if bad:
        raise refusal('the staged build is not one of production\'s command: ' + '; '.join(bad[:4]))
    bad, decisions = input_problems(recs, own, lay)
    if bad:
        raise refusal(f'{len(bad)} recorded input(s) of the staged build are not what it read - build the LST again: '
                      + '; '.join(bad[:4]))
    bad, n = build_problems(D, lay, recs, own)
    if bad:
        raise refusal(f'the staged build fails {len(bad)} content test(s): ' + '; '.join(bad[:4]))
    bad = changed_since(D, recs, own)
    if bad:
        raise refusal('the staged build is not as its nine stages left it - build the LST again: ' + '; '.join(bad[:4]))
    print(f'placing {lay["unit"]}: {D} passes its {n} content tests; code and inputs as recorded', flush=True)
    return recs, own, decisions


def write_refusal(run, lay):
    from exopipe.phase3.config import CFG
    if os.path.realpath(run.out_root) != os.path.realpath(lay['J']):
        return f'--out {run.out_root} is not the journal {lay["J"]}'
    if CFG.production_root_of(lay['root']) is not None and not CFG.run_writes_allowed(lay['root']):
        return (f'{lay["root"]} is under the production root {CFG.production_root_of(lay["root"])} and this run\'s key '
                f'({CFG.allow_key!r}) does not open it (the key {ALLOW_KEY} enters paths.PRODUCTION_WRITES_ALLOWED after its check)')
    if not os.path.exists(lay['lock']):
        return f'no heavy-stage lock {lay["lock"]}: not the node that holds production\'s 10-minute catalogs'
    return None


def run(args, run):
    from exopipe.phase3.core import placement
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    from exopipe.phase3.lib.search import sublst_switch as SW
    lay = layout(TS.parse_lst(args))
    D = os.path.abspath(args.place_staged) if getattr(args, 'place_staged', None) else None
    if run.dry_run:
        checks(lay, D, args.place_control)
        print(f'placing {lay["unit"]}: at production now {target_state(lay, D)[0]}; nothing written')
        return 0
    name = f'{lay["unit"]}.{STAGE}'
    if run.done_record_stays(name):            # placed and tested before: whatever this run finds is a record of its own
        name += time.strftime('.again_%Y%m%dT%H%M%SZ', time.gmtime())
        print(f'placing {lay["unit"]}: done before; the outcome of this run goes to the record {name}', flush=True)
    with run.unit(name, tier='sublst', lst=lay['lst'], stage=STAGE, staged=D) as u:
        why = write_refusal(run, lay)
        if why:
            raise refusal(why)
        lock = SW.heavy_lock_nowait(lay['lock'])
        try:
            moved, plan = target_state(lay, D)
            recs, own, decisions = checks(lay, D, args.place_control)
            for s in nine():
                u.add_input(os.path.join(D, '_records', 'catalog', f'{lay["unit"]}.{s}.json'))
            if plan is None:                        # the time every record names, once for every run of this journal
                plan = dict(staged=D, own=own, unit=lay['unit'], placed_utc=SW.utc())
                SW.write_json(os.path.join(lay['J'], 'plan.json'), plan)
            cp = Copy(D, own, lay, dict(source=D, placed_utc=plan['placed_utc'], journal=lay['J']))
            u.meta['read_at_production'] = any(moved.values())   # from here on a refusal is about the placed directories
            man = copy_all(cp, moved)
            manifest = SW.write_csv(os.path.join(lay['J'], 'manifest.csv'), MANIFEST_COLS, man)
            for k in KINDS:
                if not moved[k]:
                    if os.path.lexists(lay['final'][k]):
                        raise refusal(f'{lay["final"][k]} appeared while the copy was made')
                    placement.make_dirs(os.path.dirname(lay['final'][k]))
                    os.rename(lay['temp'][k], lay['final'][k])
            U = lay['final']['catalog']
            u.add_output(manifest, 'placed_build', dirs=[lay['final'][k] for k in KINDS])
            u.add_output(U, 'staged_rebuild', staged=D)
            bad, n = build_problems(U, lay, records(U, lay['unit']), U)
            u.check('the_nine_stages_content_tests', not bad, value=n, path=U,
                    detail=f'{n} tests of the products at {U}: {len(bad)} fail' + (' - ' + '; '.join(bad[:6]) if bad else ''))
            bad, after = input_problems(recs, own, lay)
            u.meta['data_decisions'] = dict(before=decisions, after=after)
            u.check('the_recorded_inputs', not bad, value=after, path=U,
                    detail='every recorded input, read again after the copy: ' + ('; '.join(bad[:4]) or 'as recorded'))
            how = collections.Counter(r['how'] for r in man)
            u.meta['files'] = dict(how)
            u.note(f'placed from {D}: {dict(how)}, {sum(r.get("bytes") or 0 for r in man)} bytes; {sum(moved.values())} of '
                   f'{len(KINDS)} directories were in place from an earlier run of this journal')
        finally:
            if lock is not None:
                lock.close()
    return None
