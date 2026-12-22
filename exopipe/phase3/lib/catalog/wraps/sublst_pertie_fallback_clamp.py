"""Production's 10-minute window tie (exopipe_ops sublst_pertie.py, in place) with the elevation BIN KEY of its untied-row
fallback tables clamped at the tables' lowest edge (clv15 fix_ledger AMEND-20261222-ELEVATION-CONVENTIONS-A4-TENMIN-PERTIE-
FALLBACK-BIN-KEY-STAYS-ON-FORMULA-CLAMPED, the refactor chat under DECISION-20261218-ELEVATION-FIX-CONVENTIONS).

    python sublst_pertie_fallback_clamp.py <sublst_pertie.py> {measure|frames|test} <the script's own arguments>
        env EXOPIPE3_PERTIE_FALLBACK_CLAMP='<min_deg>,<floor_deg>' (config catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG,
        catalog_sublst.ELEV_FLOOR_DEG)

WHY: the 10-minute floor is the EXACT AltAz elevation at the window's own mid-time (R-GREGG-20261219-ELEVATION-EXACT-ON-
SERVED-AND-DOC-UPDATE-APPROVED; tier_sublst.window_exact_elevations), but the window tie keys its fallback tables
(sublst_pertie_fallback.json, sublst_pertie_frame_fallback.json: bins 25-35, 35-50, 50-90 deg) on the nominal-LST FORMULA
elevation (gate_inputs.window_elevation, sublst_pertie.py:411) - the input the tables were derived with, which the
conventions keep (a calibrated table is applied with the inputs it was derived with). A row the exact floor admits whose
formula elevation is below 25 deg gets no bin, and production's fallback_key returns None: the untied row REFUSES the
chain (PR 295 staging, 19h: I1_19h_2025-08-08T05_Red_3290, exact 25.066 deg, formula 24.860 deg).

WHAT CHANGES: the script's fallback_key(band, el) is replaced, in this process only, by one that returns production's key
whenever production gives one, and otherwise, for a finite formula elevation el below the tables' lowest edge (the
script's ELEV_BANDS[0][0], which must equal the floor given):
  - min_deg <= el < edge: the lowest bin's key - production's own fallback_key(band, edge) - and a 'PERTIE-CLAMP:' line;
  - el < min_deg: RuntimeError 'PERTIE-CLAMP REFUSING: ...' (an inconsistency with the exact floor: exact minus formula
    is at most about 1.4 deg - a window mid-time at most 5 min from the formula's bin center, at most 1.00 deg of
    elevation, plus J2000 to date, about 0.38 deg in 2026 growing 0.01 deg per year; the derivation is the config
    comment of catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG).
A NaN or an elevation above every band keeps production's None. Only the lookups take the clamp: the subcommands measure
(the fallback, sublst_pertie.py:532), frames (the per-frame fallback, :950) and test (T2 re-derives the key, :1860). The
derivations - table, calib, errmodel, and the derivation runs of measure and frames (--no-fallback, which write the
tables' inputs) - refuse here: a table is derived with production's key, never through this file.

CENSUS (refused before the script runs): fallback_key is defined once, at module level, as def fallback_key(band, el); it
is never bound, deleted, declared global or nonlocal, imported, a parameter or a target anywhere else, never named as an
attribute, and every other use is the callee of a call (looked up in the module's globals at call time, so the
replacement is what runs); elev_band (the band lookup under the key) is named nowhere outside fallback_key. ELEV_BANDS is bound once, at module level, and nowhere else; after the import it is a
non-empty sequence of (lo, hi) pairs whose first lower edge is the smallest and equals the floor given. main is defined
once at module level. The module is loaded from its file under its own name (sys.modules, so its process-pool workers
find its functions), its directory first on sys.path, sys.argv = [script] + its arguments; its exit status passes through.

REFUSES (exit 2, 'PERTIE-CLAMP REFUSING: ...'): the clamp env missing or not two numbers with min_deg < floor_deg; a
subcommand other than measure, frames or test, or --no-fallback (or an abbreviation argparse would take for it); a census
failure.

Machine lines (stdout): 'PERTIE-CLAMP start: ...' before main(); 'PERTIE-CLAMP: ...' per clamped lookup (the first 50);
'PERTIE-CLAMP done: <n> lookup(s) clamped ...' when main() returns.

SELF-CONTAINED (stdlib only, Python 3.6): the child's interpreter and `exopipe` can be production's.
"""
import ast
import importlib.util
import math
import os
import sys

FUNC = 'fallback_key'
BAND = 'elev_band'
BANDS = 'ELEV_BANDS'
DERIVE = '--no-fallback'                    # measure / frames write the tables' derivation inputs
ENV = 'EXOPIPE3_PERTIE_FALLBACK_CLAMP'
LOOKUPS = ('measure', 'frames', 'test')
RULE = 'AMEND-20261222-ELEVATION-CONVENTIONS-A4-TENMIN-PERTIE-FALLBACK-BIN-KEY-STAYS-ON-FORMULA-CLAMPED'
BOUND = ('exact minus formula is at most about 1.4 deg: a window mid-time at most 5 min from the formula\'s bin center is at '
         'most 1.00 deg of elevation, J2000 to date at most about 0.38 deg in 2026, growing about 0.01 deg per year; config '
         'catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG')
SHOW = 50                                   # clamped lookups printed one per line; the done line counts them all


class Refused(Exception):
    pass


def limits(raw):
    """(min_deg, floor_deg) of the env value ``raw``; Refused otherwise."""
    try:
        lo, fl = (float(x) for x in str(raw or '').split(','))
    except ValueError:
        raise Refused('%s is %r, not "<min_deg>,<floor_deg>" (config catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG, '
                      'ELEV_FLOOR_DEG)' % (ENV, raw))
    if not (math.isfinite(lo) and math.isfinite(fl) and lo < fl):
        raise Refused('%s is %r: the clamp limit must be finite and below the floor' % (ENV, raw))
    return lo, fl


def _bound(node, name):
    """The lines where ``node`` (any AST node) binds, deletes or declares ``name``."""
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.append(n.lineno)
        elif isinstance(n, (ast.Global, ast.Nonlocal)) and name in n.names:
            out.append(n.lineno)
        elif isinstance(n, ast.arg) and n.arg == name:
            out.append(n.lineno)
        elif isinstance(n, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name.split('.')[0]) == name
                                                                   for a in n.names):
            out.append(n.lineno)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name:
            out.append(n.lineno)
    return out


def census(src):
    """[problem] of the script's source ``src`` (empty: the clamp holds)."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return ['the script does not parse (%s)' % e]
    bad = []
    par = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            par[ch] = node
    defs = [st for st in tree.body if isinstance(st, ast.FunctionDef) and st.name == FUNC]
    if len(defs) != 1:
        bad.append('%s is defined %d times at module level (once expected)' % (FUNC, len(defs)))
    else:
        d = defs[0]
        a = d.args
        if [x.arg for x in a.args] != ['band', 'el'] or a.vararg or a.kwarg or a.kwonlyargs or a.defaults \
                or d.decorator_list:
            bad.append('def %s (line %d) is not def %s(band, el) undecorated' % (FUNC, d.lineno, FUNC))
    other = [ln for ln in _bound(tree, FUNC) if not (len(defs) == 1 and ln == defs[0].lineno)]
    if other:
        bad.append('%s is bound, deleted, declared, imported or defined again (lines %s)' % (FUNC, sorted(set(other))))
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr == FUNC:
            bad.append('%s is named as an attribute (line %d)' % (FUNC, n.lineno))
        if isinstance(n, ast.Name) and n.id == FUNC and isinstance(n.ctx, ast.Load):
            p = par.get(n)
            if not (isinstance(p, ast.Call) and p.func is n):
                bad.append('%s is named other than as the callee of a call (line %d)' % (FUNC, n.lineno))
    inside = set()
    for d in defs:
        inside.update(id(n) for n in ast.walk(d))
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == BAND and isinstance(n.ctx, ast.Load) and id(n) not in inside:
            bad.append('%s is named outside %s (line %d)' % (BAND, FUNC, n.lineno))
    top = [st.lineno for st in tree.body if isinstance(st, ast.Assign)
           and any(isinstance(t, ast.Name) and t.id == BANDS for t in st.targets)]
    allb = _bound(tree, BANDS)
    if len(top) != 1 or sorted(set(allb)) != top:
        bad.append('%s is bound %d time(s) by a module-level assignment and at lines %s (once, at module level, '
                   'expected)' % (BANDS, len(top), sorted(set(allb))))
    if len([st for st in tree.body if isinstance(st, ast.FunctionDef) and st.name == 'main']) != 1:
        bad.append('main is not defined once at module level')
    return bad


def bands_edge(bands, floor):
    """The tables' lowest edge (ELEV_BANDS[0][0]) - Refused unless the bands are (lo, hi) pairs, the first lower edge is
    the smallest, and it equals ``floor``."""
    try:
        los = [float(lo) for lo, _hi in bands]
    except (TypeError, ValueError):
        raise Refused('the script\'s %s is %r, not (lo, hi) pairs' % (BANDS, bands))
    if not los or los[0] != min(los) or los[0] != floor:
        raise Refused('the script\'s %s lowest edge is %s, not the first band\'s, or not the floor %g deg given in %s'
                      % (BANDS, los and min(los), floor, ENV))
    return los[0]


def clamp(orig, edge, min_deg, seen):
    """fallback_key with the clamp: production's key when it gives one; the lowest bin for a formula elevation in
    [min_deg, edge); a refusal below min_deg."""
    def fallback_key(band, el):
        k = orig(band, el)
        if k is not None:
            return k
        try:
            e = float(el)
        except (TypeError, ValueError):
            return k
        if not math.isfinite(e) or e >= edge:           # NaN, or above every band: production's None
            return k
        if e < min_deg:
            raise RuntimeError('PERTIE-CLAMP REFUSING: band %s: formula elevation %.4f deg is below %g deg - an '
                               'inconsistency with the exact %g deg floor (%s; %s)' % (band, e, min_deg, edge, BOUND, RULE))
        key = orig(band, edge)
        seen.append((band, e, key))
        if len(seen) <= SHOW:
            print('PERTIE-CLAMP: band %s formula elevation %.4f deg (below the tables\' lowest edge %g deg, at or above '
                  '%g deg) -> bin %s' % (band, e, edge, min_deg, key), flush=True)
        return key
    fallback_key.__wrapped__ = orig
    return fallback_key


def run(script, args, raw):
    script = os.path.abspath(script)
    min_deg, floor = limits(raw)
    if not args or args[0] not in LOOKUPS:
        raise Refused('subcommand %r: the clamp applies where the fallback tables are APPLIED (%s), never where they are '
                      'derived' % (args[0] if args else None, ', '.join(LOOKUPS)))
    der = [x for x in args[1:] if len(x) >= 4 and DERIVE.startswith(x)]
    if der:
        raise Refused('%s %s: a derivation run (it writes the fallback tables\' inputs, keyed by production\'s '
                      'fallback_key)' % (args[0], der[0]))
    with open(script) as f:
        src = f.read()
    bad = census(src)
    if bad:
        raise Refused('the clamp does not hold on %s (check lib/catalog/wraps/sublst_pertie_fallback_clamp.py again): %s'
                      % (script, '; '.join(bad)))
    name = os.path.splitext(os.path.basename(script))[0]
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.path.dirname(script)] + [p for p in sys.path if os.path.abspath(p or '.') != here]
    spec = importlib.util.spec_from_file_location(name, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    edge = bands_edge(getattr(mod, BANDS, None), floor)
    orig = getattr(mod, FUNC)
    if orig('X', edge) is None:
        raise Refused('the script\'s %s gives no key at the lowest edge %g deg' % (FUNC, edge))
    seen = []
    setattr(mod, FUNC, clamp(orig, edge, min_deg, seen))
    sys.argv = [script] + list(args)
    print('PERTIE-CLAMP start: %s %s; untied-row fallback bin key on the formula elevation, a key-less elevation in '
          '[%g, %g) deg takes the lowest bin, below %g deg refuses (%s)' % (script, args[0], min_deg, edge, min_deg, RULE),
          flush=True)
    rc = mod.main()
    print('PERTIE-CLAMP done: %s: %d lookup(s) clamped to the lowest bin%s' % (
        args[0], len(seen), (' (formula elevations %.4f-%.4f deg)' % (min(e for _b, e, _k in seen),
                                                                        max(e for _b, e, _k in seen))) if seen else ''),
        flush=True)
    return rc


def main(argv):
    if len(argv) < 2:
        print('PERTIE-CLAMP REFUSING: usage: sublst_pertie_fallback_clamp.py <sublst_pertie.py> {measure|frames|test} ...',
              flush=True)
        sys.exit(2)
    try:
        rc = run(argv[1], argv[2:], os.environ.get(ENV, ''))
    except Refused as e:
        print('PERTIE-CLAMP REFUSING: %s' % e, flush=True)
        sys.exit(2)
    sys.exit(rc)


if __name__ == '__main__':
    main(sys.argv)
