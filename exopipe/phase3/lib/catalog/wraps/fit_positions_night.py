"""The production sub-LST fit module (exopipe_ops sublst_fit_positions.py) IN PLACE for a PER-HOUR NIGHT PASS, with its
F4 (fitted rows on a pixel centre) left to the catalog step's pool of the LST's fit records.

    python fit_positions_night.py <sublst_fit_positions.py> <the module's own arguments, --out included>

WHY: production had no night pass. Its sublst_fit_positions.py fitted the POOLED LST catalog, all nights at once, and
ran F4 on that pool (:246-250: at most ON_CENTRE_MAX_FRAC of the fitted rows within ON_CENTRE_PX of a pixel centre).
v2's per-hour night pass fits ONE night's rows, a few to a few hundred, so the module's F4 would judge a night's handful
of fitted rows, not the LST's pool, and refuse on a chance row: 1 of 36 is 2.8 per cent, and the module's F4 has no
one-row allowance, while production's 15h pool passed with 6 of 4,007. This wrapper restores production's F4 scope for
the night pass. The module runs unchanged except that its F4 threshold is infinite IN THIS PROCESS ONLY, and the catalog
step (lib/catalog/tier_sublst.st_fitpos, night_fit_pool) applies F4 to the pool - the LST-wide pass's fit record, every
other appended night's and this night's - before the night's master_catalog.csv is replaced. F1-F3 still refuse in the
module.

SELF-CONTAINED (stdlib only): the child's `exopipe` can be production's, so this file imports nothing from the branch.
It REFUSES (exit 2, 'FIT-POSITIONS-NIGHT REFUSING: ...') before the module runs when:
  - the module's path-normalized sha1 (its own code root read as the live /lustre/gh/main, as a frozen tree rewrites
    it) is not one of EXOPIPE3_FIT_NIGHT_MODULE_SHA1 (config catalog_fitpos.NIGHT_MODULE_SHA1, comma-separated; empty
    refuses): the versions this wrapper's census and F4 lines were checked on (review of v2 PR 280);
  - the module's source binds ON_CENTRE_MAX_FRAC other than once, at module level (an assignment of a module-level
    statement), or binds it in a function (assignment, global, parameter or default), or main() does not read it: the
    threshold must be the module global that main() reads at call time, or setting it here would change nothing;
  - the module's ON_CENTRE_MAX_FRAC or ON_CENTRE_PX after its import is not a finite number;
  - no --out is given, or --out is the catalog the module reads (<U>/master_catalog.csv): with F4 off, the module must
    never replace the night's catalog - the catalog step does, after the pool; or --out is given more than once
    (argparse takes the last, a prefix --o or --ou too: one --out, read as the module reads it; review of v2 PR 280).
The module is loaded from its file under its own name (registered in sys.modules, so its multiprocessing workers find
its functions), its directory first on sys.path, sys.argv = [module] + its arguments; its exit status passes through.
Machine lines (stdout): 'FIT-POSITIONS-NIGHT start: ...' before main(), the module's own lines, then
'FIT-POSITIONS-NIGHT done: ...; ON_CENTRE_PX <the module's px>; --out <out>' when main() returns (the catalog step
counts the pool at that px and refuses when it is not catalog_fitpos.ON_CENTRE_PX).
"""
import ast
import hashlib
import importlib.util
import math
import os
import sys

NAME = 'ON_CENTRE_MAX_FRAC'
PX = 'ON_CENTRE_PX'
PINS = 'EXOPIPE3_FIT_NIGHT_MODULE_SHA1'      # the accepted modules (config catalog_fitpos.NIGHT_MODULE_SHA1)
LIVE_ROOT = '/lustre/gh/main'               # the live code root a frozen tree's rewrites point away from
OUT_FORMS = ('--o', '--ou', '--out')        # argparse (allow_abbrev) takes a unique prefix of --out as --out


class Refused(Exception):
    pass


def _targets(t):
    """The names an assignment target binds (tuples and lists unpacked)."""
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, (ast.Tuple, ast.List)):
        return [n for e in t.elts for n in _targets(e)]
    if isinstance(t, ast.Starred):
        return _targets(t.value)
    return []


def census(src):
    """REFUSES unless NAME is bound exactly once, by a module-level assignment, never inside a function or class (no
    assignment, augmented assignment, global/nonlocal, parameter, default or comprehension target), and main() reads it
    (a Load of the bare name, the module global at call time). Returns the line of the module-level binding."""
    tree = ast.parse(src)
    top = []
    for st in tree.body:
        if isinstance(st, ast.Assign) and any(NAME in _targets(t) for t in st.targets):
            top.append(st.lineno)
        elif isinstance(st, (ast.AnnAssign, ast.AugAssign)) and NAME in _targets(st.target):
            top.append(st.lineno)
    if len(top) != 1:
        raise Refused(f'{NAME} is bound {len(top)} times at module level (lines {top}), not once')
    inner = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and n.id == NAME and isinstance(n.ctx, (ast.Store, ast.Del)):
                inner.append(n.lineno)
            elif isinstance(n, (ast.Global, ast.Nonlocal)) and NAME in n.names:
                inner.append(n.lineno)
            elif isinstance(n, ast.arg) and n.arg == NAME:
                inner.append(n.lineno)
            elif isinstance(n, ast.arguments):
                for d in list(n.defaults) + [d for d in n.kw_defaults if d is not None]:
                    if any(isinstance(m, ast.Name) and m.id == NAME for m in ast.walk(d)):
                        inner.append(d.lineno)
    if inner:
        raise Refused(f'{NAME} is bound, declared or used as a default inside a function or class (lines '
                      f'{sorted(set(inner))}): the module global would not be what the test reads')
    mains = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == 'main']
    if len(mains) != 1 or not any(isinstance(n, ast.Name) and n.id == NAME and isinstance(n.ctx, ast.Load)
                                  for n in ast.walk(mains[0])):
        raise Refused(f'main() does not read {NAME} (or the module has {len(mains)} main functions): F4 is not where '
                      f'this wrapper switches it off')
    return top[0]


def out_arg(args):
    """The value of --out among the module's arguments (None when absent): --out X or --out=X, a prefix --o / --ou
    counted as --out (argparse's allow_abbrev). REFUSES --out given more than once (argparse takes the last; review of
    v2 PR 280) and an --out without its value."""
    got = []
    for i, x in enumerate(args):
        k, eq, v = x.partition('=')
        if k not in OUT_FORMS:
            continue
        if not eq and i + 1 >= len(args):
            raise Refused(f'{x} has no value')
        got.append(v if eq else args[i + 1])
    if len(got) > 1:
        raise Refused(f'--out is given {len(got)} times ({", ".join(got)}): give it once (argparse takes the last)')
    return got[0] if got else None


def normalized_sha1(module, src):
    """sha1 of the module's source with its own code root (a frozen tree's <root>/) replaced by the live root (as
    lib/pages/wraps/prep_catalog.normalized_sha1)"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(module)))
    if root != LIVE_ROOT:
        src = src.replace(root + '/', LIVE_ROOT + '/')
    return hashlib.sha1(src.encode()).hexdigest()


def pinned(module, src, accepted):
    """The module's path-normalized sha1 - REFUSES one that is not among ``accepted``, or an empty ``accepted``."""
    accepted = [a.strip() for a in accepted if a.strip()]
    norm = normalized_sha1(module, src)
    if not accepted:
        raise Refused(f'{PINS} is empty: the accepted modules must be named (config catalog_fitpos.NIGHT_MODULE_SHA1)')
    if norm not in accepted:
        raise Refused(f'the module {module} (path-normalized sha1 {norm}) is not one this wrapper was checked on '
                      f'({len(accepted)} accepted, config catalog_fitpos.NIGHT_MODULE_SHA1) - check its census and F4 '
                      f'lines again and pin it')
    return norm


def run(module, args, accepted=()):
    module = os.path.abspath(module)
    with open(module) as f:
        src = f.read()
    sha1 = hashlib.sha1(src.encode()).hexdigest()
    norm = pinned(module, src, accepted)
    line = census(src)
    out = out_arg(args)
    pos = [x for x in args if not x.startswith('-')]
    if not out:
        raise Refused('no --out: with F4 off the module must not replace the catalog it reads - the catalog step '
                      'replaces it after the pool')
    if pos and os.path.realpath(out) == os.path.realpath(os.path.join(pos[0].rstrip('/'), 'master_catalog.csv')):
        raise Refused(f'--out {out} is the catalog the module reads: with F4 off it must not be replaced here')
    name = os.path.splitext(os.path.basename(module))[0]
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.path.dirname(module)] + [p for p in sys.path if os.path.abspath(p or '.') != here]
    spec = importlib.util.spec_from_file_location(name, module)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    was, px = getattr(mod, NAME, None), getattr(mod, PX, None)
    for k, v in ((NAME, was), (PX, px)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise Refused(f'the module\'s {k} is {v!r}, not a finite number')
    setattr(mod, NAME, math.inf)                        # this process only: F4 at the pool (the catalog step)
    sys.argv = [module] + list(args)
    print(f'FIT-POSITIONS-NIGHT start: module {module} sha1 {sha1} (path-normalized {norm}, pinned); {NAME} {was!r} '
          f'(line {line}) -> inf in this process (F4 at the LST pool); {PX} {px!r}; --out {out}', flush=True)
    mod.main()
    print(f'FIT-POSITIONS-NIGHT done: module sha1 {sha1}; {NAME} inf in this process (the module\'s {was!r}); {PX} '
          f'{px!r}; --out {out}', flush=True)


def main(argv):
    if len(argv) < 2:
        sys.exit('usage: fit_positions_night.py <sublst_fit_positions.py> <the module\'s arguments, --out included>')
    try:
        run(argv[1], argv[2:], os.environ.get(PINS, '').split(','))
    except Refused as e:
        print(f'FIT-POSITIONS-NIGHT REFUSING: {e}', flush=True)
        sys.exit(2)


if __name__ == '__main__':
    main(sys.argv)
