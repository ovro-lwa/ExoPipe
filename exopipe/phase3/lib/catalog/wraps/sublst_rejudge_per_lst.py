"""The 10-minute cumulative merge (production's exopipe_ops sublst_cumulative.py, in place) with its deep-omission drop's
RE-JUDGING gate taken PER LST (Gregg 2026-12-19, R-GREGG-20261219-CUMULATIVE-DROP-PER-LST-SIZE-RULE-APPROVED: "Fine." -
the cumulative 10-minute catalog's drop uses each LST's own size rule), and the detections below the exact elevation floor
left out (R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED: the exact elevation holds for served rows).

    python sublst_rejudge_per_lst.py <sublst_cumulative.py> <build dir> <LST> ...    (env EXOPIPE3_SUBLST_REJUDGE_GATES;
                                                       EXOPIPE3_SUBLST_FLOOR_LIST + EXOPIPE3_SUBLST_FLOOR_SHA256, or neither)

WHAT CHANGES: production's drop (sublst_deep_omission_drop.py, beside the merge script) judges a partial survivor's
remaining single with ONE module value, SIZE_GATE_7_8 = float(P3_SIZE_GATE_7_8 or 1.7) beams, read at import, for every
LST the merge takes - while the 10-minute size rule is per LST (search_sublst.SIZE_RULE_BY_LST: 'envelope' at the LSTs
searched again under the envelope rule, inf there - no fixed gate acts; 'production' at the others, production's 1.7).
Here the merge runs as its own __main__ (its file name, its directory first on sys.path, its argv), with the drop module
loaded first BY PATH from the merge script's directory and its re-judging function _rejudge(L, ...) wrapped: each call
sets the module's SIZE_GATE_7_8 to the gate of ITS LST L (EXOPIPE3_SUBLST_REJUDGE_GATES, JSON {LST: beams as text},
written by the serve step from deep_omission.tenmin_size_gate of each LST) for that call only. Nothing else of either
file changes; the merge imports the drop under its own name and finds this one.

THE BELOW-FLOOR LIST (given: the list beside the grouping's decision table, wraps/builder_grouping.floor_path; its bytes must
have the given sha256). The LST runs' detection tables (pertie_detections, master_catalog, selected_*) still hold the listed
detections - their catalog directories were taken in as they are -, while the grouping and the LST builds dropped them.
filter_rows is wrapped: a listed cand_id leaves the detection tables before the drop's own rule; in every other table (members,
survivors, pages, selections) a row that names one (cand_id, member_cand_id, best_cand_id) REFUSES - that LST run was not built
by the grouping that has the list. finish is wrapped: the list, byte for byte, goes into the build (deep_omission_floor.csv).
The rows left out are printed per LST and table.

CENSUS (refused at load, before the merge writes anything - a production edit that would bypass the per-LST value):
in the drop module, SIZE_GATE_7_8 is assigned exactly once, at module level, from P3_SIZE_GATE_7_8; it is never declared
global, deleted or assigned elsewhere; every read of it is inside _rejudge; _rejudge is defined once at module level with
L as its first parameter, never rebound, and named only as the callee of a call (never stored, passed or decorated). In
the merge script, the drop is imported as `import sublst_deep_omission_drop as OMIT`. With a below-floor list also: in the
drop module, filter_rows(L, R, rel, rows) and finish(B) are each defined once at module level, not decorated and never named
again; in the merge script each is named once, as the callee of an OMIT call. The census reads the source with the standard
library's ast (Python 3.6+); a module that does not parse refuses.

REFUSES (exit status 2, 'REFUSING: ...'): the gates absent, not JSON, not {LST: number} or not exactly the LSTs given
in argv; P3_SIZE_GATE_7_8 set (the per-LST gates replace it; the serve step clears it); a census failure; a call of
_rejudge for an LST without a gate; a below-floor list named without its sha256 (or the reverse), missing, of other bytes or
without the columns cand_id and lst; a listed detection in a source-level table. The gates applied are printed once per LST,
at its first re-judging.

SELF-CONTAINED (stdlib only): the child's `exopipe` can be production's, so this file imports nothing from the branch.
"""
import ast
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import runpy
import sys

DROP = 'sublst_deep_omission_drop'
NAME = 'SIZE_GATE_7_8'
FUNC = '_rejudge'
ENV = 'EXOPIPE3_SUBLST_REJUDGE_GATES'
IMPORT_LINE = 'import sublst_deep_omission_drop as OMIT'
FLOOR_ENV, FLOOR_SHA_ENV = 'EXOPIPE3_SUBLST_FLOOR_LIST', 'EXOPIPE3_SUBLST_FLOOR_SHA256'
FLOOR_COPY = 'deep_omission_floor.csv'                          # the list in the build, beside deep_omission.csv
FLOOR_FUNCS = {'filter_rows': ['L', 'R', 'rel', 'rows'], 'finish': ['B']}      # the drop's functions wrapped, their parameters
DETECTION_TABLES = ('pertie_detections.csv', 'master_catalog.csv')             # and selected_*: a listed row leaves them
ID_COLS = ('cand_id', 'member_cand_id', 'best_cand_id')


def refuse(why):
    sys.stderr.write('REFUSING: %s\n' % why)
    sys.stdout.flush()
    sys.exit(2)


def gates(raw, lsts):
    """{LST: float} of the env value ``raw`` for exactly ``lsts``; Refusal text (str) otherwise."""
    if not raw:
        return '%s is not set - the per-LST re-judging gates are required' % ENV
    try:
        g = json.loads(raw)
    except ValueError as e:
        return '%s is not JSON (%s)' % (ENV, e)
    if not isinstance(g, dict):
        return '%s is not {LST: gate}' % ENV
    out = {}
    for k, v in g.items():
        try:
            x = float(v)
        except (TypeError, ValueError):
            return '%s: gate %r of %s is not a number' % (ENV, v, k)
        if math.isnan(x) or x <= 0:
            return '%s: gate %r of %s is not a positive number of beams' % (ENV, v, k)
        out[k] = x
    if sorted(out) != sorted(set(lsts)):
        return '%s names %s, the merge takes %s' % (ENV, ', '.join(sorted(out)) or 'none', ', '.join(sorted(set(lsts))) or 'none')
    return out


def floor_list(path, sha):
    """(bytes, {cand_id}) of the below-floor list ``path`` with the sha256 ``sha``; None when neither is given; the refusal text
    (str) otherwise."""
    if not path and not sha:
        return None
    if not path or not sha:
        return '%s and %s go together (%r, %r)' % (FLOOR_ENV, FLOOR_SHA_ENV, path, sha)
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError as e:
        return 'the below-floor list %s cannot be read (%s)' % (path, e)
    now = hashlib.sha256(data).hexdigest()
    if now != sha:
        return 'the below-floor list %s has sha256 %s, %s was given' % (path, now[:12], sha[:12])
    rd = csv.DictReader(io.StringIO(data.decode('utf-8'), newline=''))
    if not {'cand_id', 'lst'} <= set(rd.fieldnames or ()):
        return 'the below-floor list %s has no columns cand_id and lst (%s)' % (path, rd.fieldnames)
    return data, {r['cand_id'] for r in rd}


def _parents(tree):
    par = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            par[ch] = node
    return par


def _enclosing_function(node, par):
    while node in par:
        node = par[node]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return node
    return None


def census_drop(src):
    """[problem] of the drop module's source ``src`` (module text): empty when the per-LST wrap holds."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return ['%s does not parse (%s)' % (DROP, e)]
    par, bad = _parents(tree), []
    top_assign = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == NAME
                                                                            for t in n.targets)]
    if len(top_assign) != 1 or len(top_assign[0].targets) != 1:
        bad.append('%s is assigned %d time(s) at module level (one, a single target, expected)' % (NAME, len(top_assign)))
    elif 'P3_SIZE_GATE_7_8' not in ast.dump(top_assign[0].value):
        bad.append('%s is not read from P3_SIZE_GATE_7_8' % NAME)
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == FUNC]
    if len(defs) != 1:
        bad.append('%s is defined %d time(s) at module level (one expected)' % (FUNC, len(defs)))
    elif not defs[0].args.args or defs[0].args.args[0].arg != 'L':
        bad.append('%s does not take the LST L as its first parameter' % FUNC)
    if defs and defs[0].decorator_list:
        bad.append('%s is decorated' % FUNC)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and NAME in node.names:
            bad.append('%s is declared global/nonlocal (line %d)' % (NAME, node.lineno))
        if isinstance(node, ast.Name) and node.id == NAME:
            if isinstance(node.ctx, ast.Load):
                fn = _enclosing_function(node, par)
                if fn is None or getattr(fn, 'name', None) != FUNC:
                    bad.append('%s is read outside %s (line %d)' % (NAME, FUNC, node.lineno))
            elif node not in [t for a in top_assign[:1] for t in a.targets]:
                bad.append('%s is assigned or deleted again (line %d)' % (NAME, node.lineno))
        if isinstance(node, ast.Attribute) and node.attr in (NAME, FUNC):
            bad.append('%s is named as an attribute (line %d)' % (node.attr, node.lineno))
        if isinstance(node, ast.Name) and node.id == FUNC:
            p = par.get(node)
            if not (isinstance(node.ctx, ast.Load) and isinstance(p, ast.Call) and p.func is node):
                bad.append('%s is named other than as the callee of a call (line %d)' % (FUNC, node.lineno))
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in (NAME, FUNC) and node not in defs:
            bad.append('%s is defined again (line %d)' % (node.name, node.lineno))
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name) in (NAME, FUNC) for a in node.names):
            bad.append('%s or %s is bound by an import (line %d)' % (NAME, FUNC, node.lineno))
    return bad


def census_merge(src):
    """[problem] of the merge script's source: it imports the drop under its own name, as OMIT."""
    n = sum(1 for ln in src.splitlines() if ln.strip() == IMPORT_LINE)
    return [] if n == 1 else ['the merge script holds %r %d time(s) (once expected)' % (IMPORT_LINE, n)]


def census_floor(drop_src, merge_src):
    """[problem] of the two sources for the below-floor wraps (module text): empty when both functions can be wrapped and the
    merge reaches each through OMIT once."""
    bad = []
    try:
        drop, merge = ast.parse(drop_src), ast.parse(merge_src)
    except SyntaxError as e:
        return ['%s or the merge script does not parse (%s)' % (DROP, e)]
    par = _parents(merge)
    for name, params in sorted(FLOOR_FUNCS.items()):
        defs = [n for n in drop.body if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(defs) != 1:
            bad.append('%s is defined %d time(s) at module level (one expected)' % (name, len(defs)))
            continue
        a = defs[0].args
        if [x.arg for x in a.args] != params or a.vararg or a.kwarg or a.kwonlyargs or defs[0].decorator_list:
            bad.append('%s does not take exactly (%s), or is decorated' % (name, ', '.join(params)))
        for node in ast.walk(drop):
            if ((isinstance(node, ast.Name) and node.id == name) or (isinstance(node, ast.Attribute) and node.attr == name)
                    or (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name and node is not defs[0])
                    or (isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names)
                    or (isinstance(node, (ast.Import, ast.ImportFrom)) and any((x.asname or x.name) == name for x in node.names))):
                bad.append('%s is named again in the drop module (line %d)' % (name, node.lineno))
        uses = [n for n in ast.walk(merge) if isinstance(n, ast.Attribute) and n.attr == name]
        ok = [n for n in uses if isinstance(n.value, ast.Name) and n.value.id == 'OMIT' and isinstance(par.get(n), ast.Call)
              and par[n].func is n]
        if len(uses) != 1 or len(ok) != 1:
            bad.append('the merge script names %s %d time(s), %d as a call of OMIT.%s (one expected)'
                       % (name, len(uses), len(ok), name))
    return bad


def wrap_floor(mod, data, listed):
    """The drop module ``mod`` with its filter_rows and finish wrapped for the below-floor list (module text)."""
    rows_of, end = mod.filter_rows, mod.finish

    def filter_rows(L, R, rel, rows):
        base = os.path.basename(rel)
        if base in DETECTION_TABLES or base.startswith('selected_'):
            kept = [r for r in rows if r.get('cand_id') not in listed]
            if len(kept) != len(rows):
                print('below the elevation floor: %s of %s: %d row(s) left out (sublst_rejudge_per_lst.py)'
                      % (base, L, len(rows) - len(kept)))
            return rows_of(L, R, rel, kept)
        bad = [r[c] for r in rows for c in ID_COLS if r.get(c) in listed]
        if bad:
            refuse('%s of the %s run %s holds %d detection(s) of the below-floor list (e.g. %s) - it was not built by the '
                   'grouping that has the list' % (rel, L, R, len(bad), ', '.join(bad[:3])))
        return rows_of(L, R, rel, rows)

    def finish(B):
        out = end(B)
        with open(os.path.join(B, FLOOR_COPY), 'wb') as f:
            f.write(data)
        print('below the elevation floor: %d detection(s) listed, the list copied to %s/%s' % (len(listed), B, FLOOR_COPY))
        return out
    filter_rows.__wrapped__, finish.__wrapped__ = rows_of, end
    mod.filter_rows, mod.finish = filter_rows, finish


def load_drop(path, per_lst):
    """The drop module loaded by path as sys.modules[DROP], its _rejudge wrapped with the gates ``per_lst``."""
    spec = importlib.util.spec_from_file_location(DROP, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[DROP] = mod
    spec.loader.exec_module(mod)
    base, orig, told = getattr(mod, NAME), getattr(mod, FUNC), set()

    def _rejudge(L, *a, **k):
        if L not in per_lst:
            refuse('re-judging of LST %r, which has no per-LST gate (%s names %s)' % (L, ENV, ', '.join(sorted(per_lst))))
        setattr(mod, NAME, per_lst[L])
        if L not in told:
            told.add(L)
            print('per-LST re-judging gate of %s: %g beams (sublst_rejudge_per_lst.py; module default %g)'
                  % (L, per_lst[L], base))
        try:
            return orig(L, *a, **k)
        finally:
            setattr(mod, NAME, base)
    _rejudge.__wrapped__ = orig
    setattr(mod, FUNC, _rejudge)
    return mod


def main(argv):
    if len(argv) < 3:
        refuse('usage: sublst_rejudge_per_lst.py <sublst_cumulative.py> <build dir> <LST> ...')
    script, rest = os.path.abspath(argv[1]), argv[2:]
    if os.environ.get('P3_SIZE_GATE_7_8') is not None:
        refuse('P3_SIZE_GATE_7_8 is set (%r) - the per-LST gates of %s replace it' % (os.environ['P3_SIZE_GATE_7_8'], ENV))
    per_lst = gates(os.environ.get(ENV, ''), rest[1:])
    if isinstance(per_lst, str):
        refuse(per_lst)
    floor = floor_list(os.environ.get(FLOOR_ENV, ''), os.environ.get(FLOOR_SHA_ENV, ''))
    if isinstance(floor, str):
        refuse(floor)
    here = os.path.dirname(script)
    drop = os.path.join(here, DROP + '.py')
    for p in (script, drop):
        if not os.path.isfile(p):
            refuse('%s is not a file' % p)
    with open(drop) as f:
        drop_src = f.read()
    with open(script) as f:
        merge_src = f.read()
    bad = census_drop(drop_src) + census_merge(merge_src) + (census_floor(drop_src, merge_src) if floor else [])
    if bad:
        refuse('the per-LST re-judging wrap does not hold on production\'s files (re-port lib/catalog/wraps/'
               'sublst_rejudge_per_lst.py): ' + '; '.join(bad))
    sys.path.insert(0, here)
    mod = load_drop(drop, per_lst)
    if floor:
        wrap_floor(mod, *floor)
    sys.argv = [script] + rest
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main(sys.argv)
