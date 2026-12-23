"""Production's served 10-minute content test (exopipe_ops sublst_reserve_test_served.py, in place) with its tier-rule-3 check
(C) honoring the deep omission's KEEP, as v2's tier rule 3 does (review of PR 295, 2026-12-22, blocker 1).

    python sublst_reserve_test_served_keep.py <sublst_reserve_test_served.py> RUN_COPY LISTING [--old-lsts '...']
        env EXOPIPE3_SERVED_KEEP_TABLE (the run's own deep_omission.csv) + EXOPIPE3_SERVED_KEEP_SHA256, or
            EXOPIPE3_SERVED_KEEP_PROBLEM (why the run's record cannot be used)

WHAT CHANGES: check C fails every member detection of a cell the deep search refused (phase3_tier_rules.deep_search_refused,
the tier-rule-3 pin) - also a cell the deep omission KEEPS (R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-HOLD-
RELEASED "pass both = keep"), so a served build that applies the KEEP would fail it. Here the script runs as its own
__main__ (its file name, its argv) with sys.modules['phase3_tier_rules'] set first to the real module whose
deep_search_refused alone is replaced: a refusal stands unless the run's own decision table (the copy deep_omission.csv,
checked against the sha256 the serve step read from the build's record: tenmin_removals.BuildOmission) keeps the cell -
every row KEEP, the pin's gate judged, the table's tag at or after the pin's attempt and within 24 h (omission_keep.py,
beside this file, loaded by path). A refusal that stands returns '<gate>; <why the omission does not keep it>'. Nothing
else of the script changes; flux_scale_failed (tier rule 4) and checks D1-D4 are production's.

CENSUS (refused before the script runs): the script imports phase3_tier_rules exactly once, as `from phase3_tier_rules
import ...` naming deep_search_refused unaliased; deep_search_refused is never bound, deleted or named as an attribute
elsewhere and is named only as the callee of a call (at least one call). The directories the script itself puts first on
sys.path (its sys.path.insert(0, '<literal>') calls, applied in order) are where the real module is imported from.

REFUSES (exit status 2, 'REFUSING: ...'): neither the table nor a problem given; the table's sha256 not the given one; a
census failure; the real module without deep_search_published. With EXOPIPE3_SERVED_KEEP_PROBLEM no refusal is kept (each
names the problem): production's behavior, fail closed.

SELF-CONTAINED (stdlib only, Python 3.6): the child's interpreter can be production's."""
import ast
import atexit
import importlib
import importlib.util
import os
import runpy
import sys
import types

MOD = 'phase3_tier_rules'
FUNC = 'deep_search_refused'
ENV_TABLE, ENV_SHA, ENV_PROBLEM = 'EXOPIPE3_SERVED_KEEP_TABLE', 'EXOPIPE3_SERVED_KEEP_SHA256', 'EXOPIPE3_SERVED_KEEP_PROBLEM'


def refuse(why):
    sys.stderr.write('REFUSING: %s\n' % why)
    sys.stdout.flush()
    sys.exit(2)


def census(src):
    """([problem], [sys.path.insert(0, literal) paths in source order]) of the served test's source ``src``."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return ['the served test does not parse (%s)' % e], []
    par = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            par[ch] = node
    bad, paths, imports, calls = [], [], [], 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name == MOD or a.name.startswith(MOD + '.') for a in node.names):
            bad.append('%s is imported as a module (line %d)' % (MOD, node.lineno))
        if isinstance(node, ast.ImportFrom):
            if node.module == MOD:
                imports.append(node)
                if not any(a.name == FUNC and a.asname is None for a in node.names):
                    bad.append('the import of %s does not name %s unaliased (line %d)' % (MOD, FUNC, node.lineno))
            elif any((a.asname or a.name) == FUNC for a in node.names):
                bad.append('%s is bound by another import (line %d)' % (FUNC, node.lineno))
        if isinstance(node, ast.Name) and node.id == FUNC:
            p = par.get(node)
            if isinstance(node.ctx, ast.Load) and isinstance(p, ast.Call) and p.func is node:
                calls += 1
            else:
                bad.append('%s is named other than as the callee of a call (line %d)' % (FUNC, node.lineno))
        if isinstance(node, ast.Attribute) and node.attr == FUNC:
            bad.append('%s is named as an attribute (line %d)' % (FUNC, node.lineno))
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal)) and \
                FUNC in ([node.name] if hasattr(node, 'name') else node.names):
            bad.append('%s is defined or declared again (line %d)' % (FUNC, node.lineno))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'insert' \
                and ast.dump(node.func.value) == ast.dump(ast.parse('sys.path', mode='eval').body) and len(node.args) == 2:
            a0, a1 = node.args
            lit = getattr(a1, 's', getattr(a1, 'value', None))
            if getattr(a0, 'n', getattr(a0, 'value', None)) == 0 and isinstance(lit, str):
                paths.append((node.lineno, node.col_offset, lit))
    if len(imports) != 1:
        bad.append('%s is imported %d time(s) by from-import (once expected)' % (MOD, len(imports)))
    if not calls:
        bad.append('%s is never called' % FUNC)
    return bad, [p for _l, _c, p in sorted(paths)]


def load_keep():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location('exopipe3_omission_keep', os.path.join(here, 'omission_keep.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def install(real, kt, problem, OK):
    """sys.modules[MOD] = a copy of ``real`` whose deep_search_refused honors the KEEP of ``kt`` (or names ``problem``)."""
    orig, pub, count = real.deep_search_refused, {}, {'refused': 0, 'kept': 0}

    def deep_search_refused(lst, night, band, S):
        g = orig(lst, night, band, S)
        if not g:
            return g
        count['refused'] += 1
        if problem:
            return '%s; deep omission %s' % (g, problem)
        if not pub:
            pub.update(real.deep_search_published())
        keep, note = kt.keeps((lst, band, night, S), g, OK.pin_attempt(pub, lst, band, S))
        if keep:
            count['kept'] += 1
            return ''
        return '%s; %s' % (g, note)
    deep_search_refused.__wrapped__ = orig
    proxy = types.ModuleType(MOD)
    proxy.__dict__.update({k: v for k, v in vars(real).items() if k not in ('__name__', '__spec__', '__loader__')})
    proxy.deep_search_refused = deep_search_refused
    sys.modules[MOD] = proxy
    atexit.register(lambda: print('KEEP-WRAP: %d deep-refused detection lookups of check C, %d kept by the deep omission'
                                  % (count['refused'], count['kept'])))
    return proxy


def main(argv):
    if len(argv) < 2:
        refuse('usage: sublst_reserve_test_served_keep.py <sublst_reserve_test_served.py> RUN_COPY LISTING [...]')
    script, rest = os.path.abspath(argv[1]), argv[2:]
    if not os.path.isfile(script):
        refuse('%s is not a file' % script)
    table, sha, problem = (os.environ.get(k, '').strip() for k in (ENV_TABLE, ENV_SHA, ENV_PROBLEM))
    if not problem and not (table and sha):
        refuse('neither %s + %s nor %s is set (the run\'s deep-omission record)' % (ENV_TABLE, ENV_SHA, ENV_PROBLEM))
    with open(script) as f:
        bad, paths = census(f.read())
    if bad:
        refuse('the KEEP wrap does not hold on production\'s served test (re-port lib/catalog/wraps/'
               'sublst_reserve_test_served_keep.py): ' + '; '.join(bad))
    OK = load_keep()
    kt = None
    if not problem:
        kt = OK.KeepTable(table, sha)
        if kt.problem is not None:
            refuse(kt.problem)
    for p in paths:
        sys.path.insert(0, p)
    real = importlib.import_module(MOD)
    if not callable(getattr(real, 'deep_search_published', None)):
        refuse('%s (%s) has no deep_search_published' % (MOD, getattr(real, '__file__', '?')))
    install(real, kt, problem, OK)
    print('KEEP-WRAP: check C tier rule 3 honors the deep omission\'s KEEP: %s' %
          (('table %s' % kt.ref()) if kt else 'NO record (%s): every refusal stands' % problem))
    sys.argv = [script] + rest
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main(sys.argv)
