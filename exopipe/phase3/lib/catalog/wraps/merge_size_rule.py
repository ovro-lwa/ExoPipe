"""Production's merge gate (exopipe_ops p3s3_merge.py, in place) for a catalog whose Stokes I and Stokes V attempts were each
searched under a size product of their own (config SIZE_ENVELOPE / SIZE_ENVELOPE_V of search_detect and search_sublst;
R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS (5)).

    python merge_size_rule.py <p3s3_merge.py> <md5 of Stokes I's product> <md5 of Stokes V's[,<md5>...]> <the script's own arguments>

WHY: the script joins the published attempts only when all share one key (rule, product md5, record version, Full-band size
test: its _size_rule_of), so it refuses every catalog of both Stokes once Stokes V has a product of its own.

WHAT CHANGES: _size_rule_of(a) is replaced, in this process only. An attempt under the product of its own Stokes gets the
script's key with the md5 replaced by a common word; one under any other product REFUSES, naming it and the md5s. Stokes V's may be
several, separated by commas: the configured product and, in the deep tier, the superseded ones whose attempts the catalog's check
judges again (search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN). The rule, the
record version and the Full-band test stay in the key, so the script's own refusal still holds them equal over all attempts.
Everything else is the script's: it runs as __main__ under its own name, and its exit status and messages pass through.

The callers (deep_chain's merge stage, tier_sublst.st_merge: size_rule.merge_command) come here only for a catalog of two
products, and hand over the md5s size_rule.one_rule_of has just read from the attempts. With one product they run the script itself.

REFUSES (exit 2, 'MERGE-SIZE-RULE REFUSING: ...') before the script runs: arguments that are not two md5s; a script whose
_size_rule_of is not defined once, at module level, as def _size_rule_of(a), or is used other than by calling it.

SELF-CONTAINED (stdlib only, Python 3.6): the child's interpreter can be production's.
"""
import ast
import os
import re
import sys
import types

FUNC = '_size_rule_of'
COMMON = 'each Stokes under its own product'


class Refused(Exception):
    pass


def split(src, path):
    """The script as two modules, (up to and with def _size_rule_of(a), the rest). Refused when the replacement would not hold."""
    tree = ast.parse(src, path)
    at = [i for i, st in enumerate(tree.body) if isinstance(st, ast.FunctionDef) and st.name == FUNC]
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    named = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == FUNC]
    again = [n for n in ast.walk(tree) if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == FUNC)
             or (isinstance(n, (ast.Global, ast.Nonlocal)) and FUNC in n.names)]
    if len(at) != 1 or len(again) != 1 or [a.arg for a in tree.body[at[0]].args.args] != ['a'] or not named \
            or not all(id(n) in called for n in named):
        raise Refused('%s: %s is not defined once at module level as def %s(a) and only called: check '
                      'lib/catalog/wraps/merge_size_rule.py against the script' % (path, FUNC, FUNC))
    first, rest = ast.parse('', path), ast.parse('', path)
    first.body, rest.body = tree.body[:at[0] + 1], tree.body[at[0] + 1:]
    return first, rest


def per_stokes(orig, md5):
    """The script's _size_rule_of with the products judged per Stokes; ``md5`` = {'I': (md5,), 'V': (md5, ...)}."""
    def _size_rule_of(a):
        key = orig(a)
        if key[0] != 'envelope':                      # production's fixed rule has no product: the script judges the mix
            return key
        if key[1] not in md5.get(a['stokes'], ()):
            sys.exit('merge gate: REFUSED - %s/%s was searched under the size product %s; the catalog\'s are %s in Stokes I and '
                     '%s in Stokes V - one product per Stokes: re-search the cell - REFUSING'
                     % (a['cell'], a['stokes'], key[1], ' or '.join(md5['I']), ' or '.join(md5['V'])))
        return (key[0], COMMON) + tuple(key[2:])
    return _size_rule_of


def main(argv):
    try:
        if len(argv) < 4 or not re.match(r'[0-9a-f]{32}$', argv[2]) or not re.match(r'[0-9a-f]{32}(,[0-9a-f]{32})*$', argv[3]):
            raise Refused('usage: merge_size_rule.py <p3s3_merge.py> <md5 of Stokes I> <md5 of Stokes V[,md5...]> [run directory], not %s'
                          % (argv[1:],))
        script = os.path.abspath(argv[1])
        with open(script) as f:
            first, rest = split(f.read(), script)
    except (Refused, OSError, SyntaxError) as e:
        print('MERGE-SIZE-RULE REFUSING: %s' % e, flush=True)
        sys.exit(2)
    mod = types.ModuleType('__main__')
    mod.__file__ = script
    sys.modules['__main__'] = mod
    sys.path[0] = os.path.dirname(script)
    sys.argv = [script] + argv[4:]
    print('MERGE-SIZE-RULE: %s, Stokes I under the size product %s, Stokes V under %s' % (script, argv[2], argv[3]), flush=True)
    exec(compile(first, script, 'exec'), mod.__dict__)
    setattr(mod, FUNC, per_stokes(getattr(mod, FUNC), {'I': (argv[2],), 'V': tuple(argv[3].split(','))}))
    exec(compile(rest, script, 'exec'), mod.__dict__)


if __name__ == '__main__':
    main(sys.argv)
