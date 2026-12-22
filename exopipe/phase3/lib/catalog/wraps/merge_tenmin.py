"""Production's merge gate (exopipe_ops p3s3_merge.py, in place) for the 10-MINUTE tier, without its staleness gate.

    P3_CADENCE=10min python merge_tenmin.py <p3s3_merge.py> <run dir>
    P3_CADENCE=10min python merge_tenmin.py <merge_size_rule.py> <p3s3_merge.py> <md5 of Stokes I> <md5 of Stokes V> <run dir>

The second form: a catalog whose Stokes I and Stokes V were each searched under a size product of their own. The runner of that
catalog (wraps/merge_size_rule.py, its own arguments) runs the module, and gets its source with the one line replaced.

WHY: the merge refuses a whole attempt that searched a night data_decisions.csv excludes now, and drops the cell's search
marker (exopipe_ops p3s3_stale_exclusions.py, 2026-09-06). That rule was made for the deep tier. A 10-minute attempt holds
every night of an LST and band; a night excluded since its search loses its own rows only, in the conformance step, and the
attempt stays (config catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH, the one place of that decision; lib/catalog/
excluded_since.py). Production's gate never fired on a 10-minute attempt: it asked the list, which is by night, for a window's
date ('2025-09-13T02'; clv15 fix_ledger FINDING-20261222-EXCLUSION-TEST-NEVER-MATCHES-10-MINUTE-WINDOW-DATES). The corrected
exclusion test takes the window's night, so from the day the merge imports it the gate would refuse whole 10-minute attempts.

WHAT CHANGES: one line, in this process only: `_stale = stale_attempts(atts)` becomes an empty list. Every other gate of the
merge runs as it is.

REFUSES (exit 2, 'MERGE-10MIN REFUSING: ...'): P3_CADENCE is not '10min' (a deep merge keeps its gate); the line does not
occur exactly once; stale_attempts or `_stale = ` is named anywhere else in the module's code (comments left out).

Machine lines (stdout): 'MERGE-10MIN start: ...' before the module runs, 'MERGE-10MIN done: ...' after it. The module's exit
status passes through.

SELF-CONTAINED (stdlib only, Python 3.6): the child's interpreter and `exopipe` can be production's.
"""
import hashlib
import io
import os
import sys
import tokenize
import types

CADENCE = '10min'
BY_STOKES = 'merge_size_rule.py'
OLD = '_stale = stale_attempts(atts)\n'
NEW = '_stale = []   # EXOPIPE3 MERGE-10MIN: a night excluded since the search loses its own rows, in the conformance\n'
CENSUS = {'stale_attempts': 2, '_stale = ': 1}              # the import and this line; this line


class Refused(RuntimeError):
    pass


def code_text(src):
    """The source with every comment taken out (as conform_noise.code_text: a `#` inside a string is no comment)."""
    lines = io.StringIO(src).readlines()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                ln = lines[row - 1]
                lines[row - 1] = ln[:col] + ('\n' if ln.endswith('\n') else '')
    except (tokenize.TokenError, SyntaxError) as e:
        raise Refused('the module does not tokenize (%s)' % e)
    return ''.join(lines)


def patch(src):
    """The module's source with the one line replaced; Refused unless the census holds."""
    bad = []
    if src.count(OLD) != 1:
        bad.append('%r occurs %d times (once expected)' % (OLD.strip(), src.count(OLD)))
    code = code_text(src)
    for tok, want in CENSUS.items():
        if code.count(tok) != want:
            bad.append('%r occurs %d times in the code (%d expected)' % (tok, code.count(tok), want))
    if bad:
        raise Refused('the module is not the one this patch was written for - ' + '; '.join(bad)
                      + ' - check lib/catalog/wraps/merge_tenmin.py again')
    return src.replace(OLD, NEW)


def start(module, src):
    """The patched source, the start line printed."""
    new = patch(src)
    print('MERGE-10MIN start: %s sha1 %s, without the staleness gate' % (module, hashlib.sha1(src.encode()).hexdigest()),
          flush=True)
    return new


def run(module, args):
    """Run the patched module as __main__ (its file name, its directory first on sys.path, sys.argv = [module] + args)."""
    module = os.path.abspath(module)
    with open(module) as f:
        src = f.read()
    patched = start(module, src)
    mod = types.ModuleType('__main__')
    mod.__file__ = module
    mod.__dict__['__builtins__'] = __builtins__
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.path.dirname(module)] + [p for p in sys.path if os.path.abspath(p or '.') != here]
    sys.argv = [module] + list(args)
    sys.modules['__main__'] = mod                           # its process-pool workers find its functions there
    exec(compile(patched, module, 'exec'), mod.__dict__)


def run_by_stokes(runner, args):
    """Run merge_size_rule.py's main: its split() gets the module's source with the one line replaced."""
    mod = types.ModuleType(BY_STOKES[:-3])
    mod.__file__ = runner
    with open(runner) as f:
        exec(compile(f.read(), runner, 'exec'), mod.__dict__)
    split = mod.split
    mod.split = lambda src, path: split(start(path, src), path)
    mod.main([runner] + list(args))


def main(argv):
    by_stokes = os.path.basename(argv[1] if len(argv) > 1 else '') == BY_STOKES
    if len(argv) != (6 if by_stokes else 3):
        sys.exit('usage: P3_CADENCE=10min merge_tenmin.py [merge_size_rule.py] <p3s3_merge.py> [<md5 I> <md5 V>] <run dir>')
    cadence = os.environ.get('P3_CADENCE')
    try:
        if cadence != CADENCE:
            raise Refused('P3_CADENCE is %r, not %r: only the 10-minute tier runs without the staleness gate' % (cadence, CADENCE))
        (run_by_stokes if by_stokes else run)(argv[1], argv[2:])
        print('MERGE-10MIN done: the staleness gate was off (a night excluded since the search loses its own rows, in the '
              'conformance)', flush=True)
    except Refused as e:
        print('MERGE-10MIN REFUSING: %s' % e, flush=True)
        sys.exit(2)


if __name__ == '__main__':
    main(sys.argv)
