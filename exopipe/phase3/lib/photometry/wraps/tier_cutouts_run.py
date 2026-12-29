"""Production's tier cutout tool (exopipe_ops photometry_tier_cutouts_20261025.py, in place) on the deep run's present directory.

    python tier_cutouts_run.py <photometry_tier_cutouts_20261025.py> <deep run directory> <the tool's own arguments>

WHY: the tool names the deep run's real directory by a literal, DEEP = '/fast/gh/main/phase3/Run_P3S5'. `serve --tier deep
--stages convert` moves that directory into the run's work directory (lib/serve/versions.py), where every other reader of the
run follows it (versions.reads).

WHAT CHANGES, in this process only: DEEP is the directory given. Everything else of the tool runs as it is.

REFUSES (exit 2, 'TIER-CUTOUTS-RUN REFUSING: ...'): the line of the literal does not occur exactly once, DEEP is assigned
anywhere else, or the directory given is none.

Stdlib only: the child's `exopipe` is production's."""
import hashlib
import os
import re
import sys
import types

LINE = re.compile(r"^DEEP = '[^'\n]*'", re.M)


class Refused(RuntimeError):
    pass


def patch(src, deep):
    """The tool's source with DEEP the directory ``deep``; Refused unless its literal line is there once and alone."""
    n, all_ = len(LINE.findall(src)), len(re.findall(r'\bDEEP\s*=(?!=)', src))
    if (n, all_) != (1, 1):
        raise Refused(f"the tool is not the one this patch was written for: {n} line(s) DEEP = '...' and {all_} assignment(s) of "
                      f'DEEP (one of each expected) - check lib/photometry/wraps/tier_cutouts_run.py again')
    return LINE.sub(lambda m: f'DEEP = {deep!r}', src)


def run(tool, deep, args):
    """Run the patched tool as __main__ (its file name, its directory first on sys.path, sys.argv = [tool] + args)."""
    tool = os.path.abspath(tool)
    if not os.path.isdir(deep):
        raise Refused(f'no deep run directory {deep}')
    with open(tool) as f:
        src = f.read()
    patched = patch(src, deep)
    print(f'TIER-CUTOUTS-RUN start: {tool} sha1 {hashlib.sha1(src.encode()).hexdigest()}, DEEP = {deep}', flush=True)
    mod = types.ModuleType('__main__')
    mod.__file__ = tool
    mod.__dict__['__builtins__'] = __builtins__
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.path.dirname(tool)] + [p for p in sys.path if os.path.abspath(p or '.') != here]
    sys.argv = [tool] + list(args)
    sys.modules['__main__'] = mod
    exec(compile(patched, tool, 'exec'), mod.__dict__)


def main(argv):
    if len(argv) < 3:
        sys.exit('usage: tier_cutouts_run.py <photometry_tier_cutouts_20261025.py> <deep run directory> <arguments of the tool>')
    try:
        run(argv[1], argv[2], argv[3:])
    except Refused as e:
        print('TIER-CUTOUTS-RUN REFUSING: %s' % e, flush=True)
        sys.exit(2)


if __name__ == '__main__':
    main(sys.argv)
