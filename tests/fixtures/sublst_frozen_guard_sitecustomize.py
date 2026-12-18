# FROZEN-CODE IMPORT GUARD (Gregg 2026-10-11, approved: "run each 10-minute LST from a frozen copy of the code taken at its
# launch").  Loaded by every Python process of a frozen 10-minute run: sublst_code_root.sh puts this directory first on PYTHONPATH
# whenever SUBLST_CODE_ROOT names a frozen tree.  The freeze rewrites every code location in the copies; this guard turns any
# location it missed into a REFUSAL instead of a silent split of the run's code version: an import whose module file resolves
# (symlinks followed) into a LIVE code root - /lustre/gh/main/clv15, /lustre/gh/main/exopipe_ops, /lustre/gh/main/exopipe - raises
# FrozenCodeRefusal naming the module and the file - a BaseException, so no `except ImportError` / `except Exception` fallback in
# the code can swallow it and carry on silently - and so does a main script run from a live code root.  Data files are not affected
# (state and reference data stay live by design).  Python 3.6+ (the run's interpreters: 3.6, 3.8, 3.10; system python3).
import os
import sys

_ROOT = os.environ.get('SUBLST_CODE_ROOT', '')
# the LIVE code roots (built, not quoted whole, so the freeze's code-root rewrite R1 never turns this deny-list into the frozen tree)
_LIVE = tuple('/lustre/gh/main/%s/' % _n for _n in ('clv15', 'exopipe_ops', 'exopipe'))


class FrozenCodeRefusal(BaseException):
    """a frozen-code run reached live code: not an ImportError, so permissive fallbacks cannot swallow it"""


def _live(path):
    if not path or path in ('built-in', 'frozen'):
        return False
    try:
        p = os.path.realpath(path)
    except Exception:
        return False
    return p.startswith(_LIVE)


class FrozenCodeGuard(object):
    """meta-path finder placed first: asks the other finders, and REFUSES a spec whose file is live code"""

    def __init__(self, root):
        self.root = root
        self.main_checked = False

    def _check_main(self):
        m = sys.modules.get('__main__')
        f = getattr(m, '__file__', None) or (sys.argv[0] if getattr(sys, 'argv', None) else '')
        if not f:
            return             # start-up imports (usercustomize ...) come before the main script is known: check later
        self.main_checked = True
        # '<stdin>' / '<string>' (a heredoc or -c program: Python 3.6 names the main script '<stdin>') is code carried by the frozen
        # script that runs it, never a file - 2026-10-12: 11h's job builder ($PY6 - <<'PYJ') was refused as live 'exopipe_ops/<stdin>'
        if f not in ('-c', '-') and not f.startswith('<') and _live(os.path.abspath(f)):
            raise FrozenCodeRefusal('REFUSING (frozen-code run, SUBLST_CODE_ROOT=%s): the main script %s is LIVE code' % (self.root, f))

    def find_spec(self, name, path=None, target=None):
        if not self.main_checked:
            self._check_main()
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, 'find_spec'):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is None:
                continue
            locs = list(spec.submodule_search_locations or [])
            bad = [x for x in [spec.origin] + locs if _live(x)]
            if bad:
                msg = 'REFUSING (frozen-code run, SUBLST_CODE_ROOT=%s): module %s resolves to LIVE code %s' % (self.root, name, bad[0])
                sys.stderr.write(msg + '\n')
                raise FrozenCodeRefusal(msg)
            return spec
        return None


if _ROOT:
    if not os.path.isfile(os.path.join(_ROOT, 'MANIFEST.sha256')):
        raise SystemExit('REFUSING (frozen-code guard): SUBLST_CODE_ROOT=%s holds no MANIFEST.sha256 - not a frozen tree' % _ROOT)
    sys.meta_path.insert(0, FrozenCodeGuard(_ROOT))

# chain to any other sitecustomize on the path (none in the run's environments on 2026-10-11; kept for safety)
try:
    import importlib.machinery as _m
    _here = os.path.dirname(os.path.abspath(__file__))
    _spec = _m.PathFinder.find_spec('sitecustomize', [p for p in sys.path if p and os.path.abspath(p) != _here])
    if _spec is not None and _spec.origin and os.path.abspath(_spec.origin) != os.path.abspath(__file__):
        _code = compile(open(_spec.origin).read(), _spec.origin, 'exec')
        exec(_code, {'__name__': 'sitecustomize', '__file__': _spec.origin})
except SystemExit:
    raise
except Exception:
    pass
