"""A built review page saved to node-local disk and loaded by a fresh process: the crash replacement of a page backend
(two_port, 2026-12-01: "There should be no downtime").

A page is classify_transients.py hosted unchanged: its module instance, imported under a name of its own, whose main() built
the App (Handler.app), filled the module's data globals (LOCOFF, DETXM, ...) and set App's class attributes (TITLE, SIBLINGS,
the cross-tier index XT, ...). save() writes, after a build, one file of two pickles: the META (the entry, the listener, the
module name, the md5 of the page code and of every project module the process imported, the page's build times) and the STATE
(the module's data globals, App's and Handler's class attributes - the App instance among them - and every object they reach).
Objects are pickled by value except: a module by its name (imported again on load; the page module itself is the one being
loaded), a lock as a new unlocked lock, functions and classes by their qualified name (pickle's own rule: the page module's
by the page module's name, registered before the state is read).

load() is what a fresh backend does in place of the build: it checks every md5 of the META against the files on disk (a code
change since the save refuses the load: StateRefused, and the page is built instead), imports the page module under its saved
name (its top-level code only, not main()), reads the STATE into it, and returns the page. A load reads no review folder,
catalog or index: those were read by the build whose state it is. Its result is checked by the caller (two_port: the page's
main path answers 200 on each listener) before it serves.

The file is written to a temporary name and renamed (atomic), on node-local disk (two_port's --state-dir; never Lustre)."""
import copyreg
import hashlib
import importlib
import importlib.util
import os
import pickle
import sys
import threading
import time
import types

FORMAT = 1
_LOCK = type(threading.Lock())
_RLOCK = type(threading.RLock())


class StateRefused(RuntimeError):
    """A saved page that cannot be loaded (another format, code changed since the save, a missing file): build it instead."""


# The reconstructors are the standard library's own (a backend unbinds this package's name, so nothing of it may be named in
# a saved page): importlib.import_module returns the module already in sys.modules - the page module is registered there
# before its state is read - and imports any other; a lock is made new and unlocked.
def _reduce_module(m):
    return importlib.import_module, (m.__name__,)


def _reduce_lock(_x):
    return threading.Lock, ()


def _reduce_rlock(_x):
    return threading.RLock, ()


def _table():
    t = copyreg.dispatch_table.copy()
    t[types.ModuleType] = _reduce_module
    t[_LOCK] = _reduce_lock
    t[_RLOCK] = _reduce_rlock
    return t


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _data(ns, skip_functions=True):
    """The data of a namespace: every name but dunders, modules, classes and functions (which the import re-creates)."""
    out = {}
    for k, v in ns.items():
        if k.startswith('__') and k.endswith('__'):
            continue
        if isinstance(v, (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType, staticmethod, classmethod,
                          property)):
            continue
        out[k] = v
    return out


def save(path, mod, meta):
    """Write the page whose module is ``mod`` to ``path`` (atomic). ``meta``: what load() checks and returns - at least
    'code' (the page code's path) and 'helpers' ({module name: [path, md5]}); 'module' and the code md5 are added here.
    Returns {'bytes', 'save_s'}."""
    t = time.time()
    meta = dict(meta, format=FORMAT, module=mod.__name__, code_md5=md5_file(meta['code']), saved=time.time())
    state = {'globals': _data(vars(mod)), 'App': _data(vars(mod.App)), 'Handler': _data(vars(mod.Handler))}
    tmp = f'{path}.part{os.getpid()}'
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    try:
        with open(tmp, 'wb') as f:
            pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
            p = pickle.Pickler(f, protocol=pickle.HIGHEST_PROTOCOL)
            p.dispatch_table = _table()
            p.dump(state)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return {'bytes': os.path.getsize(path), 'save_s': round(time.time() - t, 2)}


def read_meta(path):
    with open(path, 'rb') as f:
        meta = pickle.load(f)
    if not isinstance(meta, dict) or meta.get('format') != FORMAT:
        raise StateRefused(f'{path}: not a saved page of format {FORMAT}')
    return meta


def code_changed(meta):
    """What of the page's code differs from the save (its file or a project module it imported), or None."""
    try:
        if md5_file(meta['code']) != meta['code_md5']:
            return f'the page code {meta["code"]} changed since the save'
        for name, (p, h) in sorted((meta.get('helpers') or {}).items()):
            if md5_file(p) != h:
                return f'module {name} ({p}) changed since the save'
    except OSError as exc:
        return f'a file of the page\'s code cannot be read: {exc}'
    return None


def load(path, env_use, prepare, extra_path=()):
    """(meta, module) of the page saved at ``path``, loaded in this process: env_use(env) is the context that applies the
    page's environment (two_port's _ENV.use); prepare(module, code) is called after the import and before the state is read
    (what a build does between them: the server stub, the page-index guard). The module is registered in sys.modules under
    its saved name. StateRefused when it cannot be loaded."""
    t = time.time()
    meta = read_meta(path)
    why = code_changed(meta)
    if why:
        raise StateRefused(f'{path}: {why}')
    name, code = meta['module'], meta['code']
    if name in sys.modules:
        raise StateRefused(f'{path}: module {name} is already loaded in this process')
    spec = importlib.util.spec_from_file_location(name, code)
    mod = importlib.util.module_from_spec(spec)
    cdir = os.path.dirname(os.path.abspath(code))
    added = [d for d in [cdir] + list(extra_path) if d not in sys.path]
    for d in reversed(added):
        sys.path.insert(0, d)
    sys.modules[name] = mod
    ok = False
    try:
        with env_use(meta.get('env') or {}):
            spec.loader.exec_module(mod)
            prepare(mod, code)
            with open(path, 'rb') as f:
                pickle.load(f)                                # the META again
                state = pickle.load(f)
        vars(mod).update(state['globals'])
        for k, v in state['App'].items():
            setattr(mod.App, k, v)
        for k, v in state['Handler'].items():
            setattr(mod.Handler, k, v)
        if getattr(mod.Handler, 'app', None) is None:
            raise StateRefused(f'{path}: loaded, but its Handler has no app')
        ok = True
    except StateRefused:
        raise
    except Exception as exc:                                  # noqa: BLE001 - any failure: build the page instead
        raise StateRefused(f'{path}: {type(exc).__name__}: {exc}') from None
    finally:
        for d in added:
            try:
                sys.path.remove(d)
            except ValueError:
                pass
        if not ok:
            sys.modules.pop(name, None)
    meta['load_s'] = round(time.time() - t, 2)
    return meta, mod
