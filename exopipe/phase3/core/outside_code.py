"""The outside programs v2 may run, pinned to the reviewed versions.

Phase 3 still runs programs that are not in this repository: catalog, search, photometry and frame scripts in exopipe_ops and
clv15, and the modules they import from the production checkout. They find each other by fixed paths, so a copy in this
repository would still load its neighbors from outside. Instead, config/outside_code_pins.json names each of these programs
and every module it can import, with the sha1 of the reviewed version. ONE rule: when any listed file on disk is another
version, v2 refuses, whichever of them the work at hand would load (a program behind a wrapper and a module that only a worker
process imports leave no trace that could be judged). The whole list is compared with the disk

- before each program that core/legacy.run or a serve script starts, a search's engine included, so no time is spent on it;
- before a search publishes or ships (lib/search/deep_step.py, tier_sublst.py, tier_snapshot.py);
- when a unit ends done or no-input in a process that used outside code (core/record.UnitRecord), together with the versions
  that the process and its children say they executed: a unit that ran a version which was put back meanwhile is refused, and
  so is the rest of that run. A unit without outside code (a report, an email) is not held up.

Such a refusal stops the step (runner.cell_refusals): a changed file is no property of a cell, so no cell is left out for it. A
list or a program that cannot be read is tried again for some seconds first.

A program that lies in the listed directories and that neither the list nor its second part, ``not_checked``, names is not
started (seen are the program itself and the arguments that are absolute paths; not ``--option=/path``, the environment, the text
of ``-c`` or a linked folder). ``not_checked`` names, with the reason, the programs v2 may start in any version: page builders, servers and status tools
(they show results, they do not decide what enters them) and what has a check of its own. The third part, ``not_started``, names
programs that only appear in a text or a guard.

Changing an outside program: ``python -m exopipe.phase3.core.outside_code --accept LISTED_FILE=NEW_FILE`` adds the new version
beside the present one; that commit is reviewed and merged, then the file is installed. A job reads the list of the code tree it
runs from: install only when the backlog feeder and every running job are on a tree with the new list, else they refuse from then
on. ``--write`` later reduces the list to the versions on disk and adds modules that listed programs import and the list lacks.
Without an option the command prints what differs, what is missing, and every program that v2 or a listed program names and neither
part has. A listed file that does not exist is not judged here: the step that needs it refuses."""
import ast
import functools
import hashlib
import json
import os
import re
import time

NAME = 'config/outside_code_pins.json'         # in every refusal: runner.cell_refusals knows them by it
PINS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'outside_code_pins.json')
_SEEN = {}                                      # path -> (inode, size, mtime, ctime, sha1): each version is read once per process


def _sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def _on_disk(path):
    """The sha1 of the file, or None when there is none."""
    try:
        st = os.stat(path)
        key = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if _SEEN.get(path, ())[:4] != key:
            seen = key + (_sha1(path),)
            if time.time() - max(st.st_mtime, st.st_ctime) < 60:    # Lustre keeps whole seconds, by the writing node's clock: a
                return seen[4]                                      # second edit may leave the times as they are - read it again
            _SEEN[path] = seen
        return _SEEN[path][4]
    except FileNotFoundError:
        return None


@functools.lru_cache(maxsize=None)
def pins():
    """{absolute path: (sha1 of each reviewed version, ...)} of config/outside_code_pins.json. An unreadable or malformed list
    raises: no pin is ever dropped in silence."""
    with open(PINS_FILE) as f:
        d = json.load(f)
    out = {}
    for root, files in d['roots'].items():
        for rel, hs in files.items():
            hs = tuple([hs] if isinstance(hs, str) else hs)
            if not root.startswith('/') or not hs or any(len(h) != 40 or set(h) - set('0123456789abcdef') for h in hs):
                raise ValueError(f'{PINS_FILE}: bad entry {root} {rel}: {hs!r}')
            out[os.path.join(root, rel)] = hs
    if not out:
        raise ValueError(f'{PINS_FILE} names no file')
    return out


def not_checked():
    """{absolute path of a program, or of a folder with '/' at its end: why v2 may start it in any version}."""
    with open(PINS_FILE) as f:
        d = json.load(f).get('not_checked', {})
    return {os.path.join(root, rel): why for root, files in d.items() for rel, why in files.items()}


def _repo():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + '/'


def unknown(paths):
    """Those of ``paths`` that are programs (.py, .sh) in the listed directories, outside this repository, and in no part of the
    list."""
    with open(PINS_FILE) as f:
        roots = tuple(r + '/' for r in json.load(f)['roots'])
    skip = tuple(not_checked())
    ps = sorted({os.path.abspath(p) for p in paths if str(p).endswith(('.py', '.sh'))})
    return [p for p in ps if p.startswith(roots) and not p.startswith(_repo()) and p not in pins()
            and not any(p == s or (s.endswith('/') and p.startswith(s)) for s in skip)]


def differing(loaded=None):
    """[text] for each listed file whose version on disk is not a reviewed one, and for each file of ``loaded`` ({path: the
    hash it was executed with: sha1, its first 12 digits, or 'mixed:<h1>,<h2>'}) that ran in another version."""
    out = []
    for path, want in sorted(pins().items()):
        now = _on_disk(path)
        if now is not None and now not in want:
            out.append(f'{path} is {now[:12]}, reviewed {" or ".join(h[:12] for h in want)}')
    for path, ran in sorted((loaded or {}).items()):
        want = pins().get(os.path.abspath(path)) if path else None
        if want is None:
            continue
        parts = str(ran)[6:].split(',') if str(ran).startswith('mixed:') else [str(ran)]
        if any(len(r) < 12 or not any(h.startswith(r) for h in want) for r in parts):
            out.append(f'{path} ran as {",".join(r[:12] for r in parts)}, reviewed {" or ".join(h[:12] for h in want)}')
    return out


def refusal(loaded=None, starts=()):
    """Why v2 may not go on (differing; unknown, for the programs that would start), or None. A list or a program that cannot be
    read is a reason too, after three tries."""
    for wait in (2, 5, 0):
        try:
            d = differing(loaded) + [f'{p} is in no part of the list' for p in unknown(starts)]
            break
        except (OSError, ValueError, KeyError, AttributeError) as e:
            why = f'the list of reviewed outside programs ({NAME}) cannot be checked: {type(e).__name__}: {e}'
            if not wait or not isinstance(e, OSError):
                return why
            time.sleep(wait)
    return None if not d else f'{len(d)} outside program(s) not in the reviewed version ({NAME}): ' + '; '.join(d[:5])


def used(loaded):
    """Whether one of the files ``loaded`` lies in a listed directory outside this repository."""
    repo = _repo()
    try:
        with open(PINS_FILE) as f:
            roots = tuple(r + '/' for r in json.load(f)['roots'])
    except (OSError, ValueError, KeyError):
        return True                             # refusal() says that the list cannot be read
    return any(p and os.path.abspath(p).startswith(roots) and not os.path.abspath(p).startswith(repo) for p in loaded)


def refuse_changed(what, loaded=None, starts=()):
    """Raise core.record.Refusal when refusal(loaded, starts) has a reason; ``what`` says what does not happen."""
    why = refusal(loaded, starts)
    if why:
        from exopipe.phase3.core.record import Refusal
        raise Refusal(f'{why} - {what}')


def started(script, what='REFUSED, nothing started'):
    """``script``, about to be started: refused as refuse_changed does, and only then hashed into this process's code fingerprint
    (record.inplace_script), so that a refused start leaves no trace."""
    from exopipe.phase3.core.record import inplace_script
    refuse_changed(what, starts=[script])
    return inplace_script(script)


def _read_names(path):
    """(modules it imports, programs its strings name) of a source file. A docstring names nothing; in a shell script every
    word counts."""
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read()
    if not path.endswith('.py'):
        return set(), set(PROGRAM.findall(text))
    tree, mods, progs, docs = ast.parse(text), set(), set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            mods |= {n.module} | {f'{n.module}.{a.name}' for a in n.names}
        elif isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(n) is not None:
            docs.add(id(n.body[0].value))
    for n in ast.walk(tree):
        s = getattr(n, 's', None)                              # a string, also a constant piece of an f-string
        if isinstance(s, str) and id(n) not in docs:
            progs |= set(PROGRAM.findall(s))
            mods |= {m for x in IMPORTS.findall(s) for m in x if m}       # python -c
    return mods, progs


PROGRAM = re.compile(r'[\w./-]+\.(?:py|sh)\b')
SETTING = re.compile(r'(?:bash )?(?:\{ops\})?(' + PROGRAM.pattern + ')')        # 'x.py', '{ops}/x.py', 'bash /.../x.sh'
IMPORTS = re.compile(r'(?:^|[;\n]) *(?:import (\w+)|from (\w+) import)')


def unlisted(new=None):
    """{path: text} of the files in the listed directories that listed programs (``new``: {listed path: file to read in its place})
    import, at any place in their code, their own imports included, and that no part of the list has; and of those that a listed program
    names in a string, or this repository's Phase 3 by a whole string (its settings), and that no part of the list has."""
    with open(PINS_FILE) as f:
        d = json.load(f)
    roots, never = list(d['roots']), {os.path.join(r, p) for r, ps in d.get('not_started', {}).items() for p in ps}
    out, todo, seen, folders = {}, sorted(pins()), set(), sorted({os.path.dirname(p) for p in pins()})


    def places(s, dirs):                                       # '/x.py' is the end of an f-string, not a path from the root
        return [os.path.normpath(s if s.startswith(tuple(roots)) else f'{d}/{s}') for d in dirs]
    top = os.path.join(_repo(), 'exopipe', 'phase3')
    for d, _, files in os.walk(top):
        for p in (os.path.join(d, n) for n in files if n.endswith('.py')):
            with open(p, encoding='utf-8') as f:
                strings = {str(getattr(n, 's', '')).strip() for n in ast.walk(ast.parse(f.read()))}
            for s in (m.group(1) for m in map(SETTING.fullmatch, strings) if m):
                for c in unknown(places(s, roots)):
                    if os.path.isfile(c) and c not in never:
                        out.setdefault(c, f'{os.path.relpath(p, _repo())} names it')
    while todo:
        p = todo.pop()
        if p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        mods, progs = _read_names((new or {}).get(p, p))
        for q in (os.path.join(d, m.replace('.', '/')) for m in mods for d in [os.path.dirname(p)] + roots):
            for c in (q + '.py', os.path.join(q, '__init__.py')):
                if os.path.isfile(c) and c not in pins() and c not in not_checked():
                    out[c] = f'{p} imports it'
                    todo.append(c)
        for c in unknown(c for s in progs for c in places(s, [os.path.dirname(p)] + folders)):
            if os.path.isfile(c) and c not in never:
                out.setdefault(c, f'{p} names it')
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='outside_code', description='Compare the pinned outside programs with the disk.')
    ap.add_argument('--accept', action='append', default=[], metavar='LISTED_FILE=NEW_FILE',
                    help='add the version in NEW_FILE to those accepted of LISTED_FILE, before it is installed')
    ap.add_argument('--write', action='store_true', help='reduce the list to the versions on disk and add the missing modules')
    a = ap.parse_args(argv)
    if a.write and a.accept:
        ap.error('--write keeps the versions on disk only: accept first, write after the installation')
    new = {p: list(h) for p, h in pins().items()}
    srcs = {}
    for x in a.accept:
        p, _, srcs[p] = x.partition('=')
        if p not in new:
            ap.error(f'{p} is not listed')
        new[p] = sorted(set(new[p]) | {_sha1(srcs[p])})
    bad, more = differing(), unlisted(srcs)
    for t in bad + [f'{p} is not listed; {w}' for p, w in sorted(more.items())]:
        print(t)
    print(f'{len(pins())} pinned outside programs, {len(bad)} differ, {len(more)} not listed')
    if not (a.write or a.accept):
        return 1 if bad or more else 0
    if a.write:
        new = {p: [_on_disk(p)] for p in sorted(set(new) | {p for p, w in more.items() if w.endswith(' imports it')})}
        gone = [p for p, h in new.items() if h == [None]]
        if gone:
            print(f'listed and not on disk, nothing written: {", ".join(gone)}')
            return 2
    with open(PINS_FILE) as f:
        d = json.load(f)
    d['roots'] = {r: {} for r in d['roots']}
    for p, hs in new.items():
        root = max((r for r in d['roots'] if p.startswith(r + '/')), key=len)
        d['roots'][root][os.path.relpath(p, root)] = hs[0] if len(hs) == 1 else hs
    with open(PINS_FILE, 'w') as f:
        json.dump(d, f, indent=1, sort_keys=True)
        f.write('\n')
    print(f'written: {PINS_FILE}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
