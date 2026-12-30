"""The outside programs v2 may run, pinned to the reviewed versions.

Phase 3 still runs programs that are not in this repository: catalog, search, photometry and frame scripts in exopipe_ops and
clv15, and the modules they import from the production checkout. They find each other by fixed paths, so a copy in this
repository would still load its neighbors from outside. Instead, config/outside_code_pins.json names each of these programs
and every module it can import, with the sha1 of the reviewed version. ONE rule: when any listed file on disk is another
version, v2 refuses, whichever of them the work at hand would load (a program behind a wrapper and a module that only a worker
process imports leave no trace that could be judged). The whole list is compared with the disk

- before each program that core/legacy.run starts, a search's engine included, so no time is spent on it;
- before a search publishes (lib/search/deep_step.py, tier_sublst.py);
- when a unit ends done or no-input in a process that used outside code (core/record.UnitRecord), together with the versions
  that the process and its children say they executed: a unit that ran a version which was put back meanwhile is refused, and
  so is the rest of that run. A unit without outside code (a report, an email) is not held up.

Changing an outside program: ``python -m exopipe.phase3.core.outside_code --accept LISTED_FILE=NEW_FILE`` adds the new version
beside the present one; that commit is reviewed and merged, then the file is installed, and nothing stops in between. ``--write``
later reduces the list to the versions on disk and adds modules that listed programs import and the list lacks. Without an
option the command prints what differs or is missing in the list. Page builders, servers and status tools are not listed (they
show results, they do not decide what enters them). A listed file that does not exist is not judged here: the step that needs it
refuses."""
import ast
import functools
import hashlib
import json
import os
import time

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


def refusal(loaded=None):
    """Why v2 may not go on (differing), or None. A list that cannot be read is a reason too."""
    try:
        d = differing(loaded)
    except (OSError, ValueError, KeyError, AttributeError) as e:
        return f'the list of reviewed outside programs cannot be checked: {type(e).__name__}: {e}'
    return None if not d else (f'{len(d)} outside program(s) differ from the reviewed version '
                               f'(config/outside_code_pins.json): ' + '; '.join(d[:5]))


def used(loaded):
    """Whether one of the files ``loaded`` lies in a listed directory outside this repository."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + '/'
    try:
        with open(PINS_FILE) as f:
            roots = tuple(r + '/' for r in json.load(f)['roots'])
    except (OSError, ValueError, KeyError):
        return True                             # refusal() says that the list cannot be read
    return any(p and os.path.abspath(p).startswith(roots) and not os.path.abspath(p).startswith(repo) for p in loaded)


def refuse_changed(what):
    """Raise core.record.Refusal when refusal() has a reason; ``what`` says what does not happen."""
    why = refusal()
    if why:
        from exopipe.phase3.core.record import Refusal
        raise Refusal(f'{why} - {what}')


def unlisted():
    """{path: the program that imports it} of the modules in the listed directories which the listed programs import, at any
    place in their code, and which the list lacks; their own imports included."""
    with open(PINS_FILE) as f:
        roots = list(json.load(f)['roots'])
    out, todo, seen = {}, sorted(pins()), set()
    while todo:
        p = todo.pop()
        if p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        with open(p, encoding='utf-8', errors='replace') as f:
            tree = ast.parse(f.read())
        names = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                names |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                names |= {n.module} | {f'{n.module}.{a.name}' for a in n.names}
        for q in (os.path.join(d, m.replace('.', '/')) for m in names for d in [os.path.dirname(p)] + roots):
            for c in (q + '.py', os.path.join(q, '__init__.py')):
                if os.path.isfile(c) and c not in seen:
                    todo.append(c)
                    if c not in pins():
                        out.setdefault(c, p)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='outside_code', description='Compare the pinned outside programs with the disk.')
    ap.add_argument('--accept', action='append', default=[], metavar='LISTED_FILE=NEW_FILE',
                    help='add the version in NEW_FILE to those accepted of LISTED_FILE, before it is installed')
    ap.add_argument('--write', action='store_true', help='reduce the list to the versions on disk and add the missing modules')
    a = ap.parse_args(argv)
    bad, more = differing(), unlisted()
    for t in bad + [f'{p} is not listed; {w} imports it' for p, w in sorted(more.items())]:
        print(t)
    print(f'{len(pins())} pinned outside programs, {len(bad)} differ, {len(more)} imported and not listed')
    if not (a.write or a.accept):
        return 1 if bad or more else 0
    new = {p: list(h) for p, h in pins().items()}
    for x in a.accept:
        p, _, src = x.partition('=')
        if p not in new:
            ap.error(f'{p} is not listed')
        new[p] = sorted(set(new[p]) | {_sha1(src)})
    if a.write:
        new = {p: [_on_disk(p)] for p in sorted(set(new) | set(more))}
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
