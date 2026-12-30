"""The outside programs v2 may run, pinned to the reviewed versions.

Phase 3 still runs programs that are not in this repository: catalog, search and photometry scripts in exopipe_ops and clv15,
and the modules those scripts import from the production checkout. They find each other by fixed paths, so a copy in this
repository would still load its neighbors from outside. Instead, config/outside_code_pins.json names each file with its sha1,
and a different version is refused:

- before a program starts (core/legacy.run): the program itself, so no time is spent on it;
- when a unit ends (core/record.Unit): every file the unit's process or its children loaded, whatever loaded it.

A change of an outside program therefore needs a commit here that names its new sha1 (``python -m
exopipe.phase3.core.outside_code`` prints what differs and, with --write, renews the list for a commit). Files that the list
does not name are recorded as before (record 'code' and meta.legacy_code) and are not judged. A file is judged only at its
listed absolute path: a test's own copy elsewhere is not."""
import functools
import hashlib
import json
import os

PINS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'outside_code_pins.json')


def _sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


@functools.lru_cache(maxsize=None)
def pins():
    """{absolute path: sha1} of config/outside_code_pins.json. An unreadable or malformed list raises: no pin is ever
    dropped in silence."""
    with open(PINS_FILE) as f:
        d = json.load(f)
    out = {}
    for root, files in d['roots'].items():
        for rel, h in files.items():
            if not (root.startswith('/') and len(h) == 40 and set(h) <= set('0123456789abcdef')):
                raise ValueError(f'{PINS_FILE}: bad entry {root} {rel}: {h!r}')
            out[os.path.join(root, rel)] = h
    if not out:
        raise ValueError(f'{PINS_FILE} names no file')
    return out


def differing(loaded):
    """[text] for each file of ``loaded`` ({absolute path: the hash it was executed with, sha1 or its first 12 digits, or
    'mixed:<h1>,<h2>'}) that is pinned to another version."""
    out = []
    for path, ran in sorted(loaded.items()):
        want = pins().get(os.path.abspath(path)) if path else None
        if want is not None and (len(str(ran)) < 12 or not want.startswith(str(ran))):
            out.append(f'{path} ran as {ran if str(ran).startswith("mixed:") else str(ran)[:12]}, reviewed version {want[:12]}')
    return out


def refusal(loaded):
    """The refusal text for ``loaded``, or None."""
    d = differing(loaded)
    return None if not d else (f'{len(d)} outside program(s) differ from the reviewed version '
                               f'(config/outside_code_pins.json): ' + '; '.join(d[:5]))


def refuse_changed(path):
    """Raise core.record.Refusal when the pinned program at ``path`` differs on disk. Called before it starts."""
    p = os.path.abspath(path)
    if p in pins() and os.path.isfile(p):       # a missing program is the caller's own refusal
        why = refusal({p: _sha1(p)})
        if why:
            from exopipe.phase3.core.record import Refusal
            raise Refusal(why + ' - REFUSED, no child started')


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='outside_code', description='Compare the pinned outside programs with the disk.')
    ap.add_argument('--write', action='store_true', help='write the versions on disk into the list, for a reviewed commit')
    a = ap.parse_args(argv)
    now = {p: (_sha1(p) if os.path.isfile(p) else 'missing') for p in pins()}
    bad = [p for p, h in now.items() if h != pins()[p]]
    for p in bad:
        print(f'{p}: listed {pins()[p][:12]}, on disk {now[p][:12]}')
    print(f'{len(now)} pinned outside programs, {len(bad)} differ')
    if a.write and bad:
        if 'missing' in now.values():
            print('a listed program is missing: nothing written')
            return 2
        with open(PINS_FILE) as f:
            d = json.load(f)
        for root, files in d['roots'].items():
            for rel in files:
                files[rel] = now[os.path.join(root, rel)]
        with open(PINS_FILE, 'w') as f:
            json.dump(d, f, indent=1, sort_keys=True)
            f.write('\n')
        print(f'written: {PINS_FILE}')
        return 0
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
