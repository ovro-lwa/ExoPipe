"""The front end's copy-out (core/front.py, stage 'p2out'): one Phase 2 run from node-local /fast to the Phase 2 root, checked
file by file against its /fast source, and only then the /fast run removed.

usage: python -m exopipe.phase3.core.front_copyout <source run dir on /fast> <destination run dir> <manifest csv>

1. The copy is made beside the destination as .copyout_<name> (a name no reader takes for a Science_* run; a stale one of an
   earlier attempt is removed first): every directory, every regular file (exopipe._safe_copy.checked_copy: plain reads and
   writes, each file's size checked, retried) and every symbolic link (as a link, its target text kept, as rsync -a); any
   other kind of entry refuses the copy.
2. The check, file by file: the copy holds exactly the source's entries, each regular file with the source's size and sha1
   (both read again with plain reads; never memory-mapped), each link with the source's target. The manifest (CSV: path, kind,
   bytes, sha1) is written for every entry. A difference removes the copy and ends 1, naming the first one; the source is
   kept.
3. The copy is renamed to the destination (never over an existing one), then the source is removed.
An existing destination is never overwritten: one that the check finds equal to the source (an earlier attempt renamed it and
ended before removing the source) goes on at step 3's removal; one that differs ends 1. A source already gone with the
destination in place: the destination is checked against the manifest of the attempt that removed it; equal ends 0 (the
manifest's time is renewed: the stage takes a manifest older than its start as an earlier attempt's).
Exit 0 done (the last line names the destination, files and bytes), 1 not done.
"""
import csv
import hashlib
import os
import shutil
import stat
import sys

CHUNK = 8 << 20
FIELDS = ('path', 'kind', 'bytes', 'sha1')


def sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                return h.hexdigest()
            h.update(b)


def entries(root):
    """{relative path: (kind, st_size or link target)} of every entry under root (kind 'dir', 'file' or 'link'); ValueError on
    any other kind."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in sorted(dirnames + filenames):
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ('link', os.readlink(p))
            elif stat.S_ISDIR(st.st_mode):
                out[rel] = ('dir', None)
            elif stat.S_ISREG(st.st_mode):
                out[rel] = ('file', st.st_size)
            else:
                raise ValueError(f'{p} is not a regular file, a directory or a symbolic link; not copied')
    return out


def copy_tree(src, dst):
    from exopipe._safe_copy import checked_copy
    os.makedirs(dst)
    for rel, (kind, val) in sorted(entries(src).items()):
        s, d = os.path.join(src, rel), os.path.join(dst, rel)
        if kind == 'dir':
            os.makedirs(d, exist_ok=True)
        elif kind == 'link':
            os.symlink(val, d)
        else:
            os.makedirs(os.path.dirname(d), exist_ok=True)
            checked_copy(s, d)
    shutil.copymode(src, dst)


def compare(src, dst):
    """(manifest rows, None) when dst holds exactly src's entries with equal sizes, sha1 and link targets; (None, the first
    difference) otherwise."""
    want, got = entries(src), entries(dst)
    for rel in sorted(set(want) | set(got)):
        if rel not in got:
            return None, f'{rel} is missing from the copy'
        if rel not in want:
            return None, f'{rel} is in the copy but not in the source'
        if want[rel][0] != got[rel][0]:
            return None, f'{rel}: a {want[rel][0]} in the source, a {got[rel][0]} in the copy'
    rows = []
    for rel, (kind, val) in sorted(want.items()):
        if kind == 'dir':
            rows.append((rel, kind, '', ''))
        elif kind == 'link':
            if got[rel][1] != val:
                return None, f'{rel}: link target {val!r} in the source, {got[rel][1]!r} in the copy'
            rows.append((rel, kind, '', val))
        else:
            if got[rel][1] != val:
                return None, f'{rel}: {val} bytes in the source, {got[rel][1]} in the copy'
            a, b = sha1(os.path.join(src, rel)), sha1(os.path.join(dst, rel))
            if a != b:
                return None, f'{rel}: sha1 {a} in the source, {b} in the copy'
            rows.append((rel, kind, val, a))
    return rows, None


def against_manifest(dst, manifest):
    """None when dst holds exactly the manifest's entries (files of its bytes and sha1, links of its target); else the first
    difference."""
    try:
        with open(manifest, newline='') as f:
            rows = list(csv.DictReader(f))
    except OSError as e:
        return f'no manifest {manifest}: {e}'
    got = entries(dst)
    if set(got) != {r['path'] for r in rows}:
        return f'{dst} does not hold exactly the entries of {manifest}'
    for r in rows:
        kind, val = got[r['path']]
        if kind != r['kind']:
            return f'{r["path"]}: a {kind}, the manifest says {r["kind"]}'
        if kind == 'file' and (str(val) != r['bytes'] or sha1(os.path.join(dst, r['path'])) != r['sha1']):
            return f'{r["path"]}: size or sha1 differs from the manifest'
        if kind == 'link' and val != r['sha1']:
            return f'{r["path"]}: link target differs from the manifest'
    return None


def write_manifest(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.part', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    os.replace(path + '.part', path)


def summary(rows):
    files = [r for r in rows if r[1] == 'file']
    return f'{len(files)} files, {sum(int(r[2]) for r in files)} bytes, {len(rows) - len(files)} directories and links'


def main(argv):
    src, dst, manifest = (os.path.abspath(x) for x in argv[1:4])
    tmp = os.path.join(os.path.dirname(dst), '.copyout_' + os.path.basename(dst))
    if not os.path.isdir(src):
        if os.path.isdir(dst):
            why = against_manifest(dst, manifest)
            if why is None:
                os.utime(manifest)                  # this job's check: the stage reads the manifest's time
                print(f'COPYOUT DONE {dst}: the source was removed by an earlier attempt; the copy matches {manifest}',
                      flush=True)
                return 0
            print(f'COPYOUT NOT DONE: the source {src} is gone and {dst} does not match the manifest: {why}', flush=True)
            return 1
        print(f'COPYOUT NOT DONE: no source run {src} (and no copy {dst})', flush=True)
        return 1
    if os.path.lexists(dst):
        rows, why = compare(src, dst)
        if why:
            print(f'COPYOUT NOT DONE: {dst} exists and differs from {src}: {why}; never overwritten', flush=True)
            return 1
        print(f'COPYOUT: {dst} exists and equals {src} (an earlier attempt renamed it)', flush=True)
    else:
        if os.path.lexists(tmp):
            shutil.rmtree(tmp)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            copy_tree(src, tmp)
            rows, why = compare(src, tmp)
        except (OSError, ValueError) as e:
            rows, why = None, f'{type(e).__name__}: {e}'
        if why:
            if os.path.lexists(tmp):
                shutil.rmtree(tmp)
            print(f'COPYOUT NOT DONE: the copy of {src} was not verified: {why}; the copy removed, the source kept',
                  flush=True)
            return 1
        os.rename(tmp, dst)
    write_manifest(manifest, rows)
    shutil.rmtree(src)
    print(f'COPYOUT DONE {dst}: {summary(rows)}, each checked (size, sha1) against {src}, which was then removed; '
          f'manifest {manifest}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
