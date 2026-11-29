"""Safe file copies for every process that imports exopipe and for the in-place children (standard library only).

One file, installed by exopipe/__init__.py and loaded by path from exopipe/phase3/core/parity_sitecustomize/sitecustomize.py
(the in-place children import no exopipe).

Why: on Linux, Python 3.8+ shutil.copyfile (which shutil.copy, copy2, copytree and a move across filesystems call) copies
through os.sendfile (newer Pythons also through os.copy_file_range) and takes a return of 0 as the end of the file, without an
error. On lwacalim07 (2026-11-20) that silently truncated 14 of 560 Lustre-to-Lustre copies of 9-39 MB FITS files, to 0-85
percent of their size; shutil's ordinary read/write path truncated 0 of 448 copies of the same files there, and on lwacalim04
and lwacalim09 (same kernel and Lustre client) sendfile truncated none of 224 each. The 11-20 hybrid archive push refused 28
units at its checksum gate because of it.

install():
1. turns shutil's fast paths off, so shutil copies with ordinary reads and writes (shutil.copyfileobj, its own fallback; the
   buffer size is shutil's default). Where this Python should have the sendfile switch and does not, it refuses (raises):
   setting a renamed private name would silently do nothing.
2. replaces shutil.copyfile by a wrapper that refuses a SHORT copy whatever its cause: when the source and the copy are
   regular files and the copy is smaller than the source was when the copy began, the copy is removed and ShortCopyError
   (an OSError, errno EIO, text 'SHORT-COPY: ...') is raised. A source that grows during the copy (a log being written) is
   not refused. shutil.copy, copy2 and copytree call shutil.copyfile by its module name, so they are covered.
Idempotent per process (the wrapper is marked). tests/test_no_sendfile.py.

checked_copy() and checked_untar() (2026-11-29; tests/test_checked_copy.py): copies of a whole file or directory tree checked file
by file and as a tree, retried, then refused. Python's shutil copies of archived 10-s measurement sets from Lustre to node-local
/fast came out SHORT with no exception (2 of 358 sets on lwacalim07 with one copy stream; 27, 18 and 16 of 356-358 on lwacalim10
with three streams at once; 2 of 828 with shutil.copytree into /dev/shm on 2026-11-09), while a plain read/write copy with a
per-file size check copied 1,430 sets with 0 retries. Python 3.6 too: the in-place children load this file by path.
"""
import errno
import os
import shutil
import stat
import sys


class ShortCopyError(OSError):
    pass


class UnsupportedEntryError(OSError):
    """A source entry a checked copy does not copy: a symbolic link, a special file (device, FIFO, socket), or a tar member that
    is not a plain file or directory inside the set's own directory. Never retried."""


def sendfile_path_expected():
    """True where shutil copies through os.sendfile unless switched off (Linux, Python 3.8+)."""
    return hasattr(os, 'sendfile') and sys.platform.startswith('linux') and sys.version_info >= (3, 8)


def install():
    if getattr(shutil.copyfile, '_exopipe_safe_copy', False):
        return
    if sendfile_path_expected() and not hasattr(shutil, '_USE_CP_SENDFILE'):
        raise RuntimeError('exopipe safe copies: this Python\'s shutil has no _USE_CP_SENDFILE switch, so its sendfile copies '
                           '(which truncated silently on lwacalim07, 2026-11-20) cannot be turned off; update exopipe/_safe_copy.py '
                           'for this Python before running exopipe with it')
    shutil._USE_CP_SENDFILE = False
    if hasattr(shutil, '_USE_CP_COPY_FILE_RANGE'):
        shutil._USE_CP_COPY_FILE_RANGE = False
    orig = shutil.copyfile

    def copyfile(src, dst, *, follow_symlinks=True):
        n0 = None
        if follow_symlinks or not os.path.islink(src):
            s0 = os.stat(src)
            if stat.S_ISREG(s0.st_mode):
                n0 = s0.st_size
        out = orig(src, dst, follow_symlinks=follow_symlinks)
        if n0:
            s1 = os.stat(out)
            if stat.S_ISREG(s1.st_mode) and s1.st_size < n0:
                try:
                    os.remove(out)
                except OSError:
                    pass
                raise ShortCopyError(errno.EIO, f'SHORT-COPY: {src} -> {dst}: {s1.st_size} of {n0} bytes copied; the short '
                                                f'copy was removed')
        return out

    copyfile._exopipe_safe_copy = True
    copyfile.__doc__ = orig.__doc__
    copyfile.__wrapped__ = orig
    shutil.copyfile = copyfile


# ---- CHECKED COPIES (see the module docstring) ----
CHUNK_BYTES = 16 * 1024 * 1024      # plain reads and writes in 16 MiB chunks; never sendfile, copy_file_range or a memory map
MAX_ATTEMPTS = 3                    # attempts in all for one file or tree, the first included


def _write_chunk(fdst, buf):
    """Write one chunk to fdst; returns the bytes written (module level so a test can make it write short)."""
    return fdst.write(buf)


def _copy_stream(fsrc, fdst, chunk_bytes):
    n = 0
    while True:
        buf = fsrc.read(chunk_bytes)
        if not buf:
            return n
        n += _write_chunk(fdst, buf)


def _copy_file_once(src, dst, chunk_bytes, times, opened=None):
    """One plain read/write copy of the regular file src to dst; returns its size. ShortCopyError unless the source's size
    when opened (fstat), the bytes written and the copy's size are the same. `opened` (a dict) is marked once dst is open
    for writing (a file already there is truncated from then on); an open that fails leaves it unmarked."""
    with open(src, 'rb') as fsrc:
        n_src = os.fstat(fsrc.fileno()).st_size
        with open(dst, 'wb') as fdst:
            if opened is not None:
                opened['dst'] = True
            n_out = _copy_stream(fsrc, fdst, chunk_bytes)
    n_dst = os.stat(dst).st_size
    if not n_src == n_out == n_dst:
        raise ShortCopyError(errno.EIO, 'SHORT-COPY: %s -> %s: source %d bytes when opened, %d bytes written, copy %d bytes'
                             % (src, dst, n_src, n_out, n_dst))
    (shutil.copystat if times else shutil.copymode)(src, dst)
    return n_src


def _tree(root):
    """({relative file path: size}, sorted relative directory paths) of the tree at root. UnsupportedEntryError on a
    symbolic link or a special file."""
    files, dirs, todo = {}, [], ['']
    while todo:
        rel = todo.pop()
        with os.scandir(os.path.join(root, rel)) as it:
            entries = sorted(it, key=lambda e: e.name)
        for e in entries:
            r = os.path.join(rel, e.name)
            if e.is_symlink():
                raise UnsupportedEntryError(errno.EINVAL, 'CHECKED-COPY: %s is a symbolic link; not copied' % e.path)
            if e.is_dir(follow_symlinks=False):
                dirs.append(r)
                todo.append(r)
            elif e.is_file(follow_symlinks=False):
                files[r] = e.stat(follow_symlinks=False).st_size
            else:
                raise UnsupportedEntryError(errno.EINVAL, 'CHECKED-COPY: %s is not a regular file or a directory; not copied'
                                            % e.path)
    return files, sorted(dirs)


def _tree_difference(want, got):
    """The first difference between two _tree results, as text; None when they are the same."""
    (wf, wd), (gf, gd) = want, got
    for r in sorted(set(wf) | set(gf)):
        if r not in gf:
            return '%s is missing from the copy' % r
        if r not in wf:
            return '%s is in the copy but not in the source' % r
        if wf[r] != gf[r]:
            return '%s: source %d bytes, copy %d bytes' % (r, wf[r], gf[r])
    if wd != gd:
        return 'directories differ: only in the source %s, only in the copy %s' % (sorted(set(wd) - set(gd)),
                                                                                  sorted(set(gd) - set(wd)))
    return None


def _attempts(what, once, remove, attempts):
    """Run once() up to `attempts` times in all: a ShortCopyError removes the partial copy (remove()) and tries again; any
    other error removes it and goes on. Returns once()'s record with 'attempts' and 'failed_attempts' (the messages)."""
    failed = []
    for n in range(1, attempts + 1):
        try:
            rec = once()
        except ShortCopyError as e:
            remove()
            failed.append(e.strerror or str(e))
            continue
        except BaseException:
            remove()
            raise
        rec['attempts'] = n
        rec['failed_attempts'] = failed
        return rec
    raise ShortCopyError(errno.EIO, 'SHORT-COPY: %s: no complete copy in %d attempts; the partial copy was removed; last: %s'
                         % (what, attempts, failed[-1]))


def _remove_tree(path):
    if os.path.lexists(path):
        shutil.rmtree(path)


def _remove_file(path):
    if os.path.lexists(path) and not os.path.isdir(path):
        os.remove(path)


def checked_copy(src, dst, attempts=MAX_ATTEMPTS, chunk_bytes=CHUNK_BYTES, times=True):
    """Copy the regular file or the directory tree src to dst with plain reads and writes, checked.

    Every file: the source's size when opened (fstat), the bytes written and the copy's size must be the same. A tree (dst must
    not exist, as for shutil.copytree): every directory and file is copied, then the copy's relative file paths, sizes and
    directories must equal the source's. A file: dst is the copy's own path, replaced when it exists (as shutil.copy). Mode and
    times are copied as shutil.copy2 and copytree do (times=False: the mode only, as shutil.copy).
    A difference removes the partial copy and copies again, `attempts` times in all, then raises ShortCopyError naming the
    file and its sizes. A symbolic link or special file (as src or in the tree) raises UnsupportedEntryError, not retried.
    Returns {'attempts', 'failed_attempts', 'files', 'bytes'}."""
    st = os.lstat(src)
    if stat.S_ISDIR(st.st_mode):
        if os.path.lexists(dst):
            raise FileExistsError(errno.EEXIST, 'CHECKED-COPY: %s exists; a tree is copied to a new path' % dst)
        return _attempts(src, lambda: _copy_tree_once(src, dst, chunk_bytes, times), lambda: _remove_tree(dst), attempts)
    if not stat.S_ISREG(st.st_mode):
        raise UnsupportedEntryError(errno.EINVAL, 'CHECKED-COPY: %s is not a regular file or a directory; not copied' % src)
    if os.path.isdir(dst):
        raise IsADirectoryError(errno.EISDIR, 'CHECKED-COPY: %s is a directory; a file is copied to its own path' % dst)
    opened = {}       # a file already at dst is removed on a failure only once dst was opened for writing (truncated); a
                      # failed open (e.g. a read-only file) leaves it in place

    def remove():
        if opened:
            _remove_file(dst)

    return _attempts(src, lambda: {'files': 1, 'bytes': _copy_file_once(src, dst, chunk_bytes, times, opened)}, remove,
                     attempts)


def _copy_tree_once(src, dst, chunk_bytes, times):
    want = _tree(src)
    files, dirs = want
    os.makedirs(dst)
    for d in dirs:                                                   # sorted: a parent before its children
        os.makedirs(os.path.join(dst, d), exist_ok=True)
    n = 0
    for r in sorted(files):
        n += _copy_file_once(os.path.join(src, r), os.path.join(dst, r), chunk_bytes, times)
    diff = _tree_difference(want, _tree(dst))
    if diff:
        raise ShortCopyError(errno.EIO, 'SHORT-COPY: %s -> %s: %s' % (src, dst, diff))
    keep = shutil.copystat if times else shutil.copymode
    for d in reversed(dirs):                                          # after the files, as copytree: a directory's times
        keep(os.path.join(src, d), os.path.join(dst, d))
    keep(src, dst)
    return {'files': len(files), 'bytes': n}


def checked_untar(src, dst, attempts=MAX_ATTEMPTS, chunk_bytes=CHUNK_BYTES):
    """Stage the uncompressed tar file src, a tar of one directory (X.ms.tar holding X.ms/...), as the directory dst, whose
    name must be that directory's (dst must not exist).

    One attempt: a checked copy of the tar to dst + '.tar.part' (as checked_copy), every member extracted from that local copy
    with the same plain writes (each file's bytes written and size must equal its member's size), then the extracted tree's
    relative file paths, sizes and directories must equal the tar's members; the local tar is removed. A member that is not
    a plain file or directory inside dst's name (a link, a device, an absolute path, '..', another top directory) raises
    UnsupportedEntryError, not retried. A difference: as checked_copy (`attempts` in all, then ShortCopyError).
    Returns {'attempts', 'failed_attempts', 'files', 'bytes'}."""
    import tarfile
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, 'CHECKED-COPY: %s exists; a tar is extracted to a new path' % dst)
    top = os.path.basename(os.path.normpath(dst))
    part = dst + '.tar.part'
    parent = os.path.dirname(os.path.abspath(dst))
    os.makedirs(parent, exist_ok=True)                               # as the tree form of checked_copy (os.makedirs)

    def once():
        _copy_file_once(src, part, chunk_bytes, False)
        files, dirs, todo = {}, set(), []
        with tarfile.open(part, 'r:') as tf:
            for m in tf.getmembers():
                parts = m.name.split('/')
                if (m.name.startswith('/') or parts[0] != top or any(p in ('', '.', '..') for p in parts[1:])
                        or not (m.isdir() or m.isfile()) or (m.isfile() and len(parts) == 1)):
                    raise UnsupportedEntryError(errno.EINVAL, 'CHECKED-COPY: %s: member %r is not a plain file or directory '
                                                              'inside %s/; not extracted' % (src, m.name, top))
                rel = os.path.join(*parts[1:]) if len(parts) > 1 else ''
                for k in range(2, len(parts) + (0 if m.isfile() else 1)):  # every parent directory, and a member directory
                    dirs.add(os.path.join(*parts[1:k]))
                if m.isfile():
                    files[rel] = m.size
                    todo.append((m, rel))
            os.makedirs(dst)
            for d in sorted(dirs):
                os.makedirs(os.path.join(dst, d), exist_ok=True)
            for m, rel in todo:
                out = os.path.join(dst, rel)
                fsrc = tf.extractfile(m)
                try:
                    with open(out, 'wb') as fdst:
                        n_out = _copy_stream(fsrc, fdst, chunk_bytes)
                finally:
                    fsrc.close()
                n_dst = os.stat(out).st_size
                if not m.size == n_out == n_dst:
                    raise ShortCopyError(errno.EIO, 'SHORT-COPY: %s member %s -> %s: member %d bytes, %d bytes written, '
                                                    'copy %d bytes' % (src, m.name, out, m.size, n_out, n_dst))
        diff = _tree_difference((files, sorted(dirs)), _tree(dst))
        if diff:
            raise ShortCopyError(errno.EIO, 'SHORT-COPY: %s -> %s: %s' % (src, dst, diff))
        os.remove(part)
        return {'files': len(files), 'bytes': sum(files.values())}

    def remove():
        _remove_tree(dst)
        _remove_file(part)

    return _attempts(src, once, remove, attempts)
