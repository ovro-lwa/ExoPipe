"""The files of a deep attempt that an append carries over unchanged: hard links to the attempt it extends, and their removal
from the attempts older than the rollback.

A per-hour append (deep_step, mode 'incremental') publishes a new attempt: its base - the attempt that was current - plus one
night. Every file the base holds is in the new attempt again: 1,397 directory entries per append measured on 2026-12-22, of
which about 1,000 are image files the append never changes. Two rules keep their number down.

LINKS. A published image file that the append carried over from the base is a hard link to the base's file: one inode with two
names, no second copy. Which files: ONLY those in the three subtrees of attempts.image_subtrees (an allow-list) - the candidates'
cutouts, the sigma-stack maps and the searched frames of the Stokes. A search writes each of them once; no code rewrites or
appends to one afterwards. Everything else in the attempt is a copy, as before: the tables the engine appends to
(deep_step.APPEND_RECORDS, gate_population.csv among them: `search --stages gate-backfill --gate-backfill-write` appends to it in a
PUBLISHED attempt), refusals/, size_rule.json, the rules, adoption and reproduction records, the fit tables and the logs.

What guarantees that the linked file holds the bytes the append searched beside and tested: right after the base is copied to
the node (deep_step.stage_detect), carried() records for each image file of the copy its inode, size, modification time and
change time (ctime), and the same four of the base's file; the two must agree in size and modification time (a copy of another
size is refused: Lustre has made silent short copies). At the publish Links.place() links a file only when BOTH files still have
all four values. The kernel sets the change time at every write, truncation, rename, permission or time change of a file, and no
program can set it back. On the node (xfs) the times are kept in nanoseconds: equal values mean that nothing touched the copy since
it was made. On Lustre they have a resolution of one second: a base's file rewritten to the same size within the second in which its
values were read would not be told by them. What excludes that is that no code writes to an image file of a published attempt, and
that the append holds the cell's lock. Any other file - new in this attempt, changed since, or one the file system does not link -
is copied and checked as before. The published file is then the base's own inode, so a damaged copy on the node is never
published by a link.

FILES NOT STAGED. Two files of each candidate directory - the master cutout <cand_id>_master.fits and the picture <cand_id>.png -
are not copied to the node at all (not_staged): the engine writes them for new candidates only and never reads one, and of the
content tests only candidate_stamps names them, which asks that they exist. The base's listing gives their names and inodes
when the attempt is staged; the publish links the base's files (Links.place_not_staged), or copies one the system does not
link. For these two the guarantee is the inode alone: the published file IS the file the base held when the attempt was
staged; no copy of it is compared, and links.json gives its inode without size and time (on Lustre a file's size and times come
from the storage servers, about 60 ms per small file on 2026-12-22, its inode from the directory listing, about 0.2 ms).
Everything else is staged, because something reads it on the node: each residual cutout (candidate_stamps compares its
pixels with the searched frame), each searched frame (search_frame, the fits, detection_positions, the archive copies' names),
each sigma-stack file (the engine, noise_map).

links.json in the attempt (LINKS_RECORD) names every linked file with its inode, size and modification time, the base, and how many
files were copied instead and why. links_test() is its content test (tests.py 'attempt_links'): run on the unpublished
<attempt>.part before the rename that publishes it, and on the published attempt. It fails on a named file that is not as recorded
and on a hard-linked image file the record does not name.

WHAT THE LINKS CHANGE. An attempt and its base share the image files they have in common, so the base is no second copy of
them on the disk. Removing one attempt's name of a file leaves the other's.

REMOVAL. prune(): when an append is published, registered and recorded as done, every attempt of its chain older than the rollback
that still has image files loses its three image subtrees, oldest first: usually one, the third newest; more when an earlier
append could not remove one (no hold file, an error, a stop) or did not try. Its records, tables and logs stay, with PRUNED.json
(attempts.PRUNED): what went, when, and the attempt that superseded it. The conditions are in _why_kept(), the same for each; any
that does not hold keeps that attempt whole, and the reason is recorded and printed. A failure of the removal never fails the
append.

NIGHT DIRECTORIES. The per-hour deep catalog (lib/catalog/incremental_deep.py) leaves a directory per night of an LST hour in the
served run, with links into the attempts that were current then. It uses that one night's files. An attempt that only such
directories name therefore loses its image files too, except (for_views) the candidates' folders and searched frames of those
nights, any file whose path names no night, and the sigma-stack folder, to each file of which the directory holds a link. The
files kept are names of files that later attempts also hold, so they take no space of their own. PRUNED.json lists them and the
nights; when the served run no longer has the directory of such a night, the next append of the cell removes them as well. An
attempt that the served run itself links to stays whole.

WHO READS an attempt's image files:
  the attempt that is current: the next append (its base); the view of the per-hour deep catalog; the per-hour deep photometry
    (lib/photometry/steps_deep.published_frame_dirs), which writes the frames' real paths into its list and measures later. When
    two more appends of the cell are published in between, the attempt is older than the rollback and those frames are gone:
    the photometry engine stops with a file error, and a rerun makes a new list from the attempt that is current then;
  an attempt given by name: a replay, a rebase (its adopted base), frames --deep-adopt, archive sync and retire-refused with
    --attempt. Each refuses a pruned one (attempts.pruned_words);
  the served run and its night directories, through their links: above;
  tools/size_rule_reproduce.py: the served run's links, and attempts published before 2026-10-22, which are not of this chain. It
    passes over a frame that is missing without a message.
"""
import collections
import glob
import json
import os
import re
import shutil
import stat
import time
from concurrent.futures import ThreadPoolExecutor

from exopipe.phase3.lib.search import attempts as _ATTS

LINKS_RECORD = 'links.json'
VERSION = 1
_NIGHT = re.compile(r'\d{4}-\d\d-\d\d')
_LSTAT_THREADS = 4      # _why_kept: the sizes of files that are not hard links of each other, read from Lustre side by side


def _utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _four(st):
    """What identifies an untouched file: inode, size, modification time and change time (the kernel's own)."""
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def files_below(top, skip=(), names_only=False):
    """{path relative to ``top``: os.lstat} of every file under ``top`` (a link is a file here, never followed), and the
    number of directories below it. skip: directories (relative to ``top``) not entered. names_only: the inode number, which the
    directory's listing holds, in place of os.lstat (on Lustre the first lstat of a small file took 30 to 65 ms on 2026-12-22,
    a name with its inode in a listing about 0.2 ms)."""
    out, nd, todo = {}, 0, [top]
    skip = {os.path.join(top, s) for s in skip}
    while todo:
        with os.scandir(todo.pop()) as it:
            for e in it:
                if e.path in skip:
                    continue
                if e.is_dir(follow_symlinks=False):
                    nd += 1
                    todo.append(e.path)
                else:
                    out[os.path.relpath(e.path, top)] = e.inode() if names_only else e.stat(follow_symlinks=False)
    return out, nd


def image_files(attempt, label, stokes, names_only=False):
    """{path relative to the attempt: os.lstat, or the inode number (names_only)} of every file in the attempt's three image
    subtrees."""
    out = {}
    for s in _ATTS.image_subtrees(label, stokes):
        if os.path.isdir(os.path.join(attempt, s)):
            out.update({os.path.join(s, r): st for r, st in files_below(os.path.join(attempt, s), names_only=names_only)[0].items()})
    return out


# ---- links at the publish ---------------------------------------------------------------------------------------------------

def unread_names(cand_id):
    """The files of a candidate's directory that nothing reads on the node: not staged (module docstring, FILES NOT STAGED)."""
    return f'{cand_id}_master.fits', f'{cand_id}.png'


def not_staged(base, label, stokes):
    """(ignore, left): shutil.copytree's ``ignore`` that leaves out the master cutout and the picture of each candidate of
    ``base`` (module docstring, FILES NOT STAGED), and the dict it fills: {path relative to the attempt: inode} of the regular
    files it left out. Anything else of those names (a link) is copied as before."""
    sub = _ATTS.image_subtrees(label, stokes)[0]             # transients/Run_<label>/candidates
    top, left = os.path.join(os.path.abspath(base), sub), {}

    def ignore(src, names):
        src = os.path.abspath(os.fspath(src))
        cid = os.path.basename(src)
        want = set(unread_names(cid)) & set(names) if os.path.dirname(src) == top else ()
        if not want:
            return set()
        with os.scandir(src) as it:
            got = {e.name: e.inode() for e in it if e.name in want and e.is_file(follow_symlinks=False)}
        left.update({os.path.join(sub, cid, n): i for n, i in got.items()})
        return set(got)
    return ignore, left


def carried(base, attempt, label, stokes, left=None):
    """Right after ``base`` was copied to ``attempt`` (the staged copy): {'base', 'label', 'stokes', 'files': {relative path:
    (the copy's four values, the base file's four)}, 'not_staged': ``left`` of not_staged()} of every regular image file.
    Refuses when a copy has another size or modification time than the base's file (a short copy, or a base that changed while
    it was read)."""
    from exopipe.phase3.core.record import Refusal
    files, bad = {}, []
    for rel, st in image_files(attempt, label, stokes).items():
        if not stat.S_ISREG(st.st_mode):
            continue
        b = os.lstat(os.path.join(base, rel))
        if (b.st_size, b.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
            bad.append(f'{rel} ({st.st_size} bytes, the base\'s {b.st_size})')
        elif stat.S_ISREG(b.st_mode):
            files[rel] = (_four(st), _four(b))
    if bad:
        raise Refusal(f'{len(bad)} image file(s) of the staged copy {attempt} differ from the base {base} in size or '
                      f'modification time: {"; ".join(bad[:3])} - REFUSING (a copy that is not the base\'s file is neither '
                      f'searched beside nor published)')
    return dict(base=base, label=label, stokes=stokes, files=files, not_staged=dict(left or {}))


class Links:
    """The hard links of one publish: place() is core/placement.copy_tree's ``place_link`` for the staged ``attempt`` published
    into ``part``, place_not_staged() adds the files that were never staged, write() writes LINKS_RECORD."""

    def __init__(self, attempt, part, carried_):
        self.attempt, self.part, self.c = os.path.abspath(attempt), os.path.abspath(part), carried_
        self.linked, self.copied = {}, collections.Counter()

    def place(self, a, b):
        from exopipe.phase3.core import placement
        rel = os.path.relpath(a, self.attempt)
        if not rel.startswith(tuple(s + '/' for s in _ATTS.image_subtrees(self.c['label'], self.c['stokes']))):
            return False                          # outside the three subtrees: a file some code may write again
        if rel not in self.c['files']:
            self.copied['new in this attempt'] += 1
            return False
        src = os.path.join(self.c['base'], rel)
        staged, base = self.c['files'][rel]
        try:
            now = _four(os.lstat(a)), _four(os.lstat(src))
        except OSError as e:
            self.copied[f'not read again ({type(e).__name__})'] += 1
            return False
        if now != (staged, base):
            self.copied['changed since the base was copied' if now[0] != staged else 'the base\'s file changed since'] += 1
            return False
        why = placement.link(src, b)
        if why:
            self.copied[why] += 1
            return False
        self.linked[os.path.relpath(b, self.part)] = list(base[:3])
        return True

    def place_not_staged(self):
        """After copy_tree: the files of the base that were not staged, each a link to the base's file; one the system does not
        link is copied from the base and checked (placement.copy). A file the append wrote itself under such a name was staged
        and is already placed. Raises PlacementRefusal when the base's file is not the one it held at the staging, or cannot be
        placed."""
        from exopipe.phase3.core import placement
        for rel, ino in sorted(self.c.get('not_staged', {}).items()):
            src, b = os.path.join(self.c['base'], rel), os.path.join(self.part, rel)
            if os.path.lexists(b):
                continue
            try:
                _dev, now, mode, _gid = placement.identity(src)
                if now != ino or not stat.S_ISREG(mode):
                    raise placement.PlacementRefusal(f'placement: {rel}, not staged, is not the file the base {self.c["base"]} '
                                                     f'held when it was staged (inode {now}, then {ino})')
                why = placement.link(src, b)
                if why:
                    placement.copy(src, b, times=True)
            except OSError as e:
                raise placement.PlacementRefusal(f'placement: {rel}, not staged, cannot be placed from the base '
                                                 f'{self.c["base"]}: {type(e).__name__}: {e}') from e
            if why:
                self.copied[why] += 1
            else:
                self.linked[rel] = [ino, None, None]          # links_test compares the inode the base had at the staging

    def write(self, name):
        """LINKS_RECORD into ``part``, for the attempt ``name``; returns its path."""
        from exopipe.phase3.core.record import atomic_write_json
        p = os.path.join(self.part, LINKS_RECORD)
        atomic_write_json(p, dict(version=VERSION, made_by='search --tier deep, the append\'s publish', utc=_utc(), attempt=name,
                                  base=os.path.basename(self.c['base']), label=self.c['label'], stokes=self.c['stokes'],
                                  linked=self.linked, copied=dict(self.copied)), place=True)
        return p

    def summary(self):
        return dict(base=self.c['base'], linked=len(self.linked), copied=dict(self.copied))


def links_test(path, base=None, publishing=False):
    """(passed, linked files, detail): the content test of LINKS_RECORD at ``path``. Every file it names lies in the three image
    subtrees and is a regular file with the recorded inode, size and modification time (a file that was not staged: the inode);
    the base's file of that name is the same inode, while the base is there with its image files. An image file it does not name
    is no hard link: before the publish (``publishing``) it has one name; afterwards - a later append may link to it - it is none
    of the base's files, while the base has them. ``base``: the attempt directory the record must name. ``publishing``: also, no
    file outside the three subtrees has a second name (it would be written through both). An attempt whose own images were
    removed since (PRUNED.json) has nothing left to compare: said in the detail."""
    att = os.path.dirname(os.path.abspath(path))
    try:
        with open(path) as fh:
            d = json.load(fh)
        linked, bname = d['linked'], d['base']
        subs = tuple(s + '/' for s in _ATTS.image_subtrees(d['label'], d['stokes']))
        if d['version'] != VERSION or not isinstance(linked, dict) or os.path.basename(bname) != bname:
            raise ValueError(f'version {d["version"]!r}, base {bname!r}')
        name = d['attempt']
    except (OSError, ValueError, KeyError, TypeError) as e:
        return False, None, f'{path} cannot be read: {type(e).__name__}: {e}'
    if os.path.basename(att) not in (name, name + '.part'):
        return False, len(linked), f'the record is of {name}, not of {os.path.basename(att)}'
    if base is not None and os.path.basename(base) != bname:
        return False, len(linked), f'the record names the base {bname}, the append extended {os.path.basename(base)}'
    if _ATTS.pruned(att):
        return True, len(linked), f'not compared: {_ATTS.pruned_words(att)}'
    bdir = os.path.join(os.path.dirname(att), bname)
    gone = not os.path.isdir(bdir) or bool(_ATTS.pruned(bdir))
    bad, lists = [], {}

    def listed(rel):
        """The inode of the regular file ``rel`` of the attempt and the base's inode of that name, from the directory listings"""
        out = []
        for a in (att, bdir):
            d, n = os.path.split(os.path.join(a, rel))
            if d not in lists:
                try:
                    with os.scandir(d) as it:
                        lists[d] = {e.name: e.inode() for e in it if e.is_file(follow_symlinks=False)}
                except OSError:
                    lists[d] = {}
            out.append(lists[d].get(n))
        return out
    for rel, want in sorted(linked.items()):
        if os.path.normpath(rel) != rel or not rel.startswith(subs):
            bad.append(f'{rel}: outside the image subtrees')
            continue
        if want[1:] == [None, None]:                          # not staged: the inode is all the record has
            own, its = listed(rel)
            if os.path.dirname(os.path.dirname(rel)) + '/' != subs[0] or \
                    os.path.basename(rel) not in unread_names(os.path.basename(os.path.dirname(rel))):
                bad.append(f'{rel}: recorded without size and time, and not a file an append leaves unstaged')
            elif own is None or own != want[0]:
                bad.append(f'{rel}: inode {own}, recorded {want[0]}')
            elif not gone and its != own:
                bad.append(f'{rel}: not the file {bname} holds')
            continue
        try:
            st = os.lstat(os.path.join(att, rel))
        except OSError as e:
            bad.append(f'{rel}: {type(e).__name__}')
            continue
        if not stat.S_ISREG(st.st_mode) or [st.st_ino, st.st_size, st.st_mtime_ns] != list(want):
            bad.append(f'{rel}: inode, size, time {[st.st_ino, st.st_size, st.st_mtime_ns]}, recorded {want}')
            continue
        if not gone:
            try:
                bst = os.lstat(os.path.join(bdir, rel))
                same = (bst.st_dev, bst.st_ino) == (st.st_dev, st.st_ino)
            except OSError:
                same = False
            if not same:
                bad.append(f'{rel}: not the file {bname} holds')
    # by the listings' inode numbers (no os.lstat of each file: files_below)
    unnamed = {r: i for r, i in image_files(att, d['label'], d['stokes'], names_only=True).items() if r not in linked}
    theirs = set() if gone else set(image_files(bdir, d['label'], d['stokes'], names_only=True).values())
    bad += [f'{r}: a hard link to a file of {bname} that the record does not name' for r, i in sorted(unnamed.items()) if i in theirs]
    if publishing:
        bad += [f'{r}: a hard link the record does not name' for r, i in sorted(unnamed.items())
                if i not in theirs and os.lstat(os.path.join(att, r)).st_nlink != 1]
        bad += [f'{rel}: a second name of a file outside the image subtrees' for rel, st in
                sorted(files_below(att, skip=_ATTS.image_subtrees(d['label'], d['stokes']))[0].items()) if st.st_nlink != 1]
    if bad:
        return False, len(linked), f'{len(bad)} file(s) are not what {LINKS_RECORD} names: ' + '; '.join(bad[:3])
    return True, len(linked), (f'{len(linked)} hard links to {bname}, {sum((d.get("copied") or {}).values())} image files copied'
                               + (' (the base\'s image files are gone: compared with the record only)' if gone else ''))


# ---- removal from the attempts older than the rollback -------------------------------------------------------------------------

def read_hold(path):
    """The attempt names of the hold file (one per line; '#' starts a comment). Raises when it cannot be read or a line is not an
    attempt's name: a hold that is not understood must not let a removal through."""
    out = set()
    with open(path) as fh:
        for i, line in enumerate(fh, 1):
            n = line.split('#', 1)[0].strip()
            if n:
                m = _ATTS.parse(n)
                if not m or m.group(0) != n:
                    raise ValueError(f'line {i} is not an attempt\'s name: {n[:80]!r}')
                out.add(n)
    return out


def serving_links(run_dir, lst, cell, stokes, label, night_dir, view_dir):
    """(whole, views) for one cell and Stokes. whole: {attempt name: a path that needs all its image files}, the links of the served
    deep run ``run_dir`` and of its other versions and work directory (lib/serve/versions.py). views: {attempt name: {night: a
    path that needs its files of that night}}, the links of the night directories of the LST hour in each of them (``night_dir``:
    catalog_incremental.DEEP_NIGHT_DIR) and the views those were built from (``view_dir``); a directory there whose name is no
    night counts as whole. The catalog merge links the searched frames' and sigma-stack files' places to the attempt that was
    current when it ran, and a night's view links its candidates too; none of them follows a later append."""
    from exopipe.phase3.lib.serve import versions
    real = os.path.realpath(run_dir)
    name = os.path.basename(os.path.normpath(run_dir))
    tops = [real] + sorted(glob.glob(os.path.join(glob.escape(versions.root_of(run_dir)), '*', glob.escape(name))))
    whole, views, fr = {}, {}, 'iresid' if stokes == 'I' else 'vresid'
    for t in dict.fromkeys(os.path.realpath(x) for x in tops):
        for d in [t] + sorted(glob.glob(night_dir.format(frozen=glob.escape(t), lst=lst, night='*'))):
            e, night = glob.escape(d), os.path.basename(d)
            night = night if _NIGHT.fullmatch(night) else None

            def needs(n, p):
                (views.setdefault(n, {}).setdefault(night, p) if night else whole.setdefault(n, p))
            for p in [os.path.join(d, fr, cell)] + glob.glob(os.path.join(e, 'sigstack', f'{cell}_{stokes}_*')):
                if os.path.islink(p):
                    for q in (os.readlink(p), os.path.realpath(p)):
                        m = re.search(r'/attempts/([^/]+)/', q)
                        if m:
                            needs(m.group(1), p)
            for p in glob.glob(os.path.join(e, view_dir, f'{label.lower()}_collect_*', 'attempts', f'{cell}_{stokes}_*')):
                needs(os.path.basename(p), p)
    return whole, views


def for_views(names, label, stokes, nights):
    """Of an attempt's image files ``names`` (relative to it) those the served run's directories of ``nights`` use, sorted: each
    whose path names one of the nights (a candidate's folder, a searched frame) or no night, and every sigma-stack file."""
    stack = _ATTS.image_subtrees(label, stokes)[1] + '/'
    of = {r: _NIGHT.search(r) for r in names} if nights else {}
    return sorted(r for r, m in of.items() if r.startswith(stack) or m is None or m.group(0) in nights)


def _record_attempts(rec):
    """(the attempt a unit record published or None, the set of attempts it names as its base): meta.attempt and
    meta.base_attempt; a record without the latter (before this rule): the attempt directories its inputs lie in."""
    meta = rec.get('meta') or {}
    own = os.path.basename(str(meta.get('attempt') or '').rstrip('/')) or None
    if meta.get('base_attempt'):
        return own, {os.path.basename(str(meta['base_attempt']).rstrip('/'))}
    names = {m.group(1) for m in (re.search(r'/attempts/([^/]+)/', p) for p in rec.get('inputs') or ()) if m}
    return own, names - {own}


def _why_kept(n, rows, reg_i, c):
    """'' when the image subtrees of the attempt ``n`` (row ``reg_i`` of the cell's register rows ``rows``, [name]) may go, else the
    condition that does not hold. c: the namespace prune() builds."""
    top, cur, roll, nxt = os.path.join(c.atts, n), rows[-1], rows[-2], rows[reg_i + 1]
    m = _ATTS.parse(n)
    if not m or m['suffix'] or m.group(0) != n:
        return 'its name is not a search\'s own attempt name'
    if rows.count(n) != 1 or n in (cur, roll):
        return 'the register names it more than once, or as the current attempt or the rollback'
    if not os.path.isdir(top) or os.path.islink(top) or os.path.realpath(top) != os.path.join(os.path.realpath(c.atts), n):
        return 'not a plain directory'
    if n in c.hold:
        return f'named in the hold file {c.hold_file}'
    must = ('adoption.json', f'transients/Run_{c.label}/v_deep_images.csv')
    for a in (n, nxt, roll, cur):
        if not all(os.path.isfile(os.path.join(c.atts, a, f)) and os.path.getsize(os.path.join(c.atts, a, f)) > 0 for f in must):
            return f'{a} lacks {" or ".join(must)}'
    for a in (n, roll, cur):                                 # the adopted base itself is never one of the chain's own attempts
        with open(os.path.join(c.atts, a, 'adoption.json')) as fh:
            ad = json.load(fh)
        if os.path.basename(str(ad.get('archived_attempt') or '').rstrip('/')) == n:
            return f'the archived attempt {a} was adopted from'
    if os.path.lexists(os.path.join(c.adopt_root, n)):
        return f'an adoption overlay names it ({os.path.join(c.adopt_root, n)})'
    if any(t == m['att'] for t in c.production_rows[-1:]):
        return 'the current attempt of the production register'
    own = False
    for p in sorted(glob.glob(os.path.join(c.out, '_records', 'search', f'{c.cell}_{c.stokes}_*.json'))):
        with open(p, 'rb') as fh:
            raw = fh.read()
        if n.encode() not in raw:
            continue
        rec = json.loads(raw)
        if rec.get('status') != 'done':
            continue
        pub, bases = _record_attempts(rec)
        if pub == n and (rec.get('meta') or {}).get('mode') == 'incremental':
            own = True
        elif pub != n and n in bases and pub != nxt:
            return f'the record {os.path.basename(p)} names it as the base of {pub}'
    if not own:
        return 'no done record of an append names it as its attempt (only an attempt the per-hour append made is pruned)'
    nights = [c.nights(os.path.join(c.atts, a)) for a in (n, roll, cur)]
    if not nights[0] or not nights[0] <= nights[1] <= nights[2]:
        return f'the rollback or the current attempt does not hold every night of it ({[len(x) for x in nights]} nights)'
    # by name and size: the rollback's own files passed their content tests when it was published
    a, b = (image_files(os.path.join(c.atts, x), c.label, c.stokes, names_only=True) for x in (n, roll))
    lost = sorted(set(a) - set(b))
    if lost:
        return f'{len(lost)} of its {len(a)} image files are not in the rollback {roll}: {lost[:2]}'
    other = sorted(r for r in a if a[r] != b[r])             # (the same inode number: one file with two names)
    with ThreadPoolExecutor(_LSTAT_THREADS) as ex:
        size = [dict(zip(other, ex.map(lambda r, t=os.path.join(c.atts, x): os.lstat(os.path.join(t, r)).st_size, other)))
                for x in (n, roll)]
    lost = [r for r in other if size[0][r] != size[1][r]]
    if lost:
        return (f'{len(lost)} of its {len(a)} image files have another size in the rollback {roll}: '
                f'{[(r, size[0][r], size[1][r]) for r in lost[:2]]}')
    if c.serving is None:
        return f'the served run {c.run_dir} is not on this host, so its links into the attempt cannot be read'
    if n in c.serving[0]:
        return f'served from it: {c.serving[0][n]}'
    return ''


def _has_images(top, label, stokes, serving):
    """True when the attempt directory ``top`` has image files to remove: it was not pruned and has any of its three image subtrees,
    its removal did not end, or it kept those of a night (PRUNED.json kept_for) of which the served run has no directory any
    more (``serving``: serving_links' result, or None). An attempt pruned before PRUNED.json existed has none."""
    d = _ATTS.pruned(top)
    if d is not None and d['state'] == 'done':
        return serving is not None and not set(d['kept_for']) <= set(serving[1].get(os.path.basename(top), ()))
    if d is not None:
        return d['state'] != 'unmarked'
    return any(os.path.lexists(os.path.join(top, s)) for s in _ATTS.image_subtrees(label, stokes))


def prune(out, register, label, cell, stokes, current, lst, hold_file, nights, by=''):
    """Remove the three image subtrees of every attempt of the cell and Stokes older than the rollback (the register rows under
    ``out`` before the last two) that still has any of them, after ``current`` was published and registered in ``register``:
    oldest first, each when every condition of _why_kept holds for it, an attempt whose removal began and did not end
    (PRUNED.json, state 'started') among them. The files that the served run's night directories use stay (for_views).
    ``nights``: attempt directory -> its set of nights (deep_step._nights). Returns [{'attempt', 'pruned', 'why' | 'files',
    'folders', 'seconds' and, when files stayed for a night, 'kept_for', 'kept_images'}], one per such attempt. Never raises on
    a failure of the removal: it is in 'why'."""
    done = []
    try:
        from types import SimpleNamespace
        from exopipe.phase3.config import CFG as cfg
        from exopipe.phase3.lib.catalog.incremental_deep import VIEW_DIR
        rows = [f'{cell}_{stokes}_{t}' for _h, t in _ATTS.register_rows(register, cell)]
        atts = os.path.join(out, 'attempts')
        run_dir = os.path.join(cfg.paths.TRANSIENTS_ROOT, f'Run_{label}')

        def serving():                          # read again for each attempt, just before its files go
            return serving_links(run_dir, lst, cell, stokes, label, cfg.catalog_incremental.DEEP_NIGHT_DIR, VIEW_DIR) \
                if os.path.isdir(run_dir) else None
        now = serving()
        todo = [i for i in range(len(rows) - 2) if _has_images(os.path.join(atts, rows[i]), label, stokes, now)]
    except Exception as e:                      # noqa: a failure here is recorded, the append stands
        return [dict(attempt=None, pruned=False, why=f'{type(e).__name__}: {e}'[:300])]
    for i in todo:
        r = dict(attempt=rows[i], pruned=False)
        done.append(r)
        try:
            if rows[-1] != current:
                r['why'] = f'the register\'s current attempt is {rows[-1]}, not the one just published ({current})'
                continue
            try:
                hold = read_hold(hold_file)
            except (OSError, ValueError) as e:
                r['why'] = f'the hold file {hold_file} cannot be read ({type(e).__name__}: {e}): nothing is removed without it'
                continue
            c = SimpleNamespace(
                out=out, atts=atts, label=label, cell=cell, stokes=stokes, nights=nights, hold=hold, hold_file=hold_file,
                adopt_root=cfg.search_run.ADOPT_ROOT, run_dir=run_dir,
                production_rows=[t for _h, t in _ATTS.register_rows(
                    os.path.join(cfg.paths.OPS_ROOT, cfg.search_run.REGISTER.format(stokes=stokes)), cell)],
                serving=serving())
            r['why'] = _why_kept(rows[i], rows, i, c)
            if not r['why']:
                r.update(remove(os.path.join(atts, rows[i]), label, stokes, successor=rows[i + 1], rollback=rows[-2],
                                current=rows[-1], by=by, views=c.serving[1].get(rows[i])), pruned=True)
                del r['why']
        except Exception as e:                  # noqa: as above; PRUNED.json 'started' is taken up by the next append
            r['why'] = f'{type(e).__name__}: {e}'[:300]
    return done


def _remove_but(top, rel, keep, dirs):
    """Remove the directory ``rel`` of ``top``; when it is one of ``dirs`` - it leads to a file of ``keep`` - what is below it but
    the files ``keep`` and the directories ``dirs``."""
    p = os.path.join(top, rel)
    if rel not in dirs:
        if os.path.lexists(p):
            shutil.rmtree(p)
        return
    with os.scandir(p) as it:
        entries = [(e.name, e.is_dir(follow_symlinks=False)) for e in it]
    for n, is_dir in entries:
        if is_dir:
            _remove_but(top, os.path.join(rel, n), keep, dirs)
        elif os.path.join(rel, n) not in keep:
            os.remove(os.path.join(p, n))


def remove(top, label, stokes, successor, rollback, current, by='', views=None):
    """Remove the three image subtrees of the attempt ``top``, except the files that the served run's night directories ``views``
    ({night: path}, serving_links) use (for_views). PRUNED.json is written first (state 'started'), and again (state 'done') when
    the image files left are the kept ones, the same inodes, and every other file of the attempt still has its size and
    modification time; raises otherwise. Its 'removed' counts what went per subtree; when files stay it also has 'held' (what
    each subtree held), 'kept_for' (views) and 'kept_images' (their names). Returns {'files', 'folders', 'seconds'}, and
    'kept_for' (the nights) and 'kept_images' (their number) when files stay."""
    from exopipe.phase3.core.record import atomic_write_json
    t0, m, views = time.time(), os.path.join(top, _ATTS.PRUNED), views or {}
    subs = _ATTS.image_subtrees(label, stokes)

    def kept():
        return {r: [st.st_size, st.st_mtime_ns] for r, st in files_below(top, skip=subs)[0].items() if r != _ATTS.PRUNED}
    before = kept()
    rec = dict(version=VERSION, state='started', attempt=os.path.basename(top), utc=_utc(), by=by, successor=successor,
               rollback=rollback, current=current, removed={}, kept=before)
    held, have, stayed = {}, {}, ()             # what each subtree held; the image files there now; those an earlier removal kept
    if os.path.lexists(m):                      # a removal that began earlier: what it had counted stays in the record
        with open(m) as fh:
            old = json.load(fh)
        rec.update(utc=old['utc'], resumed=_utc())
        held, stayed = old.get('held', old['removed']), old.get('kept_images', ())
    for s in subs:
        p = os.path.join(top, s)
        if not os.path.lexists(p):
            continue
        if os.path.islink(p) or not os.path.isdir(p):
            raise RuntimeError(f'{p} is not a plain directory')
        ff, nd = files_below(p, names_only=True)
        held.setdefault(s, dict(files=len(ff), folders=nd + 1))
        have.update({os.path.join(s, r): i for r, i in ff.items()})
    # (a file an earlier removal kept for one of these nights is asked for again: lost since, the check below fails)
    keep = {r: have.get(r) for r in for_views(set(have) | set(stayed), label, stokes, views)}
    dirs = {d for r in keep for d in _parents(r) if d.startswith(subs)}
    for s, h in held.items():
        n = dict(files=sum(r.startswith(s + '/') for r in keep), folders=sum((d + '/').startswith(s + '/') for d in dirs))
        if n != h:
            rec['removed'][s] = {k: h[k] - n[k] for k in n}
    if keep:
        rec.update(held=held, kept_for=views, kept_images=sorted(keep))
    atomic_write_json(m, rec, durable=True, place=True)
    for s in subs:
        _remove_but(top, s, keep, dirs)
    left = [s for s in subs if os.path.lexists(os.path.join(top, s)) and s not in dirs]
    images, after = image_files(top, label, stokes, names_only=True), kept()
    if left or images != keep or after != before:
        wrong = sum(images.get(r, -1) != keep.get(r, -1) for r in set(images) | set(keep))
        raise RuntimeError(f'{os.path.basename(top)}: after the removal {left or "no subtree"} left, '
                           f'{sum(after.get(k) != v for k, v in before.items())} of {len(before)} kept files changed, '
                           f'{wrong} image files not as they should be ({len(keep)} to keep for a night directory)')
    rec.update(state='done', finished=_utc())
    atomic_write_json(m, rec, durable=True, place=True)
    tot = {k: sum(v[k] for v in rec['removed'].values()) for k in ('files', 'folders')}
    return dict(tot, seconds=round(time.time() - t0, 1), **(dict(kept_for=sorted(views), kept_images=len(keep)) if keep else {}))


def _parents(rel):
    """The directories that lead to the relative path ``rel``, nearest first."""
    d = os.path.dirname(rel)
    while d:
        yield d
        d = os.path.dirname(d)
