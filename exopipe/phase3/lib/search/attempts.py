"""Search attempt directories: their names, their order, and which one is current - one grammar for lib/search/deep_step,
lib/search/tests and lib/frames/deep_step.

Production writes an attempt as <collect root>/<label>_collect_<host>/attempts/<cell>_<S>_<TAG>, TAG one of:
  <UTC>        YYYYmmddTHHMMSS: a search attempt (exopipe_ops p3s5_search_fleet.sh:194 'date -u +%Y%m%dT%H%M%S'; the search step
               names its attempts the same way);
  <UTC>stdrop  the search-tier drop patch of 2026-10-30 (exopipe_ops p3s5_searchtier_drop_20261030.py:65): a hard-linked copy of the
               cell's published attempt in which the epochs the 2.0 x median gate newly refuses are dropped - their catalogue, ledger
               and candidate rows removed, their image rows in the search's refused form, refusal rows tagged <UTC>stdrop - and
               every other row is its source's; each of its logs names the source ('P3S5-STDROP <tag>: ...; source attempt <dir>;').
               142 attempts (108 I + 34 V), each the last register row of its (cell, Stokes) (census 2026-11-02). The tool
               rewrites only the catalogue, the two ledgers, the searchtier refusal file, the candidates and the logs; every other
               file is a hard link to its source's. A future patch made from a source holding search_table_record.csv (written
               since production exopipe 55b0263, 2026-10-18) would carry the source's verdicts of the dropped nights, whose
               gate-ledger rows it removed, and the search_table_record content test (lib/search/tests.py) would refuse it; none of
               the 142 holds one (their sources were searched 2026-10-04 to 10-13).
A '<...>.part' directory is a copy in progress (11 on disk) and never an attempt. No other form exists among the 3,446 attempt
directories of p3s4, p3s5 and p3t4 (census 2026-11-02). (The frames step's own attempts add '_<n>' when two start in one second:
lib/frames/deep_step._new_attempt.)
ORDER: attempts are ordered by their UTC - production's merge orders a cell's attempts by att[:15] (p3s3_merge.py) - and a drop
patch's UTC is later than its source's.
CURRENT: the last row of the register published_<S>.csv for (cell, Stokes) - production's rule (p3s3_sources.published_attempts:
'last entry wins'; the drop tool appends its row, :125-126). A drop patch therefore supersedes the attempt it patched and a later
re-search supersedes the patch; one attempt is current at a time (lib/search/deep_step.resolve_published reads the registers so).
PRUNED: an attempt older than the rollback keeps its records, tables and logs and loses its image files, the three subtrees of
image_subtrees (the per-hour append does it: lib/search/attempt_files.prune), except the files of a night that a night directory of
the served run links to (PRUNED.json names them). pruned() tells such an attempt, by its PRUNED.json or,
for the 958 attempts of the one-off removal of 2026-12-22 (which wrote no PRUNED.json), by its content; a reader that needs the
image files refuses with pruned_words().
"""
import csv
import glob
import json
import os
import re

UTC_RX = r'\d{8}T\d{6}'
SUFFIXES = ('stdrop',)
TAG_RX = UTC_RX + '(?:' + '|'.join(SUFFIXES) + ')?'
NAME = re.compile(r'^(?P<cell>\d\dh_(?:\d+MHz|Red|Green|Blue|Full))_(?P<s>[IV])_(?P<att>(?P<utc>' + UTC_RX + r')(?P<suffix>'
                  + '|'.join(SUFFIXES) + r')?)$')
STDROP_LOG = re.compile(r'^P3S5-STDROP (?P<tag>\S+): .*; source attempt (?P<src>\S+);')


def parse(path):
    """The NAME match of an attempt directory (its basename), or None."""
    return NAME.match(os.path.basename(str(path).rstrip('/')))


def utc(tag):
    """The UTC (YYYYmmddTHHMMSS) of an attempt tag, or None when the tag is not of the grammar."""
    m = re.match('^(' + UTC_RX + ')(?:' + '|'.join(SUFFIXES) + ')?$', tag or '')
    return m.group(1) if m else None


def stdrop_source(attempt_dir):
    """The directory a drop-patched attempt was made from, as its logs name it (the line of its own tag), or None (not a drop patch,
    or no such line)."""
    m = parse(attempt_dir)
    if not m or m['suffix'] != 'stdrop' or not os.path.isdir(attempt_dir):
        return None
    for fn in sorted(os.listdir(attempt_dir)):
        if fn.endswith('.log'):
            with open(os.path.join(attempt_dir, fn), errors='replace') as fh:
                for ln in fh:
                    x = STDROP_LOG.match(ln)
                    if x and x['tag'] == m['att']:
                        return x['src']
    return None


def searched_attempt(attempt_dir, _depth=0):
    """The attempt whose search wrote an attempt's rows: a search attempt itself; for a drop patch its source (its rows are the
    source's; the dropped epochs' image rows keep the source's values), followed through a patch of a patch - the path the logs name,
    which may be gone from disk; None when it cannot be told (no attempt name, or a drop patch whose logs name no source)."""
    m = parse(attempt_dir)
    if not m:
        return None
    if not m['suffix']:
        return attempt_dir
    src = stdrop_source(attempt_dir) if _depth < 8 else None
    return searched_attempt(src, _depth + 1) if src else None


def rows_utc(attempt_dir):
    """The UTC of the search whose rows an attempt holds (searched_attempt) - what an expectation by code generation must use - or
    None."""
    s = searched_attempt(attempt_dir)
    return parse(s)['utc'] if s else None


def register_lines(path):
    """[(cell, host, tag)] of a register published_<S>.csv (lines cell,host,tag), in file order; [] when there is none - THE
    register parser (register_rows; deep_omission.lst_deep_cells)."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                out.append((parts[0], parts[1], parts[2]))
    return out


def register_rows(path, cell):
    """[(host, tag)] of ``cell`` in a register published_<S>.csv (lines cell,host,tag), in file order; [] when there is none."""
    return [(h, t) for c, h, t in register_lines(path) if c == cell]


# ---- an attempt whose image files were removed ----------------------------------------------------------------------------
PRUNED = 'PRUNED.json'              # in the attempt: what was removed, when, and the attempt that superseded it


def image_subtrees(label, stokes):
    """The three subtrees of a deep attempt that hold its image files, relative to the attempt: the candidates' cutouts, the
    sigma-stack maps and the searched frames of the Stokes. A search writes each file in them once; nothing in the code
    rewrites or appends to one after the attempt is published (the records that are appended to or rewritten - the tables,
    gate_population.csv, refusals/, size_rule.json, the logs - are all outside them)."""
    return (f'transients/Run_{label}/candidates', f'transients/Run_{label}/sigstack',
            f'Run_{label}/{"iresid" if stokes == "I" else "vresid"}')


def _held_images(attempt_dir, label, stokes):
    """True when the attempt's image table holds a night of the Stokes the search measured (a row with detections before any
    cut): that night's frame was written, so an attempt without any of the three subtrees has lost it."""
    p = os.path.join(attempt_dir, 'transients', f'Run_{label}', 'v_deep_images.csv')
    try:
        with open(p, newline='') as fh:
            return any(r.get('stokes') == stokes and (r.get('n_raw_floor') or r.get('n_ident5') or '0') not in ('0', '0.0')
                       for r in csv.DictReader(fh))
    except OSError:
        return False


def pruned(attempt_dir):
    """None for an attempt that holds its image files, else what is known of their removal: {'marker': the path of
    PRUNED.json or None, 'state', 'subtrees': [the subtrees removed, relative], 'successor', 'utc', 'kept_for': {night: the
    path in the served run that its files were kept for}, 'kept_images': [those files, relative]}. PRUNED.json decides when it
    exists ('state' 'started': the removal began and may be incomplete; an unreadable one is still a pruned attempt,
    'state' 'unreadable'). Without one, an attempt whose image table holds a searched night and which has none of the three
    subtrees was pruned before the marker existed ('state' 'unmarked')."""
    m = parse(attempt_dir)
    if not m or not os.path.isdir(attempt_dir):
        return None
    runs = sorted(glob.glob(os.path.join(attempt_dir, 'transients', 'Run_*')))
    subs = [s for r in runs for s in image_subtrees(os.path.basename(r)[4:], m['s'])]
    p = os.path.join(attempt_dir, PRUNED)
    if os.path.lexists(p):
        try:
            with open(p) as fh:
                d = json.load(fh)
            return dict(marker=p, state=d['state'], subtrees=sorted(d['removed']), successor=d.get('successor'), utc=d.get('utc'),
                        kept_for=dict(d.get('kept_for', ())), kept_images=list(d.get('kept_images', ())))
        except (OSError, ValueError, KeyError, TypeError):
            return dict(marker=p, state='unreadable', subtrees=subs, successor=None, utc=None, kept_for={}, kept_images=[])
    if any(os.path.lexists(os.path.join(attempt_dir, s)) for s in subs):
        return None
    if any(_held_images(attempt_dir, os.path.basename(r)[4:], m['s']) for r in runs):
        return dict(marker=None, state='unmarked', subtrees=subs, successor=None, utc=None, kept_for={}, kept_images=[])
    return None


def removed_by_rule(path):
    """True for a subtree that the PRUNED.json of its attempt names as removed, or a path inside one: gone by rule, not lost. A
    file it names as kept, and a directory that leads to one, is not. A PRUNED.json that cannot be read names nothing."""
    head, sep, rest = os.path.abspath(path).rpartition('/attempts/')
    name, _s, rel = rest.partition('/')
    d = pruned(os.path.join(head, 'attempts', name)) if sep and rel else None
    return bool(d and d['marker'] and d['state'] != 'unreadable' and any((rel + '/').startswith(s + '/') for s in d['subtrees'])
                and not any((k + '/').startswith(rel + '/') for k in d['kept_images']))


def pruned_words(attempt_dir):
    """'' for an attempt that holds its image files, else why it cannot be used where they are needed, naming PRUNED.json."""
    d = pruned(attempt_dir)
    if d is None:
        return ''
    b = os.path.basename(str(attempt_dir).rstrip('/'))
    if d['marker'] is None:
        return (f'{b} holds no image files (none of {", ".join(d["subtrees"])}, while its image table holds searched nights): '
                f'they were removed after later attempts superseded it; it has no {PRUNED} (removed before {PRUNED} was written '
                f'for such attempts)')
    held = (f'only the image files a night directory of the served run uses (night {", ".join(sorted(d["kept_for"]))})'
            if d['kept_images'] else 'no image files')
    return (f'{b} holds {held}: {d["marker"]} ({d["state"]}) names {", ".join(d["subtrees"]) or "nothing"} as removed'
            + (f' at {d["utc"]}' if d['utc'] else '') + (f', superseded by {d["successor"]}' if d['successor'] else ''))
