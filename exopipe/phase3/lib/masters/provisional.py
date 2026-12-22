"""Identity of a deep cell's provisional masters: <cell>/coadd_provisional/PROVENANCE.json.

A night admitted after the build gets its stage-2 residual rms against the build's PROVISIONAL masters, and the search-tier
gate compares that number with the values the build recorded for its own nights (residuals_provisional.csv,
coadd_final/stage2_verdict.csv). The comparison holds only when the file in coadd_provisional/ is the one those values were
measured against. A file that is only present does not show that: until 2026-12-22 the provisional masters of 284 of the 456
installed cells came from another build than their stage-2 record (RESULT-20261222-PLACE-266-REBUILT-PROVISIONAL-DEEP-MASTERS-
CONTENT-TEST-PASS), and nothing in the files said so (the header has NCOADD, no night list).

The record names, per file, its sha256, NCOADD and nights, and the sha1 of the stage-2 records it belongs to. Two ways to
make one (``basis``):
  build      the masters build, after its last co-add pass (deep_stages.build): the files and the records are of one run.
  evidence   `masters --tier deep --stages provisional-identity`, for a cell built before builds wrote the record: the nights
             and how each file was made come from the evidence table pinned in config (masters_admit.PROVISIONAL_EVIDENCE),
             and the stage refuses unless the files and the records on disk are the ones that table describes.
``recheck`` is the content test (class provisional_identity) and the admission's gate (``problem``: admit_stages.
provisional_problem). It compares the files with the record, never with data_decisions.csv: a night excluded since the build
stays in the provisional master and in the statistics as built (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-
SINCE-AS-BUILT); what matters here is that both belong together. ``nights_left_out`` lists the nights the stage-2 record has
a value for and the file does not hold (a master made again without the nights excluded since).
"""
import csv
import json
import math
import os

FILE = 'PROVENANCE.json'
VERSION = 1
KEYS = ('version', 'cell', 'basis', 'run_id', 'commit', 'evidence', 'files', 'records')
FILE_KEYS = ('stokes', 'sha256', 'ncoadd', 'nights', 'nights_left_out', 'made')
DIR = 'coadd_provisional'
PROV = (('I', 'I_deep_Taper_R075'), ('V', 'V_deep_Taper_R0'))      # coadd_provisional/: the build's provisional masters
BUILD_RECORD = 'residuals_provisional.csv'
EVIDENCE_COLUMNS = ('cell', 'stokes', 'file', 'sha256', 'ncoadd', 'nights', 'nights_left_out', 'records', 'made', 'evidence')


class NoIdentity(ValueError):
    """The cell's files and records do not give an identity record (the reason)."""


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


def path_of(cell_dir):
    return os.path.join(cell_dir, DIR, FILE)


def files_of(cell_dir):
    """[(stokes, file name)] of the provisional masters present in the cell."""
    sc = os.path.basename(os.path.normpath(cell_dir)).split('_', 1)[1]
    return [(st, f'{v}_{sc}.fits') for st, v in PROV if os.path.exists(os.path.join(cell_dir, DIR, f'{v}_{sc}.fits'))]


def record_nights(cell_dir):
    """{'I': [...], 'V': [...]}: the nights whose residual against each provisional master the build recorded
    (residuals_provisional.csv): every row for I; for V the rows with a finite V value - the build co-adds exactly the
    aligned nights and then measures each of them (coadd.run_provisional_lst_freq)."""
    with open(os.path.join(cell_dir, BUILD_RECORD), newline='') as f:
        rows = list(csv.DictReader(f))

    def finite(x):
        try:
            return math.isfinite(float(x))
        except (TypeError, ValueError):
            return False
    return {'I': sorted(r['date'] for r in rows), 'V': sorted(r['date'] for r in rows if finite(r.get('v_rms_mjy')))}


def record_paths(cell_dir):
    """The stage-2 records of the cell, relative to it: residuals_provisional.csv, and coadd_final/stage2_verdict.csv when
    the build wrote one."""
    from exopipe.phase3.lib.masters import membership as MB
    verdict = os.path.join('coadd_final', MB.VERDICT_FILE)
    return [BUILD_RECORD] + ([verdict] if os.path.exists(os.path.join(cell_dir, verdict)) else [])


def record_sha1s(cell_dir):
    from exopipe.phase3.lib.masters import deep_inplace as IP
    return {rel: IP.sha1_file(os.path.join(cell_dir, rel)) for rel in record_paths(cell_dir)}


def ncoadd(path):
    from astropy.io import fits
    n = fits.getheader(path, memmap=False).get('NCOADD')
    return None if n is None else int(n)


def compute(cell_dir, basis, made, run_id='', commit='', nights=None, evidence=None):
    """The record of one cell from its files and records on disk. ``nights`` {stokes: [nights in the file]}, default the
    nights of the stage-2 record (a build). ``made``: how each file was made, one text or {stokes: text}. Raises NoIdentity
    when a file's NCOADD is not the number of its nights or a night is not in the record."""
    if not os.path.exists(os.path.join(cell_dir, BUILD_RECORD)):
        raise NoIdentity(f'{BUILD_RECORD} missing: no stage-2 record the provisional masters belong to')
    rec, files = record_nights(cell_dir), {}
    for st, name in files_of(cell_dir):
        held = sorted((nights or rec)[st])
        p = os.path.join(cell_dir, DIR, name)
        files[name] = dict(stokes=st, sha256=sha256_file(p), ncoadd=ncoadd(p), nights=held,
                           nights_left_out=sorted(set(rec[st]) - set(held)), made=made[st] if isinstance(made, dict) else made)
    out = dict(version=VERSION, cell=os.path.basename(os.path.normpath(cell_dir)), basis=basis, run_id=run_id,
               commit=commit, evidence=evidence or {}, files=files, records=record_sha1s(cell_dir))
    bad = problems(out, cell_dir)
    if bad:
        raise NoIdentity('; '.join(bad[:3]))
    return out


def problems(rec, cell_dir):
    """[why the record is not that of the cell's provisional masters and stage-2 records as they are on disk now]."""
    cell = os.path.basename(os.path.normpath(cell_dir))
    if rec.get('version') != VERSION:
        return [f'version {rec.get("version")!r}, not {VERSION}']
    if set(rec) != set(KEYS):
        return [f'keys {sorted(set(rec) ^ set(KEYS))} not those of a version-{VERSION} record']
    probs = []
    if rec['cell'] != cell:
        probs.append(f'the record is of cell {rec["cell"]!r}, not {cell}')
    if rec['basis'] not in ('build', 'evidence'):
        probs.append(f'basis {rec["basis"]!r}')
    now = record_sha1s(cell_dir) if os.path.exists(os.path.join(cell_dir, BUILD_RECORD)) else {}
    for rel in sorted(set(now) | set(rec['records'])):
        want, got = rec['records'].get(rel), now.get(rel)
        if want != got:
            probs.append(f'stage-2 record {rel}: ' + ('missing' if got is None else f'sha1 {got}') + ', the provisional '
                         f'masters belong to ' + ('a build without one' if want is None else f'the one with sha1 {want}'))
    here = dict((name, st) for st, name in files_of(cell_dir))
    nights = record_nights(cell_dir) if BUILD_RECORD in now else {'I': [], 'V': []}
    for st in ('I', 'V'):                            # what the build measured must be there and recorded
        if nights[st] and st not in here.values():
            probs.append(f'no provisional {st} master in {DIR}/, and the stage-2 record holds {len(nights[st])} {st} value(s)')
    for name in sorted(set(here) | set(rec['files'])):
        e = rec['files'].get(name)
        if e is None:
            probs.append(f'{name} is not in the record')
            continue
        if name not in here:
            probs.append(f'{name} recorded, but missing')
            continue
        if set(e) != set(FILE_KEYS) or e['stokes'] != here[name]:
            probs.append(f'{name}: entry {sorted(e)} (Stokes {e.get("stokes")!r}) is not a {here[name]} entry of version {VERSION}')
            continue
        got = sha256_file(os.path.join(cell_dir, DIR, name))
        if got != e['sha256']:
            probs.append(f'{name}: sha256 {got}, the record is of a file with sha256 {e["sha256"]}')
            continue
        n = ncoadd(os.path.join(cell_dir, DIR, name))
        if not e['nights'] or len(set(e['nights'])) != len(e['nights']) or not (n == e['ncoadd'] == len(e['nights'])):
            probs.append(f'{name}: {len(set(e["nights"]))} different night(s) listed, NCOADD {n} (recorded {e["ncoadd"]})')
        if now and (set(e['nights']) & set(e['nights_left_out'])
                    or set(e['nights']) | set(e['nights_left_out']) != set(nights[here[name]])):
            odd = sorted((set(e['nights']) | set(e['nights_left_out'])) ^ set(nights[here[name]])) \
                or sorted(set(e['nights']) & set(e['nights_left_out']))
            probs.append(f'{name}: its nights and the nights left out are not the {len(nights[here[name]])} nights of '
                         f'{BUILD_RECORD} ({odd[:4]})')
    return probs


def read(cell_dir):
    with open(path_of(cell_dir)) as f:
        return json.load(f)


def recheck(path):
    """[problems] of <cell>/coadd_provisional/PROVENANCE.json (or of a temporary file beside it): the content test."""
    with open(path) as f:
        rec = json.load(f)
    if not isinstance(rec, dict):
        return ['not a record (no JSON object)']
    return problems(rec, os.path.dirname(os.path.dirname(os.path.abspath(path))))


def problem(cell_dir):
    """Why an admitted night cannot be measured against the cell's provisional masters, else None: no identity record, or one
    that is not of the files and the stage-2 records on disk (each word of ``problems`` says which differs)."""
    p = path_of(cell_dir)
    if not os.path.exists(p):
        return (f'{p} missing: nothing shows that the provisional masters are the ones the cell\'s stage-2 values were '
                f'measured against. For the cells installed on 2026-12-22, their files unchanged since, `masters --tier deep '
                f'--stages provisional-identity` writes it from the evidence table (it refuses every other cell); any other '
                f'cell needs a rebuild and its installation (the build writes the record)')
    try:
        bad = recheck(p)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        bad = [f'unreadable ({type(e).__name__}: {e})']
    if bad:
        return (f'{p}: the provisional masters are not the ones the cell\'s stage-2 values were measured against '
                f'({"; ".join(bad[:3])[:600]}) - an admitted night\'s stage-2 value would not compare with the build\'s; '
                f'not admitted (restore the files, or rebuild the cell)')
    return None


def evidence_rows(table, cell):
    """{stokes: row} of the evidence table for the cell ({} when it has none)."""
    with open(table, newline='') as f:
        rd = csv.DictReader(f)
        if tuple(rd.fieldnames or ()) != EVIDENCE_COLUMNS:
            raise NoIdentity(f'{table}: columns {rd.fieldnames}, not {list(EVIDENCE_COLUMNS)}')
        return {r['stokes']: r for r in rd if r['cell'] == cell}


def from_evidence(cell_dir, rows, table, sha1, run_id='', commit=''):
    """The record of a cell built before builds wrote one, from its rows of the evidence table. Raises NoIdentity when a file
    or a stage-2 record on disk is not the one the table describes."""
    bad = []
    for st, name in files_of(cell_dir):
        if st not in rows:
            bad.append(f'{name}: no row in the evidence table')
    now = record_sha1s(cell_dir) if os.path.exists(os.path.join(cell_dir, BUILD_RECORD)) else {}
    for st, r in sorted(rows.items()):
        p = os.path.join(cell_dir, DIR, r['file'])
        if not os.path.exists(p):
            bad.append(f'{r["file"]} missing')
            continue
        got = sha256_file(p)
        if got != r['sha256']:
            bad.append(f'{r["file"]}: sha256 {got}, the evidence is of a file with sha256 {r["sha256"]}')
        if ncoadd(p) != int(r['ncoadd']):
            bad.append(f'{r["file"]}: NCOADD {ncoadd(p)}, the evidence says {r["ncoadd"]}')
        if json.loads(r['records']) != now:
            bad.append(f'the stage-2 records on disk ({now}) are not those the evidence names for {r["file"]} ({r["records"]})')
    if bad:
        raise NoIdentity('; '.join(bad[:3]))
    return compute(cell_dir, 'evidence', {st: r['made'] for st, r in rows.items()}, run_id=run_id, commit=commit,
                   nights={st: r['nights'].split() for st, r in rows.items()},
                   evidence=dict(table=os.path.basename(table), sha1=sha1, **{st: r['evidence'] for st, r in rows.items()}))
