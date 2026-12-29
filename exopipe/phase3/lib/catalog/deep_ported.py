"""Shell logic of the deep publish pass, ported to Python (DESIGN 11.1: launchers are ported, modules are called in place).

Each function names the lines it replaces. The two heredocs (PYS split, PYU0 union) are reproduced byte for byte: same
reads, same csv module calls, same row order and line endings (tests/test_catalog-deep.py runs the production heredoc
text and this port on the same synthetic run and compares the files). The differences are the ones the refactor asks
for and that change no product: the run directory is a parameter (the heredocs hard-code
/data07/gh/phase3/transients/Run_<label>, ops/p3s3_pass.sh:68, :105), the union reads only the files the associate
records list (no glob, DESIGN 11.5 / D9), and every file is written atomically (tmp + rename).
"""
import csv
import glob
import json
import math
import os

from exopipe.phase3.core import placement


def _atomic_dictwriter_rows(path, fieldnames, rows, extrasaction='raise'):
    # the directory's group and ACL, or the replaced file's (core/placement.py)
    with placement.atomic(path) as tmp, open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction=extrasaction)
        w.writeheader()
        w.writerows(rows)


def split_selection(run_dir, stokes=('V', 'I'), tiers=('wb', 'sb')):
    """ops/p3s3_pass.sh:66-76 (heredoc PYS): selected_all.csv -> selected_<S>_<tier>.csv, tier sb = 'MHz' in band.
    Returns {(S, tier): rows}. A split that cannot be written raises (D10: the pass aborts)."""
    rows = list(csv.DictReader(open(f'{run_dir}/selected_all.csv')))
    out = {}
    for st in stokes:
        for tier in tiers:
            sub = [r for r in rows if r['stokes'] == st and (('MHz' in r['band']) == (tier == 'sb'))]
            _atomic_dictwriter_rows(f'{run_dir}/selected_{st}_{tier}.csv',
                                    list(rows[0].keys()) if rows else ['cand_id'], sub)
            out[(st, tier)] = len(sub)
    return out


def union_bands(files_by_tier, tiers):
    """The bands of the union: every <band> with a <band>_sources_survivors.csv in a primary tier (PYU0 line 112)."""
    return sorted({os.path.basename(p).split('_sources_')[0] for K in tiers for p in files_by_tier.get(K, ())
                   if p.endswith('_sources_survivors.csv')})


def union_tiers(run_dir, files_by_tier, tiers, kinds, out_dir=None):
    """ops/p3s3_pass.sh:103-129 (heredoc PYU0, D9 fix 09995b5): the FOUR PRIMARY TIERS only, one row per (Stokes,
    source_id), each row carrying its 'stokes'; the header is every tier's columns in first-seen order (+ 'stokes').
    ``files_by_tier`` = {K: [paths]} - the files the associate record of tier K lists (a file not listed does not
    exist for the union). Returns [written paths]."""
    out_dir = out_dir or f'{run_dir}/source_catalogs'
    listed = {K: {os.path.abspath(p) for p in files_by_tier.get(K, ())} for K in tiers}
    written = []
    for b in union_bands(files_by_tier, tiers):
        for kind in kinds:
            rows = []
            hdr = []
            seen = set()
            for K in tiers:
                p = f'{run_dir}/source_catalogs_{K}/{b}_{kind}.csv'
                if os.path.abspath(p) not in listed[K]:
                    continue
                for r in csv.DictReader(open(p)):
                    for c in r:
                        if c not in hdr:
                            hdr.append(c)
                    k = (K[0], r.get('source_id') or tuple(r.values()))
                    if k in seen:
                        continue
                    seen.add(k)
                    r['stokes'] = K[0]
                    rows.append(r)
            if hdr:
                if 'stokes' not in hdr:
                    hdr.append('stokes')
                os.makedirs(out_dir, exist_ok=True)
                path = f'{out_dir}/{b}_{kind}.csv'
                _atomic_dictwriter_rows(path, hdr, rows, extrasaction='ignore')
                written.append(path)
    return written


# ---- what the in-place modules will read (compared with the records before they run: no stale file may enter) -------

def identity_reads(run_dir, skip_dirs):
    """The survivors files ops/p3s3_identity.py reads (:22-31) and the union copies it rewrites (:92)."""
    tier = [f for f in sorted(glob.glob(f'{run_dir}/source_catalogs_*/*_sources_survivors.csv'))
            if os.path.basename(os.path.dirname(f)) not in skip_dirs]
    union = sorted(glob.glob(f'{run_dir}/source_catalogs/*_sources_survivors.csv'))
    return {os.path.abspath(f) for f in tier}, {os.path.abspath(f) for f in union}


def identity_row_fallbacks(tier_files):
    """WAVE2 B-30 pre-check (M4) of ops/p3s3_identity.py's row parse (:34-39) over the files it reads: (rows without a positive
    finite pos_err_arcsec - empty / 0 the module takes as 60 arcsec; one NaN makes the run's search radius (K x sqrt 2 x the
    largest error) NaN, so NO row of the run associates; inf associates with every row; a negative one (hypot in the test)
    names its identity as the 'smallest' error; rows it cannot parse - it
    leaves them out of every identity), each as '<tier dir>/<file>:<row>'. A row missing a column it indexes makes the module
    itself fail (the stage refuses, D-G21), so it is not listed here."""
    import math
    noerr, bad = [], []
    for f in sorted(tier_files):
        tag = f'{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)}'
        with open(f, newline='') as fh:
            for i, r in enumerate(csv.DictReader(fh)):
                try:                       # the module's own order (:35-37): the first exception decides, as there
                    r['band']
                    float(r['ra'])
                    float(r['dec'])
                    pe = float(r.get('pos_err_arcsec') or 0)
                    r['source_id']
                    abs(float(r.get('best_snr') or 0))
                except KeyError:
                    continue
                except ValueError:
                    bad.append(f'{tag}:{i}')
                    continue
                if not (math.isfinite(pe) and pe > 0):
                    noerr.append(f'{tag}:{i}')
    return noerr, bad


def ephem_retro_rows(run_dir):
    """WAVE2 B-30 pre-check (M4) of ops/p3s2_ephem_filter.py (:45-46): the I rows of <run>/selected_all.csv whose Jupiter /
    Moon separations it computes (empty jupiter_deg) - at the epoch's DATE-OBS (its :24-38), not the frame mid-time."""
    n = 0
    with open(os.path.join(run_dir, 'selected_all.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r.get('stokes') == 'I' and not (r.get('jupiter_deg') or '').strip():
                n += 1
    return n


def ephem_time_fallbacks(text):
    """The (cell, date) epochs ops/p3s2_ephem_filter.py timed by its LST approximation (date + LST hour as UT), from its
    printed count (:63; WAVE2 B-30)."""
    import re
    return sum(int(x) for x in re.findall(r'(\d+) \(cell,date\) fell back to the LST approximation', text or ''))


def localize_reads(run_dir, pattern):
    """The survivors files ops/build_localizations.py (:21) and source_localization.py (:112) read."""
    return {os.path.abspath(p) for p in glob.glob(f'{run_dir}/{pattern}/*_sources_survivors.csv')}


def list_reads(run_dir, tiers):
    """The survivors files ops/p3s2_transient_list.py reads (:33-40)."""
    out = set()
    for K in tiers:
        out |= {os.path.abspath(p) for p in glob.glob(f'{run_dir}/source_catalogs_{K}/*_sources_survivors.csv')
                if 'ALL_' not in p}
    return out


# ---- harvest (ops/p3s3_harvest_published.sh) -------------------------------------------------------------------------

def attempt_dir(label, node, cell, st, att, collect_roots):
    """ops/p3s3_sources.attempt_dir (:30-40): the first collect root that holds the attempt, else the last root's path."""
    rel = f'{label.lower()}_collect_{node}/attempts/{cell}_{st}_{att}'
    for r in collect_roots:
        if os.path.isdir(f'{r}/{rel}'):
            return f'{r}/{rel}'
    return f'{collect_roots[-1]}/{rel}'


def parse_sources_output(text, label, collect_roots):
    """The lines `ops/p3s3_sources.py <S...>` prints (its __main__: 'cell stokes node att harvested|NOT-HARVESTED', one per
    published (cell, Stokes), last entry winning - exactly what ops/p3s3_harvest_published.sh:24 reads) ->
    [{cell, stokes, node, att, dir, harvested}]. The module is run in place (core.legacy.run); its directory rule is
    re-applied here only to name the directory (the harvested flag is the module's)."""
    out = []
    for line in text.splitlines():
        q = line.split()
        if len(q) != 5 or q[4] not in ('harvested', 'NOT-HARVESTED') or q[1] not in ('V', 'I'):
            continue
        cell, st, node, att, state = q
        out.append(dict(cell=cell, stokes=st, node=node, att=att, harvested=state == 'harvested',
                        dir=attempt_dir(label, node, cell, st, att, collect_roots)))
    return out


def harvest_commands(a, label, host, dest_root, staging):
    """The rsync of one published, unharvested attempt (ops/p3s3_harvest_published.sh:16-23): local when the attempt's
    node is this host, else over ssh with SSH_AUTH_SOCK cleared (CLAUDE.md 8; the shell lacked the prefix).
    Returns (destination dir, argv, env additions, remote?)."""
    low = label.lower()
    cell, st, node, att = a['cell'], a['stokes'], a['node'], a['att']
    dest = f'{dest_root}/{low}_collect_{node}/attempts/{cell}_{st}_{att}'
    src = f'{staging}/{cell}_{st}_{att}'
    if node == host:
        argv = ['rsync', '-a', f'{src}/Run_{label}', f'{src}/transients', f'{src}/{cell}.log', f'{dest}/']
        return dest, argv, {}, False
    argv = ['rsync', '-a', f'{node}:{src}/Run_{label}', f'{node}:{src}/transients', f'{node}:{src}/{cell}.log', f'{dest}/']
    return dest, argv, {'SSH_AUTH_SOCK': ''}, True


def harvest_rules_command(a, label, host, dest_root, staging, required):
    """B-02: the rsync of one published, unharvested attempt's rules record (lib/search/removal_rules.RULES_RECORD, written by
    the search step into the attempt directory, deep_step.stage_detect). The shell harvest (ops/p3s3_harvest_published.sh:16-23)
    pulled the run tree and the log only, so an attempt it pulled lost its record and read as searched under 'production'
    (removal_rules.attempt_rules). ``required`` (catalog_conform.MODE 'check': conform_check.rules_findings reads every
    attempt's record): a record missing at the source fails the rsync (exit 23); otherwise a missing record is skipped
    (--ignore-missing-args: an attempt searched under 'production' has none) and a present one is still copied. Same
    destination, environment and host rule as harvest_commands. Returns (destination dir, argv, env additions, remote?)."""
    from exopipe.phase3.lib.search import removal_rules as RR
    low = label.lower()
    cell, st, node, att = a['cell'], a['stokes'], a['node'], a['att']
    dest = f'{dest_root}/{low}_collect_{node}/attempts/{cell}_{st}_{att}'
    src = f'{staging}/{cell}_{st}_{att}/{RR.RULES_RECORD}'
    opts = ['-a'] if required else ['-a', '--ignore-missing-args']
    if node == host:
        return dest, ['rsync'] + opts + [src, f'{dest}/'], {}, False
    return dest, ['rsync'] + opts + [f'{node}:{src}', f'{dest}/'], {'SSH_AUTH_SOCK': ''}, True


def harvest_adoption_command(a, label, host, dest_root, staging):
    """Option B (R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED): the rsync of an adopted attempt's adoption records
    (removal_rules.ADOPTION_RECORD and REPRODUCTION_RECORD: an attempt appended to an adopted archived attempt carries
    them beside its rules record, deep_step.stage_publish; removal_rules.attempt_rules refuses an 'adopted' record
    without its adoption.json). harvest_attempt runs it when the pulled rules record reads 'adopted'; both records must
    be at the source (no --ignore-missing-args). Same destination, environment and host rule as harvest_commands.
    Returns (destination dir, argv, env additions, remote?)."""
    from exopipe.phase3.lib.search import removal_rules as RR
    low = label.lower()
    cell, st, node, att = a['cell'], a['stokes'], a['node'], a['att']
    dest = f'{dest_root}/{low}_collect_{node}/attempts/{cell}_{st}_{att}'
    srcs = [f'{staging}/{cell}_{st}_{att}/{n}' for n in (RR.ADOPTION_RECORD, RR.REPRODUCTION_RECORD)]
    if node == host:
        return dest, ['rsync', '-a'] + srcs + [f'{dest}/'], {}, False
    return dest, ['rsync', '-a'] + [f'{node}:{s}' for s in srcs] + [f'{dest}/'], {'SSH_AUTH_SOCK': ''}, True


def _reads_adopted(attempt_dir):
    """Whether an attempt directory's rules record (as pulled, before its adoption records) reads 'adopted'; an
    unreadable record is not (removal_rules.attempt_rules refuses it where it is read)."""
    import json
    from exopipe.phase3.lib.search import removal_rules as RR
    try:
        with open(os.path.join(attempt_dir, RR.RULES_RECORD)) as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return False
    return isinstance(rec, dict) and rec.get('rules') == 'adopted'


def harvest_attempt(a, label, host, dest_root, staging, rules_required, run, pause=None):
    """Pull one published, unharvested attempt: its rules record first (harvest_rules_command), then - when that record
    reads 'adopted' (option B) - its adoption records (harvest_adoption_command), then its run tree and log
    (harvest_commands), each by ``run(argv, env additions) -> exit status``; ``pause()`` runs after each remote rsync (the
    connection-burst rule). Under ``rules_required`` a record missing at the source stops the attempt before its tree is
    pulled, so the collect root never gains an attempt the check would refuse - as does a pulled record that
    removal_rules.attempt_rules refuses (an adopted one at another rules version, say) - and a record that is not at the
    destination after the pull refuses too. An adopted attempt whose adoption records are not at the source stops before
    its tree in either mode. Returns (destination dir, None) or (destination
    dir, the failure's words)."""
    from exopipe.phase3.lib.search import removal_rules as RR
    dest, argv, extra, remote = harvest_rules_command(a, label, host, dest_root, staging, rules_required)
    os.makedirs(dest, exist_ok=True)
    rc = run(argv, extra)
    if remote and pause:
        pause()
    tag = f"{a['cell']} {a['stokes']} {a['node']} {a['att']}"
    if rc != 0:
        return dest, (f'{tag}: rules record {RR.RULES_RECORD} not pulled (rsync exit {rc})'
                      + (" - catalog_conform.MODE 'check' needs it: the attempt's removal rules cannot be told without it "
                         "(conform_check.rules_findings would read it as 'production'); the run tree was not pulled"
                         if rules_required else ''))
    if _reads_adopted(dest):
        dest, argv, extra, remote = harvest_adoption_command(a, label, host, dest_root, staging)
        rc = run(argv, extra)
        if remote and pause:
            pause()
        if rc != 0:
            return dest, (f'{tag}: its rules record reads \'adopted\' and its adoption records {RR.ADOPTION_RECORD}, '
                          f'{RR.REPRODUCTION_RECORD} were not pulled (rsync exit {rc}) - its adopted nights cannot be '
                          f'told without them; the run tree was not pulled')
    if rules_required and os.path.isfile(os.path.join(dest, RR.RULES_RECORD)):
        try:
            RR.attempt_rules(dest)
        except RuntimeError as e:
            return dest, (f"{tag}: catalog_conform.MODE 'check' cannot read the pulled attempt's rules: {e}; the run "
                          f"tree was not pulled")
    dest, argv, extra, remote = harvest_commands(a, label, host, dest_root, staging)
    rc = run(argv, extra)
    if remote and pause:
        pause()
    if rc != 0:
        return dest, f'{tag}: run tree not pulled (rsync exit {rc})'
    if rules_required and not os.path.isfile(os.path.join(dest, RR.RULES_RECORD)):
        return dest, (f"{tag}: no {RR.RULES_RECORD} in {dest} after the pull - catalog_conform.MODE 'check' needs the "
                      f"attempt's rules record")
    return dest, None


def copy_state(src, dst, keep_cell=None):
    """The state the merge reads and the staleness gate edits (published_<S>.csv, markers_<S>/), copied for a run outside
    the production roots so the gate drops markers only in the copy (spec 1.3 item 3). ``keep_cell(cell)`` filters the
    published lists (the --cells test filter). Returns {'published_V': n, ...}."""
    import shutil
    os.makedirs(dst, exist_ok=True)
    n = {}
    for st in ('V', 'I'):
        p = os.path.join(src, f'published_{st}.csv')
        if os.path.exists(p):
            keep = []
            for line in open(p):
                if not line.strip():
                    continue
                cell = line.strip().split(',')[0]
                if keep_cell is None or keep_cell(cell):
                    keep.append(line if line.endswith('\n') else line + '\n')
            with open(os.path.join(dst, f'published_{st}.csv'), 'w') as f:
                f.writelines(keep)
            n[f'published_{st}'] = len(keep)
        m = os.path.join(src, f'markers_{st}')
        if os.path.isdir(m):
            md = os.path.join(dst, f'markers_{st}')
            if os.path.isdir(md):
                shutil.rmtree(md)
            shutil.copytree(m, md, symlinks=True)
            n[f'markers_{st}'] = len(os.listdir(md))
    return n


def resolved_state(src, dst, resolved, keep_cell=None):
    """The chain's own search state (published_<S>.csv, markers_<S>/) that production's p3s3_sources.py / p3s3_merge.py read
    (env P3S3_STATE_DIR) and the staleness gate edits, written under ``dst``; production's state ``src`` is only read. Each
    published list is production's (copy_state: its history, which p3s3_merge.py's first-run refresh counts) with one row
    `cell,node,att` appended for every cell whose published attempt by the shared resolver ``resolved`` {S: {cell: (node,
    att)}} is not production's current (last) row, so p3s3_sources' last-row rule gives exactly the resolver's attempt; a
    cell production lists that ``resolved`` lacks is refused by the caller. The copied list is read with THE register parser,
    attempts.register_lines (the refactor chat's decision (10) of 2026-11-27): a cell's current row is its last line there.
    Returns ({'published_V': n, ...}, {S: appended})."""
    from exopipe.phase3.lib.search import attempts
    n = copy_state(src, dst, keep_cell)
    added = {}
    for st, cells in resolved.items():
        p = os.path.join(dst, f'published_{st}.csv')
        cur = {cell: (host, tag) for cell, host, tag in attempts.register_lines(p)}   # file order: the last row wins
        rows = [f'{cell},{node},{att}\n' for cell, (node, att) in sorted(cells.items()) if cur.get(cell) != (node, att)]
        with open(p, 'a') as f:
            f.writelines(rows)
        n[f'published_{st}'] = n.get(f'published_{st}', 0) + len(rows)
        added[st] = len(rows)
    return n, added


# ---- preflight (ops/fork_serve_p3s5_20261008.sh:20-30) ---------------------------------------------------------------

def parents_missing(par, coadd_root, reasons=None):
    """The cells of <coadd_root>/[0-2][0-9]h_* (ops/p3s5_parent_union.py:16-20 scans them) without a catalogue + sidecar in
    the snapshot ``par``: (installed cells, missing cells). A cell directory WITHOUT a master is missing too, as production
    counts it ('no master', p3s5_parent_union.py:19-20) and refuses the pass on it (fork_serve_p3s5_20261008.sh:22-27).
    Machine-readable replacement of the regex over the printed list (fork_serve:24); the digest currency of each
    catalogue is the parent_snapshot content test and gate_inputs. ``reasons`` (a dict) receives cell -> reason."""
    cells, miss = [], []
    for cdir in sorted(glob.glob(f'{coadd_root}/[0-2][0-9]h_*')):
        cell = os.path.basename(cdir)
        lst, sc = cell.split('_', 1)
        if not os.path.exists(f'{cdir}/coadd_final/I_deep_Taper_R075_{sc}.fits'):
            miss.append(cell)
            if reasons is not None:
                reasons[cell] = 'no master'
            continue
        cells.append(cell)
        name = f'{par}/master_R075_{lst}_{sc}.gaul.csv'
        if not (os.path.exists(name) and os.path.exists(name + '.gen.json')):
            miss.append(cell)
            if reasons is not None:
                reasons[cell] = 'no catalogue on the current master'
    return cells, miss


def parents_unusable(par):
    """The snapshot's catalogues and sidecars no reader can use, as [(file, why)]: an empty catalogue, one without a data row
    of finite RA / Dec / peak (columns 4, 6, 10; ops/gate_inputs._read_gaul leaves the other rows out: a Gaussian in the
    corner of the image, beyond the horizon, has no RA / Dec, and in 48 of the 456 catalogues of 2026-11-10 the first row
    is one), a sidecar that is empty, not JSON or names no master. Production 2026-10-31 (deep chat; exopipe_ops 9d6a331):
    7 of 912 files of a pass's snapshot were 0-byte copies of intact Lustre sources and the pass stopped at conformance on
    a JSONDecodeError; the union now re-copies with a size check. The sidecar records no catalogue size or checksum, so a
    reader that trusts it would take an empty catalogue for a cell without parent sources: the preflight names every such
    file and refuses."""
    bad = []
    for c in sorted(glob.glob(f'{par}/master_R075_*.gaul.csv')):
        if os.path.getsize(c) == 0:
            bad.append((c, 'empty catalogue (0 bytes)'))
        else:
            ok = False
            with open(c) as f:
                for ln in f:
                    if ln.startswith('#') or not ln.strip():
                        continue
                    row = ln.split(',')
                    try:
                        ok = all(math.isfinite(float(row[i])) for i in (4, 6, 10))
                    except (ValueError, IndexError):
                        continue
                    if ok:
                        break
            if not ok:
                bad.append((c, 'no row of finite RA / Dec / peak (truncated or not a Gaussian list)'))
        side = c + '.gen.json'
        if os.path.exists(side):
            try:
                g = json.load(open(side))
            except ValueError:
                bad.append((side, 'sidecar unreadable (empty or not JSON)'))
                continue
            if not isinstance(g, dict) or not g.get('master'):
                bad.append((side, 'sidecar names no master'))
    return bad


def parents_changed(par, manifest):
    """Catalogues of the snapshot that differ in size from the preflight's manifest (or are gone), as [(file, why)]: the
    stages that hand the snapshot to production (P3_PARENT_DIR) check it is still what the preflight recorded."""
    bad = []
    for r in csv.DictReader(open(manifest)):
        c, want = r['catalogue'], r.get('bytes', '')
        if not os.path.exists(c):
            bad.append((c, 'gone since the preflight'))
        elif want != '' and os.path.getsize(c) != int(want):
            bad.append((c, f'{os.path.getsize(c)} bytes, {want} at the preflight'))
    return bad


def parents_manifest(par, path):
    """Write the snapshot's manifest (cell, catalogue, bytes, sha1, master, master_md5_data): the record of what conformance
    and the fork read through P3_PARENT_DIR (bytes: parents_changed checks the snapshot before each of them)."""
    import hashlib
    rows = []
    for c in sorted(glob.glob(f'{par}/master_R075_*.gaul.csv')):
        cell = os.path.basename(c)[len('master_R075_'):-len('.gaul.csv')]
        side = c + '.gen.json'
        g = json.load(open(side)) if os.path.exists(side) else {}
        rows.append({'cell': cell, 'catalogue': c, 'bytes': os.path.getsize(c), 'sha1': hashlib.sha1(open(c, 'rb').read()).hexdigest(),
                     'master': g.get('master', ''), 'master_md5_data': g.get('master_md5_data', '')})
    _atomic_dictwriter_rows(path, ['cell', 'catalogue', 'bytes', 'sha1', 'master', 'master_md5_data'], rows)
    return len(rows)


PATCH_RECORD = 'PATCH_RECORD.json'     # written by ops/p3s5_patch_cell.py into each attempt it publishes (p3s5_patch_cell.py:362)


def patched_from(attempt_dir):
    """B-01 (b), Gregg 2026-10-13 ("no patch path in the new code; patched Run_P3S4 results stay in Run_P3S5 until the next
    full re-search"): the Run_P3S4 source attempt of a published attempt that ops/p3s5_patch_cell.py patched (its
    PATCH_RECORD.json 'source_attempt'), else None. A patch record without a readable source names itself 'unknown'."""
    p = os.path.join(attempt_dir, PATCH_RECORD)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            return str(json.load(f).get('source_attempt') or 'unknown')
    except (OSError, ValueError):
        return 'unknown'

