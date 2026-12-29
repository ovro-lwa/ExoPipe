"""exopipe3 frames --tier sublst --stages tree-nonmember - the entry of ONE night that is NOT in the window Masters in the
tree the 10-minute search reads (the per-hour form of the stage `tree`, which runs clv15/phase3_sublst_tenmin_tree.py in
place and rebuilds the tree of an (LST hour, band) from every night's residuals and window primary-beam maps).

Ruling: Gregg 2026-11-12 - nights that are not in a Master are searched as non-members against the frozen Masters
("Approved."). The tree of a band, <root>/tenmin_root_x2/<LST>_<band>/, is what the search reads:
  subtracted/<night>T<kk>_{I,V}_sub_<band>.fits   links to the x2-aligned window residuals (one epoch per night and window)
  frames.csv                                      one row per link (the frame record: beam, flux cards, the link)
  bin_masters/PB_bin<k>_<band>.fits               the window's primary-beam map: the co-add-weighted mean of the presented
                                                  nights' window primary-beam maps
What a night of co-add weight 0 adds to it, by production's builder (phase3_sublst_tenmin_tree.py:95-145):
  - two links per window that has both Stokes, and their two rows in frames.csv, in the builder's order (night, window,
    Stokes I then V);
  - nothing in the pixels of PB_bin<k>: the night's map enters the weighted mean with weight 0. Its card PBNNIGHT (nights
    averaged) counts the night, and its header is the window primary-beam header of the EARLIEST presented night, so a
    night earlier than every presented night of a window also replaces that header.
This unit writes exactly that, and nothing else: it reads the night's own residual headers and window primary-beam
headers, the band's frames.csv and the PB_bin maps of the night's windows; no other night's file. The result is the tree
the builder writes from the same inputs (frames.csv byte for byte, the same links, PB_bin files byte for byte).

Unit of work: one (LST hour, band, night): unit <LST>_tree-nonmember_<band>_<night>, for EVERY band of the selection (a
band without an x2 residual of the night refuses T-3; it is never left out silently). It is idempotent: a night that is
presented already, with these residuals, writes nothing. With --resume a unit is skipped when the night is presented
and its record is valid for today's inputs (the record of the run that wrote stays); it is never skipped otherwise.
It writes in the order frames.csv, links, PB_bin headers. The search lists its epochs from the links
(lib/search/tier_sublst._windows), so a link never exists without its row: a run interrupted after frames.csv leaves
rows without a link, or a map with PBNNIGHT one short, and the next run of the same unit completes exactly that; a run
interrupted before frames.csv is replaced leaves the tree as it was. One writer per band's tree at a time: the lease
<tree>/.leases/<LST>_<band> (the Lease class of lib/search/tier_sublst.py), which the batch stage `tree` takes too.
Production's own chain (sublst_run_lst_nocat.sh) runs the builder without it, and the search does not take it: never run
this unit on a tree that chain is rebuilding. A per-hour search of ANOTHER night may read the tree meanwhile: it searches
the links of its own night only (lib/search/tier_sublst.preflight, included dates), this unit never touches a link of
another night, and frames.csv and the PB_bin maps are replaced atomically with unchanged pixels. A search during a BATCH
rebuild of the band's tree is not covered (the builder empties the tree; the search does not look at the lease).
The unit reads the night's inputs under this root (--out) only, in the dry run and in the run: --sublst-mirror, which
links production's inputs of every night for the batch stage, does not apply to it.

Which bands get a unit (owed_bands): with --scopes, every band named (a band without a residual refuses T-3: a named band
is always judged). Without --scopes - the per-hour chain - the bands that owe the night an entry by the night's own
records under this root: a subband when the night's job plan (the stack's admit record) holds a stack job of it; a
wideband group unless the night's wideband unit <LST>_wideband_<G>_<night> ended no-input (no window of the night was
built for the group: the band rule, an exclusion, a required member subband without the window's products, or fewer
members than the minimum - the unit's reason says which). A band that owes nothing is never dropped silently: its unit
is recorded no-input with the reason (exit 3 only when no band of the night did anything). A root without a job plan of
the night keeps every band (each then refuses or enters on its own evidence); a job plan that cannot be read refuses the
night as a whole (unit <LST>_tree-nonmember_<night>), before any band. A band where the night IS in the window Masters
keeps its unit, which ends no-input (T-2 below).

Inputs (read only): <root>/<LST>_x2/<LST>_<night>/<band>/<S>/sublst_<LST>_<night>_<band>_<S>_w<k>_resid_loo.fits (S = I,
V), <root>/<LST>/<LST>_<night>/<band>/I/sublst_<LST>_<night>_<band>_I_w<k>_pb.fits, the frozen deep weights of the band,
the non-member nights list, data_decisions.csv, the refine log <root>/<LST>_x2/logs/<LST>_<band>.log.
Outputs: the band's tree as above [tenmin_tree]: the night's links, frames.csv (replaced atomically), PB_bin<k> of the
night's windows (replaced atomically when a card changes).

Failure modes (exit 2 = refused; every gate is checked before anything is written):
  T-1  Phase 2 refused the subband (a group: a member other than 18 MHz; core.exclusions.admission), or the
       (LST hour, band, night) is excluded in data_decisions.csv, by the 10-minute tier's read of the night (the
       frames tier's reader, core.exclusions.for_tier('sublst'): the builder's own per-night read, tree:98-108).
  T-2  the night has a co-add weight above 0 in the band (a member changes the PB_bin pixels: the batch stage `tree`),
       or no weight at all (not in the frozen deep weights and not on the non-member nights list), or the band has no
       frozen deep weights file (the builder fails on it). A night that IS in the installed window Masters of the band
       (lib/masters/sublst_nonmember.band_member: a weight above 0 in a window Master's weights record; a group when any
       member subband is) ends the unit no-input before T-2 (exit 3, the per-hour chain goes on): its tree entry is the
       batch stage's, as are its other 10-minute products (Gregg 2026-11-13). A weight above 0 in the frozen deep weights
       of a night NOT in the window Masters still refuses T-2.
  T-3  no x2 residual of the night in the band, or no window with both Stokes.
  T-4  a residual without LSTBIN or DURATION, or with BINMSTR (the builder's refusal).
  T-5  a presented window without the night's window primary-beam map.
  T-6  the band has no tree to add to (no frames.csv, a frames.csv without rows or with other columns, NO_WINDOWS.txt):
       the batch stage builds it.
  T-7  the night is presented already with OTHER rows or links (residuals of another root): the batch stage rebuilds.
  T-8  a window of the night without a PB_bin map, with a PB_bin that is not a weighted mean (only non-member nights so
       far: one more would change its pixels), of another shape, or whose PBNNIGHT is not the Stokes I rows of the window
       in frames.csv (one short is accepted when the night's rows are in already: the interrupted run above).
  T-9  another night in the band's frames.csv is excluded in data_decisions.csv now (the tree is older than the
       exclusion; the builder would drop that night): the batch stage rebuilds, nothing is added to such a tree.
  T-10 a wideband group whose unit of the night under this root, <LST>_wideband_<G>_<night>, did not end done (refused,
       error, or still marked running): the group's residuals of the night on disk are then not that unit's (an earlier
       run's, or a partial set), and none of them enters the tree. A unit that ended no-input wrote nothing and left
       nothing behind (its S-G12 check): the band is judged on what is there (T-3). No record of the unit under this
       root (the batch stage wrote the group's windows): judged as before.
  S-G8 the x2 refine of the band is not complete (its log), as the batch stage.
"""
import csv
import glob
import io
import os
import re

STAGE = 'tree-nonmember'
BATCH_STAGE = 'frames --tier sublst --stages tree'
# the builder's literals (phase3_sublst_tenmin_tree.py:137-140); tests/test_sublst_tree_nonmember.py compares them with
# the script's text where the script exists
PBSRC_WEIGHTED = ('sub-LST window PB, night-weighted mean', 'phase3_sublst_tenmin_tree.py')
PBNNIGHT_COMMENT = 'nights averaged'
LEASE_SUBDIR = '.leases'    # <tree>/.leases/<LST>_<band>: beside the tree it guards, outside every '<LST>_*' listing
LEASE_POLL_S = 2            # s between attempts to take the band tree's writer lease (the unit holds it for seconds)
LEASE_WAIT_S = 1200         # s before a unit gives up waiting for it (error, retryable): longer than the 900 s after
                            # which a dead holder on another node is stale; a batch build holds it ~1 min
# cards the FITS writer derives from the pixels: never compared (a window primary-beam header may have 4 axes or 64 bits)
STRUCTURAL = ('SIMPLE', 'BITPIX', 'EXTEND')


def unit_name(lst, band, night):
    return f'{lst}_{STAGE}_{band}_{night}'


def cell_dir(tree, lst, band):
    return os.path.join(tree, f'{lst}_{band}')


def night_residuals(x2, lst, night, band):
    """{window: {Stokes: path}} of the night's x2 residuals of the band, the paths spelled as the builder's own listing
    spells them (tree:64-67: its --resid-root joined with the night directory)."""
    pat = re.compile(r'sublst_%s_%s_%s_([IV])_w(\d+)_resid_loo\.fits$' % (re.escape(lst), re.escape(night), re.escape(band)))
    found = {}
    for p in glob.glob(os.path.join(x2, f'{lst}_{night}', band, '?', 'sublst_*_resid_loo.fits')):
        m = pat.search(os.path.basename(p))
        if m:
            found.setdefault(int(m.group(2)), {})[m.group(1)] = p
    return found


def weights(lst, band):
    """({night: co-add weight}, the frozen deep weights file) as the builder reads them (tree:95-104): the rows of the
    frozen record with a weight, and the listed non-member nights it lacks at weight 0. (None, the file) without the
    file: the builder fails on it, and no night's weight is known."""
    from exopipe.phase3.lib.masters import tier_sublst as TS
    wp = TS.frozen_weights(lst, band)
    if not os.path.exists(wp):
        return None, wp
    wts = {}
    with open(wp, newline='') as f:
        for r in csv.DictReader(f):
            if r.get('weight') not in (None, ''):
                wts[r['date']] = float(r['weight'])
    for n in TS.nonmember_nights(lst) - set(wts):
        wts[n] = 0.0
    return wts, wp


def row_line(cols, row):
    """One frames.csv line (with its line end) as the builder's csv.DictWriter writes it."""
    buf = io.StringIO()
    csv.DictWriter(buf, fieldnames=list(cols)).writerow(row)
    return buf.getvalue()


def night_rows(cols, sdir, band, night, found, ks, hdr):
    """[(sort key, csv line, link, residual)] of the night's presented windows, the builder's row (tree:119-128); hdr =
    {(window, Stokes): the residual's header}, read once by assess_night."""
    out = []
    for k in ks:
        key = '%sT%02d' % (night, k)
        for i, s in enumerate(('I', 'V')):
            if s not in found[k]:           # its Stokes V waits, or was refused after it had waited (assess_night)
                continue
            src = found[k][s]
            h = hdr[(k, s)]
            link = os.path.join(sdir, '%s_%s_sub_%s.fits' % (key, s, band))
            row = {'key': key, 'date': night, 'bin': k, 'stokes': s, 'src': src, 'dc': h.get('FLUXDC', ''),
                   'has_flow': 1, 'src_dewarped': '', 'pb_blank_frac': '', 'pb_ratio_median': '',
                   'bmaj_deg': h.get('BMAJ', ''), 'bmin_deg': h.get('BMIN', ''), 'bpa_deg': h.get('BPA', ''),
                   'n_inject': 0, 'sub_path': link, 'fluxbake': int(bool(h.get('FLUXBAKE', False)))}
            out.append(((night, k, i), row_line(cols, row), link, src))
    return out


def read_frames(path, cols):
    """(refusal or None, [(sort key, raw line with its line end, row dict)]) of an existing frames.csv; the raw lines are
    kept so that the rows of the other nights are written back byte for byte."""
    with open(path, newline='') as f:
        text = f.read()
    lines = text.splitlines(keepends=True)
    rows = list(csv.DictReader(io.StringIO(text, newline='')))
    if not lines or lines[0].rstrip('\r\n').split(',') != list(cols):
        return f'{path}: its columns are not the tree writer\'s ({", ".join(cols)})', []
    if len(lines) != len(rows) + 1:
        return f'{path}: {len(lines) - 1} line(s) for {len(rows)} row(s) (a field with a line break)', []
    out = []
    for line, r in zip(lines[1:], rows):
        try:
            out.append(((r['date'], int(r['bin']), ('I', 'V').index(r['stokes'])), line, r))
        except (KeyError, ValueError, TypeError):
            return f'{path}: a row without a usable date, bin and stokes: {line.strip()[:120]}', []
    return None, out


def _cards(header):
    """The cards as the FITS writer writes them (a comment too long for its card is cut there), the structural ones
    apart."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return [str(c) for c in header.cards if c.keyword not in STRUCTURAL and not c.keyword.startswith('NAXIS')]


def assess_night(lst, band, night, x2, root, ex):
    """The night's own side of the unit, gates T-1 to T-5 (nothing here reads the band's tree): dict(refuse, ks, skipped,
    found {window: {Stokes: residual}}, hdr {(window, Stokes): residual header}, night_pb {window: the night's window
    primary-beam map}, inputs, weight, v_state). ex = the 10-minute tier's exclusion reader (frames tier `exclusions()`).
    A window is presented when both Stokes have a residual (T-3). A night whose Stokes V waits or waited (v_state,
    core/v_state.py) presents a window with its Stokes I alone when the night has its V stack: its V row follows."""
    from astropy.io import fits
    from exopipe.phase3.core import v_state as VS
    from exopipe.phase3.lib.masters import tier_sublst as TS
    n = dict(refuse=None, ks=[], skipped=[], found={}, hdr={}, night_pb={}, inputs=[], weight=None, v_state=None)
    what = f'{lst}_{night} {band}'
    wts, wp = weights(lst, band)
    n['inputs'] += [p for p in (wp, TS.nonmember_file(), TS.cfg().paths.DATA_DECISIONS) if os.path.exists(p)]
    if ex.is_excluded(lst, band, night):
        n['refuse'] = f'T-1: {what}: {ex.why(lst, band, night)} - never presented to the search'
        return n
    if wts is None:
        n['refuse'] = (f'T-2: {what}: no frozen deep weights file of the band ({wp}) - the night\'s co-add weight is not '
                       f'known (the builder fails on the file too)')
        return n
    if night not in wts:
        n['refuse'] = (f'T-2: {what}: no co-add weight - the night has no weight in {wp} and is not on the non-member '
                       f'nights list (the builder refuses it too)')
        return n
    n['weight'] = wts[night]
    if wts[night] != 0.0:
        n['refuse'] = (f'T-2: {what}: the night has the co-add weight {wts[night]:g} in {wp} - a member night changes the '
                       f'pixels of the window primary-beam maps: `{BATCH_STAGE}` rebuilds the band\'s tree')
        return n
    found = night_residuals(x2, lst, night, band)
    n['v_state'] = VS.night_state(os.path.dirname(os.path.abspath(root)), lst, night)

    def presented(k, st):
        if set(st) == {'I', 'V'}:
            return True
        stack = os.path.join(root, f'{lst}_{night}', band, 'V', f'sublst_{lst}_{night}_{band}_V_w{k}.fits')
        return set(st) == {'I'} and bool(n['v_state']) and (not band.endswith('MHz') or os.path.exists(stack))
    ks = sorted(k for k, st in found.items() if presented(k, st))
    n['skipped'] = ['%s w%d (only %s)' % (night, k, ''.join(sorted(st))) for k, st in sorted(found.items())
                    if k not in ks]
    if not ks:
        n['refuse'] = (f'T-3: {what}: no window with an x2 residual of both Stokes under '
                       f'{os.path.join(x2, f"{lst}_{night}", band)} ({len(found)} window(s) with one Stokes) - `flow --tier '
                       f'sublst --stages refine-nonmember` writes a subband\'s, the wideband stage a group\'s')
        return n
    n['ks'], n['found'] = ks, found
    for k in ks:
        for s in sorted(found[k]):
            h = fits.getheader(found[k][s])
            if 'BINMSTR' in h or 'LSTBIN' not in h or 'DURATION' not in h:
                n['refuse'] = f'T-4: {found[k][s]} lacks LSTBIN/DURATION or carries BINMSTR'
                return n
            n['hdr'][(k, s)] = h
            n['inputs'].append(found[k][s])
        pbp = os.path.join(root, f'{lst}_{night}', band, 'I', 'sublst_%s_%s_%s_I_w%d_pb.fits' % (lst, night, band, k))
        if not os.path.exists(pbp):
            n['refuse'] = f'T-5: {what} w{k}: no window primary-beam map {pbp}'
            return n
        n['night_pb'][k] = pbp
        n['inputs'].append(pbp)
    return n


def assess(lst, band, night, x2, root, tree, cols, ex):
    """What the unit would do, without writing: dict(refuse, action ('present' or 'already presented'), v_state, ks, skipped,
    lines (the new frames.csv, or None when unchanged), links [(link, residual)] to create, pb {window: target header}
    to write, inputs, weight, n_rows). assess_night (T-1 to T-5), then the band's tree (T-6 to T-9)."""
    from astropy.io import fits
    from exopipe.phase3.core import v_state as VS
    n = assess_night(lst, band, night, x2, root, ex)
    a = dict(refuse=n['refuse'], action=None, v_state=n['v_state'], ks=n['ks'], skipped=n['skipped'], lines=None, links=[], pb={},
             inputs=n['inputs'], weight=n['weight'], n_rows=0)
    if a['refuse']:
        return a
    found, ks, night_pb = n['found'], n['ks'], n['night_pb']
    cdir = cell_dir(tree, lst, band)
    sdir, bdir, fcsv = os.path.join(cdir, 'subtracted'), os.path.join(cdir, 'bin_masters'), os.path.join(cdir, 'frames.csv')
    what = f'{lst}_{night} {band}'
    if os.path.exists(os.path.join(cdir, 'NO_WINDOWS.txt')) or not os.path.exists(fcsv):
        a['refuse'] = (f'T-6: {what}: the band has no tree to add a night to ({cdir}: '
                       f'{"NO_WINDOWS.txt" if os.path.exists(fcsv) else "no frames.csv"}) - `{BATCH_STAGE}` builds it')
        return a
    bad, have = read_frames(fcsv, cols)
    if bad or not have:
        a['refuse'] = f'T-6: {what}: {bad or fcsv + " has no rows"} - `{BATCH_STAGE}` builds the band\'s tree'
        return a
    new = night_rows(cols, sdir, band, night, found, ks, n['hdr'])
    mine = [x for x in have if x[2]['date'] == night]
    others = [x for x in have if x[2]['date'] != night]
    gone = sorted(d for d in {x[2]['date'] for x in others} if ex.listed.is_excluded(lst, band, d))
    if gone:
        a['refuse'] = (f'T-9: {what}: {len(gone)} other night(s) in {fcsv} are excluded in data_decisions.csv now '
                       f'({", ".join(gone[:6])}{", ..." if len(gone) > 6 else ""}) - the tree is older than the exclusion: '
                       f'`{BATCH_STAGE}` rebuilds the band\'s tree; nothing is added to a tree that presents an excluded '
                       f'night')
        return a
    earlier = [[x[1] for x in new]] + ([[x[1] for x in new if x[0][2] == 0]] if n['v_state'] == VS.RELEASED else [])
    if mine and [x[1] for x in mine] not in earlier:          # (its Stokes I rows alone: presented while its Stokes V waited)
        a['refuse'] = (f'T-7: {what}: the night is in {fcsv} already with other rows ({len(mine)} row(s), {len(new)} to '
                       f'present) - `{BATCH_STAGE}` rebuilds the band\'s tree')
        return a
    for _key, _line, link, src in new:
        if os.path.lexists(link):
            if not os.path.islink(link) or os.readlink(link) != src:
                a['refuse'] = (f'T-7: {what}: {link} exists and is not a link to {src} - `{BATCH_STAGE}` rebuilds the '
                               f'band\'s tree')
                return a
        else:
            a['links'].append((link, src))
    target = sorted(others + [(key, line, None) for key, line, _l, _s in new], key=lambda x: x[0])
    a['n_rows'] = len(target)
    if len(mine) < len(new):
        a['lines'] = [','.join(cols) + '\r\n'] + [x[1] for x in target]
    n_now = {k: sum(1 for x in have if x[0][1] == k and x[0][2] == 0) for k in ks}
    n_target = {k: sum(1 for x in target if x[0][1] == k and x[0][2] == 0) for k in ks}
    for k in ks:
        pb = os.path.join(bdir, 'PB_bin%d_%s.fits' % (k, band))
        if not os.path.exists(pb):
            a['refuse'] = (f'T-8: {what} w{k}: no {pb} - no earlier night presented this window, so its primary-beam map '
                           f'would hold non-member nights only: `{BATCH_STAGE}` builds it')
            return a
        h = fits.getheader(pb)
        hn = fits.getheader(night_pb[k])
        if h.get('PBSRC') != PBSRC_WEIGHTED[0]:
            a['refuse'] = (f'T-8: {what} w{k}: {pb} is not a weighted mean (PBSRC {h.get("PBSRC")!r}): one more non-member '
                           f'night changes its pixels - `{BATCH_STAGE}` rebuilds the band\'s tree')
            return a
        if (h.get('NAXIS1'), h.get('NAXIS2')) != (hn.get('NAXIS1'), hn.get('NAXIS2')):
            a['refuse'] = (f'T-8: {what} w{k}: {pb} is {h.get("NAXIS1")} x {h.get("NAXIS2")} pixels, the night\'s window '
                           f'primary-beam map {hn.get("NAXIS1")} x {hn.get("NAXIS2")}')
            return a
        # the map counts the Stokes I rows of its window; one short only when the night's rows are in already (a run of
        # this unit interrupted between frames.csv and this header)
        if h.get('PBNNIGHT') not in ((n_now[k], n_now[k] - 1) if mine else (n_now[k],)):
            a['refuse'] = (f'T-8: {what} w{k}: {pb} has PBNNIGHT {h.get("PBNNIGHT")!r}, {fcsv} has {n_now[k]} Stokes I '
                           f'row(s) of the window - `{BATCH_STAGE}` rebuilds the band\'s tree')
            return a
        first = min([x[0][0] for x in target if x[0][1] == k and x[0][2] == 0])
        if first == night:                # the builder takes the header of the earliest presented night (tree:117)
            want = hn.copy()
            want['PBSRC'] = PBSRC_WEIGHTED
        else:
            want = h.copy()
        want['PBNNIGHT'] = (n_target[k], PBNNIGHT_COMMENT)
        if _cards(want) != _cards(h):     # the writer sets BITPIX and NAXIS* from the pixels, as the builder's does
            a['pb'][k] = (pb, want)
    a['action'] = 'present' if (a['lines'] or a['links'] or a['pb']) else 'already presented'
    return a


def _replace_pb(path, header):
    """Rewrite one PB_bin map with a new header and the same pixels: a temporary file beside it, then one rename (a
    reader sees the old file or the new one, never a file being written)."""
    import numpy as np
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        data = np.asarray(h[0].data)
    tmp = os.path.join(os.path.dirname(path), '.%s.%d.tmp' % (os.path.basename(path), os.getpid()))
    try:
        fits.writeto(tmp, data, header, overwrite=True)
        _sync(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _sync(path):
    """The file's bytes on disk before it replaces another (a node that fails after the rename must not leave a short
    file under the final name)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def apply(a, fcsv):
    """Write what assess found, in the order frames.csv, links, PB_bin headers. The search lists its epochs from the
    links, so a link is made only when its row is in: a failure before frames.csv is replaced leaves the tree as it was;
    a failure after it leaves rows without a link or a map one night short, which a rerun completes (assess reads the
    tree as it is)."""
    tmp = os.path.join(os.path.dirname(fcsv), '.frames.csv.%d.tmp' % os.getpid())
    try:
        if a['lines']:
            with open(tmp, 'w', newline='') as f:
                f.write(''.join(a['lines']))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, fcsv)
        for link, src in a['links']:
            os.symlink(src, link)
        for _k, (pb, header) in sorted(a['pb'].items()):
            _replace_pb(pb, header)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def tree_lease(tree, lst, band, unit):
    """The writer lease of ONE band's tree (capacity 1 across processes and nodes): two nights of an hour are added one
    after the other, and never while the batch stage rebuilds the band. The Lease class of lib/search/tier_sublst.py,
    kept beside the tree it guards (never under the search's lease root, a production path outside a parity run)."""
    from exopipe.phase3.lib.search import tier_sublst as SS
    return SS.Lease(os.path.join(tree, LEASE_SUBDIR), f'{lst}_{band}', 'node-memory', capacity=1, poll_s=LEASE_POLL_S,
                    wait_s=LEASE_WAIT_S, info={'unit': unit, 'tree': cell_dir(tree, lst, band)})


def unit_inputs(ctx, a, lst, band, ex, with_gate=True):
    """(the S-G8 gate of the band, the unit's inputs): what the assessment read, the refine log(s) the gate reads and
    the list of GPU-frame cells that sets the night's exclusion read (core.exclusions.PerNight). with_gate False (a unit
    refused on the night's own inputs): no gate, no refine log."""
    from exopipe.phase3.lib.frames import tier_sublst as F
    gate = F.tree_refine_gate(ctx, lst, band) if with_gate else []
    more = {g[3] for g in gate} | {getattr(ex.listed, 'gpu_path', None)}
    return gate, sorted(set(a['inputs']) | {p for p in more if p and os.path.exists(p)})


def owed_bands(ctx, lst, night, bands):
    """The bands of the DEFAULT selection (no --scopes) that owe one night a tree entry, by the night's own records under
    this root: (owed [band], owing nothing [(band, why)], the evidence in words).
      - a subband is owed when the night's job plan (the stack's admit record, read once per run: ctx.night_owed,
        lib/masters/sublst_nonmember.night_owed) holds a stack job of it; a subband the admission left out (excluded, or
        no usable frames) has no residual to enter;
      - a wideband group is owed unless the record of the night's wideband unit <LST>_wideband_<G>_<night> says no-input
        (no window of the night was built for the group; the unit's reason, quoted, says why); a group whose unit is
        done, refused, in error or absent keeps its unit here, which then enters the night or refuses (T-10, T-3);
      - a root without a job plan of the night (the stack ran elsewhere, or has not run) keeps every band;
      - a band where the night IS in the installed window Masters keeps its unit, which ends no-input (N-5 there).
    (None, [], why) when the night's job plan could not be read: the stage refuses the night as a whole."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    kind, plan_ = ctx.night_owed(lst, night)
    if kind == 'unreadable':
        return None, [], (f'the job plan of the night {lst}_{night} could not be read ({plan_}): which bands owe the '
                          f'night a tree entry is not known')
    if kind == 'none':
        return list(bands), [], f'no job plan of the night under this root, so every band has a unit ({plan_})'
    stacked = set(plan_)
    subbands = set(ctx.C.instrument.ALL_SUBBANDS)
    owed, rest = [], []
    for b in bands:
        if NM.band_member(ctx.root, lst, b, night):
            owed.append(b)              # its unit ends no-input: the night is in the band's window Masters (assess_night)
            continue
        if b in subbands:
            if b in stacked:
                owed.append(b)
            else:
                rest.append((b, 'the night\'s job plan holds no stack job of the subband (the admission left it out)'))
            continue
        wb = f'{lst}_wideband_{b}_{night}'
        rec = record.load_record(ctx.root, 'frames', wb)
        if rec and rec.get('status') == 'no-input':
            rest.append((b, f'the night\'s wideband unit {wb} ended no-input ({str(rec.get("reason") or "")[:200]})'))
        else:
            owed.append(b)
    return owed, rest, f'the night\'s job plan ({len(stacked)} subband(s) with a stack job) and its wideband unit records'


def wideband_gate(ctx, lst, band, night):
    """T-10: (reason, record path) when the band is a wideband group whose unit of the night under this root,
    <LST>_wideband_<band>_<night>, did not end done or no-input; else None (a subband; no record of the unit under this
    root; done; no-input)."""
    from exopipe.phase3.core import record
    if band in set(ctx.C.instrument.ALL_SUBBANDS):
        return None
    from exopipe.phase3.lib.frames import tier_sublst as F
    for end, _stokes in F.night_parts(ctx, lst, night):
        wb = f'{lst}_wideband_{band}_{night}{end}'
        rec = record.load_record(ctx.root, 'frames', wb)
        st = rec.get('status') if rec else None
        if st not in (None, 'done', 'no-input'):
            break
    else:
        return None
    return (f'T-10: {lst}_{night} {band}: the night\'s wideband unit {wb} ended {st} ({str(rec.get("reason") or "")[:200]}): '
            f'the group\'s residuals of the night on disk are not that unit\'s, none enters the tree - complete `frames '
            f'--tier sublst --stages wideband --epochs {lst}_{night}` first'), record.record_path(ctx.root, 'frames', wb)


def stage(ctx, lst, nights):
    """Run (or plan) the stage for the named nights of an LST hour: one unit per band of TREE_BANDS in the selection.
    With --scopes every named band has a unit (a band without an x2 residual of the night refuses T-3: it is recorded,
    never left out); without, the bands the night owes enter or refuse and every other band of the selection is recorded
    no-input with its reason (owed_bands)."""
    from exopipe.phase3.core.record import NoInput
    from exopipe.phase3.lib.frames import tier_sublst as F
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    if not nights:
        F.unit_refused(ctx.run, f'{lst}_{STAGE}', f'the {STAGE} stage adds ONE named night to the tree: give --epochs '
                       f'<LST>_<date> (or --lsts with --nights); the tree of every night of an LST is `{BATCH_STAGE}`',
                       ctx.dry, ctx, tier=F.TIER)
        return
    S = ctx.S
    cols = tuple(S.TREE_COLUMNS)
    tree = ctx.tree_dir()
    resume = getattr(ctx.args, 'resume', False) and not getattr(ctx.args, 'fresh', False)
    bands = [b for b in S.TREE_BANDS if not ctx.scopes or b in ctx.scopes]
    x2, root = ctx.x2_dir(lst), ctx.lst_dir(lst)      # this root only, in the plan and in the run (no --sublst-mirror)
    selection = bands
    for night in nights:
        ex = F.exclusions()
        bands = selection
        if not ctx.scopes:
            bands, rest, how = owed_bands(ctx, lst, night, selection)
            if bands is None:                 # an unreadable job plan: the night refuses as a whole, recorded
                F.unit_refused(ctx.run, f'{lst}_{STAGE}_{night}', how, ctx.dry, ctx, tier=F.TIER, stage=STAGE, lst=lst,
                               night=night)
                continue
            out, pre = (F.plan, '  ') if ctx.dry else (F.say, 'frames: ')
            out(f'{pre}{STAGE} {lst}_{night}: {len(bands)} of {len(selection)} band(s) owe the night a tree entry - {how}')
            for b, why in rest:               # a band that owes nothing has its unit too: no-input, with the reason
                F.unit_no_input(ctx.run, unit_name(lst, b, night), f'{lst}_{night} {b}: no tree entry owed - {why}',
                                ctx.dry, ctx, tier=F.TIER, stage=STAGE, lst=lst, band=b, night=night)
        if ctx.dry:
            F.plan(f'  STAGE {STAGE} {lst}_{night}: {len(bands)} band(s); x2 residuals {x2}; window PBs {root}; tree {tree}'
                   + ('; --sublst-mirror does not apply (the night\'s inputs are read under this root only)'
                      if ctx.mirror else ''))
            for b in bands:
                name = unit_name(lst, b, night)
                bm = None if ex.is_excluded(lst, b, night) else NM.band_member(ctx.root, lst, b, night)
                if bm:
                    F.plan(f'    UNIT {name}: NO-INPUT - {NM.band_member_why(lst, night, b, bm)}')
                    continue
                wb = None if ex.is_excluded(lst, b, night) else wideband_gate(ctx, lst, b, night)
                if wb:
                    F.plan(f'    UNIT {name}: WOULD REFUSE - {wb[0]}')
                    ctx.would_refuse += 1
                    ctx.planned += 1
                    continue
                a = assess(lst, b, night, x2, root, tree, cols, ex)
                why, inputs = a['refuse'], None
                if not why:
                    gate, inputs = unit_inputs(ctx, a, lst, b, ex)
                    gate = [g for g in gate if not g[1]]
                    why = f'S-G8 x2 refine of {lst} {gate[0][0]} not complete ({gate[0][2]})' if gate else None
                if why:
                    F.plan(f'    UNIT {name}: WOULD REFUSE - {why}')
                    ctx.would_refuse += 1
                elif resume and a['action'] == 'already presented' \
                        and ctx.run.resume_check(name, inputs=inputs, admitted=[night])[0]:
                    F.plan(f'    UNIT {name}: WOULD BE SKIPPED (--resume: the night is presented, the record is valid)')
                else:
                    F.plan(f'    UNIT {name}: {a["action"]}: {len(a["ks"])} window(s), {len(a["links"])} link(s), '
                           f'{"frames.csv with " + str(a["n_rows"]) + " rows" if a["lines"] else "frames.csv unchanged"}, '
                           f'{len(a["pb"])} PB_bin header(s)')
                ctx.planned += 1
            continue

        def one(b, night=night, ex=ex):
            name = unit_name(lst, b, night)
            cdir = cell_dir(tree, lst, b)
            # T-10 is read before --resume: a presented night whose wideband unit has since failed is never skipped
            wb = None if ex.is_excluded(lst, b, night) else wideband_gate(ctx, lst, b, night)
            if resume and not wb and os.path.isdir(cdir):
                # --resume: skipped only when the tree holds the night NOW (an assessment that would write or refuse is
                # never skipped) and the unit's record is valid for today's inputs. A read error here is the unit's: it
                # reads again below and its record carries the error.
                try:
                    a0 = assess(lst, b, night, x2, root, tree, cols, ex)
                except Exception:                                        # noqa: BLE001
                    a0 = None
                if a0 and not a0['refuse'] and a0['action'] == 'already presented' \
                        and F.try_resume(ctx.run, ctx.args, name, unit_inputs(ctx, a0, lst, b, ex)[1], [night]):
                    return
            with ctx.run.unit(name, tier=F.TIER, stage=STAGE, lst=lst, band=b, night=night) as u:
                # a night in the band's window Masters (an excluded one refuses T-1 below): its tree entry is the batch
                # stage's (Gregg 2026-11-13)
                bm = None if ex.is_excluded(lst, b, night) else NM.band_member(ctx.root, lst, b, night)
                if bm:
                    u.meta['master_member'] = {sb: [list(x) for x in m] for sb, m in bm.items()}
                    raise NoInput(NM.band_member_why(lst, night, b, bm))
                if wb:                        # T-10: the night's wideband unit of the group did not end done
                    u.add_input(wb[1])
                    u.set_admitted([night])
                    u.refuse(wb[0])
                # before the lease, the refusals that need no look at the tree: an excluded cell (T-1) and a band with
                # no x2 residual of the night (T-3, or T-2 before it); then a band without a tree (T-6)
                if ex.is_excluded(lst, b, night) or not night_residuals(x2, lst, night, b):
                    n = assess_night(lst, b, night, x2, root, ex)
                    if n['refuse']:
                        for p in unit_inputs(ctx, n, lst, b, ex, with_gate=False)[1]:
                            u.add_input(p)
                        u.set_admitted([] if n['refuse'].startswith('T-1') else [night])
                        u.refuse(n['refuse'])
                if not os.path.isdir(cdir):
                    u.refuse(f'T-6: {lst}_{night} {b}: the band has no tree to add a night to (no {cdir}) - '
                             f'`{BATCH_STAGE}` builds it')
                # every gate is checked under the lease, on the files as they are then: the tree is what this unit adds to
                lease = tree_lease(tree, lst, b, name)
                lease.acquire(say=lambda m: F.say(f'frames: [{name}] {m}'))
                try:
                    a = assess(lst, b, night, x2, root, tree, cols, ex)
                    gate, inputs = unit_inputs(ctx, a, lst, b, ex)
                    for p in inputs:
                        u.add_input(p)
                    u.set_admitted([] if a['refuse'] and a['refuse'].startswith('T-1') else [night])
                    if a['refuse']:
                        u.refuse(a['refuse'])
                    for sb, ok, why, _log in gate:
                        if not ok:
                            u.refuse(f'S-G8 x2 refine of {lst} {sb} not complete ({why}): a night is presented only '
                                     f'after its refine')
                    apply(a, os.path.join(cdir, 'frames.csv'))
                finally:
                    lease.release()
                if a['v_state']:
                    u.meta['v_state'] = a['v_state']
                    u.note(f'Stokes V {a["v_state"]} (V-WAIT): a window is presented with its Stokes I; its Stokes V follows')
                u.meta[STAGE] = dict(action=a['action'], windows=a['ks'], skipped=a['skipped'], weight=a['weight'],
                                     links_made=len(a['links']), frames_rows=a['n_rows'],
                                     frames_written=bool(a['lines']), pb_headers_written=sorted(a['pb']))
                u.note(f'{a["action"]}: {len(a["ks"])} window(s), {len(a["links"])} link(s) made, frames.csv '
                       f'{"written with " + str(a["n_rows"]) + " rows" if a["lines"] else "unchanged"}, '
                       f'{len(a["pb"])} PB_bin header(s) written' + (f'; skipped {"; ".join(a["skipped"])}' if a['skipped'] else ''))
                u.add_output(os.path.join(cdir, 'frames.csv'), 'tenmin_tree', lst=lst, band=b)
                for k in a['ks']:
                    u.add_output(os.path.join(cdir, 'bin_masters', 'PB_bin%d_%s.fits' % (k, b)), 'tenmin_tree', lst=lst,
                                 band=b)
            F.report(u)

        # a unit's error is in its record; the other bands go on (the batch stage's rule)
        F.parallel(one, bands, ctx.workers or S.TREE_PARALLEL)
