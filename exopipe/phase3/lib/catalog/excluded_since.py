"""A night that data_decisions.csv excludes AFTER its 10-minute search: what the 10-minute catalog does with it. The one place
of the decision is config catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH (its comment holds the reasons); this module is what
reads it, for the merge stage (tier_sublst.st_merge), the two content tests of the merged table (tests.merge_gate_record,
tests_sublst.sublst_no_excluded_epoch) and the report of the Masters to rebuild.

  'drop-its-rows'       one 10-minute search attempt holds many nights. The rows of a night excluded since leave in the
                        conformance step (removal reason 'excluded epoch ...'); the attempt and the other nights' rows stay,
                        but for a row the later rules kept only for a row that left (a detection of a pulsar group whose other
                        member was on the excluded night: judged without it, it can leave too, with its own reason).
                        A per-hour append to the cell refuses only when the night it adds is excluded (lib/search/tests).
                        The merge runs without its staleness gate (wraps/merge_tenmin.py). The merged table still holds the
                        rows: its content tests COUNT them by LST, band and night, and pass. The content test of the
                        conformance's OUTPUT refuses while one remains.
  'refuse-the-attempt'  the deep tier's rule (2026-09-06) for the 10-minute tier too: the merge's own staleness gate runs, and
                        a row of the merged table on an excluded night fails its content tests.

Every other tier keeps 'refuse-the-attempt' whatever the key says: one deep attempt whose searched night is excluded since is
refused whole (exopipe_ops p3s3_stale_exclusions.py; deep_chain.py).

The Masters: every night's 10-minute residual is its window image minus the window's leave-one-out Master, so a night excluded
since is still in what the OTHER nights' kept rows were searched on. masters_to_rebuild lists those Masters; it is a report,
never a refusal. A Master that is built, or subtracted from a new night, with such a night in it refuses by itself
(masters/tests_sublst.window_master_record; masters/sublst_nonmember.master_problems, N-8). A search of the whole cell on
residuals already made is not refused for it.
"""
import collections
import glob
import os
import re

DROP, REFUSE = 'drop-its-rows', 'refuse-the-attempt'
TIER = 'sublst'


def policy(tier):
    """DROP or REFUSE for a tier: the 10-minute tier's is the config key's, every other tier's is REFUSE. A key that is
    neither refuses."""
    if tier != TIER:
        return REFUSE
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core.record import Refusal
    v = CFG.catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH
    if v not in (DROP, REFUSE):
        raise Refusal(f'catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH is {v!r}: {DROP!r} or {REFUSE!r}')
    return v


def rows_by_night(rows, ex):
    """{(LST, band, night): count} of the catalog rows on a night the exclusion reader ``ex`` excludes for the row's band."""
    from exopipe.phase3.core.exclusions import night_of
    n = collections.Counter()
    for r in rows:
        if ex.is_excluded(r['lst'], r['band'], r['date']):
            n[(r['lst'], r['band'], night_of(r['date']))] += 1
    return dict(n)


def text(counts):
    """One line of rows_by_night's result: every (LST, band, night) with its count."""
    if not counts:
        return '0 rows on a night excluded now'
    return (f'{sum(counts.values())} row(s) on {len(counts)} (LST, band, night) excluded now: '
            + '; '.join(f'{" ".join(k)}: {counts[k]}' for k in sorted(counts)))


def masters_to_rebuild(root, tree, attempts, ex):
    """The attempts whose leave-one-out Masters hold a night excluded now: ([{cell, stokes, masters: [{subband, windows,
    nights}], residuals: [{subband, windows, count, nights}]}], [what could not be read]). ``attempts``: (cell, Stokes)
    pairs; ``root``: paths.SUBLST_ROOT; ``tree``: the arm's window tree, whose residuals the search reads. Judged by subband
    (a wideband image is made from its member subbands' residuals), each by its own exclusion.
    masters: the window Masters INSTALLED now under <root>/<LST>_masters/; a night with a weight above 0 is in the Master.
    residuals: a Master rebuilt without the night, its residuals not made again, looks clean there. A residual records of
    its Master only the number of nights (LOONCOAD) and the file name, which every build shares. So where an excluded night
    has a 10-minute stack (it may have been in an earlier Master; ``nights``), the residuals whose number is not the
    installed Master's are listed. An equal number proves nothing: a rebuild that dropped one night and took in another
    keeps it."""
    from exopipe.phase3.core import cells, v_state
    from exopipe.phase3.core.record import Refusal, fits_primary_cards
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    held, others, unread = {}, {}, []       # (LST, subband, Stokes) -> {night: [window]}; -> the residuals entry or None

    def other_master(lst, sb, S, weights):
        nights = [n for n in sorted(ex_nights(lst)) if ex.is_excluded(lst, sb, n)
                  and os.path.isdir(os.path.join(root, lst, f'{lst}_{n}', sb))]
        bad = collections.Counter()
        for p in sorted(glob.glob(os.path.join(tree, f'{lst}_{sb}', 'subtracted', f'*_{S}_sub_{sb}.fits'))) if nights else ():
            m = re.match(r'(\d{4}-\d\d-\d\d)T0(\d)_', os.path.basename(p))
            w = weights.get(int(m.group(2))) if m else None
            if w is None:                                   # no window in the name, or its Master is in ``unread``
                continue
            try:
                cards = fits_primary_cards(p)
                if v_state.bare(cards, p):                  # nothing was subtracted: no Master in it
                    continue
                n = int(cards['LOONCOAD'])
            except (OSError, KeyError, ValueError) as e:
                unread.append(f'{p}: LOONCOAD: {type(e).__name__}: {e}')
                continue
            if n != sum(x > 0 for x in w.values()) - (w.get(m.group(1), 0) > 0):       # a member night's own is left out
                bad[int(m.group(2))] += 1
        return dict(subband=sb, windows=sorted(bad), count=sum(bad.values()), nights=nights) if bad else None

    def ex_nights(lst):
        pre = f'{lst}_'
        d = os.path.join(root, lst)
        return [x[len(pre):] for x in (os.listdir(d) if os.path.isdir(d) else ()) if re.fullmatch(pre + r'\d{4}-\d\d-\d\d', x)]

    def of(lst, sb, S):
        if (lst, sb, S) in held:
            return held[(lst, sb, S)]
        out = held[(lst, sb, S)] = {}
        fits = sorted(glob.glob(os.path.join(root, f'{lst}_masters', sb, S, f'sublst_master_{lst}_{sb}_{S}_w[0-9].fits')))
        if not fits:
            unread.append(f'{lst} {sb} {S}: no installed window Master under {root}/{lst}_masters/')
        weights = {}
        for p in fits:
            k = int(re.search(r'_w(\d)\.fits$', p).group(1))
            try:
                w = NM._weights_of(NM.master_products(root, lst, sb, S, k)[1])
            except Refusal as e:
                unread.append(f'{lst} {sb} {S} w{k}: {e}')
                continue
            weights[k] = w
            for night in sorted(n for n, x in w.items() if x > 0 and ex.is_excluded(lst, sb, n)):
                out.setdefault(night, []).append(k)
        others[(lst, sb, S)] = other_master(lst, sb, S, weights)
        return out
    rep = []
    for cell, S in attempts:
        lst, band = cell.split('_', 1)
        ms, rs = [], []
        for sb in cells.band_members(band):
            nights = of(lst, sb, S)
            if nights:
                ms.append(dict(subband=sb, windows=sorted({k for v in nights.values() for k in v}), nights=sorted(nights)))
            if others[(lst, sb, S)]:
                rs.append(others[(lst, sb, S)])
        if ms or rs:
            rep.append(dict(cell=cell, stokes=S, masters=ms, residuals=rs))
    return rep, unread


def rebuild_lines(rep, unread, n_attempts):
    """The report's lines for the merge log: its head (the counts, and what they rest on), one line per attempt, one per
    Master or residual not read."""
    n_held, n_res = sum(bool(r['masters']) for r in rep), sum(bool(r['residuals']) for r in rep)
    head = (f'Masters to rebuild: {n_held} of {n_attempts} attempt(s) have installed leave-one-out Masters that hold a night '
            f'excluded now; {n_res} have residuals made with a Master of another number of nights than the installed one, in a '
            f'subband with an excluded night' + (f'; {len(unread)} Master(s) or residual(s) could not be read' if unread else '')
            + ' (a report: no row is refused for it; read from the weights of the Masters installed now and the number of nights '
              'each residual records, so a Master rebuilt with the same number of nights and no new subtraction is not seen)')
    return ([head]
            + [f"Masters to rebuild: {r['cell']} {r['stokes']}: "
               + '; '.join([f"{m['subband']} window(s) {','.join(map(str, m['windows']))} hold {', '.join(m['nights'])}"
                            for m in r['masters']]
                           + [f"{m['subband']} window(s) {','.join(map(str, m['windows']))}: {m['count']} residual(s) of another "
                              f"Master than the installed one (excluded now: {', '.join(m['nights'])})" for m in r['residuals']])
               for r in rep]
            + [f'Masters to rebuild: NOT READ: {u}' for u in unread])
