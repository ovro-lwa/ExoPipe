"""A night that data_decisions.csv excludes AFTER its 10-minute search: what the 10-minute catalog does with it. The one place
of the decision is config catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH (its comment holds the reasons); this module is what
reads it, for the merge stage (tier_sublst.st_merge), the two content tests of the merged table (tests.merge_gate_record,
tests_sublst.sublst_no_excluded_epoch) and the report of the Masters to rebuild.

  'drop-its-rows'       one 10-minute search attempt holds many nights. A night excluded since loses its own rows only, in the
                        conformance step (removal reason 'excluded epoch ...'); the attempt and the other nights' rows stay.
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
(masters/tests_sublst.window_master_record; masters/sublst_nonmember.master_problems, N-8).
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


def masters_to_rebuild(root, attempts, ex):
    """The attempts whose leave-one-out Masters hold a night excluded now: ([{cell, stokes, masters: [{subband, windows,
    nights}]}], [what could not be read]). ``attempts``: (cell, Stokes) pairs; ``root``: paths.SUBLST_ROOT. The Masters are
    the window Masters INSTALLED now under <root>/<LST>_masters/ of the attempt's band - of each member subband for a wideband
    band, whose image is made from the subbands' residuals -, a night with a weight above 0 is in the Master, and a subband's
    Master is judged by the subband's own exclusion. A Master rebuilt since the search is no longer listed, though the
    attempt's residuals were made with the earlier one."""
    from exopipe.phase3.core import cells
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    held, unread = {}, []                                   # (LST, subband, Stokes) -> {night: [window]}

    def of(lst, sb, S):
        if (lst, sb, S) in held:
            return held[(lst, sb, S)]
        out = held[(lst, sb, S)] = {}
        fits = sorted(glob.glob(os.path.join(root, f'{lst}_masters', sb, S, f'sublst_master_{lst}_{sb}_{S}_w[0-9].fits')))
        if not fits:
            unread.append(f'{lst} {sb} {S}: no installed window Master under {root}/{lst}_masters/')
        for p in fits:
            k = int(re.search(r'_w(\d)\.fits$', p).group(1))
            try:
                w = NM._weights_of(NM.master_products(root, lst, sb, S, k)[1])
            except Refusal as e:
                unread.append(f'{lst} {sb} {S} w{k}: {e}')
                continue
            for night in sorted(n for n, x in w.items() if x > 0 and ex.is_excluded(lst, sb, n)):
                out.setdefault(night, []).append(k)
        return out
    rep = []
    for cell, S in attempts:
        lst, band = cell.split('_', 1)
        ms = []
        for sb in cells.band_members(band):
            nights = of(lst, sb, S)
            if nights:
                ms.append(dict(subband=sb, windows=sorted({k for v in nights.values() for k in v}), nights=sorted(nights)))
        if ms:
            rep.append(dict(cell=cell, stokes=S, masters=ms))
    return rep, unread


def rebuild_lines(rep, unread, n_attempts):
    """The report's lines for the merge log: its head (the counts), one line per attempt, one per Master not read."""
    head = (f'Masters to rebuild: {len(rep)} of {n_attempts} attempt(s) were searched on leave-one-out Masters that hold a '
            f'night excluded now' + (f'; {len(unread)} Master(s) or subband(s) could not be read' if unread else '')
            + ' (a report: no row is refused for it)')
    return ([head]
            + [f"Masters to rebuild: {r['cell']} {r['stokes']}: "
               + '; '.join(f"{m['subband']} window(s) {','.join(map(str, m['windows']))} hold {', '.join(m['nights'])}"
                           for m in r['masters']) for r in rep]
            + [f'Masters to rebuild: NOT READ: {u}' for u in unread])
