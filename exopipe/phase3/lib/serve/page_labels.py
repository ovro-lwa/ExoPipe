"""Gregg's labels on the page rows of a served run: which row shows each present label of its journals (labels), for the
served-removals gates of both tiers (served_removals.judge) and, in the same way, the carries of the labels (journals).

A journal keeps a label under the name its page row had when it was given, and a later catalog can name that row otherwise. A label
under the name of a page row is that row's. One under a name that no row has is on the row that holds the detections it was given on,
else on that at its stored position (grouping_stage.rows_at); of several possible rows it counts for each. A row whose labels
disagree (merge_conflicts.jsonl) shows every one of them, marked AMBIGUOUS."""
import collections
import glob
import os

JOURNALS = ('judgements_{S}', 'judgements_{S}_multi', 'judgements_fpsample_{S}_*')      # directories holding judgements.jsonl
# one label on one page row: ``row`` '' when it finds none, ``name`` the id it is stored under, ``one`` False when it could be of
# several rows; ``beside`` of a label "real" without a row: the page rows within one beam of it (within_a_beam), None when no record gives
# its position
Label = collections.namedtuple('Label', 'stokes row verdict journal name one beside')


def labels(run, catalogs=None, positions=None):
    """[Label]: the present labels of every journal of ``run`` (JOURNALS) on the page rows they belong to now. The deep gate gives
    ``catalogs``, a function (run, S) -> the directories of its pages (default: the 10-minute run's), and ``positions``,
    journals.deep_positions."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve import journals
    catalogs, out = catalogs or journals._sublst_old_catalogs, []
    for S in 'IV':
        dirs, have = catalogs(run, S), None
        for p in [p for name in JOURNALS for p in sorted(glob.glob(os.path.join(run, name.format(S=S), 'judgements.jsonl')))]:
            journal = os.path.basename(os.path.dirname(p))
            lines, _conflicts = journals._files(run, journal)       # refused, both, when a line is not whole
            J = GS.read_journal(None, lines=lines)
            conflicts = GS._open_conflicts(p, J)
            if not J and not conflicts:
                continue
            if have is None:
                have = {GS._page_id(r) for d in dirs for r in GS._survivor_rows(d).values()}
            if positions:
                lines = positions(run, S, lines, have)
                J = GS.read_journal(None, lines=lines)
            now, at, row_of, newest = GS._placed_judgements(lines, J, have, dirs, journals._sublst_given_on(run, S, catalogs))
            for name, r in now.items():
                v = r.get('judge_confidence') or ''
                if v and not GS.is_parked(name):                    # one that a pass has parked has no page row
                    rows = [name] if name in have or name in newest else [x['position_row'] for x in at.get(name, ([], {}))[0]]
                    out += [Label(S, row, v, journal, newest.get(name, name), len(rows) < 2,
                                  None if rows or v != 'real' else within_a_beam(dirs, r)) for row in rows or ['']]
            for name, r in GS._placed_conflicts(conflicts, row_of).items():
                out += [Label(S, name if name in have else '', v, journal, name, True, None)
                        for v in sorted({v.get('judge_confidence') or '' for v in r.get('verdicts', [])} - {''})
                        if not GS.is_parked(name)]
    return list(dict.fromkeys(x._replace(beside=None if x.beside is None else tuple(x.beside)) for x in out))


def within_a_beam(dirs, r):
    """[(separation, one beam (arcmin), band, page row)], nearest first: the page rows of the catalogue directories with a band row
    within one beam of its band of the stored position of the judgement ``r``; None when it stores none."""
    from exopipe.phase3.core import astrometry as A
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    out = {}
    if {r.get('src_ra'), r.get('src_dec')} & {None, ''}:
        return None
    for d in dirs:
        for x in GS._survivor_rows(d).values():
            sep = float(A.sep_arcmin(float(r['src_ra']), float(r['src_dec']), float(x['ra']), float(x['dec'])))
            beam, row = 2 * GS.half_beam_arcsec(x['band']) / 60.0, GS._page_id(x)
            if sep <= beam and (row not in out or sep < out[row][0]):
                out[row] = (sep, beam, x['band'], row)
    return sorted(out.values())
