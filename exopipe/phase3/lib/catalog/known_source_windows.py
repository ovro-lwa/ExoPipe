"""The known sources as a content test of the catalog's grouping (config catalog_grouping.KNOWN_SOURCES; Gregg 2026-12-26, on a
source whose bands of one 10-minute window lay in two groups: "Can't you use the known sources to get this right?").

THE TEST. A source is at one place on the sky. So, in one window (10-minute tier: a 10-minute window; deep tier: an LST hour of
a night), all detections that agree with the catalog position of a listed source are in one group of the grouping's multiples
level. A detection agrees when it lies within KNOWN_SOURCE_ERRORS of its own position errors (grouping.mahalanobis with the
covariance the grouping itself uses) of the position, and not nearer, in the same unit, to one of the source's bright neighbors
(KNOWN_SOURCE_NEIGHBORS), whose residuals reach the source. A window with two or more agreeing detections is a TESTED window; one
whose agreeing detections are in two or more groups is SPLIT. grouping_stage.run_group runs the test on every grouping, of
both tiers and both Stokes, before anything is saved, and refuses on failures().

WHAT REFUSES
  1. a split window, unless no two of its groups can be one source: two groups that hold two detections of one image (window
     and band) more than half a beam apart are kept apart by the grouping's own limit (grouping._SameWindow). Those
     windows are counted (kept_apart);
  2. a night's append (mode 'incremental') refuses only for the windows it adds. An append keeps the identities of the earlier
     windows and seldom joins their groups, so an earlier split window would stop every later hour, and hardly any could mend
     it. It is recorded; the next grouping of all nights refuses it;
  3. a grouping of all 24 LST hours that is not an append and has no tested window: every listed source is overhead in some of
     them, so the test itself has failed (a wrong list, wrong positions, lost detections). A grouping of fewer hours (a subset
     run by hand) may hold no listed source: it passes, and its record says that nothing was tested.

DEEP STOKES V has no multiples level (P_MULTIPLES None, ruled 2026-10-26): its groups are the identities, and those are tested.

NOT TESTED: whether the windows of a source are in one group. The test sees one window at a time; a source whose windows lie in
several groups passes.

THE RECORD, summary.json 'known_sources': the limit, the level, the LST hours, the pairs of LST hour and night, the tested
windows (all, those an append adds, per source) and every split window with its bands and groups. The count of tested windows is
also in the summary's 'counts' (known_source_windows), and the units of run_group's callers carry words() as a note: every split
window that did not refuse is named there."""
import collections

import numpy as np

from exopipe.phase3.lib.catalog import grouping as G


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG.catalog_grouping


def listed():
    """[(name, ra, dec, ((neighbor ra, dec), ...))] of config, checked: a list that cannot be used refuses, it never tests less"""
    g = _cfg(); out = []; near = dict(g.KNOWN_SOURCE_NEIGHBORS)
    for name, ra, dec, _whence in g.KNOWN_SOURCES:
        out.append((name, float(ra), float(dec), tuple((float(a), float(d)) for a, d in near.pop(name, ()))))
    names = [x[0] for x in out]; bad = []
    if not out or len(set(names)) != len(names):
        bad.append('it is empty or names a source twice')
    if near:
        bad.append(f'KNOWN_SOURCE_NEIGHBORS names {sorted(near)}, not in the list')
    bad += [f'{n}: no position on the sky' for n, *p in out for a, d in [p[:2], *p[2]] if not (0 <= a < 360 and -90 <= d <= 90)]
    if not float(g.KNOWN_SOURCE_ERRORS) > 0:
        bad.append(f'KNOWN_SOURCE_ERRORS is {g.KNOWN_SOURCE_ERRORS}')
    if bad:
        raise G.GroupingRefused('grouping: config catalog_grouping.KNOWN_SOURCES cannot be used: ' + '; '.join(bad) + ' - REFUSING')
    return out


def _errors_from(det, j, ra, dec):
    """the offsets of detections j from a position, in units of their own position errors"""
    x, y = G.offset_en(np.full(len(j), ra), np.full(len(j), dec), det['ra'][j], det['dec'][j])
    return G.mahalanobis(x, y, det['C'][j])


def agreeing(det, unit, ra, dec, neighbors=()):
    """the detections that agree with the position (module docstring); unit = grouping._unit of the detections"""
    j = np.nonzero(unit @ G._unit(np.array([ra]), np.array([dec]))[0] > 0)[0]      # its hemisphere: the tangent plane's sky
    u = _errors_from(det, j, ra, dec); k = u <= float(_cfg().KNOWN_SOURCE_ERRORS); j, u = j[k], u[k]
    for a, d in neighbors:
        k = u <= _errors_from(det, j, a, d); j, u = j[k], u[k]
    return j


def _may_be_one(det, unit, a, b):
    """may two groups (the indices of their detections) be one source? Not when they hold two detections of one image more
    than half the smaller beam apart (the limit of grouping._SameWindow, over every window both hold)"""
    image = {}
    for i in a.tolist():
        image.setdefault((str(det['key'][i]), str(det['band'][i])), []).append(i)
    for j in b.tolist():
        for i in image.get((str(det['key'][j]), str(det['band'][j])), ()):
            if unit[i] @ unit[j] < np.cos(np.radians(0.5 * min(float(det['beam'][i]), float(det['beam'][j])) / 60.0)):
                return False
    return True


def measure(det, group_ids, tier, stokes, mode, earlier=frozenset()):
    """The record of the test (module docstring). group_ids: the multiples-level group of each detection of det; mode: the run mode
    of grouping.group_catalog; earlier: the windows (det['key']) that the state held before an append."""
    g = _cfg(); ids = np.asarray(group_ids).astype(str); unit = G._unit(det['ra'], det['dec'])
    hours = {str(x)[:3] for x in det['lst']}; append = mode == 'incremental'
    rec = dict(errors=float(g.KNOWN_SOURCE_ERRORS), level='multiples' if G.operating_point(tier, stokes)[1] is not None else 'identity',
               mode=mode, lst_hours=len(hours), lst_nights=len({(str(x)[:3], str(n)) for x, n in zip(det['lst'], det['night'])}),
               must_test=not append and len(hours) == 24,
               listed=0, windows=0, windows_added=0, kept_apart=0, by_source={}, split=[])
    for name, ra, dec, neighbors in listed():
        rec['listed'] += 1
        by = collections.defaultdict(list)
        for i in agreeing(det, unit, ra, dec, neighbors).tolist():
            by[str(det['key'][i])].append(i)
        for key, js in sorted(by.items()):
            if len(js) < 2:
                continue
            added = not (append and key in earlier)
            rec['windows'] += 1; rec['windows_added'] += added
            rec['by_source'][name] = rec['by_source'].get(name, 0) + 1
            parts = collections.defaultdict(list)
            for i in js:
                parts[ids[i]].append(i)
            if len(parts) < 2:
                continue
            whole = {x: np.nonzero(ids == x)[0] for x in parts}; names = sorted(parts)
            one = any(_may_be_one(det, unit, whole[a], whole[b]) for k, a in enumerate(names) for b in names[:k])
            rec['kept_apart'] += not one
            lst, _, when = key.partition('|'); date, _, window = when.partition('T')
            rec['split'].append(dict(source=name, lst=lst, date=date, window=f'T{window}' if window else '', added=added,
                                     refuses=added and one,
                                     groups={x: sorted(str(det['band'][i]) for i in parts[x]) for x in names}))
    return rec


def failures(rec):
    """[what refuses the grouping] of a record of measure()"""
    out = []
    for s in rec['split']:
        if s['refuses']:
            out.append(f"known source {s['source']}: its detections of LST {s['lst']}, {s['date']}, "
                       + (f"10-minute window {s['window']}" if s['window'] else 'the hour')
                       + f", within {rec['errors']:g} of their position errors of its catalog position, are in {len(s['groups'])} groups: "
                       + ', '.join(f"{x} ({' '.join(b)})" for x, b in s['groups'].items()))
    if rec['must_test'] and not rec['windows']:
        out.append(f"known sources: none of the {rec['listed']} listed sources has two agreeing detections in any window of "
                   f"all 24 LST hours ({rec['lst_nights']} pairs of LST hour and night) - the test has tested nothing (config "
                   f"catalog_grouping.KNOWN_SOURCES, or lost detections)")
    return out


def words(rec):
    """one line for the unit's record"""
    seen = [s for s in rec['split'] if not s['refuses']]
    return (f"known sources: {rec['windows']} windows of {len(rec['by_source'])} of {rec['listed']} listed sources tested at the "
            f"{rec['level']} level" + (f", {rec['windows_added']} of them added by this run" if rec['mode'] == 'incremental' else '')
            + (f" - NOTHING WAS TESTED ({rec['lst_hours']} of 24 LST hours in the input)" if not rec['windows'] else '')
            + (''.join(f"; split and not refused: {s['source']} {s['lst']} {s['date']}{s['window']} "
                       f"({'an earlier window' if not s['added'] else 'two places in one image'})" for s in seen) if seen else ''))
