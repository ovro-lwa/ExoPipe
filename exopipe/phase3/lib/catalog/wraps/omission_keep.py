"""The deep omission's KEEP as tier rule 3 reads it for the 10-minute tier: one rule for every reader.

R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-HOLD-RELEASED: for every propagating deep gate, the tier's own rms
and rate tests - "pass both = keep"; R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS: "theres no need to veto shorter
timescales if longer timescales fail QA". A detection of an (LST, band, night, Stokes) cell the deep search refused
(phase3_tier_rules.deep_search_refused: the tier-rule-3 pin's gate) is KEPT only when a deep-omission decision table, named
by its path and its sha256 (never "the newest table"), holds for the cell:
  - KEEP in every decision row of the cell (OMIT, ABSENT or no row: removed);
  - the pin's refusing gate among the 'gates' of a row (the table judged that refusal);
  - that row's 'deep_attempt' AT OR AFTER the pin's attempt of the (cell, Stokes) and within MAX_TAG_LAG_S of it. This is an
    ORDERING check, not an identity check: the table's tag is the merged refusal record's per-cell tag (exopipe_ops
    p3s3_merge.py), the pin's is the published attempt per (cell, Stokes) (exopipe_ops tier_rule3_pin.py); measured
    2026-12-22 on the 12-13 pin against the 11-25 table: 1,387 of 1,387 (pin key, table row) pairs at or after, 0 equal,
    largest lag 4.0 h (the refactor chat 2026-12-22: at or after and within 24 h, else refuse).
Readers: catalog tier_sublst.tier_rule3 and its content tests (tests_sublst.tier_rules_recomputed), the served views'
served_view.tier_rules (lib/serve/tests.py, the build's own record), and the wrap of production's in-place served test
(sublst_reserve_test_served_keep.py, which loads this file by path).

SELF-CONTAINED (stdlib only, Python 3.6): the in-place served test's child can run production's interpreter."""
import csv
import hashlib
import io

COLS = ('lst', 'band', 'night', 'stokes', 'gates', 'deep_attempt', 'verdict')
MAX_TAG_LAG_S = 86400.0          # s: the table's tag at most this long after the pin's attempt


def _tag_s(tag):
    """Seconds of a YYYYMMDDTHHMMSS tag (None when it is not one)."""
    import datetime
    try:
        t = datetime.datetime.strptime(str(tag).strip(), '%Y%m%dT%H%M%S')
    except ValueError:
        return None
    return (t - datetime.datetime(1970, 1, 1)).total_seconds()


def pin_attempt(published, lst, band, stokes):
    """The pin's attempt tag of (LST, band, Stokes) from phase3_tier_rules.deep_search_published() ({(cell, S): 'node,tag'});
    '' when the pin has none."""
    v = (published or {}).get(('%s_%s' % (lst, band), stokes), '')
    return v.split(',')[-1].strip() if v else ''


class KeepTable:
    """A deep-omission decision table read from ``data`` (bytes) or ``path``, its sha256 equal to ``sha256`` when given.
    ``problem``: None, or why it cannot be used (every keeps() is then False: fail closed)."""

    def __init__(self, path, sha256=None, data=None):
        self.path, self.sha256, self.problem, self.cells = path, None, None, {}
        try:
            if data is None:
                with open(path, 'rb') as f:
                    data = f.read()
            self.sha256 = hashlib.sha256(data).hexdigest()
            if sha256 and sha256 != self.sha256:
                self.problem = 'the deep-omission table %s has sha256 %s, the pin %s' % (path, self.sha256[:16],
                                                                                         str(sha256)[:16])
                return
            rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'), newline='')))
        except (OSError, csv.Error, UnicodeDecodeError) as e:
            self.problem = 'the deep-omission table %s is unreadable (%s: %s)' % (path, type(e).__name__, e)
            return
        miss = [c for c in COLS if not rows or c not in rows[0]]
        if miss:
            self.problem = 'the deep-omission table %s has %s' % (path, ('no column ' + ', '.join(miss)) if rows else 'no row')
            return
        for r in rows:
            self.cells.setdefault((r['lst'], r['band'], r['night'], r['stokes']), []).append(
                (r['verdict'], set(x for x in r['gates'].split(';') if x), r['deep_attempt'].strip()))

    def ref(self):
        return ('%s (sha256 %s)' % (self.path, str(self.sha256)[:16])) if self.problem is None else 'UNUSABLE: ' + self.problem

    def verdict(self, cell):
        return ';'.join(sorted(set(v for v, _g, _a in self.cells.get(tuple(cell), ()))))

    def keeps(self, cell, gate, attempt):
        """(True, why) when the table keeps the refused cell ``cell`` (lst, band, night, stokes) that the pin refused by
        ``gate`` in the pin's attempt ``attempt`` (YYYYMMDDTHHMMSS); else (False, why)."""
        if self.problem is not None:
            return False, self.problem
        rows = self.cells.get(tuple(cell), [])
        if not rows:
            return False, 'deep omission: no row'
        if any(v != 'KEEP' for v, _g, _a in rows):
            return False, 'deep omission verdict %s' % self.verdict(cell)
        held = [(g, a) for _v, g, a in rows if gate in g]
        if not held:
            return False, ('deep omission KEEP judged gates %s, not the pin\'s gate %s'
                           % (';'.join(sorted(set().union(*[g for _v, g, _a in rows]))) or '(none)', gate))
        p = _tag_s(attempt)
        if p is None:
            return False, 'deep omission KEEP: the pin names no attempt tag for the cell (%r)' % (attempt,)
        lags = [(_tag_s(a), a) for _g, a in held]
        ok = [a for t, a in lags if t is not None and 0 <= t - p <= MAX_TAG_LAG_S]
        if not ok:
            return False, ('deep omission KEEP of the refusal record tagged %s: not at or after the pin\'s attempt %s '
                           'within %g h' % (','.join(a for _t, a in lags), attempt, MAX_TAG_LAG_S / 3600))
        return True, 'deep omission KEEP (gate %s, record %s, pin attempt %s)' % (gate, ok[0], attempt)
