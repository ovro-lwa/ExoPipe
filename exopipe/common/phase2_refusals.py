"""The subbands Phase 2 refused, read from its archive: the one reader of a run's excluded_subbands.csv.

Phase 2 leaves a subband of an hour out of the dewarping, the stacks and the widebands when data_decisions.csv excludes it, when
Phase 1 refused it, when its dirty image fails the noise test, or when its flux scale is outside the window of the Masters
(exopipe/phase2/phase2_controller.subband_exclusions). It writes each with its reason into excluded_subbands.csv, which the
copy-out takes into the archive with the run: <phase 2 root>/<LST>/<date>/Science_*/. Phase 3 admits no such subband to a
Master, a search, the photometry or a wideband (Gregg 2026-12-27); exopipe/phase3/core/inputs.phase2_refused is its way here.

The newest complete run of the hour decides, as for the images (a run in the copy-out is named .copyout_*). Phase 2 writes the
file only when it leaves something out, so no file means that nothing was refused: by a run that made flux_scale_test.csv
because the present Phase 2 always writes one of the two, by an older run because it made no such test. An hour without a run
has no refusal either; whether Phase 2 will still process it cannot be told from here.

Programs that run as scripts under another Python (3.6) load this file by its path: the standard library only."""
import csv
import os
import re

FILE, HEADER = 'excluded_subbands.csv', 'subband,reason'
FLUX_FILE = 'flux_scale_test.csv'                      # Phase 2's flux-scale test: one row per subband it judged
FLUX_REFUSED = ('outside', 'too few sources')          # the verdicts that refuse the subband (phase2/flux_window.py)
LISTED = 'data_decisions exclude'                      # the reason of a subband that data_decisions.csv excluded
_ROW = re.compile('([0-9]+MHz),(.*)')


class Unreadable(ValueError):
    """A record that cannot be read as Phase 2 writes it: never taken for one without a refusal."""


def newest_run(hour_dir):
    """The newest Science_* run of <phase 2 root>/<LST>/<date>, or None."""
    try:
        runs = [n for n in os.listdir(hour_dir) if n.startswith('Science_')]
    except (FileNotFoundError, NotADirectoryError):
        return None
    return os.path.join(hour_dir, max(runs)) if runs else None


def _lines(path):
    try:
        with open(path) as fh:
            return fh.read().splitlines()
    except FileNotFoundError:
        return None


def of_run(run):
    """{subband: reason} of one run, data_decisions.csv's exclusions of that time included (LISTED). The writer does not quote
    a reason: everything after the first comma is the reason."""
    path, out = os.path.join(run, FILE), {}
    lines = _lines(path)
    if lines is not None:
        if not lines or lines[0] != HEADER:
            raise Unreadable('%s does not begin with "%s"' % (path, HEADER))
        for line in lines[1:]:
            m = _ROW.fullmatch(line)
            if not m:
                raise Unreadable('%s names no subband in its line "%s"' % (path, line[:80]))
            out[m.group(1)] = m.group(2).strip() or 'no reason given'
        if not out:
            raise Unreadable('%s holds no subband: Phase 2 writes it only with one' % path)
    lost = sorted(r['subband'] for r in csv.DictReader(_lines(os.path.join(run, FLUX_FILE)) or ())
                  if r['verdict'] in FLUX_REFUSED and r['subband'] not in out)
    if lost:
        raise Unreadable('%s refuses %s, and %s does not name %s' % (os.path.join(run, FLUX_FILE), ', '.join(lost), FILE,
                                                                     'it' if len(lost) == 1 else 'them'))
    return out


def of_hour(root, lst, night):
    """{subband: reason} of the newest run of the hour under the Phase 2 archive ``root``; {} without a run."""
    run = newest_run(os.path.join(root, lst, night))
    return of_run(run) if run else {}


def refused(root, lst, night):
    """of_hour without the subbands that data_decisions.csv excluded at that time (LISTED): the present list decides those,
    for each tier with its own scope."""
    return {sb: why for sb, why in of_hour(root, lst, night).items() if why != LISTED}
