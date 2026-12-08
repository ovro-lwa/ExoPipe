"""The wideband step's report in the hour's one email (R-GREGG-20261112-ONE-EMAIL-AT-END-OF-PHASE3: "one email at the end
of Phase 3 that is close to identical to the current one in what is included, just with the transient and forced photometry
highlights added").

Before the one email, an hour sent two: the wideband step's (exopipe/phase1/post_process_science.py send_email_report,
subject "OVRO-LWA Results: <run>") and Phase 2's. Run with --defer_email (the driver's front end always passes it), the
wideband step sends nothing and writes the report it would have sent, subject, HTML body and attachment paths, to
<Phase 1 run>/QA/wideband_email_deferred.json (post_process_science.write_deferred_email). The one email carries it as its
own section, the wideband email's body unchanged except its title line, after the Phase 3 highlights, and its attachments
after Phase 2's (the same 24 MB limit: phase2_science_agg.send_email_report, appendix_html and appendix_attachments).

Which Phase 1 run: the one Phase 2 read, as its log names it (core/inputs.phase2_phase1_runs), under paths.PHASE1_ROOT (a
front-end hour's chain gets its own Phase 1 root there: core/front.chain_forward). No such record (an hour whose wideband
step sent its own email, or ran before --defer_email existed) is a limit the highlights block states; nothing is invented.
"""
import json
import os

# post_process_science.DEFERRED_EMAIL_FILE (tests/test_email.py checks the name; post_process_science is not imported here:
# its import needs the Phase 1 environment)
DEFERRED_EMAIL_FILE = 'wideband_email_deferred.json'
TITLE = '<h3>Pipeline Run Completed</h3>'          # the wideband email's first line (post_process_science send_email_report)


def record_paths(sci_dir, lst, date, CFG):
    """[(Phase 1 run label, path of its deferred wideband report)] for every Phase 1 run Phase 2 read, sorted by label."""
    from exopipe.phase3.core import inputs
    runs = sorted(set(inputs.phase2_phase1_runs(sci_dir).values()))
    return [(r, os.path.join(CFG.paths.PHASE1_ROOT, lst, date, r, 'QA', DEFERRED_EMAIL_FILE)) for r in runs]


def section(rec, path):
    """The wideband email's body as the one email shows it: its title line replaced by a heading naming it."""
    html = rec.get('html') or ''
    head = (f'<h3>Wideband step (Phase 1): its report, deferred to this email</h3>'
            f'<p><small>{rec.get("subject") or ""}; from {path}</small></p>')
    return '<hr>' + head + (html[len(TITLE):] if html.startswith(TITLE) else html)


def report(sci_dir, lst, date, CFG):
    """(the section's HTML or '', [attachment paths], [limits], the record's path or None)."""
    cands = record_paths(sci_dir, lst, date, CFG)
    if not cands:
        return '', [], [f'wideband step report: Phase 2\'s log in {sci_dir} names no Phase 1 run; the wideband step\'s report '
                        f'is not in this email'], None
    have = [(r, p) for r, p in cands if os.path.isfile(p)]
    if not have:
        return '', [], [f'wideband step report: no deferred report ({DEFERRED_EMAIL_FILE}) in Phase 1 run(s) '
                        f'{", ".join(r for r, _ in cands)} under {CFG.paths.PHASE1_ROOT} (its email was sent by the wideband '
                        f'step itself, or the step did not run with --defer_email)'], None
    limits = []
    run, path = have[-1]
    if len(have) > 1:
        limits.append(f'wideband step report: Phase 2 read {len(have)} Phase 1 runs with a deferred report; the latest, {run}, '
                      f'is shown ({", ".join(r for r, _ in have[:-1])} not shown)')
    try:
        with open(path) as f:
            rec = json.load(f)
    except (OSError, ValueError) as e:
        return '', [], limits + [f'wideband step report: {path} could not be read ({type(e).__name__}: {e})'], None
    if not isinstance(rec, dict) or not rec.get('html'):
        return '', [], limits + [f'wideband step report: {path} holds no report body'], None
    return section(rec, path), [a for a in rec.get('attachments') or [] if isinstance(a, str)], limits, path
