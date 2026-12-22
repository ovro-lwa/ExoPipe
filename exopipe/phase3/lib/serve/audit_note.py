"""The note "verdict changed at audit <date>" on a 10-minute source page (R-GREGG-20261222-ELEVEN-ANSWERS-..., answer 7).

The audit pass (lib/catalog/audit_sublst.py) adds every detection it removed or readmitted, and every source it gave another
name, to <10-minute grouping>/verdict_changes.csv. A build of the served runs copies that table beside its pages (copy_table,
called by lib/serve/sublst_build.stokes_link_stage with the grouping the build reads), so the notes appear, and go back, with
the pages of a build.
The two-port server shows html_for at the top of the page of the identity a removed detection belonged to, or a readmitted one
joined, or that a renamed source has now (its successor when a grouping run merged it since). A source that lost its only detection has no page: it is in the
table and in the audit's compare.json."""
import html
import os
import threading

from exopipe.phase3.lib.serve import label_identity

_CACHE_ATTR = '_audit_note_cache'
_LOCK = threading.Lock()


def copy_table(grouping_dir, run_dir, u):
    """The table of ``grouping_dir`` copied into the run being built; nothing when no audit was ever committed there."""
    from exopipe.phase3.core import placement
    from exopipe.phase3.lib.catalog.audit_sublst import CHANGES
    src = os.path.join(grouping_dir, CHANGES)
    if not os.path.exists(src):
        return None
    dst = os.path.join(run_dir, CHANGES)
    placement.copy(src, dst)
    u.add_output(dst, 'verdict_changes')
    return dst


def changes(page):
    """{identity ID: [rows]} of the page's run, read once per version of the table; {} without one."""
    from exopipe.phase3.lib.catalog import audit_sublst as A
    from exopipe.phase3.lib.serve.stokes_banner import run_dir
    d = run_dir(page.entry)
    p = os.path.join(d, A.CHANGES) if d else None
    try:
        st = os.stat(p) if p else None
    except OSError:
        st = None
    if st is None:
        return {}
    key, merged = (os.path.realpath(p), st.st_mtime_ns, st.st_size), label_identity.merge_map(page)
    with _LOCK:
        c = getattr(page, _CACHE_ATTR, None)
        if c is None or c[0] != key:
            by = {}
            for r in A._rows(p):
                i = r['identity_after'] if r['after'] == 'kept' or r['change'] == 'source name' else r['identity_before']
                by.setdefault(merged.get(i, i), []).append(r)
            c = (key, by)
            setattr(page, _CACHE_ATTR, c)
        return c[1]


def _line(r):
    if r['change'] == 'source name':
        return html.escape(f'{r["lst"]} {r["band"]} Stokes {r["stokes"]}: source {r["before"]} is named {r["after"]} now')
    el = f', exact elevation {float(r["exact_elevation_deg"]):.2f} deg' if r['exact_elevation_deg'] else ''
    what = (f'removed ({r["after_rule"].replace("_", " ")}: {r["after_reason"]})' if r['after'] != 'kept' else
            f'readmitted (it had been removed: {r["before_rule"].replace("_", " ")}, {r["before_reason"]})')
    return html.escape(f'{r["lst"]} {r["night"]} {r["band"]} Stokes {r["stokes"]}, S/N {float(r["snr"]):.1f}{el}: {what}')


def html_for(page, sid, gids):
    """The note for source ``sid`` whose rows carry the identity IDs ``gids``, newest audit first; '' without a changed verdict."""
    by = changes(page)
    rows = [r for g in gids for r in by.get(g, [])]
    out = []
    for date, audit in sorted({(r['audit_date'], r['audit']) for r in rows}, reverse=True):
        mine = sorted((r for r in rows if (r['audit_date'], r['audit']) == (date, audit)), key=lambda r: r['cand_id'])
        n = sum(r['change'] == 'verdict' for r in mine)
        out.append(f'<b>{"Verdict" if n else "Source name"} changed at audit {html.escape(date)}</b> ({html.escape(mine[0]["reason"])}; '
                   f'ruling {html.escape(mine[0]["ruling"])})' + (f': {n} detection{"s" if n > 1 else ""} of this source' if n else '')
                   + '<br>' + '<br>'.join(_line(r) for r in mine))
    if not out:
        return ''
    return ('<div class="audit-note" style="font-family:sans-serif;font-size:14px;border:2px solid #b60;background:#fff4e0;'
            'padding:6px 10px;margin:4px 0 8px 0">' + '<hr>'.join(out) + '</div>')
