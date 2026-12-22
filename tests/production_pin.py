"""THE PRODUCTION PIN of the port tests (V_combview review F3, 2026-11-04).

The tests of a PORT compare the refactor's code with production's code it ports. Production keeps moving (exopipe_ops dde1760,
dbc40a6, edf3263, 35aad1a on 2026-11-04 alone), and a test that runs production's LIVE file fails on every production commit:
test_snapshot_view's production side refused the synthetic world after dbc40a6, so 8 of its 9 tests failed, the stage's own gates
and content tests among them, for production's reason. So the PORTED production files are read at ONE pinned exopipe_ops commit,
each by its git blob sha (a commit and its blobs never change), and materialized into the test's scratch:

  materialize(dest)  writes every pinned file under dest (same relative paths), each checked against its pinned blob sha, and
                     returns dest; a test puts dest first on sys.path / reads the files there
  drift()            [(path, pinned blob, live blob, commits since the pin touching it)] of the pinned files production has
                     changed since (its working tree, committed or not) - test_production_pin in each test file turns this into
                     ONE explicit failure that names what to port, instead of cascading failures

What is pinned: production code the refactor PORTS - the combined view's builder, the deep-omission decisions and drop, the
re-judging module (snapshot_rejudge.py), the 10-minute merge the refactor's test runs, the dated drivers whose heredoc is ported, the
restore-only wave's served-difference test (snapshot_restore_wave_diff.py, ported as lib/catalog/restore_wave.py). What is NOT pinned: production code the refactor
RUNS IN PLACE (the clv15 snapshot chain and its merge, snapshot_filter_catalog.py, snapshot_localize_tiers.sh, the localizer and the
astrometry figure): the stage and the tests' production side run the same live file, so a parity compares like with like.

Moving the pin is a port: the round that ports production's later commits moves PIN_COMMIT and PIN_BLOBS with it.
"""
import hashlib
import os
import subprocess

OPS_REPO = '/lustre/gh/main/exopipe_ops'
# exopipe_ops 0e05399 (2026-11-04 23:37, production HEAD when the V3 round started): the V2 follow-up's files unchanged since fa90670
# - the combined view of dbc40a6 (Card 2 per frame, re-judging, the re-point fix, the rate population; dde1760's per-image wideband
# omission), the snapshot decisions of dbc40a6 / dde1760, the 10-minute decisions of dde1760 (gate pairing), the 10-minute drop of
# 35aad1a (edf3263's re-judging + the approval marker), snapshot_rejudge.py (dbc40a6), the dated drivers 20261102 / 20261104 (their
# step-2 heredocs identical) - and the restore-only wave's per-batch served-difference test (snapshot_restore_wave_diff.py, 8ff3fc8)
# the V3 round ports, with the wave's dated view driver (comb_build_wave_20261104.sh, 8ff3fc8 + 19a1831 + 0e05399). Moved from
# c7ca600 (dde1760^) by the V2 follow-up round, from fa90670 by the V3 round (2026-11-04).
# Moved from 0e05399 to exopipe_ops b114ff3 (2026-11-12 21:41, the newest commit touching a pinned file; refactor chat 2026-11-14,
# ledger STATUS-20261114-V2-PRODUCTION-PIN-DRIFT-PORTS-OWED) with the ports of 40d6f42 (the 10-minute re-judging's size gate:
# size_beams - size_err_beams), d1616d6 (the 2024-12-28 ghost-track gate; pull request 44), 5c49199 (the combined view's flux-scale
# and exclusion gate) and b114ff3 (the 1-minute elevation floor at the block's own time, the view and the re-judging); then to
# fba778e (the view's summary 'rejudge' back under NEW_ON - FINDING-20261114-SNAPCOMB-B114FF3-REJUDGE-SUMMARY-UNDER-EL-ON; the
# port writes it whenever Card 2 is on, so no port change). Moved from fba778e to exopipe_ops 0904351 (2026-11-16 01:03, the newest
# commit touching a pinned file; the other pinned files unchanged since fba778e) with the port of the served-difference test's
# changes for the Release 1 view: 9cfcca4 (first version, OLD none), 3ca5efc (cause 'excluded'), 3000328 (FAIL: served on an
# excluded cell-band), 236ce9e + 0904351 (cause 'reprocessed', re-found within 2 px and one frame interval).
# Moved from 0904351 to exopipe_ops 352ef13 (2026-11-25 17:34, the newest commit touching a pinned file; the other pinned files
# unchanged since 0904351) with cutover row 70 (FIX-20261125-SNAPCOMB-REJUDGE-PER-RUN-SAMPLE-CATALOGS): 352ef13 re-judges each
# member on the sample catalogs its chain read, from a by-hand CSV run,samples_dir (SNAPCOMB_REJUDGE_SAMPLES; unlisted members on
# the live clv15 directory). The port is by design, not by that switch: each run's own record (lib/catalog/run_samples.py) - the
# tests' production side runs with no SNAPCOMB_REJUDGE_SAMPLES (prod_view clears SNAP*), i.e. on the live clv15 catalogs, which
# are the bytes the synthetic runs recorded (tests/snapshot_chain_fixture.py copies them before its chain child reads them).
# Moved from 352ef13 to exopipe_ops e282055 (2026-12-19 02:13, the newest commit touching a pinned file; the other pinned files
# unchanged since 352ef13) with the exact-elevation pull request: 4dec088 (the view's exact elevation floor in every tier on
# served rows, R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED; it supersedes b114ff3's 1-minute floor) and
# e282055 (the record's pass / remove verdict vocabulary and the gross-corruption time bounds).
PIN_COMMIT = 'e282055e40e999bbe029829d9a31ff78d6e568e0'
PIN_BLOBS = {
    'snapshot_combined_view.py': '515f7840c5c3156c47a6d61555c34791c129a752',        # 4dec088 (352ef13, fba778e, b114ff3, 5c49199, dbc40a6)
    'snapshot_deep_omission.py': 'b55e6d76d64ed2d289834edce963119a2e48fdb1',        # dbc40a6
    'snapshot_rejudge.py': '30f1ca525538c0ef71ed762d76ad717a3593096b',              # e282055 (4dec088, b114ff3; dbc40a6 new)
    'sublst_deep_omission.py': 'a031a978422129f40fc83285169ccde89ec3f2f9',          # dde1760
    'sublst_deep_omission_drop.py': '23f61f185614f0c66a4638ab8c57909bb1ef570c',     # 40d6f42 (35aad1a)
    'sublst_cumulative.py': '540491780d9d35a01bd7a8cf9e4e8c7ea00632c6',             # d1616d6 (0d4f1a9)
    'snapshot_batch/comb_build_20261102.sh': 'c68c54847628076892dbeac4775e739f68e4e807',
    'snapshot_batch/comb_build_20261104.sh': '1be26d8d82c916601edbd9c6743ac350ce93d145',   # dbc40a6
    'snapshot_restore_wave_diff.py': 'b63d25d6063a3033e28d501fe94465bc0df85e77',    # 0904351 (236ce9e, 3000328, 3ca5efc, 9cfcca4, 8ff3fc8)
    'snapshot_batch/comb_build_wave_20261104.sh': 'eb01aac7fa0af9fb7db6ab2eea9642c42d60999e',   # 0e05399 (8ff3fc8, 19a1831)
}


def blob_sha(data):
    """git's blob id of ``data`` (bytes): sha1 of 'blob <len>\\0' + data."""
    h = hashlib.sha1(b'blob %d\x00' % len(data))
    h.update(data)
    return h.hexdigest()


def _git(*args):
    p = subprocess.run(['git', '-C', OPS_REPO] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(f'git {" ".join(args)} in {OPS_REPO}: {p.stderr.decode("utf-8", "replace").strip()[:300]}')
    return p.stdout


def materialize(dest, files=None):
    """Write the pinned files (all, or ``files``) under ``dest``, each verified against its pinned blob sha; returns ``dest``.
    The pinned commit must name the same blob (the pin is one commit, the blob sha its double check)."""
    for path in (files or sorted(PIN_BLOBS)):
        want = PIN_BLOBS[path]
        at_pin = _git('rev-parse', f'{PIN_COMMIT}:{path}').decode().strip()
        if at_pin != want:
            raise RuntimeError(f'production pin: {path} at {PIN_COMMIT[:12]} is blob {at_pin[:12]}, not the pinned {want[:12]}')
        data = _git('cat-file', 'blob', want)
        if blob_sha(data) != want:
            raise RuntimeError(f'production pin: {path} read back as {blob_sha(data)[:12]}, not {want[:12]}')
        p = os.path.join(dest, path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as f:
            f.write(data)
    return dest


def drift(files=None):
    """[(path, pinned blob, live blob, [commits since the pin touching it])] of the pinned files that production's working tree
    holds in another version now (committed or not)."""
    out = []
    for path in (files or sorted(PIN_BLOBS)):
        live_p = os.path.join(OPS_REPO, path)
        live = blob_sha(open(live_p, 'rb').read()) if os.path.exists(live_p) else 'absent'
        if live != PIN_BLOBS[path]:
            log = _git('log', '--format=%h %cs %s', f'{PIN_COMMIT}..HEAD', '--', path).decode().splitlines()
            out.append((path, PIN_BLOBS[path], live, [ln[:110] for ln in log] or ['(uncommitted in the working tree)']))
    return out


def drift_message(rows):
    return ('production moved since the pin %s: ' % PIN_COMMIT[:7] + '; '.join(
        f'{p} (pinned {pin[:7]}, live {live[:7]}: {", ".join(c.split()[0] for c in commits)})' for p, pin, live, commits in rows)
        + ' - port these commits, then move tests/production_pin.py PIN_COMMIT / PIN_BLOBS with the port')
