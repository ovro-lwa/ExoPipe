#!/usr/bin/env python3
"""STANDING TEST - the hour's ONE email (Gregg 2026-11-12: "one email at the end of Phase 3 that is close to identical to
the current one in what is included, just with the transient and forced photometry highlights added"), on synthetic data.

  wideband the one email carries the wideband step's deferred report (post_process_science --defer_email) after the
           highlights, its attachments after Phase 2's; exactly one message is sent (exopipe3 notify end to end)
  mailer   the Phase 2 report rebuilt by a later process (restore_email_inputs) is the report the Phase 2 process itself
           would have sent: same body, same attachments in the same order; --defer_email records the command and the
           duration; the review copy (write_to) sends nothing. The one email (Gregg 2026-11-14): Phase 2's QA sections,
           then the Phase 3 QA percentiles, then the highlights; no "Transient Detections" section; the ionosphere
           numbers worded by their percentiles
  block    the Phase 3 highlights block: targets first, then the top transients; every limit and missing input is said in
           the block; Galactic latitude in bold near the plane
  sources  the listed rows on a stub of the page code: the five value filters, the page's defaults, its bright-source
           staircase and its pulsar match; the same value filters on the forced-photometry events
  qa       the Phase 3 QA percentile table (lib/qa/percentiles.py: computed, written as a product, its content test, a
           stale table not used) and the ionosphere percentiles
  served   the page rule on the real served deep Stokes V page, read only (skipped where the registry is absent)

Nothing is sent: every report is written to a scratch file. Run standalone:  python tests/test_email.py [test_name ...]
"""
import email
import email.header
import json
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def _run_dir(root, detections=True):
    """A Phase 2 run directory with the files the report reads (names as in a real run of 04h 2024-12-19)."""
    rd = os.path.join(root, '04h', '2024-12-19', 'Science_20260527_182537')
    qa = os.path.join(rd, 'QA')
    diag = os.path.join(rd, 'Dewarp_Diagnostics')
    os.makedirs(qa)
    os.makedirs(diag)
    os.makedirs(os.path.join(rd, 'detections'))
    pre = '2024-12-19_04h_'
    for name in (pre + 'thermal_noise_vs_freq.png', pre + 'dewarp_vs_frequency.png',
                 'I_deep_Taper_Robust-0.75_20241219_LST04h_3color.png', pre + 'Flux_Check_Hybrid_3C147.png'):
        open(os.path.join(qa, name), 'wb').write(b'PNG ' + name.encode())
    open(os.path.join(qa, pre + 'thermal_noise.csv'), 'w').write('freq,rms\n41,0.050\n73,0.020\n')
    open(os.path.join(qa, pre + 'flux_check_hybrid.csv'), 'w').write('source,ratio\n3C147,1.01\n')
    json.dump({'disturbance_rms_arcmin': 1.25, 'disturbance_quality': 'Good', 'median_shift_arcmin': 2.0, 'n_anchors': 800},
              open(os.path.join(diag, pre + 'warp_stats_73MHz.json'), 'w'))
    open(os.path.join(diag, pre + 'anchor_vectors_73MHz.png'), 'wb').write(b'PNG anchors')
    open(os.path.join(rd, 'phase2_04h_2024-12-19_Science_20260527_182537.log'), 'w').write('log\n')
    open(os.path.join(rd, 'detections', 'search_73MHz.csv'), 'w').write('status,snr,ra_hms,dec_dms\nPASS,9.5,04:10:00,+30:00:00\n')
    if detections:
        for name in ('subband_detections.csv', 'wideband_detections.csv', 'combined_detections.csv'):
            open(os.path.join(rd, name), 'w').write('image,snr\nx.fits,9.5\n')
    return rd


def _parts(eml):
    """(subject, html body, [attachment file names in order]) of a written report."""
    msg = email.message_from_string(open(eml).read())
    body, names = None, []
    for part in msg.walk():
        if part.get_content_type() == 'text/html':
            body = part.get_payload(decode=True).decode()
        elif part.get_filename():
            names.append(part.get_filename())
    return str(email.header.make_header(email.header.decode_header(msg['Subject']))), body, names


def _as_phase2_fills(agg, rd):
    """The two module lists as the Phase 2 process leaves them before the send (run_wideband_stacking: thermal-noise
    plot, dewarp summary plot, 3-color PNG; then gather_detections' tables)."""
    del agg.ATTACHMENT_FILES[:]
    del agg.EMAIL_REPORT_LINES[:]
    qa = os.path.join(rd, 'QA')
    for name in ('2024-12-19_04h_thermal_noise_vs_freq.png', '2024-12-19_04h_dewarp_vs_frequency.png',
                 'I_deep_Taper_Robust-0.75_20241219_LST04h_3color.png'):
        agg.ATTACHMENT_FILES.append(os.path.join(qa, name))
    if os.path.exists(os.path.join(rd, 'combined_detections.csv')):
        agg.ATTACHMENT_FILES.extend(os.path.join(rd, n) for n in ('subband_detections.csv', 'wideband_detections.csv'))
    else:
        agg.EMAIL_REPORT_LINES.append('No significant detections found.')


def test_mailer_rebuilt_report_is_the_phase2_report():
    from exopipe.phase2 import phase2_science_agg as agg
    for detections in (True, False):
        d = tempfile.mkdtemp(prefix='test_email_')
        try:
            rd = _run_dir(d, detections=detections)
            kw = dict(run_command='phase2_controller.py --lst 04h --date 2024-12-19', run_duration=1448.0, lst='04h',
                      date='2024-12-19')
            _as_phase2_fills(agg, rd)
            agg.send_email_report(rd, write_to=os.path.join(d, 'a'), **kw)
            # a later process: the deferred record + the files of the run
            agg.write_deferred_email(rd, **kw)
            saved = agg.restore_email_inputs(rd)
            assert saved == kw, saved
            agg.send_email_report(rd, write_to=os.path.join(d, 'b'), **saved)
            sa, ba, na = _parts(os.path.join(d, 'a.eml'))
            sb, bb, nb = _parts(os.path.join(d, 'b.eml'))
            assert (sa, ba, na) == (sb, bb, nb), (na, nb)
            assert sa == 'OVRO-LWA Phase 2: 04h 2024-12-19 — Science_20260527_182537', sa
            assert na[:3] == ['2024-12-19_04h_thermal_noise_vs_freq.png', '2024-12-19_04h_dewarp_vs_frequency.png',
                              'I_deep_Taper_Robust-0.75_20241219_LST04h_3color.png'], na
            assert ('subband_detections.csv' in na) == detections and len(na) == len(set(na)), na
            assert open(os.path.join(d, 'a.html')).read() == ba
            # the one email: the QA sections, then the Phase 3 QA percentiles, then the highlights; nothing else
            block = '<h4>Phase 3 highlights</h4><p>TEST BLOCK</p>'
            qa = '<h4>Phase 3 QA percentiles</h4><p>QA BLOCK</p>'
            agg.restore_email_inputs(rd)
            agg.send_email_report(rd, write_to=os.path.join(d, 'c'), highlights_html=block, phases='Phases 2-3',
                                  qa_extra_html=qa, ionosphere_rank={'disturbance': 'RMS 1.25 at percentile 40'}, **saved)
            sc, bc, nc = _parts(os.path.join(d, 'c.eml'))
            assert sc == sa.replace('Phase 2:', 'Phases 2-3:') and nc == na, (sc, nc)
            head = ba[:ba.index('<h4>Transient Detections</h4>')]
            assert "Disturbance: Good (RMS 1.25')" in head
            assert bc == (head.replace('Phase 2 Pipeline', 'Phases 2-3 Pipeline')
                          .replace("Good (RMS 1.25')", 'RMS 1.25 at percentile 40') + qa + block), bc
            assert 'Transient Detections' not in bc and 'No significant detections found' not in bc
            assert bc.index('<h4>Thermal Noise</h4>') < bc.index('<h4>Ionosphere Quality</h4>') < bc.index(qa) < bc.index(block)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_mailer_run_that_was_not_deferred_has_no_record():
    from exopipe.phase2 import phase2_science_agg as agg
    d = tempfile.mkdtemp(prefix='test_email_')
    try:
        rd = _run_dir(d)
        assert agg.restore_email_inputs(rd) == {}
        agg.ATTACHMENT_FILES.append('/nonexistent/left_over.png')       # a second call starts from empty lists
        agg.restore_email_inputs(rd)
        assert '/nonexistent/left_over.png' not in agg.ATTACHMENT_FILES and len(agg.ATTACHMENT_FILES) == 5
        before = sorted(os.listdir(rd)) + sorted(os.listdir(os.path.join(rd, 'QA')))
        agg.send_email_report(rd, write_to=os.path.join(d, 'x'), lst='04h', date='2024-12-19')
        assert sorted(os.listdir(rd)) + sorted(os.listdir(os.path.join(rd, 'QA'))) == before   # nothing written in the run
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_block_states_chain_outcome_limits_targets_then_transients():
    from exopipe.phase3.lib.notify import block
    d = tempfile.mkdtemp(prefix='test_email_')
    try:
        step = lambda name, status, rc: {'name': name, 'argv': ['py', '-m', 'exopipe.phase3', name, '--tier', 'deep'],
                                         'status': status, 'rc': rc}
        recs = {'done': {'chain_status': 'done', 'steps': [step('search', 'done', 0), step('catalog', 'no-input', 3)]},
                'refused': {'chain_status': 'refused', 'log': '/x/logs/04h.log',
                            'steps': [step('search', 'done', 0), step('catalog', 'refused', 2)]},
                'failed': {'chain_status': 'failed', 'steps': [step('search', 'error', 1)]},
                # a step refused one cell (a <b> in its reason must be escaped) and the chain went on (core/runner.py)
                'cells': {'chain_status': 'cells-refused', 'log': '/x/logs/04h.log',
                          'steps': [step('masters', 'cells-refused', 2), step('catalog', 'done', 0)],
                          'refused_cells': [{'cell': '04h_Red', 'name': 'masters --tier deep', 'code': 'G-M05',
                                             'reason': 'excluded night <b>'}] * 2}}     # its I and V units
        # the per-cell list the runner writes beside the summary (one implementation: runner.refused_by_cell)
        from exopipe.phase3.core import runner
        recs['cells']['refused_by_cell'] = runner.refused_by_cell(recs['cells']['refused_cells'])
        for k, r in recs.items():
            json.dump(r, open(os.path.join(d, k + '.json'), 'w'))
        t, ok = block.chain_summary(os.path.join(d, 'done.json'))
        assert ok is True and 'done (2 steps: 1 done, 1 no-input)' in t, t
        t, ok = block.chain_summary(os.path.join(d, 'refused.json'))
        assert ok is False and 'REFUSED at step 2 (<code>catalog --tier</code>, exit code 2)' in t and '/x/logs/04h.log' in t, t
        t, ok = block.chain_summary(os.path.join(d, 'failed.json'))
        assert ok is False and 'FAILED at step 1' in t, t
        t, ok = block.chain_summary(os.path.join(d, 'cells.json'))
        assert ok is False and 'COMPLETE with 1 refused cell</strong> (2 steps: 1 cells-refused, 1 done)' in t, t
        assert t.count('<li>') == 1, t                                  # one bullet per cell (I and V together)
        assert '<li>04h_Red: refused by <code>masters --tier deep [G-M05]</code>: excluded night &lt;b&gt;' in t, t
        t, ok = block.chain_summary(None)
        assert ok is None and 'none given' in t
        t, ok = block.chain_summary(os.path.join(d, 'missing.json'))
        assert ok is None and 'unreadable' in t
        targets = [{'target': 'HD 189733 <b>', 'sample': 'Hot / Warm Jupiter', 'found_by': 'forced photometry',
                    'tier': '10-minute', 'band': '73 MHz', 'stokes': 'V', 'time_utc': '2024-12-19 08:10:00',
                    'flux_jy': 1.2345, 'snr_formal': 7.26, 'snr_local': None, 'link': 'http://h/p1'}]
        trans = [{'rank': 1, 'tier': 'deep', 'band': '41 MHz', 'stokes': 'I', 'time_utc': '2024-12-19',
                  'ra_deg': 62.55, 'dec_deg': -0.5, 'snr_formal': 12.04, 'snr_local': float('nan'), 'cls': 'single',
                  'link': 'http://h/p2'}]
        from exopipe.phase3.config import CFG
        trans.append(dict(trans[0], rank=2, gal_lat_deg=45.04, elevation_deg=61.4))
        trans[0].update(gal_lat_deg=-5.04, elevation_deg=40.2)
        counts = {'served': 120, 'candidates': 90, 'snr': 100, 'elev': 80, 'nve': 70, 'size': 60, 'axis': 50, 'defaults': 119,
                  'bright_pass': 110, 'bright_no_data': 2, 'pulsar': 3, 'pass': 40, 'listed': 37, 'n_max': 9.0,
                  'bright': {'mean_sky_loss': 0.0499, 'bands': 19, 'candidates_removed': 863, 'listed': 5280}}
        h = block.build('04h_2024-12-19', 'CHAIN', ['the 10-s table is missing'], targets, '1 detection of 40 targets',
                        [('V', [], 0), ('I', trans, 37)], 37, {'deep Stokes I': counts}, 20, cfg=CFG.notify)
        order = [h.index(x) for x in ('CHAIN', 'Limits and missing inputs', 'the 10-s table is missing',
                                      'Detections of Hot / Warm Jupiter and 10 pc sample targets', 'HD 189733 &lt;b&gt;',
                                      '1 detection of 40 targets', '(37 pass every filter)', '|S/N| above 7, elevation above 35 deg',
                                      'allowed mean sky loss of 5%',
                                      'deep Stokes I: 120 detections of 90 listed candidates', 'Passing S/N: 100; elevation: 80; '
                                      'count in the epoch image (at most 9): 70; size: 60; axis ratio: 50',
                                      'the bright-source filter: 110 (mean sky loss 5.0% over 19 searched bands; it removes 863 of '
                                      'the page\'s 5280 listed candidates; 2 of this hour\'s detections have no precomputed data '
                                      'for it and are never removed by it, as on the page)', 'known pulsar: 3. Passing all: 40 detections of 37 '
                                      'candidates', 'Stokes V: top 0 of 0', '<p>None.</p>', 'Stokes I: top 2 of 37', '12.0')]
        assert order == sorted(order), order
        assert '<td>7.3</td><td>&ndash;</td>' in h and '<td>12.0</td><td>&ndash;</td>' in h   # a missing value is a dash
        assert '<td><strong>-5.0</strong></td><td>40</td>' in h and '<td>+45.0</td><td>61</td>' in h, h   # bold below 10 deg
        assert '04:10:12.0 -00:30:00' in h, h
        assert 'HD 189733 <b>' not in h
        none = block.build('04h_2024-12-19', 'CHAIN', [], [], 'No target detected (40 measured).', [('V', [], 0), ('I', [], 0)],
                           0, {}, 20, cfg=CFG.notify)
        assert 'Limits and missing inputs' not in none and '<p>None.</p>' in none and 'No target detected' in none
        assert block.gal_lat({}, 10.0) == '&ndash;' and block.gal_lat({'gal_lat_deg': 10.0}, 10.0) == '+10.0'
        assert block.sexagesimal(359.99999, 89.99999) == '00:00:00.0 +90:00:00', block.sexagesimal(359.99999, 89.99999)
        assert block.sexagesimal(None, 1) == '&ndash;'
    finally:
        shutil.rmtree(d, ignore_errors=True)


STUB_FILTERS = """
def passes(dets, flt):
    if not flt:
        return True
    return any(all(d.get(k) in rng for k, rng in flt.items()) for d in dets)
"""

# A stub of the page server's script with the names lib/notify/page_rule.py uses. A page's data come from two files:
# <catalog-dir>/sources.json (its sources) and <run>/page_<P3_PAGE_ID>.json (its percentile breakpoints, defaults and
# staircase), so the page's environment must be set when its object is built.
STUB_PAGE = """
import json, os, types
BSF_DEFAULT_B, BSF_DEFAULT_X = (0.6, 0.0), (1.0, 2.5)
BSF_OPT_LEVELS, BSF_OPT_RSTEP, BSF_OPT_NR = (5, 10), 0.05, 200
PAGE = {}
class L(list):
    def tolist(self):
        return list(self)
def read_queue(path):
    return [(l.split()[0], 'p1') for l in open(path) if l.strip()], {}, {}
def load_sources(run, blind=False, catalog_dir=None, extra_dir=None):
    print('stub page: loading', catalog_dir)
    J = json.load(open(os.path.join(catalog_dir, 'sources.json')))
    return {sid: types.SimpleNamespace(detections=s['detections'], bands=s['bands']) for sid, s in J.items()}
def bsf_path(app):
    return os.path.join(app.run_dir, 'bright_source_filter.npz')
class App:
    MCHAIN_RAW, FILTER_DEFAULTS = None, True
    def __init__(self, run_dir, sources, queue_entries, queue_prov, labels_dir, panel_format, hide_gate=False, entry_sel=None):
        import review_filters as RF
        PAGE.update(json.load(open(os.path.join(run_dir, 'page_' + os.environ['P3_PAGE_ID'] + '.json'))))
        self.run_dir, self.sources, self.RF, self.mstokes = run_dir, sources, RF, PAGE['stokes']
        if PAGE.get('stale'):
            print('bright-source filter: x.npz: 1 parent catalogs changed or missing since it was made (first c) - '
                  'their 1 cells never remove a detection and leave the sky loss; the other 3 cells exact')
        self.queue_ids = [s for s, p in queue_entries if s in sources]
        self.mdets = {sid: [d['m'] for d in s.detections] for sid, s in sources.items()}
        self.metrics_json = json.dumps({'ref': PAGE['ref']}).encode()
        self.fp_default_allowed = PAGE['defaults']
        sids = list(sources)
        self.bsf = None if PAGE.get('no_bsf') else dict(
            BP=types.SimpleNamespace(psr_match=lambda r: r.get('credible') == '1'), sids=sids, n_miss=0,
            ok=L((s, p) not in {tuple(x) for x in PAGE.get('no_data', [])}
                 for s in sids for p in range(len(sources[s].detections))),
            d_src=L(i for i, s in enumerate(sids) for _ in sources[s].detections),
            d_pos=L(p for s in sids for p in range(len(sources[s].detections))))
def _bsf_opt_prep(app, key, levels, rstep, nr):
    assert key == (0.0, 0.6, 0.0, False, 1.0, 2.5, False), key
    return {'n_listed': len(app.queue_ids)}
def bsf_search(prep, loss, n_starts=24, budget_s=10.0):
    assert budget_s == float('inf') and loss == 0.05, (budget_s, loss)
    return 'K', PAGE['n_removed'], loss, [], 'greedy', 1
def bsf_steps_of(prep, K):
    return PAGE['steps']
def bsf_sky_browser(app, steps, a, bh, bl):
    return {'41MHz': PAGE['mean_loss'], '46MHz': PAGE['mean_loss'], 'Full': None}
def bsf_det_state(P, key):
    gone = {tuple(x) for x in PAGE['removed']}
    rem = L((P['sids'][s], p) in gone for s, p in zip(P['d_src'], P['d_pos']))
    return rem, rem, rem
"""


def _w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def _stub_pages(d):
    """A stub page code, two pages (deep Stokes V 'pD', 10-minute Stokes I 'pT') and their registry under d; the hour is
    04h 2024-12-19. Returns (registry path, run of pD, forced review root)."""
    code = os.path.join(d, 'code', 'classify_transients.py')
    _w(code, STUB_PAGE)
    _w(os.path.join(d, 'code', 'review_filters.py'), STUB_FILTERS)
    r1, r2, rev = os.path.join(d, 'run_deep'), os.path.join(d, 'run_tenmin'), os.path.join(d, 'review')
    good = dict(snr=9.5, elev=60.0, nve=12.0, size=1.0, axis=1.2, glat=5.04, fp_c_zone='clear')

    def det(n, band='41MHz', date='2024-12-19', lst='04h', snr=9.5, pre='VD', **m):
        return dict(cand_id=f'{pre}_{lst}_{date}_{band}_{n:04d}', lst=lst, date=date, band=band, snr=snr, ra=15.0, dec=10.0,
                    m=dict(good, snr=abs(snr), **m))

    def src(dets, **row):
        return dict(detections=dets, bands={b: dict(dict(ra='15.001', dec='10.001'), **row) for b in {x['band'] for x in dets}})
    S = {
        'J0100+1000': src([det(1), det(1, date='2024-12-20', snr=30.0)], promotion='REP', multi_integration='1',
                          xm_best='10pc:GJ 1000', xm_offset_pct='40', xm_p_chance='0.002', xm_ambiguous='0'),
        'J0200+2000': src([det(2, snr=12.0, fp_c_zone='in zone')], xm_best='10pc:GJ 2000'),      # hidden by a page default
        'J0300+3000': src([det(3, snr=50.0)]),                                                   # not in the page's queue
        'J0400+4000': src([det(4, snr=40.0)], credible='1', xm_best='ATNF_psr:PSR J0400+4000'),  # a known pulsar
        'J0500+5000': src([det(5, snr=41.0, elev=35.0)]),                                        # elevation not above 35
        'J0600+6000': src([det(6, snr=42.0, nve=41.0)]),                                         # busy epoch image
        'J0700+7000': src([det(7, snr=43.0, size=None)]),                                        # no fitted size
        'J0800+8000': src([det(8, snr=44.0)]),                                                   # removed by the staircase
        'J0900+9000': src([det(9, snr=-7.0)]),                                                   # |S/N| not above 7
        'J1000+1000': src([det(10, snr=-8.0)], credible='1', xm_best='LPT:GLEAM-X J1'),          # a long-period transient
        'J1100+1100': src([det(11, snr=20.0, glat=-45.0), det(11, band='46MHz', snr=15.0), det(12, snr=18.0, axis=1.75)],
                          xm_best='Hot_Warm_Jupiters:HIP 1', xm_offset_pct='70', xm_p_chance='0.01', xm_ambiguous='1'),
    }
    c1, c2 = os.path.join(r1, 'cat_V'), os.path.join(r2, 'cat_I')
    _w(os.path.join(c1, 'sources.json'), json.dumps(S))
    _w(os.path.join(c2, 'sources.json'), json.dumps({'J2000+2000': src([det(1, band='Red', date='2024-12-19T03', snr=8.0,
                                                                             pre='I1')])}))
    _w(os.path.join(r1, 'queue.txt'), ''.join(f'{s}\n' for s in S if s != 'J0300+3000') + 'J9999+9999\n')
    _w(os.path.join(r2, 'queue.txt'), 'J2000+2000\n')
    ref = {'nve': [float(i) * 40 / 90 for i in range(101)]}                 # the 90th percentile breakpoint: 40
    json.dump(dict(stokes='V', ref=ref, defaults={'fp_c_zone': ['clear', 'not evaluated']}, removed=[['J0800+8000', 0]],
                   steps=[[1.0, 5.0]], mean_loss=0.0499, n_removed=1), open(os.path.join(r1, 'page_pD.json'), 'w'))
    json.dump(dict(stokes='I', ref=ref, defaults={}, removed=[], steps=[], mean_loss=0.0, n_removed=0),
              open(os.path.join(r2, 'page_pT.json'), 'w'))
    # the positions the elevation floors judged: deep at the peak pixel once fitted (0001: 100, 40 deg), else at (ra, dec);
    # 10-minute at (ra, dec) (0001: 35, 35 deg); their times: frame_times.csv (deep) and STUB_WINDOW_TIMES (10-minute)
    _w(os.path.join(r1, 'master_catalog.csv'), 'cand_id,lst,date,band,stokes,n_v_epoch,global_snr,ra,dec,peak_ra,peak_dec\n'
       'VD_04h_2024-12-19_41MHz_0001,04h,2024-12-19,41MHz,V,12,11.25,15.0,10.0,100.0,40.0\n'
       'VD_04h_2024-12-19_41MHz_0002,04h,2024-12-19,41MHz,V,12,,15.0,10.0,,\n'
       'VD_04h_2024-12-19_41MHz_0010,04h,2024-12-19,41MHz,V,12,,15.0,10.0,,\n'
       'VD_04h_2024-12-19_41MHz_0011,04h,2024-12-19,41MHz,V,12,,15.0,10.0,,\n'
       'VD_04h_2024-12-19_46MHz_0011,04h,2024-12-19,46MHz,V,50,,15.0,10.0,,\n'
       'VD_04h_2024-12-20_41MHz_0001,04h,2024-12-20,41MHz,V,20,,15.0,10.0,,\n'
       'VD_05h_2024-12-19_41MHz_0001,05h,2024-12-19,41MHz,V,4,,15.0,10.0,,\n'
       'ID_04h_2024-12-19_41MHz_0001,04h,2024-12-19,41MHz,I,,,15.0,10.0,,\n')
    _w(os.path.join(r1, 'frame_times.csv'), 'stokes,lst,band,date,date_obs,date_end\n'
       'V,04h,41MHz,2024-12-19,2024-12-19T06:00:00.000,2024-12-19T06:59:50.000\n')
    _w(os.path.join(r2, 'master_catalog.csv'), 'cand_id,lst,date,band,stokes,n_v_epoch,global_snr,ra,dec\n'
       'I1_04h_2024-12-19T03_Red_0001,04h,2024-12-19T03,Red,I,,,35.0,35.0\n'
       'I1_04h_2024-12-19T03_Red_0002,04h,2024-12-19T03,Red,I,,,15.0,10.0\n'
       'I1_04h_2024-12-19T04_Red_0001,04h,2024-12-19T04,Red,I,,,15.0,10.0\n'
       'I1_07h_2024-12-19T01_Red_0001,07h,2024-12-19T01,Red,I,,,15.0,10.0\n')
    img = 'lst,scope,stokes,date,n_ident5,n_after_morph,n_after_mstruct,n_after_jupiter,n_final,n_raw_floor,elev_min_deg\n'
    _w(os.path.join(r1, 'v_deep_images.csv'), img + '04h,41MHz,V,2024-12-19,90,80,12,12,12,90,25.0\n'
       '04h,41MHz,V,2024-12-20,90,80,20,20,20,95,25.0\n05h,41MHz,V,2024-12-19,90,80,4,4,4,60,25.0\n'
       '04h,46MHz,V,2024-12-19,90,80,0,0,0,70,25.0\n04h,46MHz,V,2024-12-20,90,80,,0,0,70,25.0\n'
       '04h,41MHz,I,2024-12-19,300,7,,7,7,900,25.0\n')
    _w(os.path.join(r2, 'v_deep_images.csv'), img + '04h,Red,I,2024-12-19T03,50,2,,2,2,400,25.0\n'
       '04h,Red,I,2024-12-19T04,50,1,,1,1,300,25.0\n04h,Red,I,2024-12-19T05,50,0,,0,0,200,25.0\n'
       '07h,Red,I,2024-12-19T01,50,1,,1,1,300,25.0\n04h,Red,V,2024-12-19T03,9,9,3,3,3,9,25.0\n')
    _w(os.path.join(r1, 'scintillation_index.csv'), 'lst,date,band,scint_index,n_sources,n_frames,pct_in_band,state\n'
       '04h,2024-12-19,41MHz,0.1234,50,300,61.5,other\n04h,2024-12-20,41MHz,0.9,50,300,99,other\n')
    fr = os.path.join(rev, 'Run_SNAPFORCED_Vdeep_gen5')
    ev = lambda who, sample, band, snr, label, ra='67.5', dec='37.0', date='2024-12-19': (     # noqa: E731
        f'F_04h_{date}_{band}_deep_{sample}_{who},{who},{sample},{who},{band},deep,20241219_120000,{snr},{label},{ra},{dec},30,17,,\n')
    _w(os.path.join(fr, 'forced_assoc_events.csv'),
       'cand_id,identity_id,sample,target,band,tier,ts,snr,identity_label,ra,dec,sep_target_arcsec,pct_target,bg_name,pct_bg\n'
       + ev('HIP_57274', 'HWJ', '41MHz', -9.0, 'target') + ev('HIP_57275', 'HWJ', '41MHz', -6.5, 'target')
       + ev('GJ_1', '10pc', '46MHz', 8.0, 'target')                      # its epoch image holds 50 detections
       + ev('GJ_2', '10pc', '41MHz', 9.0, 'target')                      # no fit
       + ev('GJ_3', '10pc', '41MHz', 10.0, 'target', dec='-30.0')        # elevation 23 deg
       + ev('GJ_4', '10pc', '41MHz', 12.0, 'background source')
       + ev('GJ_5', '10pc', '59MHz', 8.5, 'ambiguous', ra='', dec='')    # position from the fit; no count for its image
       + ev('X_1', 'flare', '41MHz', 70.0, 'target') + ev('HIP_57274', 'HWJ', '41MHz', -60.0, 'target', date='2024-12-20'))
    _w(os.path.join(fr, 'forced_assoc_identity.csv'), 'identity_id,label,target_pcc\nHIP_57274,target,0.00013\n')
    fit = lambda who, sample, band, extra='': f'F_04h_2024-12-19_{band}_deep_{sample}_{who},-7.5,1.1,1.3{extra}\n'   # noqa: E731
    _w(os.path.join(fr, 'forced_fits.csv'), 'cand_id,fit_peak_jyb,size_beams,axis_ratio,fit_ra_deg,fit_dec_deg\n'
       + ''.join(fit(*x) for x in (('HIP_57274', 'HWJ', '41MHz'), ('HIP_57275', 'HWJ', '41MHz'), ('GJ_1', '10pc', '46MHz'),
                                   ('GJ_3', '10pc', '41MHz'), ('GJ_4', '10pc', '41MHz')))
       + fit('GJ_5', '10pc', '59MHz', ',67.5,37.0'))
    reg = os.path.join(d, 'registry.json')
    page = lambda i, run, cat: {'id': i, 'code': code, 'env': {'P3_PAGE_ID': i},                     # noqa: E731
                                'argv': ['--run', run, '--queue', os.path.join(run, 'queue.txt'), '--catalog-dir', cat]}
    json.dump({'pages': [page('pD', r1, c1), page('pT', r2, c2), {'id': 'pF', 'code': code, 'argv': ['--run', fr]}]},
              open(reg, 'w'))
    return reg, r1, rev


def STUB_WINDOW_TIMES(lst, night, band, S, k):
    """The stub's one 10-minute window time (window 4 of 6 of LST 04h on 2024-12-19, Red, Stokes I), as
    tier_sublst.window_times returns it from the window stack image's header; None for any other window."""
    if (lst, night, band, S, k) == ('04h', '2024-12-19', 'Red', 'I', 3):
        return '2024-12-19T06:29:55.000', '2024-12-19T06:39:53.000', 'stub'
    return None


class _Config:
    """config notify and paths pointed at the stub for the length of a test (and the stub's window times)."""

    def __init__(self, reg, rev, pages, phase2_root=None, **notify):
        from exopipe.phase3.config import CFG
        from exopipe.phase3.lib.notify import qa, sources
        self.CFG, self.mods = CFG, (sources, qa)
        self.new = {'notify': {'REGISTRY': reg, 'PAGES': pages}, 'paths': {'SNAPSHOT_REVIEW_ROOT': rev}}
        self.new['notify'].update(notify)
        if phase2_root:
            self.new['paths']['PHASE2_ROOT'] = phase2_root

    def __enter__(self):
        self.old = {s: {k: getattr(getattr(self.CFG, s), k) for k in kv} for s, kv in self.new.items()}
        for s, kv in self.new.items():
            for k, v in kv.items():
                setattr(getattr(self.CFG, s), k, v)
        self._clear()
        self.mods[0].WINDOW_TIMES = STUB_WINDOW_TIMES
        return self.CFG

    def _clear(self):
        sources, qa = self.mods
        sources._CACHE.clear(); sources._RULES.clear(); qa._COUNTS.clear(); sources._FRAME_TIMES.clear()

    def __exit__(self, *exc):
        for s, kv in self.old.items():
            for k, v in kv.items():
                setattr(getattr(self.CFG, s), k, v)
        self._clear()
        self.mods[0].WINDOW_TIMES = None


def test_sources_apply_the_filters_of_the_list_through_the_page_code():
    from exopipe.phase3.lib.notify import sources
    d = tempfile.mkdtemp(prefix='test_email_')
    env0, path0 = os.environ.get('P3_PAGE_ID'), list(sys.path)
    try:
        reg, _r1, rev = _stub_pages(d)
        pages = {('deep', 'V'): 'pD', ('10-minute', 'I'): 'pT', ('10-minute', 'V'): 'pGone'}
        with _Config(reg, rev, pages, DEEP_MIN_FRACTION=0.0) as CFG:
            parts, n_pass, per_tier, limits = sources.transients('04h_2024-12-19', CFG, 10)
            (sv, rows_v, nv), (si, rows_i, ni) = parts
            assert (sv, si, nv, ni, n_pass) == ('V', 'I', 3, 1, 4), parts
            # most significant passing detection per candidate; the long-period transient stays, the pulsar does not
            assert [(r['link_text'], r['band'], r['snr_local'], r['snr_formal'], r['rank']) for r in rows_v] == \
                [('J1100+1100', '41MHz', 20.0, None, 1), ('J0100+1000', '41MHz', 9.5, 11.25, 2),
                 ('J1000+1000', '41MHz', -8.0, None, 3)], rows_v
            assert rows_v[1]['cls'] == 'REP, multi-integration' and rows_v[1]['link'].endswith('/p/pD/source/J0100+1000?b=41MHz')
            assert (rows_v[1]['ra_deg'], rows_v[1]['time_utc'], rows_v[1]['gal_lat_deg']) == \
                (15.001, '2024-12-19, LST 04h hour', 5.04), rows_v[1]
            assert rows_v[0]['cls'] == '2 bands this hour' and rows_v[0]['gal_lat_deg'] == -45.0, rows_v[0]
            assert [(r['link_text'], r['time_utc']) for r in rows_i] == \
                [('J2000+2000', '2024-12-19, 10-minute window 4 of 6 of LST 04h')], rows_i
            c = per_tier['deep Stokes V']
            assert {k: c[k] for k in ('served', 'candidates', 'snr', 'elev', 'nve', 'size', 'axis', 'defaults', 'bright_pass',
                                      'pulsar', 'pass', 'listed', 'n_max')} == \
                dict(served=12, candidates=10, snr=11, elev=11, nve=11, size=11, axis=11, defaults=11, bright_pass=11, pulsar=1,
                     **{'pass': 4}, listed=3, n_max=40.0), c
            assert c['bright']['mean_sky_loss'] == 0.0499 and c['bright']['bands'] == 2 and c['bright']['listed'] == 10, c
            assert per_tier['10-minute Stokes I']['pass'] == 1 and len(per_tier) == 2
            # at least half of the listed candidates of a Stokes are deep; no deep Stokes I candidate passes, so its
            # 10-minute row is still listed (Gregg 2026-11-14 "10-minute rows should still appear when no deep one passes.")
            CFG.notify.DEEP_MIN_FRACTION = 0.5
            (_sv, rows_v2, _nv), (_si, rows_i2, ni2) = sources.transients('04h_2024-12-19', CFG, 10)[0]
            assert rows_v2 == rows_v and rows_i2 == rows_i and len(rows_i2) == 1 and ni2 == 1, (rows_v2, rows_i2)
            R = lambda tiers: [{'tier': 'deep' if t == 'd' else '10-minute', 'rank': i + 1} for i, t in enumerate(tiers)]   # noqa: E731
            pick = lambda tiers, n, f=0.5: [r['rank'] for r in sources.at_least_deep(R(tiers), n, f)]                     # noqa: E731
            assert pick('ttttdddd', 4) == [1, 2, 5, 6]            # two 10-minute rows leave, the two best deep rows enter
            assert pick('ttdtttd', 4) == [1, 2, 3, 7]
            assert pick('tttd', 4) == [1, 4] and pick('tttt', 4) == [1, 2, 3, 4] and pick('dtdt', 4) == [1, 2, 3, 4]
            assert pick('tttttt', 4) == [1, 2, 3, 4] and pick('ttttttd', 4) == [1, 7]   # no deep: top 10-minute rows
            assert pick('tdt', 3) == [1, 2] and pick('tttt', 3, 0.0) == [1, 2, 3] and pick('', 4) == []
            CFG.notify.DEEP_MIN_FRACTION = 0.0
            # the missing page; the deep detections judged on the page's own elevation (no exact elevation at the floor's
            # time: 7 in neither master_catalog.csv nor an as-run catalog, the 46MHz one without a frame time); the deep run
            # has neither a floor record nor deep-chain records and its catalog was written now, after the exact deep floor
            # entered the code: no record; the 10-minute run has no record and its catalog was written now, after the exact
            # 10-minute floor entered the code
            nf = [x for x in limits if 'have no exact elevation at the floor\'s time' in x]
            fl = [x for x in limits if 'was floored on the formula' in x or 'has no record of the elevation' in x]
            assert len(limits) == 4 and sum('pGone' in x for x in limits) == 1 and len(nf) == 1 and nf[0].startswith(
                'deep Stokes V: 8 of the 12 served detections of this hour have no exact elevation at the floor\'s time; the '
                'elevation filter judges them on the page\'s own value') and '7 - no position' in nf[0] \
                and '1 - no floor elevation (ValueError: 04h: the frame-mid elevation needs' in nf[0], limits
            assert [x.split(':')[0] for x in fl] == ['deep Stokes V', '10-minute Stokes I'] and \
                'has no record of the elevation its floor applied (no deep floor record, ' in fl[0] and \
                'not before the exact deep floor entered the code on 2026-12-19)' in fl[0] and \
                'has no record of the elevation its floor applied (no ' in fl[1] and \
                'not before the exact 10-minute floor entered the code on 2026-12-19)' in fl[1], fl
            # the page's environment and the module path are as before; each page had its own module
            assert os.environ.get('P3_PAGE_ID') == env0 and sys.path == path0
            assert sources._RULES['pD'].CT is not sources._RULES['pT'].CT and 'stub page: loading' in sources._RULES['pD'].log
            # targets: the forced events under the same value filters, then the passing cross-matched detections
            tg, note, lim = sources.targets('04h_2024-12-19', CFG)
            assert [(t['target'], t['found_by'], t['snr_formal'], t['flux_jy']) for t in tg] == \
                [('HIP 57274', 'forced photometry', -9.0, -7.5), ('GJ 5', 'forced photometry', 8.5, -7.5),
                 ('HIP 1', 'untargeted search', None, None), ('GJ 1000', 'untargeted search', 11.25, None)], tg
            assert tg[2]['note'].startswith('AMBIGUOUS association') and '2 detections' in tg[2]['note'], tg[2]
            assert tg[0]['link'].endswith('/p/pF/source/HIP_57274') and tg[0]['p_chance'] == 0.00013, tg[0]
            for text in ('7 forced-photometry events', '3 pass every filter', 'S/N above 7: 6', 'elevation above 35 deg: 6',
                         'fitted size below 1.75 beams: 6', 'fitted axis ratio below 1.75: 6',
                         '90th percentile: 6, of which 0 are 10-second or 1-minute events (no listed page, no count) and 1 are '
                         'of an epoch image without a catalog detection, and pass',
                         '1 events have no fitted size or axis ratio and fail, of which 0 have |S/N| at or below 7',
                         '1 given to a catalogued background source',
                         '2 served untargeted detections', '(2 more are cross-matched and do not pass)'):
                assert text in note, (text, note)
            assert sum('no served event list' in x for x in lim) == 7, lim
            assert 'because their page' not in note, note
            # the hour's detections without precomputed bright-source data are counted; the page's stale-catalog warning
            # is a limit
            J = json.load(open(os.path.join(d, 'run_deep', 'page_pD.json')))
            json.dump(dict(J, no_data=[['J0100+1000', 0], ['J0100+1000', 1]], stale=True),
                      open(os.path.join(d, 'run_deep', 'page_pD.json'), 'w'))
            sources._CACHE.clear(); sources._RULES.clear()
            parts, n_pass, per_tier, limits = sources.transients('04h_2024-12-19', CFG, 10)
            assert per_tier['deep Stokes V']['bright_no_data'] == 1 and n_pass == 4, per_tier
            assert any(x.startswith('deep Stokes V, page pD: bright-source filter:') and 'changed or missing' in x
                       for x in limits), limits
            # a page whose own Stokes is not the one config notify.PAGES names is refused
            CFG.notify.PAGES = {**pages, ('10-minute', 'V'): 'pT'}
            sources._CACHE.clear(); sources._RULES.clear()
            parts, n_pass, per_tier, limits = sources.transients('04h_2024-12-19', CFG, 10)
            assert any('10-minute Stokes V: page pT is a Stokes I page by its own code' in x for x in limits), limits
            assert list(per_tier) == ['deep Stokes V', '10-minute Stokes I'], per_tier
            CFG.notify.PAGES = pages
            # a page without a bright-source filter file is not listed, and says why
            _w(os.path.join(d, 'run_tenmin', 'page_pT.json'), json.dumps(dict(stokes='I', ref={}, defaults={}, no_bsf=True)))
            sources._CACHE.clear(); sources._RULES.clear()
            parts, n_pass, per_tier, limits = sources.transients('04h_2024-12-19', CFG, 10)
            assert n_pass == 3 and list(per_tier) == ['deep Stokes V'], per_tier
            assert any('10-minute Stokes I' in x and 'no readable bright-source filter file' in x for x in limits), limits
            # a staircase that removes more sky than allowed refuses the page
            J = json.load(open(os.path.join(d, 'run_deep', 'page_pD.json')))
            json.dump(dict(J, mean_loss=0.0502), open(os.path.join(d, 'run_deep', 'page_pD.json'), 'w'))
            sources._CACHE.clear(); sources._RULES.clear()
            parts, n_pass, per_tier, limits = sources.transients('04h_2024-12-19', CFG, 10)
            assert n_pass == 0 and any('removes 0.0502 of the searched sky' in x for x in limits), limits
            # ... and then the deep forced events have no count: they FAIL the count filter instead of passing it
            tg, note, lim = sources.targets('04h_2024-12-19', CFG)
            assert [t['target'] for t in tg if t['found_by'] == 'forced photometry'] == [], tg
            assert 'S/N above 7: 6' in note and '90th percentile: 0, of which 0 are 10-second' in note, note
            assert '7 deep or 10-minute events fail it because their page' in note, note
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_email_elevation_is_the_floors_exact_value_not_the_formula():
    """The Elevation column of the transient table is the value the tier's elevation FLOOR judged (the review of 2026-12-19:
    a reader takes it for the floor's value): deep - removal_rules.deep_elevation under catalog_conform.DEEP_ELEV_EPOCH /
    DEEP_ELEV_FUNCTION (exact AltAz at the frame's mid-time from the run's frame_times.csv, at the peak pixel once fitted);
    10-minute - tier_sublst.window_exact_elevations (exact AltAz at the window's mid-time). The stub's positions are chosen
    where the exact value differs by more than 0.2 deg from the formula at mid-hour (the column's value before) and from the
    formula at the floor's own time (the frame's mid-time LST; the window's nominal LST), and where the shown whole degree
    differs from the mid-hour formula's, so the column fails on any formula. A row without its floor time shows no value and
    says so in the limits."""
    from exopipe.phase3.config import CFG as C0
    from exopipe.phase3.core import astrometry as A
    from exopipe.phase3.lib.notify import block, sources
    from exopipe.phase3.lib.search import removal_rules as RR
    assert (C0.catalog_conform.DEEP_ELEV_EPOCH, C0.catalog_conform.DEEP_ELEV_FUNCTION) == ('frame-mid', 'exact-altaz')
    d = tempfile.mkdtemp(prefix='test_email_')
    try:
        reg, r1, rev = _stub_pages(d)
        pages = {('deep', 'V'): 'pD', ('10-minute', 'I'): 'pT'}
        with _Config(reg, rev, pages, DEEP_MIN_FRACTION=0.0) as CFG:
            parts, _n, _pt, limits = sources.transients('04h_2024-12-19', CFG, 10)
            (_sv, rows_v, _nv), (_si, rows_i, _ni) = parts
            assert not [x for x in limits if 'the Elevation column is empty' in x], limits
            v = {r['link_text']: r for r in rows_v}
            frame = ('2024-12-19T06:00:00.000', '2024-12-19T06:59:50.000')
            window = STUB_WINDOW_TIMES('04h', '2024-12-19', 'Red', 'I', 3)[:2]
            cases = (('deep', v['J0100+1000'], 100.0, 40.0, RR.frame_mid_unix(*frame),
                      RR.deep_elevation('04h', 100.0, 40.0, epoch='frame-mid', frame_time=frame, function='formula')[0]),
                     ('10-minute', rows_i[0], 35.0, 35.0, A.frame_mid_utc(*window).unix,
                      float(RR._elevation(15.0 * (4 + 3.5 / 6), 35.0, 35.0))))
            for tier, r, ra, dec, t, own_formula in cases:
                exact = float(A.elevation_exact_deg(ra, dec, t)[0])
                mid_hour = sources.elevation_deg(4.5, ra, dec, CFG.notify.SITE_LAT_DEG)
                assert r['tier'] == tier and r['elevation_deg'] is not None and abs(r['elevation_deg'] - exact) < 1e-9, \
                    (tier, r['elevation_deg'], exact)
                assert min(abs(r['elevation_deg'] - mid_hour), abs(r['elevation_deg'] - own_formula)) > 0.2 and \
                    round(r['elevation_deg']) != round(mid_hour), (tier, r['elevation_deg'], mid_hour, own_formula)
                html = block.table([('Elevation (deg)', lambda x: block.num(x.get('elevation_deg'), '.0f'))], [r])
                assert f'>{exact:.0f}<' in html and f'>{mid_hour:.0f}<' not in html, (tier, html)
            # the rows whose deep floor judged them at (ra, dec): no peak pixel recorded
            for sid, cid in (('J1100+1100', 'VD_04h_2024-12-19_41MHz_0011'), ('J1000+1000', 'VD_04h_2024-12-19_41MHz_0010')):
                want = RR.deep_elevation('04h', 15.0, 10.0, frame_time=frame)[0]
                assert abs(v[sid]['elevation_deg'] - want) < 1e-9, (sid, cid, v[sid]['elevation_deg'], want)
            # no floor time: no value, and the limits say so - never another elevation in its place
            os.remove(os.path.join(r1, 'frame_times.csv'))
            sources.WINDOW_TIMES = lambda *key: None
            sources._CACHE.clear(); sources._RULES.clear(); sources._FRAME_TIMES.clear()
            parts, _n, _pt, limits = sources.transients('04h_2024-12-19', CFG, 10)
            rows = [r for _st, chosen, _c in parts for r in chosen]
            assert len(rows) == 4 and all(r['elevation_deg'] is None for r in rows), rows
            el = [x for x in limits if 'the Elevation column is empty' in x]
            assert len(el) == 2 and el[0].startswith('deep Stokes V: the Elevation column is empty for 3 listed') and \
                'frame-mid elevation needs' in el[0] and el[1].startswith('10-minute Stokes I: the Elevation column is '
                                                                          'empty for 1 listed') and 'no window time' in el[1], el
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _add_elevation_cases(d, r1, rev, lat):
    """The detections and forced events of test_email_elevation_filter_judges_the_floors_exact_value, added to the stub of
    _stub_pages(d): each at a position where the formula at the middle of the LST hour (the page's own value,
    review_filters.py:441) and the floor's exact value fall on opposite sides of 35 deg. Returns {name: (ra, dec)}."""
    from exopipe.phase3.lib.notify import sources
    r2 = os.path.join(d, 'run_tenmin')
    P = {'J0056+1000': (14.0, 10.0),      # deep: formula 34.85, exact at the frame's mid-time 35.15
         'J0852+2800': (133.0, 28.0),     # deep: formula 35.14, exact 34.84
         'J0028+1500': (7.0, 15.0),       # 10-minute window 1 of 6: formula 32.36, exact at the window's mid-time 37.59
         'J0832+2500': (128.0, 25.0),     # 10-minute window 1 of 6: formula 37.67, exact 32.42
         'J0832+2501': (128.0, 25.0),     # the same, without a row in master_catalog.csv: no floor elevation
         'J0056+1001': (14.0, 10.0)}      # deep, as J0056+1000, but only in master_catalog_asrun.csv (conformance-removed)

    def src(n, name, band, date, pre):
        ra, dec = P[name]
        m = dict(snr=30.0 + n, elev=sources.elevation_deg(4.5, ra, dec, lat), nve=12.0, size=1.0, axis=1.2, glat=5.04,
                 fp_c_zone='clear')
        return {'detections': [dict(cand_id=f'{pre}_04h_{date}_{band}_{n:04d}', lst='04h', date=date, band=band,
                                    snr=30.0 + n, ra=ra, dec=dec, m=m)],
                'bands': {band: {'ra': str(ra), 'dec': str(dec)}}}
    for run, cat, new, mc in (
            (r1, 'cat_V', {'J0056+1000': src(21, 'J0056+1000', '41MHz', '2024-12-19', 'VD'),
                           'J0852+2800': src(22, 'J0852+2800', '41MHz', '2024-12-19', 'VD'),
                           'J0056+1001': src(26, 'J0056+1001', '41MHz', '2024-12-19', 'VD')},
             ['VD_04h_2024-12-19_41MHz_0021,04h,2024-12-19,41MHz,V,12,,14.0,10.0,,\n',
              'VD_04h_2024-12-19_41MHz_0022,04h,2024-12-19,41MHz,V,12,,133.0,28.0,,\n']),
            (r2, 'cat_I', {'J0028+1500': src(23, 'J0028+1500', 'Red', '2024-12-19T00', 'I1'),
                           'J0832+2500': src(24, 'J0832+2500', 'Red', '2024-12-19T00', 'I1'),
                           'J0832+2501': src(25, 'J0832+2501', 'Red', '2024-12-19T00', 'I1')},
             ['I1_04h_2024-12-19T00_Red_0023,04h,2024-12-19T00,Red,I,,,7.0,15.0\n',
              'I1_04h_2024-12-19T00_Red_0024,04h,2024-12-19T00,Red,I,,,128.0,25.0\n'])):
        p = os.path.join(run, cat, 'sources.json')
        S = json.load(open(p))
        S.update(new)
        json.dump(S, open(p, 'w'))
        with open(os.path.join(run, 'queue.txt'), 'a') as f:
            f.write(''.join(f'{s}\n' for s in new))
        with open(os.path.join(run, 'master_catalog.csv'), 'a') as f:
            f.write(''.join(mc))
    # the as-run catalog (the merge output, before the conformance removed rows; not fitted): the detection the conformance
    # removed, which its page shows as a filtered row, is judged at its as-run (ra, dec); a detection that is in
    # master_catalog.csv keeps that position (its as-run row here names another one, where the exact value is below 35)
    _w(os.path.join(r1, 'master_catalog_asrun.csv'), 'cand_id,lst,date,band,stokes,n_v_epoch,global_snr,ra,dec\n'
       'VD_04h_2024-12-19_41MHz_0021,04h,2024-12-19,41MHz,V,12,,133.0,28.0\n'
       'VD_04h_2024-12-19_41MHz_0026,04h,2024-12-19,41MHz,V,12,,14.0,10.0\n')
    # forced events at the same kind of positions: deep (the frame of 41MHz), 10-minute (window 1 of 6), 1-minute (the
    # middle of the block's minute, 06:05:30 UTC), 10-s (no instant in the event lists: the formula), and one 10-minute event
    # without a position (not judged)
    head = ('cand_id,identity_id,sample,target,band,tier,ts,snr,identity_label,ra,dec,sep_target_arcsec,pct_target,bg_name,'
            'pct_bg\n')
    fits = 'cand_id,fit_peak_jyb,size_beams,axis_ratio,fit_ra_deg,fit_dec_deg\n'
    for run, cases in (('Run_SNAPFORCED_Vdeep_gen5', (('2024-12-19_41MHz_deep', 'GJ_21', 'J0056+1000'),
                                                      ('2024-12-19_41MHz_deep', 'GJ_22', 'J0852+2800'))),
                       ('Run_SNAPFORCED_I10min_gen5', (('2024-12-19T00_Red_10min', 'GJ_23', 'J0028+1500'),
                                                       ('2024-12-19T00_Red_10min', 'GJ_24', 'J0832+2500'),
                                                       ('2024-12-19T00_Red_10min', 'GJ_28', None))),
                       ('Run_SNAPFORCED_V1min_gen6', (('2024-12-19_41MHz_1min_20241219_060500', 'GJ_26', 'J0028+1500'),
                                                      ('2024-12-19_41MHz_1min_20241219_060500', 'GJ_27', 'J0832+2500'))),
                       ('Run_SNAPFORCED_V10s_gen6', (('2024-12-19_41MHz_10s', 'GJ_25', 'J0832+2500'),))):
        fr = os.path.join(rev, run)
        os.makedirs(fr, exist_ok=True)
        ev, fi = os.path.join(fr, 'forced_assoc_events.csv'), os.path.join(fr, 'forced_fits.csv')
        new_ev = not os.path.exists(ev)
        with open(ev, 'a') as f_ev, open(fi, 'a') as f_fi:
            if new_ev:
                f_ev.write(head)
                f_fi.write(fits)
            for key, who, name in cases:
                cid = f'F_04h_{key}_10pc_{who}'
                band = key.split('_')[1]
                ra, dec = P[name] if name else ('', '')
                f_ev.write(f'{cid},{who},10pc,{who},{band},x,20241219_060500,9.5,target,{ra},{dec},30,17,,\n')
                f_fi.write(f'{cid},-7.5,1.1,1.3\n')
    return P


def test_email_elevation_filter_judges_the_floors_exact_value():
    """The 35-deg elevation filter of the transient list and of the forced events judges the value the Elevation column
    shows - the exact elevation at the tier floor's time and position (floor_elevations; the follow-up of PR #290) - not the
    formula at the middle of the LST hour (the page's own value, review_filters.py:441). Detections and events at positions
    where the two fall on opposite sides of 35 deg: deep (the frame of 2024-12-19 06:00-07:00 UTC; ~0.15 deg each side),
    10-minute (window 1 of 6, 06:00-06:10 UTC; ~2.6 deg each side) and 1-minute forced events (06:05:30 UTC, the middle of
    the block's minute). The one below 35 by the formula and above it exactly is listed with that value; the one above by
    the formula and below exactly is not. A deep detection only in master_catalog_asrun.csv (conformance-removed) is judged
    at its as-run position. Without an exact value (no row in either catalog; a 10-s event, whose instant the event lists do
    not carry) the page's value, the formula, still judges - counted in the limits and the note; a forced event without a
    position is not judged and fails. A window whose time cannot be used takes only its own rows' values. A served deep
    run's floor is read from the deep chain's conform stage record that belongs to its catalog
    (<run>/_records/catalog/<label>/stage_conform/stage.json, a stage copy with the catalog's content): a record of the
    exact elevation at the frame's mid-time gives no sentence, another record is said as recorded, a run without chain
    records predates them (the formula at mid-hour), and records that do not belong or disagree are no record. A 10-minute
    run's floor is read from the served run's own floor record (lib/catalog/floor_record.py: <run>/_records/floor.json),
    whose sha256 must be the served master_catalog.csv's - of a per-LST run, for the hour's LST; of the cumulative, its
    entry for the hour's LST: exact at the frame's (window's) mid-time gives no sentence, another method is said as
    recorded, 'unrecorded', another LST, no entry, another sha256 or an unreadable record is no record; the chain's stage
    records inside the served run are not read; a run without floor.json is floored on the formula only when its catalog
    was written before 2026-12-19."""
    from exopipe.phase3.core import astrometry as A
    from exopipe.phase3.lib.notify import block, sources
    from exopipe.phase3.lib.search import removal_rules as RR
    d = tempfile.mkdtemp(prefix='test_email_')
    try:
        reg, r1, rev = _stub_pages(d)
        pages = {('deep', 'V'): 'pD', ('10-minute', 'I'): 'pT'}
        with _Config(reg, rev, pages, DEEP_MIN_FRACTION=0.0) as CFG:
            lat = CFG.notify.SITE_LAT_DEG
            P = _add_elevation_cases(d, r1, rev, lat)
            w1 = ('2024-12-19T06:00:00.000', '2024-12-19T06:09:58.000')
            sources.WINDOW_TIMES = lambda *k: ((*w1, 'stub') if k == ('04h', '2024-12-19', 'Red', 'I', 0)
                                               else STUB_WINDOW_TIMES(*k))
            frame = ('2024-12-19T06:00:00.000', '2024-12-19T06:59:50.000')
            exact = {'deep': lambda ra, dec: RR.deep_elevation('04h', ra, dec, frame_time=frame)[0],
                     '10-minute': lambda ra, dec: float(A.elevation_exact_deg(ra, dec, A.frame_mid_utc(*w1).unix)[0])}
            want = {'J0056+1000': ('deep', True), 'J0852+2800': ('deep', False), 'J0056+1001': ('deep', True),
                    'J0028+1500': ('10-minute', True), 'J0832+2500': ('10-minute', False)}
            for name, (tier, up) in want.items():         # the stub's positions straddle 35 deg as described
                f_, e_ = sources.elevation_deg(4.5, *P[name], lat), exact[tier](*P[name])
                assert (e_ > 35.1) == up and (f_ > 35.1) != up and min(abs(f_ - 35), abs(e_ - 35)) > 0.1, (name, f_, e_)
            parts, _n, per_tier, limits = sources.transients('04h_2024-12-19', CFG, 20)
            listed = {r['link_text']: r for _st, chosen, _c in parts for r in chosen}
            for name, (tier, up) in want.items():
                assert (name in listed) == up, (name, up, sorted(listed))
                if up:
                    r = listed[name]
                    assert r['tier'] == tier and abs(r['elevation_deg'] - exact[tier](*P[name])) < 1e-9, (name, r)
                    html = block.table([('Elevation (deg)', lambda x: block.num(x.get('elevation_deg'), '.0f'))], [r])
                    assert f'>{r["elevation_deg"]:.0f}<' in html and r['elevation_deg'] > 35, (name, html)
            # without a floor elevation the page's value judges: listed (37.7 by the formula; 32.4 exactly), column empty
            r = listed.get('J0832+2501')
            assert r is not None and r['elevation_deg'] is None, (sorted(listed), r)
            nf = [x for x in limits if x.startswith('10-minute Stokes I: 1 of the 4 served detections of this hour have no '
                                                     'exact elevation at the floor\'s time')]
            assert len(nf) == 1 and '1 - no position' in nf[0], limits
            assert any(x.startswith('10-minute Stokes I: the Elevation column is empty for 1 listed') and 'J0832+2501' in x
                       for x in limits), limits
            ct = per_tier['10-minute Stokes I']
            assert (ct['served'], ct['elev'], ct['elev_page'], ct['pass']) == (4, 3, 1, 3), ct
            assert '(1 of the 4 detections have no exact elevation at the floor\'s time' in block.filter_sentence('x', dict(
                ct, bright=dict(ct['bright'], candidates_removed=0))), ct
            # the forced events: the deep, 10-minute and 1-minute ones judged on the exact value; the 10-s one on the
            # formula (said in the limits); the one without a position not judged
            t1 = A.snapshot_time_unix('1min', None, A.frame_mid_utc('2024-12-19T06:05:00', '2024-12-19T06:05:00').unix)
            for name, up in (('J0028+1500', True), ('J0832+2500', False)):
                f_, e_ = sources.elevation_deg(4.5, *P[name], lat), float(A.elevation_exact_deg(*P[name], t1)[0])
                assert (e_ > 35.1) == up and (f_ > 35.1) != up and min(abs(f_ - 35), abs(e_ - 35)) > 0.1, (name, f_, e_)
            one = sources.floor_elevations([('1-minute', None, P['J0028+1500'], '20241219_060500', '41MHz', 'V'),
                                            ('1-minute', None, P['J0028+1500'], '20241219_060510', '41MHz', 'V'),
                                            ('10-s', None, P['J0028+1500'], '20241219', '41MHz', 'V')], '04h')
            e1 = float(A.elevation_exact_deg(*P['J0028+1500'], t1)[0])     # the 1-minute floor's instant: ts + 30 s
            assert one[0][0] is not None and abs(one[0][0] - e1) < 1e-9 and one[1][0] is None and \
                'not a block\'s minute start' in one[1][1] and one[2][0] is None and 'instant_mid_unix' in one[2][1], one
            tg, note, lim = sources.targets('04h_2024-12-19', CFG)
            forced = {t['target'] for t in tg if t['found_by'] == 'forced photometry'}
            assert {'GJ 21', 'GJ 23', 'GJ 25', 'GJ 26'} <= forced and not {'GJ 22', 'GJ 24', 'GJ 27', 'GJ 28'} & forced, forced
            assert 'deep: the frame\'s mid-time; 10-minute: the window\'s mid-time; 1-minute: the middle of the block\'s ' \
                   'UTC minute; for 3 events without one - 10-second events' in note and \
                   '1 events have no position: not judged, they fail it' in note, note
            fl = [x for x in lim if x.startswith('forced photometry, 10-s Stokes V: 1 of the 1 events of this hour have no '
                                                 'exact elevation at the floor\'s time')]
            fd = [x for x in lim if 'have no exact elevation' in x and '10-s' not in x]   # the stub's 46 and 59 MHz events
            assert len(fl) == 1 and '1 - no 10-second instant' in fl[0] and len(fd) == 1 and fd[0].startswith(
                'forced photometry, deep Stokes V: 2 of the 9 events') and '2 - no floor elevation (ValueError: 04h: the ' \
                'frame-mid elevation needs' in fd[0], lim
            # a window whose time cannot be used (an unreadable header; a time the IERS table does not cover) takes only its
            # own rows' values: window 4 of 6 (J2000+2000) keeps its exact value
            for bad in (lambda: (_ for _ in ()).throw(OSError('unreadable header')),
                        lambda: ('2031-01-01T00:00:00.000', '2031-01-01T00:09:58.000', 'stub')):
                sources.WINDOW_TIMES = lambda *k, bad=bad: bad() if k == ('04h', '2024-12-19', 'Red', 'I', 0) \
                    else STUB_WINDOW_TIMES(*k)
                sources._CACHE.clear(); sources._RULES.clear(); sources._FRAME_TIMES.clear()
                parts, _n, per_tier, limits = sources.transients('04h_2024-12-19', CFG, 20)
                listed = {r['link_text']: r for _st, chosen, _c in parts for r in chosen}
                ct = per_tier['10-minute Stokes I']
                nf = [x for x in limits if x.startswith('10-minute Stokes I: 3 of the 4 served detections')]
                assert ct['elev_page'] == 3 and len(nf) == 1 and '2 - the window time of 04h 2024-12-19T00 Red I cannot be ' \
                    'used (' in nf[0] and '1 - no position' in nf[0], (ct, limits)
                r = listed['J2000+2000']
                assert r['elevation_deg'] is not None and abs(r['elevation_deg'] - float(A.elevation_exact_deg(
                    35.0, 35.0, A.frame_mid_utc(*STUB_WINDOW_TIMES('04h', '2024-12-19', 'Red', 'I', 3)[:2]).unix)[0])) \
                    < 1e-9, r
            # the served runs' floors (floored_as): deep from the run's own floor record (pages --tier deep --from-run),
            # else the deep chain's conform stage record that belongs to the served catalog, else - neither - by the time
            # its catalog was written; 10-minute from the served run's own floor record (below)
            def fl_of(page):
                sources._CACHE.clear(); sources._RULES.clear(); sources._FRAME_TIMES.clear()
                return [x for x in sources.transients('04h_2024-12-19', CFG, 20)[3] if x.startswith(page) and (
                    'was floored on' in x or 'has no record of the elevation' in x)]
            mc, rec = os.path.join(r1, 'master_catalog.csv'), os.path.join(r1, '_records', 'catalog')

            def chain(label, st, conform_copy=True, fitpos_copy=False):
                sd = os.path.join(rec, label, 'stage_conform')
                os.makedirs(sd, exist_ok=True)
                json.dump(st, open(os.path.join(sd, 'stage.json'), 'w'))
                txt = open(mc).read()
                _w(os.path.join(sd, 'master_catalog.csv'), txt if conform_copy else txt + 'changed\n')
                if fitpos_copy:
                    os.makedirs(os.path.join(rec, label, 'stage_fitpos'), exist_ok=True)
                    _w(os.path.join(rec, label, 'stage_fitpos', 'master_catalog.csv'), txt)
                return os.path.join(sd, 'stage.json')

            def twin_copy(label):       # the stage copy rewritten after it was read: its size and time kept, other bytes
                p_ = os.path.join(rec, label, 'stage_conform', 'master_catalog.csv')
                t_ = os.stat(p_)
                b_ = bytearray(open(p_, 'rb').read())
                b_[-2] = ord('X') if b_[-2] != ord('X') else ord('Y')
                open(p_, 'wb').write(bytes(b_))
                os.utime(p_, ns=(t_.st_atime_ns, t_.st_mtime_ns))
            EX, FM = {'elev_epoch': 'frame-mid', 'elev_function': 'exact-altaz'}, {'elev_epoch': 'frame-mid',
                                                                                  'elev_function': 'formula'}
            import calendar
            from exopipe.phase3.lib.catalog import floor_record as FRD
            fj1 = os.path.join(r1, '_records', 'floor.json')

            def deep_fj(ep, fn, reason=None, sha=None, kind='deep'):     # the record pages --tier deep --from-run writes
                os.makedirs(os.path.dirname(fj1), exist_ok=True)
                json.dump(dict(version=1, kind=kind, source='/src/Run_X', source_kind='deep-run', elev_epoch=ep,
                               elev_function=fn, reason=reason, derived_from=[],
                               master_catalog_sha256=sha or FRD.sha256_file(mc)), open(fj1, 'w'))
            fl = [x for x in limits if 'was floored on' in x or 'has no record of the elevation' in x]
            assert [x.split(':')[0] for x in fl] == ['deep Stokes V', '10-minute Stokes I'], fl
            # neither a floor record nor deep-chain records: judged by the time its master_catalog.csv was written, against
            # the day the exact deep floor entered the code (2026-12-19; Run_P3S5's catalog was written 2026-11-13)
            since = calendar.timegm((2026, 12, 19, 0, 0, 0))
            none = ('no deep floor record, ' + fj1 + ', and no deep-chain records, ' + rec + '; its master_catalog.csv was '
                    'written ')
            json.dump(EX, open(os.path.join(r1, 'stage.json'), 'w'))      # the old place: not a record of the chain
            for t_, want in ((1795588474, 'was floored on the formula at the middle of the LST hour (no record of its '
                              'floor\'s method: ' + none + '2026-11-25 06:34 UTC, before the exact deep floor entered the '
                              'code on 2026-12-19: production\'s code), not on the exact elevation'),
                             (since - 1, 'was floored on the formula at the middle of the LST hour (no record of its '
                              'floor\'s method: ' + none + '2026-12-18 23:59 UTC, before'),
                             (since, 'has no record of the elevation its floor applied (' + none + '2026-12-19 00:00 UTC, '
                              'not before the exact deep floor entered the code on 2026-12-19): the Elevation column '
                              'shows'),
                             (1797811200, 'has no record of the elevation its floor applied (' + none + '2026-12-21 00:00 '
                              'UTC, not before the exact deep floor entered the code on 2026-12-19)')):
                os.utime(mc, (t_, t_))
                fl = fl_of('deep Stokes V')
                assert len(fl) == 1 and want in fl[0], (t_, want, fl)
            os.unlink(os.path.join(r1, 'stage.json'))
            before, after = 1795588474, 1797811200
            sha16 = FRD.sha256_file(mc)[:16]
            for case, want in (
                    (lambda: chain('A', EX), None),                           # the exact elevation at the frame's mid-time
                    (lambda: chain('A', FM), 'was floored on the formula at the frame\'s mid-time (as its '
                     + os.path.join(rec, 'A', 'stage_conform', 'stage.json') + ' records), not on the exact'),
                    (lambda: chain('A', {'elev_epoch': 'mid-hour', 'elev_function': 'exact-altaz'}),
                     'was floored on the exact elevation (astropy AltAz) at the middle of the LST hour (as its '),
                    (lambda: chain('A', {'elev_epoch': 'mid-hour', 'elev_function': 'formula'}),
                     'was floored on the formula at the middle of the LST hour (as its '),
                    (lambda: chain('A', EX, conform_copy=False),              # a record of another catalog
                     'has no record of the elevation its floor applied (none of the 1 deep-chain conform stage records '
                     'under ' + rec + ' belongs to its master_catalog.csv: no stage copy has its content): the Elevation '
                     'column shows, and the elevation filter judges, the exact elevation at the floor\'s time (as ruled '
                     '2026-12-19), which may not be the value that run was floored on'),
                    (lambda: chain('A', EX, conform_copy=False, fitpos_copy=True), None),   # the fitted copy is the catalog
                    # the copy read once, then rewritten with its size and time kept: compared byte for byte again (filecmp
                    # would answer from its cache)
                    (lambda: (chain('A', EX), fl_of('deep Stokes V'), twin_copy('A')),
                     'has no record of the elevation its floor applied (none of the 1 deep-chain conform stage records '
                     'under ' + rec + ' belongs to its master_catalog.csv: no stage copy has its content)'),
                    (lambda: (chain('A', EX), chain('B', {'elev_epoch': 'mid-hour', 'elev_function': 'formula'})),
                     'conform stage records that belong to its master_catalog.csv disagree: '),
                    (lambda: (chain('A', EX), chain('B', EX)), None),          # two alike
                    (lambda: chain('A', {'mode': 'remove'}), 'names no elev_epoch / elev_function'),
                    (lambda: os.makedirs(rec), 'has no record of the elevation its floor applied (' + rec + ' holds no '
                     'deep-chain conform stage record)'),
                    # the run's own floor record (pages --tier deep --from-run) is read first
                    (lambda: deep_fj('frame-mid', 'exact-altaz'), None),
                    (lambda: deep_fj('mid-hour', 'formula'), 'was floored on the formula at the middle of the LST hour (as '
                     'its ' + fj1 + ' records), not on the exact'),
                    (lambda: (chain('A', FM), deep_fj('frame-mid', 'exact-altaz')), None),     # before the chain records
                    (lambda: (chain('A', EX), deep_fj('mid-hour', 'formula')), 'was floored on the formula at the middle '
                     'of the LST hour (as its ' + fj1 + ' records)'),
                    # its sha256 must be the served catalog's: else no record - not the write-time inference, even for a
                    # catalog written before 2026-12-19
                    (lambda: (deep_fj('frame-mid', 'exact-altaz', sha='0' * 64), os.utime(mc, (before, before))),
                     'has no record of the elevation its floor applied (' + fj1 + ' is not the record of its '
                     'master_catalog.csv: it names sha256 0000000000000000, the served file\'s is ' + sha16 + '; ' + r1
                     + ' holds no deep-chain records (' + rec + ')): the Elevation column shows'),
                    # ... and then the chain record that belongs to the catalog is read
                    (lambda: (chain('A', FM), deep_fj('frame-mid', 'exact-altaz', sha='0' * 64)),
                     'was floored on the formula at the frame\'s mid-time (as its '
                     + os.path.join(rec, 'A', 'stage_conform', 'stage.json') + ' records)'),
                    (lambda: (deep_fj('unrecorded', 'unrecorded', reason='the source run /src/Run_X holds neither a floor '
                                      'record nor deep-chain records'), os.utime(mc, (before, before))),
                     'has no record of the elevation its floor applied (' + fj1 + ': the source run /src/Run_X holds '
                     'neither a floor record nor deep-chain records; ' + r1 + ' holds no deep-chain records'),
                    (lambda: deep_fj('frame-mid', 'exact-altaz', kind='per-lst'), 'has no record of the elevation its '
                     'floor applied (' + fj1 + ' is the record of a per-lst run, not of a deep run'),
                    (lambda: deep_fj('frame-mid', 'exact-altaz', kind='cumulative'), fj1 + ' is the record of a '
                     'cumulative run, not of a deep run'),
                    (lambda: deep_fj('frame-mid', 'exact-altaz', kind='other'), fj1 + ' is of no known kind (\'other\')')):
                shutil.rmtree(os.path.join(r1, '_records'), ignore_errors=True)
                os.utime(mc, (after, after))
                case()
                fl = fl_of('deep Stokes V')
                assert (fl == []) if want is None else (len(fl) == 1 and want in fl[0]), (want, fl)
            shutil.rmtree(os.path.join(r1, '_records'))
            # 10-minute: the served run's own floor record (lib/catalog/floor_record.py: <run>/_records/floor.json, written
            # by the page placement and the cumulative build), whose sha256 must be the served master_catalog.csv's; of a
            # cumulative run, its entry for the hour's LST (04h). Only a run without floor.json is judged by its catalog's
            # write time against 2026-12-19 (Run_SLSTB's case: written 2026-11-25 - the formula at the window's nominal LST)
            from exopipe.phase3.lib.catalog import floor_record as FR
            from exopipe.phase3.lib.catalog import tier_sublst as TSL
            r2 = os.path.join(d, 'run_tenmin')
            mc2, fj = os.path.join(r2, 'master_catalog.csv'), os.path.join(r2, '_records', 'floor.json')
            os.utime(mc2, (1795588474, 1795588474))     # 2026-11-25 06:34:34 UTC
            ctx2 = types.SimpleNamespace(U=r2, unit='04h_B', recdir=os.path.join(r2, '_records', 'catalog', '04h_B'),
                                         run=types.SimpleNamespace(run_id='test-run'))
            for name in ('tier-rules', 'fitpos'):       # the chain's stage records in the served run: not its record
                TSL.Stage(ctx2, name, TSL.DryUnit()).keep_stage_copy()
            os.utime(mc2, (1795588474, 1795588474))
            fl = fl_of('10-minute Stokes I')
            assert len(fl) == 1 and 'was floored on the formula at the window\'s nominal LST (no record of its floor\'s ' \
                'method: no 10-minute floor record, ' + fj + '; its master_catalog.csv was written 2026-11-25 06:34 UTC, ' \
                'before the exact 10-minute floor entered the code on 2026-12-19: built by the formula code), not on the ' \
                'exact elevation' in fl[0], fl
            shutil.rmtree(os.path.join(r2, '_records'))
            os.utime(mc2, (1797811200, 1797811200))     # 2026-12-21 00:00 UTC
            fl = fl_of('10-minute Stokes I')
            assert len(fl) == 1 and 'has no record of the elevation its floor applied (no 10-minute floor record, ' + fj \
                + '; its master_catalog.csv was written 2026-12-21 00:00 UTC, not before the exact 10-minute floor' \
                in fl[0], fl
            os.utime(mc2, (1795588474, 1795588474))     # from here on the write time must not matter: the run has a record
            txt2, sha = open(mc2).read(), FR.sha256_file(mc2)
            EXR = {'elev_epoch': 'frame-mid', 'elev_function': 'exact-altaz', 'reason': None}
            UNR = {'elev_epoch': 'unrecorded', 'elev_function': 'unrecorded'}

            def per_lst(lst='04h', sha_=None, **kw):
                return dict(version=1, kind='per-lst', lst=lst, master_catalog_sha256=sha_ or sha, **dict(EXR, **kw))

            def cum(lsts, sha_=None):
                return dict(version=1, kind='cumulative', master_catalog_sha256=sha_ or sha, lsts=lsts)

            def ent(**kw):
                return dict(EXR, run='/runs/Run_SLST04B', version='v1', **kw)

            def put(rec):
                os.makedirs(os.path.dirname(fj), exist_ok=True)
                if isinstance(rec, str):
                    _w(fj, rec)
                else:
                    json.dump(rec, open(fj, 'w'))

            def twin():                 # the served catalog rewritten: its size and time kept, other bytes
                b_ = bytearray(txt2.encode())
                b_[-2] = ord('X') if b_[-2] != ord('X') else ord('Y')
                open(mc2, 'wb').write(bytes(b_))
                os.utime(mc2, (1795588474, 1795588474))
            NOREC = 'has no record of the elevation its floor applied ('
            for case, want in (
                    (lambda: put(per_lst()), None),                         # a placed run, exact at the window's mid-time
                    (lambda: put(per_lst(elev_function='formula')),
                     'was floored on the formula at the frame\'s mid-time (as its ' + fj + ' records), not on the exact '
                     'elevation'),
                    (lambda: put(per_lst(elev_epoch='mid-hour')),
                     'was floored on the exact elevation (astropy AltAz) at the middle of the LST hour (as its ' + fj),
                    (lambda: put(per_lst(lst='05h')), NOREC + fj + ' is the record of LST \'05h\', not of 04h)'),
                    (lambda: put(per_lst(sha_='0' * 64)),
                     NOREC + fj + ' is not the record of its master_catalog.csv: it names sha256 0000000000000000, the '
                     'served file\'s is ' + sha[:16] + ')'),
                    (lambda: (put(per_lst()), twin()), NOREC + fj + ' is not the record of its master_catalog.csv'),
                    (lambda: put(per_lst(reason='the inputs disagree', **UNR)), NOREC + fj + ': the inputs disagree)'),
                    (lambda: put(per_lst(elev_function=None)), NOREC + fj + ': it names no elev_epoch / elev_function)'),
                    (lambda: put(cum({'03h': ent(**UNR, reason='old'), '04h': ent()})), None),     # the cumulative
                    (lambda: put(cum({'04h': ent(elev_function='formula'), '05h': ent()})),
                     'was floored on the formula at the frame\'s mid-time (as its ' + fj + ' (its entry for LST 04h) '
                     'records)'),
                    (lambda: put(cum({'04h': ent(reason='the LST run holds no floor record', **UNR), '05h': ent()})),
                     NOREC + fj + ' (its entry for LST 04h): the LST run holds no floor record)'),
                    (lambda: put(cum({'05h': ent()})), NOREC + fj + ' has no entry for LST 04h)'),
                    (lambda: put(cum({'04h': ent()}, sha_='1' * 64)), NOREC + fj + ' is not the record of its '),
                    (lambda: put('{"kind": "cumul'), NOREC + fj + ' cannot be read (JSONDecodeError)'),
                    (lambda: put(dict(per_lst(), kind='other')), NOREC + fj + ' is of no known kind (\'other\')'),
                    # a deep run's record (pages --tier deep --from-run) is not a 10-minute run's
                    (lambda: put(dict(per_lst(), kind='deep')), NOREC + fj + ' is the record of a deep run, not of a '
                     'per-lst or cumulative run)')):
                shutil.rmtree(os.path.join(r2, '_records'), ignore_errors=True)
                _w(mc2, txt2)
                os.utime(mc2, (1795588474, 1795588474))
                case()
                fl = fl_of('10-minute Stokes I')
                assert (fl == []) if want is None else (len(fl) == 1 and want in fl[0]), (want, fl)
            _w(mc2, txt2)
            put(per_lst())
            f0 = CFG.catalog_conform.DEEP_ELEV_FUNCTION         # the 10-minute floor's own convention, not the deep config's
            CFG.catalog_conform.DEEP_ELEV_FUNCTION = 'formula'
            try:
                fl = fl_of('10-minute Stokes I')
            finally:
                CFG.catalog_conform.DEEP_ELEV_FUNCTION = f0
            assert fl == [], fl
            shutil.rmtree(os.path.join(r2, '_records'))
    finally:
        sources.WINDOW_TIMES = None
        shutil.rmtree(d, ignore_errors=True)


def test_qa_percentile_table_and_ionosphere_percentiles():
    from exopipe.phase3.lib.notify import qa
    d = tempfile.mkdtemp(prefix='test_email_')
    try:
        assert qa.midrank(2, [1, 2, 2, 3]) == 50.0 and qa.midrank(1, [1, 2, 3]) == 100 / 6 and qa.midrank(None, [1]) is None
        assert qa.midrank(1, []) is None
        reg, _r1, rev = _stub_pages(d)
        root = os.path.join(d, 'phase2')
        rd = _run_dir(root)                                             # 04h 2024-12-19: disturbance RMS 1.25'
        for date, rms, var in (('2024-12-20', 0.30, 0.2), ('2024-12-21', 0.50, 0.4)):
            dd = os.path.join(root, '04h', date, 'Science_20260527_000000', 'Dewarp_Diagnostics')
            os.makedirs(dd)
            json.dump({'disturbance_rms_arcmin': rms}, open(os.path.join(dd, 'x_warp_stats_73MHz.json'), 'w'))
            json.dump({'mean_variability': var}, open(os.path.join(dd, 'x_ionosphere_variability_73MHz.json'), 'w'))
        os.makedirs(os.path.join(root, '05h', '2024-12-19', 'Science_20260527_000000'))      # no diagnostics yet
        pages = {('deep', 'V'): 'pD', ('10-minute', 'I'): 'pT', ('10-minute', 'V'): 'pGone'}
        with _Config(reg, rev, pages, phase2_root=root) as CFG:
            html, limits = qa.phase3_percentiles('04h_2024-12-19', CFG)
            assert html.startswith('<h4>Phase 3 QA percentiles</h4>') and len(limits) == 1 and 'pGone' in limits[0], limits
            # deep V, 41 MHz: counts after the master-structure gate 12 (this hour), 20, 4 -> mid-rank 50; 46 MHz: a
            # searched image without a candidate is in the table (count 0), one without a recorded count is not
            for text in ('<td>41MHz</td><td>12 (50)</td><td>&ndash;</td><td>0.123 (62)</td>',
                         '<td>46MHz</td><td>0 (50)</td><td>&ndash;</td><td>&ndash;</td>',
                         # 10-minute I, Red: searched windows of 2, 1 and 0 candidates this hour, 1 in another hour:
                         # the largest, 2 -> (3 + 0.5) / 4 = 88
                         '<td>Red</td><td>&ndash;</td><td>2 (88); 3 windows</td><td>&ndash;</td>',
                         'deep, Stokes V: 4 images; 10-minute, Stokes I: 4 images'):
                assert text in html, (text, html)
            assert html.index('<td>41MHz</td>') < html.index('<td>46MHz</td>') < html.index('<td>Red</td>')
            # the table as a product: written beside the per-image table, its content test passes, a reader takes the
            # file while it is current and computes again when the per-image table has moved
            from exopipe.phase3.core import validate
            from exopipe.phase3.lib.qa import percentiles
            r1 = os.path.join(d, 'run_deep')
            path, n = percentiles.write(r1, 'deep')
            assert n == 5 and os.path.basename(path) == 'qa_percentiles.csv', (path, n)
            first = open(path).read().split('\n')[1]
            assert first == f'04h,2024-12-19,41MHz,V,deep,12,after_mstruct,50.0,90,50.0,3,{percentiles.version(r1)}', first
            assert 'I,deep,7,after_morph,50.0,900,50.0,1,' in open(path).read()
            res = [f(path) for _n, f in validate.tests_for('qa_percentiles')]
            assert res and all(r[0] for r in res), res
            assert percentiles.read(r1, 'deep')[1] == 'table' and percentiles.read(r1, 'deep')[0] == percentiles.table(r1, 'deep')
            with open(os.path.join(r1, 'v_deep_images.csv'), 'a') as f:
                f.write('06h,41MHz,V,2024-12-19,90,80,30,30,30,99,25.0\n')
            assert percentiles.read(r1, 'deep')[1] == 'computed' and len(percentiles.read(r1, 'deep')[0]) == 6
            res = [f(path) for _n, f in validate.tests_for('qa_percentiles')]
            assert not res[0][0] and 'stale table' in res[0][2], res
            out = os.path.join(d, 'out')
            words, lim = qa.ionosphere_rank(rd, '04h_2024-12-19', CFG, out)
            assert words == {'disturbance': "RMS 1.25', percentile 83 of the 3 processed hours with this measurement (0 = the "
                                            "calmest hour on record, 100 = the most disturbed)"}, words
            assert len(lim) == 1 and 'variability' in lim[0], lim           # this hour's run has no variability file
            pop = json.load(open(os.path.join(out, 'notify', CFG.notify.IONOSPHERE_POPULATION)))
            assert sorted(pop) == ['04h_2024-12-19', '04h_2024-12-20', '04h_2024-12-21'], pop
            # an hour whose diagnostics are gone leaves the population; a rewritten file is read again
            shutil.rmtree(os.path.join(root, '04h', '2024-12-20'))
            json.dump({'disturbance_rms_arcmin': 0.2, 'median_shift_arcmin': 2.0, 'n_anchors': 800},
                      open(os.path.join(rd, 'Dewarp_Diagnostics', '2024-12-19_04h_warp_stats_73MHz.json'), 'w'))
            words, _lim = qa.ionosphere_rank(rd, '04h_2024-12-19', CFG, out)
            assert words['disturbance'].startswith("RMS 0.20', percentile 25 of the 2 processed hours"), words
            # an hour that gains its diagnostics, and an hour whose file is rewritten, are read again
            dd = os.path.join(root, '05h', '2024-12-19', 'Science_20260527_000000', 'Dewarp_Diagnostics')
            os.makedirs(dd)
            json.dump({'disturbance_rms_arcmin': 0.1}, open(os.path.join(dd, 'x_warp_stats_73MHz.json'), 'w'))
            json.dump({'disturbance_rms_arcmin': 0.15}, open(os.path.join(
                root, '04h', '2024-12-21', 'Science_20260527_000000', 'Dewarp_Diagnostics', 'x_warp_stats_73MHz.json'), 'w'))
            words, _lim = qa.ionosphere_rank(rd, '04h_2024-12-19', CFG, out)
            assert words['disturbance'].startswith("RMS 0.20', percentile 83 of the 3 processed hours"), words
            pop = json.load(open(os.path.join(out, 'notify', CFG.notify.IONOSPHERE_POPULATION)))
            assert sorted(pop) == ['04h_2024-12-19', '04h_2024-12-21', '05h_2024-12-19'] and \
                pop['04h_2024-12-21']['var'] == 0.4 and pop['04h_2024-12-21']['rms'] == 0.15, pop
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_qa_percentile_blank_count_after_an_empty_morphology_gate_is_zero():
    # the Stokes V search records no master-structure count for an image with nothing left after the morphology gate
    # (Run_SLSTB: 319 of 31,078 V images): its count is 0 and it is in the population; any other blank count is left out
    from exopipe.phase3.lib.qa import percentiles
    d = tempfile.mkdtemp(prefix='test_email_')
    try:
        _w(os.path.join(d, 'v_deep_images.csv'),
           'lst,scope,stokes,date,n_after_morph,n_after_mstruct,n_raw_floor\n'
           '15h,41MHz,V,2025-05-01T00,0,,0\n'           # nothing after the morphology gate: count 0
           '15h,41MHz,V,2025-05-01T01,6,2,9\n'
           '15h,41MHz,V,2025-05-01T02,6,,9\n'           # a count that is not recorded: left out
           '15h,41MHz,V,2025-05-01T03,,,9\n'            # no count at all: left out
           '15h,41MHz,I,2025-05-01T00,,,40\n')          # Stokes I counts after the morphology gate: blank = left out
        rows = percentiles.table(d, percentiles.TENMIN)
        got = [(r['date'], r['stokes'], r['count'], r['count_kind'], r['percentile'], r['population']) for r in rows]
        assert got == [('2025-05-01T00', 'V', 0, 'after_mstruct', 25.0, 2),
                       ('2025-05-01T01', 'V', 2, 'after_mstruct', 75.0, 2)], got
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_qa_percentile_review59_optional_raw_count_refusal_and_no_stray_tmp():
    # review of PR 59: n_raw_floor is reference only (an older per-image table without it gives count_raw ''); the chain's
    # call raises core.record.Refusal itself; a write that fails leaves no tmp file beside the run's products
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.qa import percentiles
    d = tempfile.mkdtemp(prefix='test_email_')
    try:
        _w(os.path.join(d, 'v_deep_images.csv'),
           'lst,scope,stokes,date,n_after_morph,n_after_mstruct\n'
           '15h,41MHz,V,2025-05-01T00,3,1\n15h,41MHz,V,2025-05-01T01,6,2\n')
        path = percentiles.write_for_chain(d, percentiles.TENMIN)
        rows = percentiles.read(d, percentiles.TENMIN)
        assert rows[1] == 'table' and [(r['count'], r['count_raw'], r['percentile_raw']) for r in rows[0]] == [(1, '', ''), (2, '', '')], rows
        _w(os.path.join(d, 'v_deep_images.csv'), 'lst,scope,stokes,date,n_after_morph,n_after_mstruct\n15h,41MHz,V,x,7,\n')
        try:
            percentiles.write_for_chain(d, percentiles.TENMIN)
            why = ''
        except Refusal as e:
            why = str(e)
        assert 'no searched image with a recorded count' in why and not os.path.exists(path), why
        _w(os.path.join(d, 'v_deep_images.csv'), 'lst,scope,stokes,n_after_morph\n')
        try:
            percentiles.write_for_chain(d, percentiles.TENMIN)
            why = ''
        except Refusal as e:
            why = str(e)
        assert 'lacks' in why and 'n_raw_floor' not in why, why
        _w(os.path.join(d, 'v_deep_images.csv'), 'lst,scope,stokes,date,n_after_morph,n_after_mstruct\n15h,41MHz,V,x,3,1\n')
        os.makedirs(os.path.join(d, 'blocked'))
        try:
            percentiles.write(d, percentiles.TENMIN, path=os.path.join(d, 'blocked'))   # os.replace onto a directory fails
            failed = False
        except OSError:
            failed = True
        assert failed and not [f for f in os.listdir(d) if '.tmp' in f], os.listdir(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_page_rule_on_the_served_deep_page_readonly():
    """The rule of the real served deep Stokes V page, built from its own code (read only): the staircase holds the
    allowed mean sky loss, and the process is left as it was. Skipped where the registry or the page is absent."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.notify import page_rule, sources
    try:
        p = sources._registry(CFG).get(CFG.notify.PAGES[('deep', 'V')])
    except (OSError, ValueError, KeyError):
        p = None
    if not p or not p.get('code') or not os.path.exists(p['code']) or not os.path.isdir(p['run'] or ''):
        print('      (skipped: the served deep Stokes V page is not on this node)')
        return
    env0, path0, mods0 = dict(os.environ), list(sys.path), set(sys.modules)
    rule = page_rule.PageRule(p['entry'], CFG.notify.BRIGHT_SKY_LOSS)
    assert dict(os.environ) == env0 and sys.path == path0
    here = os.path.dirname(os.path.abspath(p['code']))
    assert not [m for m in set(sys.modules) - mods0
                if os.path.dirname(str(getattr(sys.modules[m], '__file__', None) or '')) == here]
    b = rule.bright
    assert 0.8 * b['allowed'] < b['mean_sky_loss'] <= b['allowed'] + 1e-6 and b['bands'] >= 15, b
    assert 0 < b['candidates_removed'] < b['listed'] and 0 < b['detections_removed'] == len(rule.removed), b
    assert rule.stokes == 'V' and all(len(rule.ref[k]) == 101 for k in ('snr', 'elev', 'nve', 'size', 'axis')), rule.ref.keys()
    sid = next(iter(rule.app.queue_ids))
    d0 = rule.app.sources[sid].detections[0]
    hour = rule.hour(d0['lst'], str(d0['date'])[:10])
    assert hour and all({'snr', 'elev', 'nve', 'size', 'axis', 'glat'} <= set(m) for _s, _p, _d, m, _r in hour)
    assert isinstance(rule.passes_defaults(hour[0][3]), bool) and isinstance(rule.pulsar(sid), bool)


def _wideband_record(p1_run):
    """The wideband step's deferred report, written by post_process_science itself (--defer_email: send_email_report writes
    QA/<DEFERRED_EMAIL_FILE>), with one refused subband, one detection line and one attachment; no SMTP connection."""
    from exopipe.phase1 import post_process_science as PPS
    saved = {k: getattr(PPS, k) for k in ('DEFER_EMAIL', 'SECRETS_FILE', 'REFUSED_SUBBANDS', 'MISSING_SUBBANDS',
                                          'WIDEBAND_NOT_FORMED', 'WIDEBAND_CARVEOUT')}
    smtp = PPS.smtplib.SMTP

    def no_smtp(*a, **k):
        raise AssertionError('the wideband step opened an SMTP connection')
    att = os.path.join(p1_run, 'Wideband', 'wideband_photometry.png')
    os.makedirs(os.path.dirname(att))
    open(att, 'wb').write(b'PNG wideband')
    try:
        PPS.DEFER_EMAIL, PPS.SECRETS_FILE, PPS.smtplib.SMTP = True, os.path.join(p1_run, 'no_secrets.json'), no_smtp
        PPS.REFUSED_SUBBANDS, PPS.MISSING_SUBBANDS = {'23MHz': 'antenna lookup failed (test)'}, {}
        PPS.WIDEBAND_NOT_FORMED, PPS.WIDEBAND_CARVEOUT = [], []
        del PPS.ATTACHMENT_FILES[:]
        del PPS.EMAIL_REPORT_LINES[:]
        PPS.ATTACHMENT_FILES.append(att)
        PPS.EMAIL_REPORT_LINES.append('TARGET tau Boo: 0.42 Jy at 6.1 sigma (wideband test line)')
        PPS.send_email_report(p1_run)
    finally:
        for k, v in saved.items():
            setattr(PPS, k, v)
        PPS.smtplib.SMTP = smtp
        del PPS.ATTACHMENT_FILES[:]
        del PPS.EMAIL_REPORT_LINES[:]
    return os.path.join(p1_run, 'QA', PPS.DEFERRED_EMAIL_FILE), PPS.DEFERRED_EMAIL_FILE


def test_one_email_carries_the_deferred_wideband_report():
    """exopipe3 notify end to end on a fixture (the highlights readers stubbed): the hour's one email carries the wideband
    step's deferred report (post_process_science --defer_email) as its own section after the highlights, its attachment
    after Phase 2's, and exactly one message is sent; without the record the email is still sent once and the block names
    the missing report."""
    from email import message_from_bytes
    from exopipe.common import phase2_config
    from exopipe.phase2 import phase2_science_agg as agg
    from exopipe.phase3 import cli
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.notify import qa, sources, wideband
    d = tempfile.mkdtemp(prefix='test_email_wb_', dir=os.environ.get('TMPDIR'))
    sent, slack = [], []

    class FakeSMTP:
        def __init__(self, *a, **k):
            pass

        def send_message(self, msg):
            sent.append(msg.as_bytes())

        def quit(self):
            pass
    stubs = [(sources, 'targets', lambda item, C: ([], 'no target detections (stub)', [])),
             (sources, 'transients', lambda item, C, n: ([], 0, {}, [])),
             (qa, 'phase3_percentiles', lambda item, C: ('', [])),
             (qa, 'ionosphere_rank', lambda rd, item, C, out: ({}, [])),
             (agg.smtplib, 'SMTP', FakeSMTP),
             (agg, 'post_to_slack', lambda *a, **k: slack.append(a)),
             (phase2_config, 'SECRETS_FILE', os.path.join(d, 'no_secrets.json'))]
    old = [(m, k, getattr(m, k)) for m, k, _ in stubs]
    cfg_old = (CFG.paths.PHASE1_ROOT, CFG.notify.SEND, CFG.notify.HOLD_UNTIL_ALL_STEPS_ALLOWED)
    try:
        for m, k, v in stubs:
            setattr(m, k, v)
        rd = _run_dir(os.path.join(d, 'phase2'))
        with open(os.path.join(rd, 'phase2_04h_2024-12-19_Science_20260527_182537.log'), 'a') as f:
            for sb in ('41MHz', '73MHz'):                  # phase2_controller.discover_subbands' line for each subband
                f.write(f'2026-05-27 18:25:40 - INFO -    {sb}  Run_20260527_120000 (12 FITS files)\n')
        p1_run = os.path.join(d, 'phase1', '04h', '2024-12-19', 'Run_20260527_120000')
        rec, name = _wideband_record(p1_run)
        assert name == wideband.DEFERRED_EMAIL_FILE and os.path.isfile(rec), (name, rec)
        # the hold (test_notify_holds_the_email_until_every_chain_step_is_allowed) off: this test is about what is sent
        CFG.paths.PHASE1_ROOT, CFG.notify.SEND = os.path.join(d, 'phase1'), True
        CFG.notify.HOLD_UNTIL_ALL_STEPS_ALLOWED = False
        argv = ['notify', '--epochs', '04h_2024-12-19', '--phase2-run', rd, '--cores', 'none']
        rc = cli.main(argv + ['--out', os.path.join(d, 'out1')])
        assert rc == 0, rc
        assert len(sent) == 1 and len(slack) == 1, (len(sent), len(slack))           # exactly one email
        msg = message_from_bytes(sent[0])
        body = next(p.get_payload(decode=True).decode() for p in msg.walk() if p.get_content_type() == 'text/html')
        names = [p.get_filename() for p in msg.walk() if p.get_filename()]
        from email.header import decode_header, make_header
        subject = str(make_header(decode_header(msg['Subject'])))
        assert subject.startswith('OVRO-LWA Phases 2-3: 04h 2024-12-19'), subject
        wb = '<h3>Wideband step (Phase 1): its report, deferred to this email</h3>'
        assert body.count(wb) == 1 and body.index('Phase 3 highlights') < body.index(wb), body[:400]
        tail = body[body.index(wb):]
        assert 'OVRO-LWA Results: Run_20260527_120000' in tail and rec in tail and f'Run Directory: {p1_run}' in tail
        assert 'Subbands refused by Phase 1 (1;' in tail and '23MHz: antenna lookup failed (test)' in tail
        assert 'TARGET tau Boo: 0.42 Jy at 6.1 sigma (wideband test line)' in tail
        assert 'Pipeline Run Completed' not in body and 'Transient Detections' not in body
        assert names[-1] == 'wideband_photometry.png' and names.index('wideband_photometry.png') > \
            names.index('2024-12-19_04h_thermal_noise_vs_freq.png'), names
        # no deferred record (the wideband step sent its own email): still one email, the missing report stated
        os.remove(rec)
        del sent[:]
        rc = cli.main(argv + ['--out', os.path.join(d, 'out2')])
        assert rc == 0 and len(sent) == 1, (rc, len(sent))
        body = next(p.get_payload(decode=True).decode() for p in message_from_bytes(sent[0]).walk()
                    if p.get_content_type() == 'text/html')
        assert wb not in body and 'wideband step report: no deferred report (wideband_email_deferred.json) in Phase 1 ' \
            'run(s) Run_20260527_120000' in body, body[:1500]
    finally:
        for m, k, v in old:
            setattr(m, k, v)
        CFG.paths.PHASE1_ROOT, CFG.notify.SEND, CFG.notify.HOLD_UNTIL_ALL_STEPS_ALLOWED = cfg_old
        shutil.rmtree(d, ignore_errors=True)


def test_notify_holds_the_email_until_every_chain_step_is_allowed():
    """Gregg 2026-12-17: "there's no point sending the emails until all of these steps are ready". notify writes the
    email under <out>/notify/ and sends nothing while a writer step of the per-hour chain may not write production
    (cli.epoch_steps_not_allowed) or the hour's chain record names a step not allowed; it sends once neither holds.
    Amended the same day ("Should the emails start once the 10-minute and 1-hour steps are on (about 12-24)? I
    recommend yes. - fine"): only the steps of notify.HOLD_TIERS (deep, sublst) hold it; the 10-second steps and the
    archive push do not, and the sent email names them as not yet available."""
    from exopipe.common import phase2_config
    from exopipe.phase2 import phase2_science_agg as agg
    from exopipe.phase3 import cli
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.notify import qa, sources
    item = '04h_2024-12-19'
    d = tempfile.mkdtemp(prefix='test_email_hold_', dir=os.environ.get('TMPDIR'))
    sent = []

    class FakeSMTP:
        def __init__(self, *a, **k):
            pass

        def send_message(self, msg):
            sent.append(msg.as_bytes())

        def quit(self):
            pass
    stubs = [(sources, 'targets', lambda item, C: ([], 'no target detections (stub)', [])),
             (sources, 'transients', lambda item, C, n: ([], 0, {}, [])),
             (qa, 'phase3_percentiles', lambda item, C: ('', [])),
             (qa, 'ionosphere_rank', lambda rd, item, C, out: ({}, [])),
             (agg.smtplib, 'SMTP', FakeSMTP),
             (agg, 'post_to_slack', lambda *a, **k: None),
             (phase2_config, 'SECRETS_FILE', os.path.join(d, 'no_secrets.json'))]
    old = [(m, k, getattr(m, k)) for m, k, _ in stubs]
    cfg_old = (CFG.paths.PHASE1_ROOT, CFG.notify.SEND, CFG.notify.HOLD_UNTIL_ALL_STEPS_ALLOWED,
               CFG.paths.PRODUCTION_WRITES)
    try:
        for m, k, v in stubs:
            setattr(m, k, v)
        # the keys of this commit: the 10-minute catalog and the pages of a night have entered, their serve not yet
        held = cli.epoch_steps_not_allowed(item)
        assert ('serve --tier sublst', 'serve:sublst:epoch', 'sublst') in held and all(k for _n, k, _t in held), held
        assert not any(n in ('catalog --tier sublst', 'pages --tier sublst') for n, _k, _t in held), held
        # the archive push names what it pushes with --tier: no tier of the chain, so it never holds the email
        assert ('archive push', 'archive:epoch', None) in held, held
        assert {t for _n, _k, t in held} == {'deep', 'sublst', 'snapshot', None}, held
        rd = _run_dir(os.path.join(d, 'phase2'))
        CFG.paths.PHASE1_ROOT, CFG.notify.SEND = os.path.join(d, 'phase1'), True
        recs = {}
        # chain-record entries as the runner writes them (argv from python3 -m exopipe.phase3 on; commands as in the
        # 00h 2026-12-12 record); the tier is read from the command, never from the key: a refused deep step may
        # record the bare step name ('catalog')
        py = ['/x/bin/python3', '-m', 'exopipe.phase3']
        cmds = {'na': (['search', '--tier', 'deep'], None),
                'na_snap': (['frames', '--tier', 'snapshot', '--epochs', item], 'frames'),
                'na_arch': (['archive', 'push', '--epochs', item], 'archive:epoch'),
                'na_sub': (['pages', '--tier', 'sublst', '--epochs', item], 'pages:sublst:epoch'),
                'na_deep_pages': (['pages', '--run', 'P3S5', '--deep-parent-dir', 'pass', '--epochs', item],
                                  'pages:deep:epoch'),
                'na_deep_bare': (['catalog', '--tier', 'deep', '--incremental', '--resume', '--run', 'P3S5',
                                  '--inc-parents', 'pass', '--epochs', item], 'catalog'),
                'na_garbled': (['pages', '--no-such-option'], 'pages')}
        for name, (cmd, key) in [('done', (['search', '--tier', 'deep'], None))] + sorted(cmds.items()):
            statuses = ['done', 'done' if name == 'done' else 'not-allowed']
            recs[name] = os.path.join(d, f'{name}.json')
            with open(recs[name], 'w') as f:
                json.dump({'status': statuses[-1], 'chain_status': statuses[-1], 'log': os.path.join(d, 'x.log'),
                           'steps': [dict({'step': i, 'argv': py + cmd, 'status': s},
                                          **({'not_allowed': {'key': key}} if key and s == 'not-allowed' else {}))
                                     for i, s in enumerate(statuses)]}, f)
        argv = ['notify', '--epochs', item, '--phase2-run', rd, '--cores', 'none']

        def run(rec, out):
            rc = cli.main(argv + ['--chain-record', recs[rec], '--out', os.path.join(d, out)])
            assert rc == 0, rc
            return os.path.isfile(os.path.join(d, out, 'notify', f'{item}.eml'))
        # a step not yet allowed in this code: held (written, nothing sent), even for a done chain record
        assert run('done', 'out1') and sent == [], len(sent)
        # every step allowed (production writes on): sent
        CFG.paths.PRODUCTION_WRITES = True
        assert cli.epoch_steps_not_allowed(item) == []
        assert not run('done', 'out2') and len(sent) == 1, len(sent)
        # ... but the hour's record naming a step not allowed holds it (a retry that did not reach that step)
        assert run('na', 'out3') and len(sent) == 1, len(sent)
        # a record entry of a 10-second step or the archive push: sent; of a 10-minute or deep step (whatever its
        # key, its tier a default or not) or of a command that does not parse: held
        assert not run('na_snap', 'out5') and len(sent) == 2, len(sent)
        assert not run('na_arch', 'out6') and len(sent) == 3, len(sent)
        for n, rec in enumerate(('na_sub', 'na_deep_pages', 'na_deep_bare', 'na_garbled')):
            assert run(rec, f'out7_{n}') and len(sent) == 3, (rec, len(sent))
        # only steps outside notify.HOLD_TIERS not allowed (as once the deep and 10-minute keys have entered): sent,
        # and the email names those steps as not yet available
        CFG.paths.PRODUCTION_WRITES = False
        rest = [h for h in held if h[2] not in CFG.notify.HOLD_TIERS]
        assert [h[0] for h in rest if h[2] is None] == ['archive push'] and len(rest) > 1, rest
        deep = [h for h in held if h[2] == 'deep']
        assert {'pages', 'serve'} <= {h[0] for h in deep}, deep      # their tier is their parser's default
        real = cli.epoch_steps_not_allowed
        try:
            # only deep steps off, or only 10-minute steps off: held
            for n, part in enumerate((deep, [h for h in held if h[2] == 'sublst'])):
                assert part
                cli.epoch_steps_not_allowed = lambda it, part=part: part
                assert run('done', f'out9_{n}') and len(sent) == 3, (n, len(sent))
            cli.epoch_steps_not_allowed = lambda it: rest
            assert not run('done', 'out8') and len(sent) == 4, len(sent)
            # only the archive push off: sent, and the 10-second lines are not named as missing
            cli.epoch_steps_not_allowed = lambda it: [h for h in rest if h[2] is None]
            assert not run('done', 'out10') and len(sent) == 5, len(sent)
        finally:
            cli.epoch_steps_not_allowed = real
        def body(m):
            return b''.join(p.get_payload(decode=True) or b'' for p in email.message_from_bytes(m).walk()
                            if not p.is_multipart()).decode('utf-8', 'replace')
        assert 'Not yet available for this hour: the 10-second' in body(sent[3]), body(sent[3])[:400]
        assert 'frames --tier snapshot' in body(sent[3]) and 'archive push' in body(sent[3])
        assert 'Not yet available for this hour: the products' in body(sent[4]) and '10-second' not in body(sent[4])
        assert 'Not yet available' not in body(sent[0])
        # a not-held entry of the hour's record (the 10-second frames step) is named in the sent email
        assert 'Not yet available for this hour: the 10-second' in body(sent[1])
        assert 'frames --tier snapshot' in body(sent[1])
        # the hold off: sent whatever the keys and the record
        CFG.notify.HOLD_UNTIL_ALL_STEPS_ALLOWED = False
        assert not run('na', 'out4') and len(sent) == 6, len(sent)
    finally:
        for m, k, v in old:
            setattr(m, k, v)
        (CFG.paths.PHASE1_ROOT, CFG.notify.SEND, CFG.notify.HOLD_UNTIL_ALL_STEPS_ALLOWED,
         CFG.paths.PRODUCTION_WRITES) = cfg_old
        shutil.rmtree(d, ignore_errors=True)


def test_report_of_an_hour_whose_phase_3_waits():
    """--before-phase3 (core/new_coadds.py; Gregg 2026-12-30: new hours stop after Phase 2 until their LST has new co-adds): Phase 2's own
    report with its transient detections, a sentence that Phase 3 has not run, the peel section and the wideband step's report. It is
    written and not sent until notify.SEND_BEFORE_PHASE3 is True, whatever notify.SEND says; the hour's later email is another file."""
    from exopipe.phase2 import phase2_science_agg as agg
    from exopipe.phase3 import cli
    from exopipe.phase3.config import CFG
    from exopipe.phase3.config.steps.notify import notify as committed
    from exopipe.phase3.lib.notify import peelqa, qa, wideband
    assert committed.SEND_BEFORE_PHASE3 is False
    item, d, calls = '04h_2024-12-19', tempfile.mkdtemp(prefix='test_email_before_', dir=os.environ.get('TMPDIR')), []
    real = agg.send_email_report

    def mailer(rd, **k):
        calls.append(k)
        return real(rd, **k) if k['write_to'] else calls[0] is not None and 'fail' not in k['qa_extra_html']
    limit = ['no ionosphere population (stub)']
    stubs = [(agg, 'send_email_report', mailer), (qa, 'ionosphere_rank', lambda rd, it, C, out: ({}, limit)),
             (peelqa, 'report', lambda it, C, rec, out: f'<h4>PEEL {it} {rec}</h4>'),
             (wideband, 'report', lambda rd, l, dt, C: ('<hr><h3>WIDEBAND</h3>', [], ['one band missing (stub)'], None))]
    old, cfg_old = [(m, k, getattr(m, k)) for m, k, _ in stubs], (CFG.notify.SEND, CFG.notify.SEND_BEFORE_PHASE3)
    try:
        for m, k, v in stubs:
            setattr(m, k, v)
        rd, out = _run_dir(os.path.join(d, 'phase2')), os.path.join(d, 'out')
        argv = ['notify', '--epochs', item, '--phase2-run', rd, '--cores', 'none', '--before-phase3', '--out', out]
        files = lambda: sorted(os.listdir(os.path.join(out, 'notify')))                              # noqa: E731
        CFG.notify.SEND, CFG.notify.SEND_BEFORE_PHASE3 = True, False
        assert cli.main(argv + ['--dry-run']) == 0 and not calls and not os.path.exists(os.path.join(out, 'notify'))
        assert cli.main(argv) == 0 and files() == [f'{item}_before_phase3{x}' for x in ('.eml', '.html', '_section.html')], files()
        subject, body, names = _parts(os.path.join(out, 'notify', f'{item}_before_phase3.eml'))
        assert subject.startswith('OVRO-LWA Phase 2: 04h 2024-12-19'), subject
        order = [body.index(x) for x in ('Thermal Noise', 'Phase 3 of this hour has not run', limit[0], 'one band missing (stub)',
                                         f'PEEL {item} None', '<h4>Transient Detections</h4>', 'WIDEBAND')]
        assert order == sorted(order) and 'waits for the new co-adds of LST 04h' in body and 'highlights' not in body, body
        assert 'subband_detections.csv' in names and len(calls) == 1, names
        # sent only when both settings are True
        CFG.notify.SEND, CFG.notify.SEND_BEFORE_PHASE3 = False, True
        assert cli.main(argv) == 0 and calls[-1]['write_to'], calls[-1]
        CFG.notify.SEND = True
        assert cli.main(argv) == 0 and calls[-1]['write_to'] is None and len(calls) == 3
        limit[0] = 'fail'
        try:                                                                                         # the mailer said no: an error, never silent
            assert cli.main(argv) == 1
        except RuntimeError as e:
            assert str(e).startswith('N3: the mailer did not send the Phase 2 report'), e
        assert len(calls) == 4, calls
        assert cli.main(argv + ['--chain-record', os.path.join(d, 'x.json')]) == 2 and len(calls) == 4
        assert cli.main([a for a in argv if a not in ('--phase2-run', rd)] + ['--set', f'paths.PHASE2_ROOT={d}/none']) == 3
    finally:
        for m, k, v in old:
            setattr(m, k, v)
        CFG.notify.SEND, CFG.notify.SEND_BEFORE_PHASE3 = cfg_old
        shutil.rmtree(d, ignore_errors=True)


def _all_tests():
    return sorted((n, f) for n, f in globals().items() if n.startswith('test_') and callable(f))


def main(argv):
    names = argv or [n for n, _ in _all_tests()]
    fails = 0
    for n, f in _all_tests():
        if n not in names:
            continue
        try:
            f()
            print(f'PASS  {n}')
        except Exception as e:                     # noqa: BLE001 - report every failure
            fails += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL  {n}: {e}')
    print(f'{len([n for n, _ in _all_tests() if n in names]) - fails}/{len([n for n, _ in _all_tests() if n in names])} passed')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
