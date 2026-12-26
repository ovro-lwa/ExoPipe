#!/usr/bin/env python3
"""A label whose id is no page row of the served version any more is carried by the detections it was given on, where an
earlier version still on disk has them, else by its stored position (catalog/grouping_stage.rows_at, carry_judgements(
old_catalogs=, given_on=); serve/journals.sublst_carry_journals and sublst_carry_between pass both).

The four real cases of the served 10-minute run on 2026-12-22 are the fixtures: the page renamed the rows J0922+5038 (Stokes V,
probably-real), J1049+3542 (V, FP), J0212+5223 (I, probably-FP) and J2215+5134 (I, real) after Gregg had judged them. Their
page rows and detections are copied values (a part of each page row's band rows and detections). Also: a label on two page
rows, on none, without a position; the refusal of a carry that would drop a real-type label, with its row, why each of the row's
detections left and the ways out; the labels given between the carry and the switch, and the switch's question before it
(sublst_carry_between(check=True)). Standard library, numpy, scipy; a scratch directory of its own."""
import argparse
import contextlib
import csv
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from exopipe.phase3.config import CFG                              # noqa: E402
from exopipe.phase3.config.steps import catalog as CC              # noqa: E402
from exopipe.phase3.lib.catalog import grouping as G               # noqa: E402
from exopipe.phase3.lib.catalog import grouping_stage as GS        # noqa: E402
from exopipe.phase3.lib.serve import journals                      # noqa: E402
from exopipe.phase3.lib.serve import label_identity as LI          # noqa: E402
from exopipe.phase3.lib.serve import served_removals as SR         # noqa: E402
from exopipe.phase3.lib.serve import page_labels as PL             # noqa: E402
from exopipe.phase3.lib.serve import tenmin_removals as TR         # noqa: E402
from exopipe.phase3.lib.serve import tests as ST                   # noqa: E402
from exopipe.phase3.lib.serve import versions                      # noqa: E402

Refusal = journals.Refusal
TOP = tempfile.mkdtemp(prefix='label_carry_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH'))
# (page row, source_id, band, ra deg, dec deg, position error arcsec, S/N, [(detection, ra deg, dec deg)])
V_ROWS = [
    ('J0922+5039', 'J0922+5039', '50MHz', 140.73144, 50.65605, 332.6, 5.22,
     [('V1_09h_2025-01-10T03_50MHz_0041', 140.73144, 50.65605)]),
    ('J1049+3540', 'J1049+3540', '32MHz', 162.27481, 35.68008, 453.2, -9.43,
     [('V1_13h_2025-04-11T02_32MHz_0076', 162.3396, 35.75154), ('V1_13h_2025-04-11T03_32MHz_0087', 161.97967, 35.45438),
      ('V1_13h_2025-04-11T03_32MHz_0090', 162.46486, 35.78722)]),
    ('J1049+3540', 'J1049+3544', '36MHz', 162.29192, 35.73905, 708.5, 8.12,
     [('V1_13h_2025-04-11T03_36MHz_0052', 162.29192, 35.73905)]),
    ('J1048+3524', 'J1048+3524', '27MHz', 162.18214, 35.41604, 463.1, 5.41,
     [('V1_07h_2025-01-06T03_27MHz_0182', 162.18214, 35.41604)])]
I_ROWS = [
    ('J0212+5222', 'J0212+5222', '36MHz', 33.0388, 52.37827, 173.1, 8.89,
     [('I1_06h_2024-12-21T04_36MHz_0299', 33.10962, 52.46862), ('I1_06h_2025-01-05T05_36MHz_2658', 33.0388, 52.37827)]),
    ('J0212+5222', 'J0212+5223', 'Red', 33.00948, 52.38834, 116.2, 12.31,
     [('I1_22h_2025-08-18T03_Red_4253', 33.00948, 52.38834)]),
    ('J0212+5222', 'J0212+5225', '27MHz', 33.03419, 52.42632, 290.3, 9.26,
     [('I1_06h_2024-12-23T02_27MHz_1393', 32.75286, 52.19144)]),
    ('J0217+5242', 'J0217+5242', '18MHz', 34.44196, 52.70429, 631.5, 10.06,
     [('I1_05h_2024-12-31T03_18MHz_0869', 34.44196, 52.70429)]),
    ('J2215+5135', 'J2215+5135', 'Blue', 333.8951, 51.5914, 91.3, 9.04,
     [('I1_21h_2025-08-16T02_Blue_0003', 333.8951, 51.5914)]),
    ('J2215+5135', 'J2215+5135', '32MHz', 333.8902, 51.5901, 42.1, 19.6,
     [('I1_21h_2025-08-16T05_32MHz_0603', 333.8902, 51.5901)]),
    # two page rows 3 arcmin from each other: a label beside the first could be either's
    ('J0837+0602', 'J0837+0602', 'Red', 129.28801, 6.03637, 215.2, 10.7,
     [('I1_09h_2025-01-01T00_Red_5524', 129.23673, 5.94583)]),
    ('J0837+0602', 'J0837+0608', '36MHz', 129.29126, 6.1341, 262.7, 7.87,
     [('I1_09h_2025-01-02T00_36MHz_1978', 129.31766, 6.288)]),
    ('J0836+0605', 'J0837+0605', 'Blue', 129.26925, 6.08869, 211.2, 9.15,
     [('I1_06h_2025-01-10T04_Blue_0522', 129.26925, 6.08869)]),
    ('J0836+0605', 'J0836+0605', '55MHz', 129.23498, 6.09342, 186.0, 12.75,
     [('I1_08h_2025-01-02T05_55MHz_0279', 129.23498, 6.09342)])]
# Made up, after the case of J0837+0602 on the served run (at the position of its own band row the probability of one source is
# 0.967, for J0836+0605 at 3.3 arcmin it is 0.977): a page row of large position error that fails the grouping's test of one
# source at its own position, and one of small error 3 arcmin from it that passes
BESIDE = [('J1320+2000', 'J1320+2000', '18MHz', 200.0, 20.0, 1600.0, 8.0, [('I1_12h_2025-04-01T00_18MHz_0001', 200.0, 20.0)]),
          ('J1320+2003', 'J1320+2003', 'Blue', 200.0, 20.05, 120.0, 8.0, [('I1_12h_2025-04-02T00_Blue_0002', 200.0, 20.05)])]
# made up: a page row at 0 deg right ascension and declination
ZERO = [('J0000+0000', 'J0000+0000', 'Blue', 0.0, 0.0, 120.0, 8.0, [('I1_00h_2025-01-02T00_Blue_0001', 0.0, 0.0)])]
# the new version's identity of each detection, where it is not the old page row (J1049+3540 is two identities under design B)
NEW = {'V1_13h_2025-04-11T03_32MHz_0087': 'J1047+3527', 'V1_13h_2025-04-11T02_32MHz_0076': 'J1049+3545',
       'V1_13h_2025-04-11T03_32MHz_0090': 'J1049+3545', 'V1_13h_2025-04-11T03_36MHz_0052': 'J1049+3545'}


def label(sid, conf, reason='', ra='', dec='', **k):
    """a record as the review page wrote them on 2026-11: the position is the text of one band row's ra and dec"""
    return dict(action='classify', scope='source', source_id=sid, judge_confidence=conf, judge_fp_reason=reason,
                judge_fp_reason_2='', judge_note='', src_ra=ra, src_dec=dec, presentation_id='p1', run_id='Run_SLSTB', **k)


V1 = label('J0922+5038', 'probably-real', 'low-significance', '140.73207', '50.64935', ts='2026-11-19T20:18:16Z')
V2 = label('J1049+3542', 'FP', 'bilobe', '162.29192', '35.73905', ts='2026-11-19T20:19:31Z')
I1 = label('J0212+5223', 'probably-FP', '', '33.04887', '52.42202', ts='2026-11-25T17:31:34Z')
I2 = label('J2215+5134', 'real', '', '333.89522', '51.59136', ts='2026-11-25T17:27:43Z')
I2_OWN = label('J2215+5135', 'real', '', '333.8951', '51.5914', ts='2026-11-27T23:33:22Z')
AT_TWO = ('129.28801', '6.04637')                        # 0.6 arcmin beside the position of J0837+0602


def retract(sid):
    return dict(action='retract', scope='source', source_id=sid, presentation_id='p1')


def table(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def catalogs(d, rows, page_col):
    """one catalogue directory: a survivors and a members file per band"""
    for band in sorted({r[2] for r in rows}):
        rr = [r for r in rows if r[2] == band]
        table(f'{d}/{band}_sources_survivors.csv', [
            {'source_id': r[1], page_col: r[0], 'band': band, 'ra': r[3], 'dec': r[4], 'pos_err_arcsec': r[5], 'best_snr': r[6],
             'best_cand_id': r[7][0][0]} for r in rr])
        table(f'{d}/{band}_source_members.csv', [
            dict(source_id=r[1], band=band, cand_id=c, det_ra=a, det_dec=b, det_date=c.split('_')[2]) for r in rr
            for c, a, b in r[7]])


class World:
    """a served run (its Stokes pages and journals) and a build of the next version; ``drop``: detections the new version
    does not hold; ``more``: further Stokes I page rows; ``multi``: those of the page of repeating sources alone"""

    def __init__(self, V=(), I=(), drop=(), more=(), multi=()):
        self.d = tempfile.mkdtemp(dir=TOP)
        self.run, self.B = f'{self.d}/Run_OLD', f'{self.d}/Run_NEW'
        for S, rows, labels in (('V', V_ROWS, V), ('I', I_ROWS + list(more), I)):
            catalogs(f'{self.run}/source_catalogs_{S}', rows, 'identity_id')
            catalogs(f'{self.run}/source_catalogs_{S}_multi', multi if S == 'I' else (), 'identity_id')
            by = {}
            for r in rows + (list(multi) if S == 'I' else []):
                for det in r[7]:
                    if det[0] not in drop:
                        by.setdefault((NEW.get(det[0], r[0]), r[2]), []).append(det)
            catalogs(f'{self.B}/source_catalogs_{S}_sb',
                     [('GTI-' + n, n, band, dets[0][1], dets[0][2], 60.0, 9.0, dets) for (n, band), dets in sorted(by.items())],
                     'group_identity_id')
            self.write(S, labels)

    def write(self, S, labels):
        os.makedirs(f'{self.run}/judgements_{S}', exist_ok=True)
        with open(f'{self.run}/judgements_{S}/judgements.jsonl', 'a') as f:
            f.write(''.join(json.dumps(r) + '\n' for r in labels))

    def seed(self):
        self.counts, self.marks = journals.sublst_carry_journals(self.run, self.B)
        return self

    def between(self, S, labels):
        self.write(S, labels)
        self.counts = journals.sublst_carry_between(self.run, self.B, self.marks)
        return self

    def asked(self, S, labels):
        """the switch's question about the lines given since the carry: '' or the refusal; nothing is written either way"""
        def files():
            return {p: open(p, 'rb').read() for t, _d, ff in os.walk(self.B) for p in [os.path.join(t, f) for f in ff]}
        self.write(S, labels)
        was, dirs = files(), sorted(os.listdir(self.B))
        try:
            got, why = journals.sublst_carry_between(self.run, self.B, self.marks, check=True), ''
            assert not any(got.values()), got
        except Refusal as e:
            why = str(e)
        assert files() == was and sorted(os.listdir(self.B)) == dirs, 'the check wrote'
        return why

    def report(self, S):
        with open(f'{self.B}/judgements_{S}/carry_report.csv', newline='') as f:
            return list(csv.DictReader(f))

    def state(self, S):
        """{new source: its judgement}, after the journal's own content test"""
        p = f'{self.B}/judgements_{S}/judgements.jsonl'
        ok, _n, why = ST.carry_consistent(p)
        assert ok, why
        return GS._latest_state(p)

    def refused(self, S):
        """the carry refuses and leaves no journal and no report of the Stokes"""
        try:
            self.seed()
        except Refusal as e:
            assert os.listdir(f'{self.B}/judgements_{S}') == [], os.listdir(f'{self.B}/judgements_{S}')
            return str(e)
        raise AssertionError('not refused')


def conflict(w, sid, verdicts=(dict(judge_confidence='real', source='A'), dict(judge_confidence='FP', source='B'))):
    """a merge-conflict record of the served run w under the id sid (Stokes V)"""
    os.makedirs(f'{w.run}/judgements_V', exist_ok=True)
    with open(f'{w.run}/judgements_V/{GS.MERGE_CONFLICTS}', 'a') as f:
        f.write(json.dumps(dict(ts='2026-12-01T00:00:00Z', origin='carry', source_id=sid, group_identity_id='', verdicts=[
            dict(dict(judge_fp_reason='', judge_fp_reason_2='', judge_note='', source='', identity='', ts=''), **v)
            for v in verdicts])) + '\n')


def conflicts_of(w):
    """[(page id, its verdicts)] of the conflict records of the new version"""
    with open(f'{w.B}/judgements_V/{GS.MERGE_CONFLICTS}') as f:
        return [(r['source_id'], sorted(v['judge_confidence'] for v in r['verdicts'])) for r in map(json.loads, f)]


def verdicts(state):
    return {n: (r['judge_confidence'], r['judge_fp_reason'], r.get('carried_by_position')) for n, r in state.items()}


def outcomes(rows):
    return sorted((r['old_sources'], r['outcome']) for r in rows if r['outcome'] != 'carried')


BOTH, SAME = 'by its position (chance and one source)', 'its position (same coordinate)'         # how a row was found


SOFT = 'probably-real', 'lean-real'                       # never asked about (Gregg 2026-12-25)


@contextlib.contextmanager
def may_go(run, *keys):
    """while it holds, the configuration has an approval of each of ``keys`` for the run ``run``, and no other"""
    C = CFG.catalog_conform
    was, C.APPROVED_SERVED_REMOVALS = C.APPROVED_SERVED_REMOVALS, tuple((run, k, 'R-TEST') for k in keys)
    try:
        yield
    finally:
        C.APPROVED_SERVED_REMOVALS = was


def close(got, want, what):
    assert abs(float(got) - want) <= 0.02 * abs(want), (what, got, want)


# =====================================================================================================================
def test_the_four_labels():
    """each is placed on its page row and goes on by that row's detections; the report has the numbers of the placement"""
    w = World(V=[V1, V2], I=[I2, I1, I2_OWN]).seed()
    assert verdicts(w.state('V')) == {'J0922+5039': ('probably-real', 'low-significance', 'J0922+5038'),
                                      'J1047+3527': ('FP', 'bilobe', 'J1049+3542'),
                                      'J1049+3545': ('FP', 'bilobe', 'J1049+3542')}, w.state('V')
    r = w.state('V')['J1049+3545']
    assert (r['carried_from_source'], r['shared_detections'], r['carried_from_run']) == (
        'J1049+3540', 'J1049+3540:3/4', 'Run_OLD') and 'src_ra' not in r and 'src_dec' not in r, r
    assert outcomes(w.report('V')) == [('J0922+5038', 'placed on page row J0922+5039 ' + BOTH),
                                       ('J1049+3542', 'placed on page row J1049+3540 by ' + SAME)], w.report('V')
    c = w.counts['judgements_V']
    assert (c['judged_old'], c['carried'], c['placed_by_position'], c['unmatched'], c['real_unmatched']) == (2, 3, 2, 0, 0), c
    # 0.403 arcmin at 332.6 arcsec on both: 0.051 of the combined error; the chance of another page row so near is small
    r = [x for x in w.report('V') if x['old_sources'] == 'J0922+5038'][0]
    assert (r['position_row'], r['position_band'], r['verdicts'], r['new_source']) == ('J0922+5039', '50MHz', 'probably-real', '')
    close(r['sep_arcmin'], 0.403, 'separation')
    close(r['offset_sigma'], 0.0514, 'offset in sigma')
    assert 0.0 < float(r['offset_percentile']) < 1.0 and 0.97 <= float(r['p_one_source']) <= 1.0 \
        and 0.0 < float(r['p_chance']) < 0.01, r
    # Stokes I: J2215+5135 has a judgement of its own, given after the one under the old name
    assert verdicts(w.state('I')) == {'J0212+5222': ('probably-FP', '', 'J0212+5223'), 'J2215+5135': ('real', '', None)}
    assert outcomes(w.report('I')) == [
        ('J0212+5223', 'placed on page row J0212+5222 ' + BOTH),
        ('J2215+5134', 'placed on page row J2215+5135 ' + BOTH + ', not carried: the row has a newer judgement - a '
                       'REAL-TYPE label replaced: real by real of J2215+5135')]
    # three band rows of J0212+5222 lie near the label: the report gives the one least likely there by chance
    r = w.report('I')[-2]
    assert (r['old_sources'], r['position_band']) == ('J0212+5223', '27MHz'), r


def test_the_last_given_wins():
    """of the page row's own judgement and the one placed on it, whichever the journal holds last, whatever its verdict"""
    own_fp = dict(I2_OWN, judge_confidence='FP', judge_fp_reason='sidelobe')
    for labels, want in (([I2, own_fp], ('FP', 'sidelobe', None)), ([own_fp, I2], ('real', '', 'J2215+5134'))):
        w = World(I=labels).seed()
        assert verdicts(w.state('I')) == {'J2215+5135': want}, (want, w.state('I'))
        # the loser is named either way, also when it is the page row's own label; a real-type one as such
        lost = [(r['old_sources'], r['outcome']) for r in w.report('I') if 'newer judgement' in r['outcome']]
        assert lost == ([('J2215+5134', 'placed on page row J2215+5135 ' + BOTH + ', not carried: the row has a newer '
                                        'judgement - a REAL-TYPE label replaced: real by FP of J2215+5135')] if want[2] is None
                        else [('J2215+5135', 'not carried: the row has a newer judgement')]), lost
        assert w.counts['judgements_I']['judged_old'] == 2 and w.counts['judgements_I']['real_replaced'] == (want[2] is None)
    # the page row's own real label under a newer FP placed on the row by its position: named, and counted
    w = World(I=[I2_OWN, dict(I2, judge_confidence='FP')]).seed()
    assert verdicts(w.state('I')) == {'J2215+5135': ('FP', '', 'J2215+5134')}, w.state('I')
    r = w.report('I')[-1]
    assert (r['old_sources'], r['outcome'], r['verdicts'], w.counts['judgements_I']['real_replaced']) == (
        'J2215+5135', 'not carried: the row has a newer judgement - a REAL-TYPE label replaced: real by FP of J2215+5134',
        'real', 1), r
    # two old names of one page row: the later one, and the report names both
    other = dict(I2, source_id='J2215+5136', judge_confidence='lean-FP')
    w = World(I=[I2, other]).seed()
    assert verdicts(w.state('I')) == {'J2215+5135': ('lean-FP', '', 'J2215+5136')} and len(outcomes(w.report('I'))) == 2
    # a retracted label is not carried; the row's own one stands although it is older
    w = World(I=[own_fp, I2, retract('J2215+5134')]).seed()
    assert verdicts(w.state('I')) == {'J2215+5135': ('FP', 'sidelobe', None)} and not outcomes(w.report('I'))


def test_a_repeated_line_gives_no_label():
    """a line with note_correction_ts (a label written again with its note corrected) keeps the label's place in the order of the
    journal; after a retract it gives the label anew. The 10-minute seed carry, the deep one and the labels of the gates"""
    own, old = dict(I2_OWN, ts='2026-11-20T00:00:00Z'), dict(I2, judge_confidence='FP', ts='2026-10-08T02:46:07Z')
    again = lambda r: dict(r, note_correction='', note_correction_ts='2026-12-02T00:00:00Z')                          # noqa: E731
    fp = ('FP', '', 'J2215+5134')
    for what, labels, want in (('an older FP repeated after the real label', [old, own, again(old)], ('real', '', None)),
                               ('the row\'s own label repeated', [own, old, again(own)], fp),
                               ('the only line of an id has the field', [own, again(old)], fp),
                               ('a label changed since, without the field', [old, own, dict(old, judge_note='x')], fp),
                               ('retracted, then repeated', [old, own, retract('J2215+5134'), again(old)], fp),
                               ('the row\'s own retracted, then repeated', [own, old, retract('J2215+5135'), again(own)], ('real', '', None)),
                               ('repeated, then retracted', [own, old, again(old), retract('J2215+5134')], ('real', '', None))):
        w = World(I=labels).seed()
        assert verdicts(w.state('I')) == {'J2215+5135': want}, (what, w.state('I'))
    # the review's case for a deep row: its own real label of 2026-11-20, and under an older name an FP of 2026-10-08 written again on
    # 2026-12-02 (the served journals hold 55 such lines; this pair of labels is constructed)
    own, old = label('J1000+1000', 'real', ts='2026-11-20T00:00:00Z'), label('J0959+1000', 'FP', ra='150.0', dec='10.001')
    run, U = deep_world(dict(V=[old, own, again(old)]))
    on = PL.labels(run, journals.deep_catalogs, journals.deep_positions)
    assert on == [PL.Label('V', 'J1000+1000', 'real', 'judgements_V', 'J1000+1000', True, None)], on
    assert '0 labels of real type replaced' in journals.deep_carry(run, U)[-1] and carried(U, 'V') == {
        'NJ1000+1000': ('real', None)}, carried(U, 'V')


def test_two_page_rows():
    """a label that could be either of two page rows is not carried: listed with both"""
    fp = label('J0837+0603', 'FP', 'leakage', *AT_TWO)
    rows, near = GS.rows_at({'x': fp}, [f'{World().run}/source_catalogs_I'])['x']
    assert [r['position_row'] for r in rows] == ['J0836+0605', 'J0837+0602'] and near['position_row'] == 'J0837+0602', rows
    assert all(float(r['p_chance']) <= 0.003 and float(r['offset_sigma']) <= 4 for r in rows), rows
    w = World(I=[fp, I1]).seed()
    amb = [r for r in w.report('I') if r['old_sources'] == 'J0837+0603']
    assert [(r['position_row'], r['outcome']) for r in amb] == [
        (p, 'old judgement AMBIGUOUS: 2 page rows at its stored position - not carried') for p in ('J0836+0605', 'J0837+0602')]
    assert set(w.state('I')) == {'J0212+5222'}, w.state('I')
    c = w.counts['judgements_I']
    assert (c['unmatched'], c['real_unmatched'], c['carried'], c['placed_by_position']) == (1, 0, 1, 1), c
    for conf in SOFT:
        assert World(I=[dict(fp, judge_confidence=conf), I1]).seed().counts['judgements_I']['unmatched'] == 1
    why = World(I=[dict(fp, judge_confidence='real'), I1]).refused('I')
    assert 'J0837+0603 (real; the key of an approval judgements_I:J0837+0603): old judgement AMBIGUOUS' in why and '[J0836+0605 ' in why \
        and '[J0837+0602 ' in why, why
    with may_go('SLSTB', 'judgements_I:J0837+0603'):
        assert World(I=[dict(fp, judge_confidence='real'), I1]).seed().counts['judgements_I']['real_unmatched'] == 0


def test_the_position_is_a_copy():
    """a label at exactly the coordinate of a row is that row's, though the grouping's test of one source fails there (its
    probability is below 0.97) and another row lies near; 0.6 arcmin beside it, it may be either's: ambiguous"""
    w = World(I=[label('J1320+2001', 'FP', 'leakage', '200.0', '20.0')], more=BESIDE).seed()
    assert verdicts(w.state('I')) == {'J1320+2000': ('FP', 'leakage', 'J1320+2001')}, w.state('I')
    r = next(r for r in w.report('I') if r['old_sources'] == 'J1320+2001')
    assert r['outcome'] == 'placed on page row J1320+2000 by its position (same coordinate)' and float(r['p_one_source']) < 0.97 \
        and float(r['sep_arcmin']) == 0.0 == float(r['p_chance']) and r['row_detections'] == '', r
    w = World(I=[label('J1320+2001', 'FP', 'leakage', '200.0', '20.01')], more=BESIDE).seed()
    rep = w.report('I')
    assert [r['position_row'] for r in rep] == ['J1320+2000', 'J1320+2003'] and not w.state('I'), rep
    assert all('AMBIGUOUS: 2 page rows at its stored position' in r['outcome'] for r in rep), rep
    # nearest by angle, not by the offset in sigma: 1.2 arcmin from J1320+2003 (0.4 sigma), 1.8 from J1320+2000 (0.05 sigma)
    near = GS.rows_at({'x': label('x', 'FP', '', '200.0', '20.03')}, [f'{w.run}/source_catalogs_I'])['x'][1]
    assert (near['position_row'], near['sep_arcmin']) == ('J1320+2003', '1.200'), near


def test_a_row_of_the_multiples_page_alone():
    """the page of repeating sources shows rows the main page does not: a label is placed on one of them too"""
    w = World(I=[label('J1320+2001', 'real', '', '200.0', '20.049')], multi=BESIDE[1:]).seed()
    assert verdicts(w.state('I')) == {'J1320+2003': ('real', '', 'J1320+2001')}, w.state('I')


def test_a_judgement_carried_before():
    """the note that an earlier carry placed a judgement by its position does not go on with a judgement on its own row"""
    w = World(V=[label('J1048+3524', 'FP', carried_by_position='J1048+3525', carried_from_run='Run_OLDER')]).seed()
    assert verdicts(w.state('V')) == {'J1048+3524': ('FP', '', None)} \
        and w.state('V')['J1048+3524']['carried_from_run'] == 'Run_OLD', w.state('V')


def test_no_page_row():
    """a label at whose position the version has no page row, or without a position: listed; one "real" refuses"""
    for what, a in (('no page row at its stored position', ('140.73207', '51.10')),       # 27 arcmin from J0922+5039
                    ('no page row has its id, none lies near a stored position', ('200.0', '10.0')),
                    ('no page row has its id, none lies near a stored position', ('', '')),
                    ('no page row has its id, none lies near a stored position', ('140.73207', '')),
                    ('no page row has its id, none lies near a stored position', ('', '50.64935')),
                    ('no page row has its id, none lies near a stored position', (None, None))):
        w = World(V=[label('J0922+5106', 'FP', 'leakage', *a), V2]).seed()
        assert outcomes(w.report('V'))[0] == ('J0922+5106', f'old judgement reached no new detection: {what}'), w.report('V')
        row = [r for r in w.report('V') if r['old_sources'] == 'J0922+5106'][0]
        assert row['position_row'] == ('J0922+5039' if a[1] == '51.10' else ''), row
        assert set(w.state('V')) == {'J1047+3527', 'J1049+3545'} and w.counts['judgements_V']['unmatched'] == 1
        why = World(V=[label('J0922+5106', 'real', '', *a), V2]).refused('V')
        assert f'J0922+5106 (real; the key of an approval judgements_V:J0922+5106): old judgement reached no new detection: {what}' in why and 'nothing written' in why, why
    # the rows of the other Stokes are not looked at
    assert 'J2215+5134 (real; ' in World(V=[I2]).refused('V')
    # a position of 0 deg is a position, as a number or as text
    for zero in (0.0, '0.0'):
        w = World(I=[label('J0000-0000', 'real', '', zero, zero)], more=ZERO).seed()
        assert verdicts(w.state('I')) == {'J0000+0000': ('real', '', 'J0000-0000')}, w.state('I')


def test_real_label_whose_detections_are_gone():
    """under an id that IS a page row, or placed on one: the new version holds none of the row's detections"""
    gone = ['V1_09h_2025-01-10T03_50MHz_0041']
    own = label('J0922+5039', 'real')
    why = World(V=[own], drop=gone).refused('V')
    assert 'J0922+5039 (real; the key of an approval judgements_V:J0922+5039): old judgement reached no new detection' in why, why
    why = World(V=[dict(V1, judge_confidence='real')], drop=gone).refused('V')
    assert '1 judgement(s) "real"' in why and 'J0922+5038 (real; the key of an approval judgements_V:J0922+5039): old judgement reached' in why, why
    assert outcomes(World(V=[V1], drop=gone).seed().report('V'))[0][0] == 'J0922+5038'              # (probably-real)
    w = World(V=[dict(own, judge_confidence='FP')], drop=gone).seed()
    assert outcomes(w.report('V')) == [('J0922+5039', 'old judgement reached no new detection')] and not w.state('V')
    # without the old catalogues (the deep tier's carry) nothing changes: listed, not placed, not refused
    w = World(V=[own, V2], drop=gone)
    old = GS.page_members([f'{w.run}/source_catalogs_V'])
    c = GS.carry_judgements(f'{w.run}/judgements_V/judgements.jsonl', old,
                            GS.identities_of_catalogs([f'{w.B}/source_catalogs_V_sb']), f'{w.d}/deep', 'Run_NEW')
    with open(f'{w.d}/deep/carry_report.csv', newline='') as f:
        rep = list(csv.DictReader(f))
    assert outcomes(rep) == [('J0922+5039', 'old judgement reached no new detection'),
                             ('J1049+3542', 'old judgement reached no new detection')], rep
    assert (c['carried'], c['unmatched'], c['placed_by_position']) == (0, 2, 0), c


def test_the_refusal_says_why_and_the_ways_out():
    """the id the label was given under, its page row, each detection of the row with the reason it left, the ways out; a
    reason that cannot be read never stands in the refusal's place"""
    four = [c for c, _a, _b in V_ROWS[1][7]] + [V_ROWS[2][7][0][0]]            # the four detections of page row J1049+3540
    asked, real = [], TR.why_left

    def stand_in(served, new, S, cands):
        asked.append((os.path.basename(served), os.path.basename(new), S, sorted(cands)))
        return {c: f'left for reason {i}' for i, c in enumerate(sorted(cands)[:-1])}           # none for the last
    lost = [dict(V2, judge_confidence='real')]
    try:
        TR.why_left = stand_in
        why = World(V=lost, drop=four).refused('V')
        assert asked == [('Run_OLD', 'Run_NEW', 'V', sorted(four))], asked
        assert 'J1049+3542 (real; the key of an approval judgements_V:J1049+3540): old judgement reached no new detection' in why, why
        assert ' - page row J1049+3540: ' in why and why.count(' left for reason ') == 3, why
        assert all(f'{c} left for reason {i}' in why for i, c in enumerate(sorted(four)[:-1])), why
        assert f'{sorted(four)[-1]} reason not read' in why, why
        assert GS.WAYS_OUT in why and all(x in why for x in ('APPROVE that it goes', 'RETRACT it', 'MOVE it')), why
        # a carry that refuses nothing, and a label that lies on no page row, ask for no reasons
        del asked[:]
        World(V=lost).seed()
        for conf in ('FP', *SOFT):
            World(V=[dict(V2, judge_confidence=conf)], drop=four).seed()
        with may_go('SLSTB', 'judgements_V:J1049+3540'):
            World(V=lost, drop=four).seed()
        why = World(V=[label('J1300+1000', 'real', '', '195.0', '10.0')]).refused('V')
        assert asked == [] and ' - page row ' not in why and GS.WAYS_OUT in why, (asked, why)
    finally:
        TR.why_left = real
    # this world's runs hold no master_catalog.csv: the reasons cannot be read, and the carry refuses all the same
    why = World(V=lost, drop=four).refused('V')
    assert why.count('reason not read (') == 4 and 'master_catalog.csv' in why and GS.WAYS_OUT in why, why


def test_the_switch_asks_first():
    """a line given since the carry that leaves a label "real" without a page row refuses the switch, and nothing is written;
    every other line passes, and nothing is written either"""
    lost = label('J1300+1000', 'real', '', '195.0', '10.0')
    own = label('J0922+5039', 'real')
    gone = ['V1_09h_2025-01-10T03_50MHz_0041']
    w = World(V=[V1]).seed()
    assert w.asked('V', []) == ''
    why = w.asked('V', [lost])
    assert 'judgements_V' in why and '1 judgement(s) "real"' in why and 'J1300+1000 (real; ' in why and GS.WAYS_OUT in why, why
    assert 'J1300+1000 (real; ' in w.asked('V', [])                             # it refuses until the label is taken back
    with may_go('SLSTB', 'judgements_V:J1300+1000'):                            # or until it is approved
        assert w.asked('V', []) == ''
    with may_go('P3S5', 'judgements_V:J1300+1000'):
        assert 'J1300+1000 (real; ' in w.asked('V', [])
    assert w.asked('V', [retract('J1300+1000')]) == ''
    # the lines that pass: a verdict of another type that reaches nothing; a real one on a row, by its id or by its position
    for rec in (*(dict(lost, judge_confidence=c) for c in ('FP', 'unsure', *SOFT)), own, V1):
        assert World().seed().asked('V', [rec]) == '', rec
    # its page row's detections are all gone, and the carry listed the row's FP as unmatched: relabeled real, it refuses
    w = World(V=[dict(own, judge_confidence='FP')], drop=gone).seed()
    assert outcomes(w.report('V')) == [('J0922+5039', 'old judgement reached no new detection')]
    why = w.asked('V', [own])
    assert 'J0922+5039 (real; ' in why and f' - page row J0922+5039: {gone[0]} reason not read (' in why, why
    # a label that the carry itself had to refuse is not asked about again: only the lines since the carry
    w = World(V=[V1]).seed()
    w.marks['judgements_V'] = 2
    assert w.asked('V', [lost]) == ''
    # a version without the journal's directory gets none by the question
    w = World(V=[V1]).seed()
    w.write('V', [own])
    maps, bare = journals.sublst_carry_maps(w.run, w.B), tempfile.mkdtemp(dir=os.path.dirname(w.B))
    assert journals.sublst_carry_between(w.run, bare, w.marks, maps=maps, check=True)['judgements_V'] == {}
    assert os.listdir(bare) == []


def test_labels_between_the_carry_and_the_switch():
    """a line under the old name reaches the row it is placed on, in the journal's order; nothing refuses after the switch
    (the switch asked before: test_the_switch_asks_first)"""
    w = World(V=[V1]).seed()
    assert verdicts(w.state('V')) == {'J0922+5039': ('probably-real', 'low-significance', 'J0922+5038')}
    w.between('V', [retract('J0922+5038')])
    assert w.state('V') == {} and w.counts['judgements_V']['retracted'] == 1
    w = World(V=[V1]).seed().between('V', [label('J0922+5039', 'FP', 'leakage')])
    assert verdicts(w.state('V')) == {'J0922+5039': ('FP', 'leakage', None)}
    assert outcomes(w.report('V'))[-1][1].endswith('not carried: the row has a newer judgement - a REAL-TYPE label replaced: '
                                                   'probably-real by FP of J0922+5039'), w.report('V')
    w = World(V=[label('J0922+5039', 'FP', 'leakage')]).seed().between('V', [V1])
    assert verdicts(w.state('V')) == {'J0922+5039': ('probably-real', 'low-significance', 'J0922+5038')}
    # the same label sent again writes nothing; the same verdict under the row's own name is written once (its provenance)
    w = World(V=[V1]).seed().between('V', [V1])
    assert (w.counts['judgements_V']['unchanged'], w.counts['judgements_V']['carried']) == (1, 0), w.counts
    w = World(V=[V1]).seed().between('V', [dict(V1, source_id='J0922+5039')])
    assert w.counts['judgements_V']['carried'] == 1 and verdicts(w.state('V'))['J0922+5039'][2] is None
    # a line of another page leaves the placed label and its report row alone
    w = World(V=[V1]).seed().between('V', [V2])
    assert w.counts['judgements_V']['placed_by_position'] == 1 and len(w.state('V')) == 3, w.counts
    # a real label that reaches nothing: counted and listed, once
    lost = label('J1300+1000', 'real', '', '195.0', '10.0')
    w = World(V=[V1]).seed().between('V', [lost])
    assert (w.counts['judgements_V']['real_unmatched'], w.counts['judgements_V']['unmatched']) == (1, 1), w.counts
    w.between('V', [lost])
    assert sum(o[0] == 'J1300+1000' for o in outcomes(w.report('V'))) == 1 and set(w.state('V')) == {'J0922+5039'}


def test_conflicts_beside_placed_labels():
    """an unsettled conflict record and labels placed by position in one labels directory: the seed carries both, also where
    there is no journal; the switch's question writes nothing and still refuses a real label; the append writes the record
    once"""
    carried = conflicts_of
    placed = {'J0922+5039': ('probably-real', 'low-significance', 'J0922+5038')}
    both = [('J1048+3524', ['FP', 'real'])]
    lost = label('J1300+1000', 'real', '', '195.0', '10.0')
    w = World(V=[V1])
    conflict(w, 'J1048+3524')
    w.seed()
    assert verdicts(w.state('V')) == placed and carried(w) == both, (w.state('V'), carried(w))
    # no label since the carry: the question passes, the append repeats neither the label nor the record
    assert w.asked('V', []) == ''
    w.between('V', [])
    assert verdicts(w.state('V')) == placed and carried(w) == both, (w.state('V'), carried(w))
    # a conflict record and a real label that reaches nothing, both since the carry: the question refuses for the label
    conflict(w, 'J1049+3540')
    assert w.asked('V', []) == '' and 'J1300+1000 (real; ' in w.asked('V', [lost])
    w.between('V', [retract('J1300+1000')])
    assert carried(w) == both + [(n, ['FP', 'real']) for n in ('J1047+3527', 'J1049+3545')], carried(w)
    # a labels directory with a conflict record and no journal
    w = World()
    os.remove(f'{w.run}/judgements_V/judgements.jsonl')
    conflict(w, 'J1048+3524')
    w.seed()
    assert carried(w) == both and w.marks['judgements_V'] == 0 and w.state('V') == {}, (carried(w), w.marks)
    maps = journals.sublst_carry_maps(w.run, w.B)
    assert set(maps) == {'V'} and not any(journals.sublst_carry_between(w.run, w.B, w.marks, maps=maps, check=True).values())


def test_a_conflict_whose_row_was_renamed():
    """a conflict record kept under a former name goes with the label of that name to its page row: none of its verdicts is
    carried as the source's. One that lists the verdict "real" and reaches nothing refuses, as such a label does, in the
    carry and in the switch's question; both ways out of the refusal work"""
    of_v1 = dict(judge_confidence='probably-real', judge_fp_reason='low-significance', source='J0922+5038', ts=V1['ts'])
    two = [of_v1, dict(judge_confidence='FP', judge_fp_reason='bilobe', source='X', ts='2026-11-20T00:00:00Z')]
    w = World(V=[V1])
    conflict(w, 'J0922+5038', two)
    w.seed()
    assert w.state('V') == {} and conflicts_of(w) == [('J0922+5039', ['FP', 'probably-real'])], (w.state('V'), conflicts_of(w))
    assert ('J0922+5038', 'old merge conflict placed on page row J0922+5039 ' + BOTH) in outcomes(w.report('V'))
    # the same when the label was taken back: its lines still tell the position; and two records of one row are one
    w = World(V=[V1, retract('J0922+5038')])
    conflict(w, 'J0922+5038', two[1:])
    conflict(w, 'J0922+5039', two[:1])
    w.seed()
    assert w.state('V') == {} and conflicts_of(w) == [('J0922+5039', ['FP', 'probably-real'])], (w.state('V'), conflicts_of(w))
    # a record that has no row: with the verdict "real" it refuses, without one it is reported
    lost = 'old merge conflict reached no new detection'
    for conf in (*SOFT, 'real'):
        w = World(V=[V1])
        conflict(w, 'J1300+1000', [dict(judge_confidence=conf), dict(judge_confidence='FP')])
        with may_go('SLSTB', *['judgements_V:J1300+1000'] * (conf == 'real')):
            assert ('J1300+1000', lost) in outcomes(w.seed().report('V')), conf
    w = World(V=[V1])
    conflict(w, 'J1300+1000')
    why = w.refused('V')
    assert '1 judgement(s) "real"' in why and f'J1300+1000 (real|FP; the key of an approval judgements_V:J1300+1000): {lost}' in why, why
    assert GS.WAYS_OUT + GS.WAYS_OUT_CONFLICT in why, why
    conflict(w, 'J1300+1000', [])                                               # RETRACT it
    w.seed()
    assert ('J1300+1000', lost) in outcomes(w.report('V')) and conflicts_of(w) == []
    w = World(V=[V1])
    conflict(w, 'J1300+1000')
    assert 'J1300+1000' in w.refused('V')
    conflict(w, 'J1048+3524')                                                   # MOVE it
    conflict(w, 'J1300+1000', [])
    w.seed()
    assert conflicts_of(w) == [('J1048+3524', ['FP', 'real'])]
    w = World(V=[V1])
    conflict(w, 'J1300+1000', [dict(judge_confidence='FP'), dict(judge_confidence='unsure')])
    w.seed()
    assert ('J1300+1000', lost) in outcomes(w.report('V')) and conflicts_of(w) == []
    assert GS.WAYS_OUT_CONFLICT not in World(V=[label('J1300+1000', 'real')]).refused('V')
    # the detection of its page row left: the refusal says why it did
    gone = 'V1_07h_2025-01-06T03_27MHz_0182'
    w = World(V=[V1], drop=(gone,))
    conflict(w, 'J1048+3524')
    why = w.refused('V')
    assert f'J1048+3524 (real|FP; the key of an approval judgements_V:J1048+3524): {lost}' in why and f' - page row J1048+3524: {gone} reason not read (' in why, why
    # written since the carry, with no label line: the switch's question refuses, the append after the switch reports
    w = World(V=[V1]).seed()
    conflict(w, 'J1300+1000')
    assert f'J1300+1000 (real|FP; the key of an approval judgements_V:J1300+1000): {lost}' in w.asked('V', [])
    w.between('V', [])
    assert w.counts['judgements_V']['conflicts_lost'] == 1 and ('J1300+1000', lost) in outcomes(w.report('V'))


def test_rows_without_a_position():
    """a page row without a position or its error refuses, in both carries; it is not read when every label has its page row"""
    for col in ('ra', 'pos_err_arcsec'):
        w = World(V=[label('J1048+3524', 'FP')])
        p = f'{w.run}/source_catalogs_V/27MHz_sources_survivors.csv'
        with open(p, newline='') as f:
            rows = list(csv.DictReader(f))
        table(p, [dict(r, **{col: ''}) for r in rows])
        w.seed()
        assert set(w.state('V')) == {'J1048+3524'}
        try:
            w.between('V', [V1])
            raise AssertionError('not refused')
        except Refusal as e:
            assert 'without a usable position' in str(e), e
        w.B += '_2'
        os.rename(w.B[:-2], w.B)
        os.rename(f'{w.B}/judgements_V', f'{w.B}/judgements_V_first')
        assert 'without a usable position' in w.refused('V')


def test_the_criterion_is_the_chance_coincidence():
    """an offset of at most the grouping's 4 sigma, and a chance coincidence at most serve.LABEL_CHANCE_MAX (0.003) probable or a
    probability of one source of at least 0.97, the grouping's own; both ends of each decide, and the row says which test passed.
    The nearest row is a candidate beside another one that passes, also when it does not pass itself"""
    S = CFG.serve
    assert S.LABEL_CHANCE_MAX == 0.003 and 'LABEL_CHANCE_MAX' in S.PROTECTED_KEYS

    def at(limit, r, d, one=None):
        was, P = S.LABEL_CHANCE_MAX, G.Params()
        S.LABEL_CHANCE_MAX, P.p_thr = limit, one or P.p_thr
        try:
            return GS.rows_at({'x': r}, d, P)['x']
        finally:
            S.LABEL_CHANCE_MAX = was
    d = [f'{World().run}/source_catalogs_V']
    p, q = (float(GS.rows_at({'x': V1}, d)['x'][1][k]) for k in ('p_chance', 'p_one_source'))
    got = [[x['position_test'] for x in at(a * p, V1, d, q + b)[0]] for a in (1.01, 0.99) for b in (-1e-5, 1e-5)]
    assert got == [['chance and one source'], ['chance'], ['one source'], []], (p, q, got)
    P = G.Params()
    assert P.p_thr == 0.97 == CC.catalog_grouping.P_IDENTITY
    assert P.u_cap == 4.0 == CC.catalog_grouping.U_CAP
    u = float(GS.rows_at({'x': V1}, d)['x'][1]['offset_sigma'])
    for cap, n in ((u + 1e-2, 1), (u - 1e-2, 0)):
        P.u_cap = cap
        assert len(GS.rows_at({'x': V1}, d, P)['x'][0]) == n, (u, cap)
    # 1.8 arcmin from J1320+2000 (chance 0.00012) and 1.2 from J1320+2003 (0.00023), the nearest
    d, r = [f'{World(more=BESIDE).run}/source_catalogs_I'], label('x', 'FP', '', '200.0', '20.03')
    for limit, one, want in ((0.00018, 0.9999, [('J1320+2000', 'chance'), ('J1320+2003', '')]), (0.0001, 0.9999, []),
                             (0.0001, 0.97, [('J1320+2003', 'one source')])):
        got = [(x['position_row'], x['position_test']) for x in at(limit, r, d, one)[0]]
        assert got == want, (limit, one, got)
    # one page row with both band rows: the band row that passes is the one reported, though the other is less likely by chance
    d = [f'{World(more=[BESIDE[0], ("J1320+2000", "J1320+2000", *BESIDE[1][2:])]).run}/source_catalogs_I']
    got = [(x['position_row'], x['position_band'], x['position_test']) for x in at(0.0001, r, d)[0]]
    assert got == [('J1320+2000', 'Blue', 'one source')], got


# ---- by the detections the label was given on ------------------------------------------------------------------------
def made(name, dec, days, ra=200.0, err=120.0):
    """a Stokes I page row at 23 MHz: a detection on each of the days, 6 arcsec apart"""
    return (name, name, '23MHz', ra, dec, err, 8.0, [(f'I1_12h_2025-04-{n:02d}T00_23MHz_{n:04d}', ra, 20.02) for n in days])


def earlier(w, rows, stamp='20261116T000000'):
    """an earlier version of the served run ``w``, as production's swap leaves it"""
    for sub, rr in (('', rows), ('_multi', ())):
        catalogs(f'{w.run}.prev_{stamp}/source_catalogs_I{sub}', rr, 'identity_id')


def test_by_its_detections():
    """the page row that holds the most of the detections of the row a label was given on has it, wherever it lies; a tie is
    ambiguous; none held, or no version known that shows the label's row: the stored position"""
    was, here, far = made('J1320+2001', 20.02, (1, 2, 3)), made('J1320+2002', 20.02, (1,)), made('J1320+2030', 20.5, (2, 3))
    old = label('J1320+2001', 'lean-FP', '', '200.0', '20.02')
    for more, known, row, how in (
            ((here, far), was, 'J1320+2030', 'its detections (2/3)'), ((here, far), None, 'J1320+2002', SAME),
            ((made('J1320+2002', 20.02, (7,)), made('J1320+2030', 20.5, (8,))), was, 'J1320+2002', SAME),
            # the row of the earlier version has another coordinate: the label was not given on it
            ((here, far), made('J1320+2001', 20.0203, (1, 2, 3)), 'J1320+2002', SAME),
            ((here, far), made('J1320+2009', 20.02, (1, 2, 3)), 'J1320+2002', SAME)):
        w = World(I=[old], more=more)
        if known:
            earlier(w, [known])
        w.seed()
        r = next(r for r in w.report('I') if r['old_sources'] == 'J1320+2001')
        assert r['outcome'] == f'placed on page row {row} by {how}' and r['position_row'] == row, (r, row, how)
        assert verdicts(w.state('I')) == {row: ('lean-FP', '', 'J1320+2001')}, w.state('I')
        assert (r['row_detections'], r['sep_arcmin']) == (('2/3', '28.801') if 'det' in how else ('', '0.000')), r
    two = (here, made('J1320+2030', 20.5, (2,)))
    w = World(I=[old], more=two)
    earlier(w, [was])
    w.seed()
    assert [(r['position_row'], r['outcome']) for r in w.report('I') if r['old_sources'] == 'J1320+2001'] == [
        (n, 'old judgement AMBIGUOUS: 2 page rows hold as many of its detections (1/3) - not carried')
        for n in ('J1320+2002', 'J1320+2030')] and not w.state('I'), w.report('I')
    w = World(I=[dict(old, judge_confidence='real')], more=two)
    earlier(w, [was])
    assert '2 page rows hold as many of its detections (1/3)' in w.refused('I')
    # a label given between the carry and the switch goes the same way
    w = World(more=(here, far))
    earlier(w, [was])
    assert verdicts(w.seed().between('I', [old]).state('I')) == {'J1320+2030': ('lean-FP', '', 'J1320+2001')}, w.state('I')
    # a page row farther than the search radius of the position: its detections decide, the numbers of the position are empty
    for near in ((), (made('J1320+2002', 20.02, (7,)),)):
        w = World(I=[old], more=(made('J1320+3000', 30.0, (1, 2, 3)), *near))
        earlier(w, [was])
        r = next(r for r in w.seed().report('I') if r['old_sources'] == 'J1320+2001')
        assert (r['position_row'], r['row_detections'], r['sep_arcmin'], r['p_chance']) == ('J1320+3000', '3/3', '', ''), r


def test_the_version_it_was_given_on():
    """the newest earlier version that shows the label's row at the label's coordinate; versions that were never served, or came
    later, do not count"""
    old, w = label('J1320+2001', 'FP', '', '200.0', '20.02'), World()
    for stamp, days in (('20261116T000000', (1,)), ('20261118T000000', (2,))):
        earlier(w, [made('J1320+2001', 20.02, days)], stamp)
    earlier(w, [made('J1320+2001', 20.3, (3,))], '20261119T000000')

    def got(run):
        return {k: [d['cand_id'][7:17] for d in v] for k, v in journals._sublst_given_on(run, 'I')(
            {'J1320+2001': old, 'J1320+2003': dict(old, source_id='J1320+2003'), 'x': label('x', 'FP')}).items()}
    assert got(w.run) == {'J1320+2001': ['2025-04-02']}, got(w.run)
    # the versions of the pointer form: R/<vid>/<name>, their switches in the pointer log
    d = tempfile.mkdtemp(dir=TOP)
    R = f'{d}/Run_X.versions'
    for vid, days in (('20261201T000000Z', (4,)), ('20261202T000000Z', (5,)), ('20261203T000000Z', (6,)),
                      ('20261204T000000Z', (7,))):
        catalogs(f'{R}/{vid}/Run_X/source_catalogs_I', [made('J1320+2001', 20.02, days)], 'identity_id')
    with open(f'{R}/POINTER_LOG.jsonl', 'w') as f:
        f.write(''.join(json.dumps(dict([('from', None), ('to', v)])) + '\n' for v in (
            '20261201T000000Z', '20261203T000000Z', '20261204T000000Z')))
    assert got(f'{R}/20261203T000000Z/Run_X') == {'J1320+2001': ['2025-04-04']}, got(f'{R}/20261203T000000Z/Run_X')
    assert got(f'{R}/20261204T000000Z/Run_X') == {'J1320+2001': ['2025-04-06']}, 'the newest of two served'
    catalogs(f'{d}/Run_X.prev_20261130T000000/source_catalogs_I', [made('J1320+2001', 20.02, (9,))], 'identity_id')
    assert got(f'{R}/20261201T000000Z/Run_X') == {'J1320+2001': ['2025-04-09']}, 'production\'s swap before the first version'


def way_back(labels, conflicts_=(), J='judgements_I', before=()):
    """({page id: its verdict on the restored pages}, the report, the refusals, the lines the restored journal took, P's run,
    R's run) of the labels given on the pages of version P, which R, the version restored, takes (journals.place_posted).
    ``before``: the page rows of a version served before P"""
    d = tempfile.mkdtemp(dir=TOP)
    P, R = f'{d}/Run_NEW', f'{d}/Run_OLD'

    def rows(*rr):                                         # (a fifth field: the Dec of the detections, when not the row's)
        return [(n, n, '55MHz', ra, dec, 20.0, 9.0, [(f'I1_10h_2025-01-{day:02d}T0{day % 6}_55MHz_0001', ra, (*at, dec)[0])
                                                     for day in days]) for n, ra, dec, days, *at in rr]
    catalogs(f'{R}/source_catalogs_I', rows(
        ('J1000+1000', 150.0, 10.0, [1]), ('J1100+1000', 165.0, 10.0, [2]), ('J1100+1003', 165.0, 10.05, [3]),
        ('J1200+1000', 180.0, 10.0, [4]), ('J1300+1000', 195.0, 10.0, [5]), ('J1400+0959', 210.0, 9.99, [6]),
        ('J1400+1001', 210.0, 10.01, [7]), ('J1500+1000', 225.0, 10.0, [8]), ('J1700+1000', 255.0, 10.0, [9, 10]),
        ('J1800+1010', 270.0, 10.17, [13], 10.08), ('J1900+1000', 285.0, 10.1, [19], 10.05),
        ('J2000+1000', 300.0, 10.08, [20], 10.04)), 'identity_id')
    catalogs(f'{P}/source_catalogs_I', rows(
        ('J1000+1000', 150.0, 10.0, [1, 11]), ('J1100+1000', 165.0, 10.05, [12]), ('J1200+1000', 180.0, 10.05, [14]),
        ('J1300+1001', 195.0, 10.01, [5, 15]), ('J1400+1000', 210.0, 10.0, [6, 7]), ('J1600+1000', 240.0, 10.0, [16]),
        ('J1700+1000', 255.0, 10.005, [9]), ('J1700+0959', 255.0, 9.995, [10]), ('J1800+1000', 270.0, 10.0, [13], 10.08),
        ('J1900+1000', 285.0, 10.0, [19], 10.05), ('J2000+1000', 300.0, 10.0, [20], 10.04)), 'identity_id')
    if before:
        catalogs(f'{P}.prev_20261116T000000/source_catalogs_I', rows(*before), 'identity_id')
    for run, name, recs in ((R, 'judgements', [label('J1300+1000', 'FP', 'old', ts='2026-11-01T00:00:00Z')]),
                            (P, 'judgements', labels), (P, 'merge_conflicts', conflicts_)):
        os.makedirs(f'{run}/{J}', exist_ok=True)
        with open(f'{run}/{J}/{name}.jsonl', 'a') as f:
            f.write(''.join(json.dumps(r) + '\n' for r in recs))
    before = open(f'{R}/{J}/judgements.jsonl').read()
    lines, report, lost = journals.place_posted(P, R, '2026-12-24T00:00:00Z', [J, 'judgements_V'])
    assert open(f'{R}/{J}/judgements.jsonl').read() == before, 'placing wrote'
    n = journals.append_posted(P, R, [J, 'judgements_V'], lines)
    after = open(f'{R}/{J}/judgements.jsonl').read()
    assert after.startswith(before) and n.get(J, 0) == len(after.splitlines()) - 1, n
    assert not any(journals.append_posted(P, R, [J], journals.place_posted(P, R, '2026-12-24T00:00:00Z', [J])[0]).values())
    assert open(f'{R}/{J}/judgements.jsonl').read() == after, 'repeated: a line twice'
    state = {k: (r['judge_confidence'], r['judge_fp_reason']) for k, r in GS._latest_state(f'{R}/{J}/judgements.jsonl').items()}
    return state, report.get(J, {}), lost, [json.loads(x) for x in after.splitlines()[1:]], P, R


def given(sid, conf, reason='', dec='10.0', **k):
    """a label given on P; its stored position is the row's"""
    return label(sid, conf, reason, str(15.0 * int(sid[1:3])), dec, ts='2026-12-24T01:00:00Z', **k)


OLD_ROW = {'J1300+1000': ('FP', 'old')}


def test_the_way_back_by_the_detections_of_an_earlier_name():
    """a label under a name that neither P nor the version restored has: the row that holds the detections it was given on takes
    it; without a version that shows them, only a row at its position could, and there is none"""
    x = given('J1530+1000', 'real', dec='11.0')
    for before, row in (((('J1530+1000', 225.0, 11.0, [8], 10.0),), 'J1500+1000'), ((), 'J1530+1000')):
        state, _r, lost, _got, _P, _R = way_back([x], before=before)
        assert state == {**OLD_ROW, row: ('real', '')} and bool(lost) == (not before), (before, state, lost)


def test_the_way_back_same_name():
    """the same name reaches the same source, or the source at its position, never another source of that name"""
    a, b, c = given('J1000+1000', 'real'), given('J1100+1000', 'real', dec='10.05'), given('J1200+1000', 'FP', 'x', dec='10.05')
    state, report, lost, got, P, _R = way_back([a, b, c])
    assert state == {'J1000+1000': ('real', ''), 'J1100+1003': ('real', ''), **OLD_ROW} and not lost, (state, lost)
    assert got[0] == a and got[1] == dict(b, source_id='J1100+1003', carried_from_source='J1100+1000',
                                          carried_from_run='Run_NEW'), got
    assert report == {'J1100+1000': dict(label='real', rows=['J1100+1003'], lines=[]),
                      'J1200+1000': dict(label='FP', rows=[], lines=[json.dumps(c)])}, report
    for conf in GS.REAL_VERDICTS:                          # the source of that name in R is 3 arcmin away: another one
        state, _r, lost, got, P, _R = way_back([given('J1200+1000', conf, dec='10.05')])
        assert state == OLD_ROW and got == [] and lost == [
            f'J1200+1000 ({conf}) of {P}/judgements_I/judgements.jsonl: no page row'] * (conf == 'real'), (state, lost)


def test_the_way_back_renamed_row():
    """a renamed row, by its detections (its position alone would not do: the label stores none); a retraction goes with it"""
    x = dict(given('J1300+1001', 'real', 'n'), src_ra='', src_dec='')
    state, report, lost, got, _P, _R = way_back([x])
    assert state == {'J1300+1000': ('real', 'n')} and not lost and report['J1300+1001']['rows'] == ['J1300+1000'], (state, lost)
    state, report, lost, got, _P, _R = way_back([x, retract('J1300+1001')])
    assert state == {} and not lost and got[1]['retract_carried_from_run'] == 'Run_NEW' and 'carried_from_run' not in got[1], got
    assert report['J1300+1001']['label'] == 'retracted', report


def test_the_way_back_ambiguous_or_nowhere():
    """a label whose detections two rows of R hold, or that no row of R shows: one "real" refuses, by name; another is kept
    in R's journal, on no page; what the next build's carry wrote and what is older than the version stay behind"""
    for sid, words in (('J1400+1000', '2 page rows (J1400+0959, J1400+1001)'), ('J1600+1000', 'no page row')):
        x = given(sid, 'real')
        state, report, lost, _got, P, _R = way_back([x])
        assert lost == [f'{sid} (real) of {P}/judgements_I/judgements.jsonl: {words}'], lost
        assert not any(way_back([given(sid, conf)])[2] for conf in SOFT)
        y = given(sid, 'FP', 'y')
        state, report, lost, got, _P, _R = way_back([x, y])  # the last label counts
        assert not lost and got == [x, y] and state == {sid: ('FP', 'y'), **OLD_ROW}, (lost, got)
        assert report == {sid: dict(label='FP', rows=[] if sid == 'J1600+1000' else ['J1400+0959', 'J1400+1001'], lines=[])}, report
        assert not way_back([x, retract(sid)])[2]
        c = dict(ts='2026-12-24T02:00:00Z', origin='post', source_id=sid, group_identity_id='', verdicts=[
            dict(judge_confidence='real', source='A', ts='1'), dict(judge_confidence='FP', source='B', ts='2')])
        assert way_back([], [c])[2][0].startswith(f'{sid} (real|FP) of ') and not way_back([], [c, dict(c, verdicts=[])])[2]
    for x in (given('J1600+1000', 'real', carried_from_run='Run_OLD'), dict(given('J1600+1000', 'real'), ts='2026-12-01T00:00:00Z'),
              dict(retract('J1300+1001'), retract_carried_from_run='Run_OLD')):
        state, report, lost, got, _P, _R = way_back([x])
        assert (state, report, lost, got) == (OLD_ROW, {}, [], []), (state, report, lost, got)


def test_the_way_back_two_pages_one_row():
    """two page rows of P that are one row of R: different verdicts, "real" among them, refuse, whichever came last and also when
    the real one was carried to P; the way out, a retraction of one of them, leaves the other; equal ones pass"""
    a, b, Y = 'J1700+1000', 'J1700+0959', 'J1700+1000'
    carried = lambda s: given(s, 'real', carried_from_run='Run_OLD')                          # noqa: E731
    for labels in ([given(a, 'real'), given(b, 'FP')], [given(b, 'FP'), given(a, 'real')], [given(a, 'FP'), given(b, 'real')],
                   [carried(a), carried(b), given(b, 'FP')], [given(a, 'real'), given(b, 'lean-real')]):
        lost = way_back(labels)[2]
        assert lost and all('the page row J1700+1000, with another label than J1700+' in x for x in lost), (labels, lost)
        for s, other in ((a, b), (b, a)):
            state, report, lost, _got, _P, _R = way_back(labels + [retract(s)])
            want = [r['judge_confidence'] for r in labels if r['source_id'] == other][-1]
            if any(r['source_id'] == other and 'carried_from_run' not in r for r in labels):
                assert state[Y][0] == want and not lost, (labels, s, state, lost)
            else:                                              # the other's label is R's own: nothing is appended
                assert not lost and _got == [], (lost, _got)
    c = dict(ts='2026-12-24T02:00:00Z', origin='post', source_id=a, group_identity_id='', verdicts=[
        dict(judge_confidence='real', source='A', ts='1'), dict(judge_confidence='FP', source='B', ts='2')])
    assert way_back([given(b, 'FP')], [c])[2]
    for v in ('real', 'FP'):
        state, report, lost, _got, _P, _R = way_back([given(a, v), given(b, v)])
        assert state == {Y: (v, ''), **OLD_ROW} and not lost and report[b]['rows'] == [Y], (state, lost)
    state, _r, lost, _got, _P, _R = way_back([given(a, 'FP', 'x'), given(b, 'FP', 'y')])          # none is "real": the later
    assert state[Y] == ('FP', 'y') and not lost, (state, lost)
    assert not any(way_back([given(a, 'FP'), given(b, conf)])[2] for conf in SOFT)


def test_the_way_back_far_from_its_page():
    """a label that lands, by a detection both pages hold, on a row more than 5 arcmin from its page is carried and named with
    both positions and that detection, also when the row has the same id; one 4.8 arcmin away is not named"""
    a, b, c = (given(s, 'real') for s in ('J1800+1000', 'J1900+1000', 'J2000+1000'))
    state, report, lost, got, _P, _R = way_back([a, b, c])
    assert not lost and got[1:] == [b, c] and state == {'J1800+1010': ('real', ''), 'J1900+1000': ('real', ''),
                                                        'J2000+1000': ('real', ''), **OLD_ROW}, (state, lost, got)
    assert report == {
        'J1800+1000': dict(label='real', rows=['J1800+1010'], lines=[], apart=dict(
            label_at=[270.0, 10.0], row_at=[270.0, 10.17], arcmin=10.2, detections=['I1_10h_2025-01-13T01_55MHz_0001'])),
        'J1900+1000': dict(label='real', rows=['J1900+1000'], lines=[], apart=dict(
            label_at=[285.0, 10.0], row_at=[285.0, 10.1], arcmin=6.0, detections=['I1_10h_2025-01-19T01_55MHz_0001']))}, report


# ---- a deep run -----------------------------------------------------------------------------------------------------
DEEP_ROWS = [('J1000+1000', 'J1000+1000', '23MHz', 150.0, 10.0, 60.0, 8.0, [('VD_05h_2025-01-01_23MHz_0001', 150.0, 10.0)]),
             ('J1100+1000', 'J1100+1000', '23MHz', 165.0, 10.0, 60.0, 8.0, [('VD_06h_2025-01-01_23MHz_0002', 165.0, 10.0)])]
DEEP_FORK = [('J1200+1000', 'J1200+1000', '23MHz', 180.0, 10.0, 60.0, 8.0, [('VD_07h_2025-01-01_23MHz_0003', 180.0, 10.0),
                                                                            ('VD_08h_2025-01-02_23MHz_0004', 180.0, 10.0)])]


def deep_world(labels, new=DEEP_ROWS + DEEP_FORK):
    """(old run, new run) of a deep run in both Stokes: the old one with DEEP_ROWS on its main pages, DEEP_FORK on its multiples
    pages alone, its transient list and the journals ``labels`` {Stokes: [record]}; the new one with the rows ``new``, each under a
    name of its own (N + the old one)."""
    d = tempfile.mkdtemp(dir=TOP)
    old, U = f'{d}/Run_P3S4', f'{d}/Run_P3SX'
    for S in 'VI':
        catalogs(f'{old}/source_catalogs_{S}', DEEP_ROWS, 'identity_id')
        catalogs(f'{old}/views/source_catalogs_{S}_multi', DEEP_FORK, 'identity_id')
        catalogs(f'{U}/source_catalogs_{S}_wb', [('GDP-' + r[0], 'N' + r[1], *r[2:]) for r in new], 'group_identity_id')
        if S in labels:
            os.makedirs(f'{old}/judgements_{S}')
            with open(f'{old}/judgements_{S}/judgements.jsonl', 'w') as f:
                f.write(''.join(json.dumps(r) + '\n' for r in labels[S]))
    table(f'{old}/TRANSIENT_LIST_P3S4_20250201T0000.csv', [
        dict(source_id=n, identity_id=n, stokes=S, band='23MHz', ra_deg=ra, dec_deg=10.0, best_snr=8.0)
        for S, n, ra in (('V', 'J1059+1000', 165.0), ('V', 'J1700+1000', 255.0), ('I', 'J1701+1000', 255.0))])
    return old, U


def carried(U, S):
    """{new row: (verdict, the name it was given under)} of the new journal, None without one"""
    p = f'{U}/judgements_{S}/judgements.jsonl'
    return {n: (r['judge_confidence'], r.get('carried_by_position')) for n, r in GS._latest_state(p).items()} if os.path.exists(p) else None


def test_a_deep_carry():
    """journals.deep_carry: by the detections, of the multiples pages too; a label under an older name first goes to its row, by its
    stored position or by that of the published list; what is dropped is in the report"""
    old, U = deep_world(dict(V=[label('J1000+1000', 'real'), label('J1059+1000', 'lean-real'),
                                label('J1159+1000', 'probably-real', ra='180.0', dec='10.001'), label('J1700+1000', 'FP')]))
    got = journals.deep_carry(old, U)
    assert carried(U, 'V') == {'NJ1000+1000': ('real', None), 'NJ1100+1000': ('lean-real', 'J1059+1000'),
                               'NJ1200+1000': ('probably-real', 'J1159+1000')} and carried(U, 'I') is None, carried(U, 'V')
    assert sorted(got) == ['CARRY V: 4 judged old sources (2 of them under a name that no row has any more, placed on one); 3 new sources '
                   'carried a judgement; 0 conflicts left unjudged; 1 old judgements reached no new detection; 0 labels of real type '
                   'replaced by a newer one of the same row',
                   f'I: no label at {old}/judgements_I/judgements.jsonl - nothing to carry'], got
    with open(f'{U}/judgements_V/carry_report.csv', newline='') as f:
        rows = {r['old_sources']: r['outcome'] for r in csv.DictReader(f)}
    assert rows['J1700+1000'].startswith('old judgement reached no new detection'), rows
    r = GS._latest_state(f'{U}/judgements_V/judgements.jsonl')['NJ1200+1000']
    assert (r['carried_from_run'], r['run_id'], r['carried_from_source'], r['shared_detections']) == (
        'Run_P3S4', 'Run_P3SX', 'J1200+1000', 'J1200+1000:2/2'), r


def test_a_deep_carry_drops_no_real_label():
    """a label "real" that reaches no new detection refuses, and then neither Stokes is written: under an older name without a
    row, without a position, and on a row whose detections all left; not when it is approved for that run, nor one of another verdict"""
    fine = [label('J1000+1000', 'real')]
    for conf in SOFT:
        old, U = deep_world(dict(V=fine, I=[label('J1701+1000', conf)]))
        assert journals.deep_carry(old, U) and carried(U, 'I') == {}
    for rec, new, words in ((label('J1701+1000', 'real'), DEEP_ROWS, 'J1701+1000 (real; '),
                            (label('J1702+1000', 'real'), DEEP_ROWS, 'none lies near a stored position'),
                            (label('J1200+1000', 'real'), DEEP_ROWS, 'page row J1200+1000')):
        old, U = deep_world(dict(V=fine, I=[rec]), new)
        for run_, journal_ in (('P3SX', 'judgements_V'), ('P3SY', 'judgements_I')):     # an approval of the other Stokes, of another run
            with may_go(run_, f'{journal_}:{rec["source_id"]}'):
                try:
                    journals.deep_carry(old, U)
                except Refusal as e:
                    assert 'G18 deep carry, Stokes I: 1 judgement(s) "real"' in str(e) and words in str(e), e
                else:
                    raise AssertionError(f'not refused: {rec}, {run_}, {journal_}')
            assert carried(U, 'V') is None and carried(U, 'I') is None, (carried(U, 'V'), carried(U, 'I'))
        with may_go('P3SX', f'judgements_I:{rec["source_id"]}'):
            assert journals.deep_carry(old, U) and carried(U, 'I') == {}


def test_a_deep_carry_by_an_earlier_version():
    """a label whose name an earlier version of the old run shows goes to the row that holds its detections now"""
    old, U = deep_world(dict(V=[label('J1130+1200', 'real', ra='172.5', dec='12.0')]))
    catalogs(f'{old}.prev_20241231T000000/views/source_catalogs_V_multi',
             [('J1130+1200', 'J1130+1200', '23MHz', 172.5, 12.0, 60.0, 8.0, DEEP_FORK[0][7])], 'identity_id')
    journals.deep_carry(old, U)
    assert carried(U, 'V') == {'NJ1200+1000': ('real', 'J1130+1200')}, carried(U, 'V')


def test_a_deep_carry_seeds_only():
    """refused, nothing written: a journal of the new run that is not empty (either Stokes), no old run, no new catalogs"""
    for S in 'VI':
        old, U = deep_world(dict(V=[label('J1000+1000', 'real')], I=[label('J1000+1000', 'real')]))
        os.makedirs(f'{U}/judgements_{S}')
        with open(f'{U}/judgements_{S}/judgements.jsonl', 'w') as f:
            f.write(json.dumps(label('X', 'FP')) + '\n')
        why = deep_refused(old, U)
        assert 'exists and is not empty' in why and carried(U, 'I' if S == 'V' else 'V') is None, why
        os.unlink(f'{old}/judgements_{S}/judgements.jsonl')                     # nothing to carry in that Stokes: refused all the same
        assert 'exists and is not empty' in deep_refused(old, U) and carried(U, 'I' if S == 'V' else 'V') is None
    old, U = deep_world(dict(V=[label('J1000+1000', 'real')], I=[label('J1000+1000', 'real')]))
    assert 'no served run to carry from' in deep_refused(f'{old}x', U)
    for f in os.listdir(f'{U}/source_catalogs_I_wb'):
        os.unlink(f'{U}/source_catalogs_I_wb/{f}')
    assert 'no source catalogs of Stokes I' in deep_refused(old, U) and carried(U, 'V') is None


def deep_refused(old, U):
    try:
        return f'NOT REFUSED: {journals.deep_carry(old, U)}'
    except Refusal as e:
        return str(e)


def test_a_deep_conflict_goes_on():
    """a merge conflict of the old run without a label beside it is carried"""
    old, U = deep_world({})
    os.makedirs(f'{old}/judgements_V')
    with open(f'{old}/judgements_V/{GS.MERGE_CONFLICTS}', 'w') as f:
        f.write(json.dumps(dict(ts='2026-12-01T00:00:00Z', origin='carry', source_id='J1000+1000', group_identity_id='', verdicts=[
            dict(judge_confidence=c, judge_fp_reason='', judge_fp_reason_2='', judge_note='', source=s, identity='', ts='')
            for c, s in (('real', 'A'), ('FP', 'B'))])) + '\n')
    assert journals.deep_carry(old, U)[1].startswith('CARRY V: 0 judged old sources')
    with open(f'{U}/judgements_V/{GS.MERGE_CONFLICTS}') as f:
        assert [r['source_id'] for r in map(json.loads, f)] == ['NJ1000+1000']


# ---- the labels of an in-place deep pass ----------------------------------------------------------------------------
def det(k, ra, band='23MHz', night='2025-01-01'):
    return f'VD_05h_{night}_{band}_{k:04d}', ra, 10.0


def row(name, *dets, snr=8.0):
    return name, name, dets[0][0].split('_')[3], dets[0][1], 10.0, 60.0, snr, list(dets)


A, B_, C1, C2 = det(1, 150.0), det(2, 165.0), det(3, 180.0), det(4, 180.0, night='2025-01-02')
D1, D2, D3 = (det(k, 195.0, night=f'2025-01-0{k}') for k in (5, 6, 7))
WAS = [row('J1000+1000', A), row('J1100+1000', B_), row('J1200+1000', C1, C2), row('J1300+1000', D1, D2, D3)]
NOW = [row('J1000+1001', A), row('J1100+1000', B_), row('J1200+1001', C1), row('J1200+1002', C2), row('J1300+1001', D1, D2),
       row('J1300+1000', D3)]
JV, FP_V = 'judgements_V', 'judgements_fpsample_V_20261022'


def version(name, rows, labels=None, of=None, d=None):
    """a version of a deep run with the Stokes V page rows ``rows`` and the journals ``labels`` {directory: [record]}, or those of the
    version ``of``: then a pass made it, and the record of its seal says that the labels were put on its rows"""
    R = f'{d or tempfile.mkdtemp(dir=TOP)}/{name}'
    catalogs(f'{R}/source_catalogs_V', rows, 'identity_id')
    for J in labels or os.listdir(of):
        if J.startswith('judgements_'):
            os.makedirs(f'{R}/{J}')
            for name_ in ('judgements.jsonl', GS.MERGE_CONFLICTS):
                text = ''.join(json.dumps(r) + '\n' for r in labels[J]) if labels and name_ == 'judgements.jsonl' else '\n'.join(
                    journals._lines(f'{of}/{J}/{name_}') + ['']) if of else ''
                if text.strip():
                    with open(f'{R}/{J}/{name_}', 'w') as f:
                        f.write(text)
    if of:
        with open(f'{os.path.dirname(R)}/VERSION.json', 'w') as f:
            json.dump({'checks': [{'name': journals.ON_ROWS, 'passed': True}]}, f)
    return R


def journal(R, J=JV):
    with open(f'{R}/{J}/judgements.jsonl') as f:
        return f.read()


def put(old, new, journals_=(JV,)):
    """the labels of ``old`` put on the rows of ``new``: no line of a journal changes, each added one names the line it repeats or ends,
    and a second run adds nothing. Returns moved_labels' answer."""
    before = {J: journal(new, J) for J in journals_}
    moved = journals.moved_labels(old, new, journals_)
    n = journals.write_moved(new, moved)
    for J in journals_:
        text = journal(new, J)
        assert text.startswith(before[J]) and len(text[len(before[J]):].splitlines()) == n.get(J, 0), (J, n)
        assert ST.copies_repeat_their_line(f'{new}/{J}/judgements.jsonl')[0]
    again = journals.moved_labels(old, new, journals_)
    assert again['copies'] == again['conflicts'] == {} and (again['lost'], again['off']) == (moved['lost'], moved['off']), again
    return moved


def served_first(rows, labels):
    """the first version (version) of a deep run under a versions root with its pointer log; those that ``passed`` makes follow it"""
    d = f'{tempfile.mkdtemp(dir=TOP)}/Run_P3SX{versions._suffix()}/20261201T000000Z'
    os.makedirs(d)
    return pointed(version('Run_P3SX', rows, labels, d=d))


def named_before(before, rows, labels):
    """the served version with the page rows ``rows``, which no pass has made, after one with the rows ``before``; ``labels``: of both"""
    first = served_first(before, {JV: labels})
    d = f'{os.path.dirname(os.path.dirname(first))}/20261202T000000Z'
    os.makedirs(d)
    return pointed(version('Run_P3SX', rows, {JV: labels}, d=d))


def pointed(R):
    """``R``, now the served version of its run by the pointer log"""
    vid = os.path.basename(os.path.dirname(R))
    with open(f'{os.path.dirname(os.path.dirname(R))}/POINTER_LOG.jsonl', 'a') as f:
        f.write(json.dumps(dict(utc=f'{vid[:4]}-{vid[4:6]}-{vid[6:8]}T01:00:00Z', to=vid)) + '\n')
    return R


def passed(old, rows):
    """(the version that a pass made of ``old`` with the page rows ``rows``, moved_labels' answer)"""
    root, d = os.path.dirname(os.path.dirname(old)), None
    if root.endswith(versions._suffix()):
        d = f'{root}/202612{max(int(x[6:8]) for x in os.listdir(root) if x[0] == "2") + 1:02d}T000000Z'
        os.makedirs(d)
    new = version('Run_P3SX', rows, of=old, d=d)
    moved = put(old, new)
    return pointed(new) if d else new, moved


def judged(R, *records, J=JV):
    """the reviewer's lines ``records`` on the pages of the version R"""
    with open(f'{R}/{J}/judgements.jsonl', 'a') as f:
        f.write(''.join(json.dumps(r) + '\n' for r in records))


def on_rows(R, J=JV):
    """{id: (verdict, the id it is a copy of, its line)} as the pages read the journal"""
    return {k: (r['judge_confidence'], r.get('carried_from_source'), r.get(GS.COPIED_LINE))
            for k, r in GS._latest_state(f'{R}/{J}/judgements.jsonl').items()}


def ambiguous(R, J=JV):
    """{id: [verdict]} of the pages that show the banner"""
    p = f'{R}/{J}/judgements.jsonl'
    return {k: sorted(v['judge_confidence'] for v in r['verdicts'])
            for k, r in GS._open_conflicts(p, GS._latest_state(p)).items() if r['verdicts']}


def test_labels_follow_their_rows():
    """each label shows on the row that holds most of its row's detections now, on a tie on each, and under no other id; one under an
    older name goes by its position; the copy is the label as it was given"""
    given_ = [label('J1000+1000', 'real', ts='2026-11-01T00:00:00Z', note_correction_ts='2026-12-02T00:00:00Z',
                    carried_from_run='Run_P3S4'),
              label('J1059+1000', 'uncertain', ra='165.0', dec='10.0', ts='2026-11-02T00:00:00Z'),
              label('J1200+1000', 'FP', 'bilobe', ts='2026-11-03T00:00:00Z'), label('J1300+1000', 'lean-real', ts='2026-11-04T00:00:00Z')]
    old = version('Run_P3SX', WAS, {JV: given_, FP_V: [label('J1000+1000', 'FP', ts='2026-11-05T00:00:00Z')]})
    new = version('Run_P3SX', NOW, of=old)
    moved = put(old, new, (JV, FP_V))
    assert on_rows(new) == {
        'J1000+1001': ('real', 'J1000+1000', 1), 'J1100+1000': ('uncertain', 'J1059+1000', 2),
        'J1200+1001': ('FP', 'J1200+1000', 3), 'J1200+1002': ('FP', 'J1200+1000', 3),
        'J1300+1001': ('lean-real', 'J1300+1000', 4)}, on_rows(new)
    assert on_rows(new, FP_V) == {'J1000+1001': ('FP', 'J1000+1000', 1)}, on_rows(new, FP_V)
    assert not moved['lost'] and not moved['off'] and not journals.moved_refusals(moved, ())
    r = GS._latest_state(f'{new}/{JV}/judgements.jsonl')
    assert [r['J1000+1001'].get(k) for k in ('ts', 'src_ra', 'src_dec', 'shared_detections', 'carried_from_run', 'note_correction_ts')] == [
        '2026-11-01T00:00:00Z', '150.0', '10.0', 'J1000+1000:1/1', None, None], r['J1000+1001']
    assert (r['J1300+1001']['shared_detections'], r['J1200+1001']['judge_fp_reason']) == ('J1300+1000:2/3', 'bilobe'), r
    text = journals.moved_text(moved)
    assert text[0].startswith(f'labels of {JV}: 4 belong to a page row of another id now, 5 copies under the ids of those rows; 2 of real '
                              'type: J1000+1000 -> J1000+1001 (real), J1300+1000 -> J1300+1001 (lean-real)'), text
    assert text[1] == f'labels of {JV}: the source of J1300+1000 (lean-real) is 2 page rows now. The label shows on J1300+1001 (2 of its 3 ' \
        'detections). Not on J1300+1000 (1 detection, RA 195.0000 Dec +10.0000 deg): was part of a source labeled real', text
    assert text[2] == f'labels of {JV}: 4 ids say nothing any more: they name no page row, or one of another source', text
    # the dry form: the same from the served version's journals and the catalogs the views will be made of
    dry = journals.moved_labels(old, f'{new}/none', (JV, FP_V), at=old, catalogs=lambda run, S: [f'{new}/source_catalogs_{S}'])
    assert journals.moved_text(dry) == text, journals.moved_text(dry)


def test_a_name_of_another_source():
    """names that change places, and a name that another source has now: a row shows the label of its own source or none, also in the
    passes after, when the name goes on to a third source or comes back"""
    X, Y, Z = 'J1000+1000', 'J1100+1000', 'J1200+1000'
    one = version('Run_P3SX', [row(X, A), row(Z, B_)], {JV: [label(X, 'real')]})
    two, _ = passed(one, [row(Y, A), row(X, B_)])
    assert on_rows(two) == {Y: ('real', X, 1)}, on_rows(two)
    three, _ = passed(two, [row(X, C1), row(Z, B_), row('J1000+1003', A)])
    assert on_rows(three) == {'J1000+1003': ('real', X, 1)}, on_rows(three)
    four, _ = passed(three, [row(X, A), row(Y, B_)])
    assert on_rows(four) == {X: ('real', X, 1)}, on_rows(four)
    one = version('Run_P3SX', [row(X, A), row(Y, B_)], {JV: [label(X, 'real'), label(Y, 'FP')]})
    two, moved = passed(one, [row(Y, A), row(X, B_)])
    assert on_rows(two) == {Y: ('real', X, 1), X: ('FP', Y, 2)} and not moved['conflicts'], on_rows(two)
    three, _ = passed(two, [row(X, A), row(Y, B_)])
    assert on_rows(three) == {X: ('real', X, 1), Y: ('FP', Y, 2)}, on_rows(three)


def test_a_label_taken_back_stays_so():
    """a label that was taken back on its row under a later name does not show again when the row is renamed, stays as it is, or has
    the label's first name again; a new label counts"""
    X, Y, Z = 'J1000+1000', 'J1100+1000', 'J1200+1000'
    one = version('Run_P3SX', [row(X, A)], {JV: [label(X, 'real', ra='150.0', dec='10.0')]})
    two, _ = passed(one, [row(Y, A)])
    judged(two, retract(Y))
    three, moved = passed(two, [row(Z, A)])
    assert on_rows(three) == {} and [(r['source_id'], r['action'], r['carried_as']) for r in moved['copies'][JV]] == [
        (Z, 'retract', 'retracted')], moved
    four, _ = passed(three, [row(Z, A)])
    five, _ = passed(four, [row(X, A)])
    assert on_rows(four) == on_rows(five) == {}, (on_rows(four), on_rows(five))
    judged(five, label(X, 'FP'))
    six, _ = passed(five, [row(Y, A)])
    assert list(on_rows(six)) == [Y] and on_rows(six)[Y][:2] == ('FP', X), on_rows(six)


def test_an_older_label_under_the_new_name():
    """a label of the row's earlier name that a later one replaced: it does not show when a part of the row has that name again, and
    does not hide that rows with different verdicts became one"""
    R, Y = 'J1200+1000', 'J1200+1004'
    old = version('Run_P3SX', [row(R, C1, C2, D1)], {JV: [label(Y, 'uncertain', ra='180.0', dec='10.0'), label(R, 'FP')]})
    for now, want in (([row(R, C1), row(Y, C2)], {R: 'FP', Y: 'FP'}), ([row(R, C1, C2), row(Y, D1)], {R: 'FP'})):
        new, _ = passed(old, now)
        assert {k: v[0] for k, v in on_rows(new).items()} == want, on_rows(new)
    old = version('Run_P3SX', [row(R, C1, C2), row('J1100+1000', B_)], {JV: [
        label(Y, 'uncertain', ra='180.0', dec='10.0'), label(R, 'real'), label('J1100+1000', 'FP')]})
    new, _ = passed(old, [row(Y, C1, C2, B_)])
    assert ambiguous(new) == {Y: ['FP', 'real']} and on_rows(new) == {}, (ambiguous(new), on_rows(new))


def test_the_row_of_most_detections():
    """a row that holds the fewer of a labeled row's detections shows nothing"""
    old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real'), label('J1300+1000', 'FP')]})
    new, _ = passed(old, [row('J1100+1000', A), row('J1100+1003', B_), row('J1300+1001', D1, D2), row('J1300+1002', D3)])
    assert on_rows(new) == {'J1100+1000': ('real', 'J1000+1000', 1), 'J1300+1001': ('FP', 'J1300+1000', 2)}, on_rows(new)


def test_a_row_that_comes_back():
    """a label that no served row shows goes to the row of the new version at its position, if that is one and held no detection of the
    pages before; else it keeps its line and is reported"""
    given_ = [label('J0959+1000', 'real', ra='150.0', dec='10.0'), label('J1700+1000', 'FP', ra='255.0', dec='10.0')]
    old = version('Run_P3SX', WAS[1:], {JV: given_})
    new, moved = passed(old, NOW)
    assert on_rows(new) == {'J1000+1001': ('real', 'J0959+1000', 1), 'J1700+1000': ('FP', None, None)}, on_rows(new)
    assert not moved['lost'] and [x['id'] for x in moved['off']] == ['J1700+1000'], moved
    E2 = det(8, 150.0, night='2025-01-09')
    for beside in (row('J1000+1002', E2), row('J1000+1000', A, B_)):     # a second row there; a row that was there under another name
        old = version('Run_P3SX', [row('J1100+1000', B_)], {JV: given_})
        new, moved = passed(old, [row('J1000+1001', A), beside] if beside[7] == [E2] else [beside])
        assert set(on_rows(new)) == {'J0959+1000', 'J1700+1000'} and not moved['copies'], (on_rows(new), moved)
        assert [x['id'] for x in moved['off']] == ['J0959+1000', 'J1700+1000'], moved


def test_a_label_near_rows_that_could_each_be_its_source():
    """a label put by its position alone (1.8 arcmin from a served row) is not copied when that row is several now, and a later pass
    puts it nowhere either; with the row's own coordinate it is that row's, and goes to each. The position alone needs a chance
    coincidence of at most serve.LABEL_CHANCE_MAX"""
    split = [row('J1200+1001', C1), row('J1200+1002', C2)]
    for ra, want in (('180.03', []), ('180.0', ['J1200+1001', 'J1200+1002'])):
        old = version('Run_P3SX', WAS, {JV: [label('J1159+1000', 'real', ra=ra, dec='10.0')]})
        new, moved = passed(old, split)
        assert [k for k in on_rows(new) if k != 'J1159+1000'] == want and [x['id'] for x in moved['off']] == [
            x for x in ['J1159+1000'] if not want], (on_rows(new), moved)
        assert passed(old, [row('J1200+1001', C1, C2)])[1]['off'] == []
    # by the detections it was given on, in the version before, which had a row of its name: to each
    first = served_first([row('J1200+1000', C1, C2)], {JV: [label('J1200+1000', 'real', ra='180.0', dec='10.0')]})
    d = f'{os.path.dirname(os.path.dirname(first))}/20261202T000000Z'
    os.makedirs(d)
    here = 'J1200+1005', 'J1200+1005', '23MHz', 180.03, 10.0, 60.0, 8.0, [C1, C2]      # (the position it shows is another now)
    old = version('Run_P3SX', [here], {JV: [label('J1200+1000', 'real', ra='180.0', dec='10.0')]}, d=d)
    assert set(on_rows(passed(pointed(old), split)[0])) == {'J1200+1001', 'J1200+1002'}
    S, near = GS._cfg().serve, label('J1159+1000', 'real', ra='180.03', dec='10.0')
    was, new = S.LABEL_CHANCE_MAX, version('Run_P3SX', [row('J1000+1000', A)], {JV: [near]})
    try:
        for S.LABEL_CHANCE_MAX, want in ((was, {'J1200+1001'}), (0.0, {'J1159+1000'})):      # (0: the grouping's test alone passes)
            assert set(on_rows(passed(new, [row('J1000+1000', A), row('J1200+1001', C1)])[0])) == want, want
    finally:
        S.LABEL_CHANCE_MAX = was


def test_the_later_label_of_a_row():
    """two labels of one row's detections, one under its id and one under the name it had in the version before: the later one counts"""
    mine, other = label('J1000+1000', 'FP'), label('J0959+1000', 'real', ra='150.0', dec='10.0')
    for labels, want in (([mine, other], ('real', 'J0959+1000', 2)), ([other, mine], ('FP', 'J1000+1000', 2))):
        new, moved = passed(named_before([row('J0959+1000', A)], WAS, labels), NOW)
        assert on_rows(new) == {'J1000+1001': want} and not moved['lost'] + moved['off'], on_rows(new)


def test_a_label_at_the_position_of_a_labeled_row():
    """a label under an id of no row that lies at the position of a row with a label of its own never takes its place: a later one, or
    one of real type beside none of real type, is reported by name and kept: no page row shows it, so none is lost; an older one is
    ended"""
    X, Y = 'J1000+1000', 'J1000+1001'                      # (X is called Y in the next version)
    park, back = f'{Y} (no page row, line %d)', dict(retract(X), ts='2026-12-02T00:00:00Z')

    def beside(verdict):
        return label(Y, verdict, ra='150.0', dec='10.0')
    for own, other, first, kept in (
            ([label(X, 'FP')], 'real', False, True), ([label(X, 'FP')], 'uncertain', False, True),
            ([label(X, 'real')], 'FP', False, True), ([label(X, 'lean-real')], 'real', False, True),
            ([label(X, 'FP')], 'real', True, True), ([label(X, 'FP')], 'uncertain', True, False),
            ([label(X, 'real')], 'lean-real', True, False),
            ([label(X, 'FP'), back], 'real', True, True), ([label(X, 'FP'), back], 'uncertain', True, False)):
        what = [r.get('judge_confidence') for r in own], other, first
        old = version('Run_P3SX', WAS, {JV: [beside(other)] * first + own + [beside(other)] * (not first)})
        new, moved = passed(old, NOW)
        own_line, line = len(own) + first, 1 if first else len(own) + 1
        want = {} if own[-1] is back else {Y: (own[0]['judge_confidence'], X, own_line)}
        assert on_rows(new) == {**want, **({park % line: (other, Y, line)} if kept else {})}, (what, on_rows(new))
        named = moved['off']
        assert [(x['id'], x['row']) for x in named] == [(Y, '')] * kept and not moved['lost'], (what, moved)
        why = f'it lies at the position of the page row {X}, which shows ' + (
            f'its own label {own[0]["judge_confidence"]}' if want else 'nothing, its own label was taken back later')
        assert all(x['why'] == why for x in named), (what, named)
        assert (why in '\n'.join(journals.moved_text(moved))) == kept, (what, journals.moved_text(moved))
    # taken back before the other was given: the row has no label of its own
    old = version('Run_P3SX', WAS, {JV: [label(X, 'FP'), back, beside('real')]})
    assert on_rows(passed(old, NOW)[0]) == {Y: ('real', None, None)}


def test_an_approval_of_the_other_stokes():
    """rows of one id in Stokes I and V that both leave: the approval of the one does not let the label of the other go"""
    I_, J, sid = ('ID_05h_2025-01-01_23MHz_0001', 150.0, 10.0), 'judgements_I', 'J1000+1000'
    old = version('Run_P3SX', WAS, {JV: [label(sid, 'real')], J: [label(sid, 'real')]})
    catalogs(f'{old}/source_catalogs_I', [row(sid, I_)], 'identity_id')
    new = version('Run_P3SX', NOW[2:], of=old)
    catalogs(f'{new}/source_catalogs_I', [row('J1100+1000', (I_[0], 165.0, 10.0))], 'identity_id')
    moved = journals.moved_labels(old, new, (J, JV))
    assert [(x['journal'], x['row']) for x in moved['lost']] == [(J, sid), (JV, sid)], moved['lost']
    for S, other in (('V', J), ('I', JV)):
        bad = journals.moved_refusals(moved, {f'judgements_{S}:{sid}': ('R-TEST', None)})
        assert len(bad) == 1 and f'{sid} (real, {other}): ' in bad[0], (S, bad)


def test_a_corrected_note_given_during_a_pass():
    """the reviewer's label repeated with its note corrected, from a carried copy of it, is a line of theirs: given on the served version
    after the next one took its journals, it goes there, and the next name of the row shows that note"""
    old, _ = passed(version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real')]}), NOW)
    new = version('Run_P3SX', [row('J1000+1002', A)], of=old)
    note = dict(json.loads(journal(old).splitlines()[-1]), judge_note='seen again', note_correction_ts='2026-12-02T00:00:00Z')
    assert note['carried_ts'] and note['source_id'] == 'J1000+1001', note
    judged(old, note)
    assert journals.lacking(old, new, (JV,))
    moved = journals.moved_labels(old, new, (JV,))
    assert moved['given'] == {JV: [json.dumps(note)]}, moved['given']
    journals.write_moved(new, moved)
    r = GS._latest_state(f'{new}/{JV}/judgements.jsonl')
    assert list(r) == ['J1000+1002'] and r['J1000+1002']['judge_note'] == 'seen again' and not journals.lacking(old, new, (JV,)), r


def test_the_dry_form():
    """the dry form of a publish: a label "real" whose row disappears refuses until it is approved; the parts of a labeled source are
    printed with it"""
    from exopipe.phase3.lib.serve import deep
    old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real'), label('J1300+1000', 'real')]})
    W = f'{tempfile.mkdtemp(dir=TOP)}/work'
    catalogs(f'{W}/source_catalogs_V_wb', NOW[1:], 'identity_id')
    real = versions.served, versions.work_path
    versions.served, versions.work_path = lambda U: argparse.Namespace(run=old), lambda U: W
    try:
        for keys, says in (((), 'not approved'), ((f'{JV}:J1000+1000',), 'approved to leave (R-TEST)')):
            with may_go('P3SX', *keys):
                lines = deep.labels_describe('U', 'Run_P3SX')
            text = '\n'.join(lines)
            assert text.count(says) == (1 if keys else 2) and ('WOULD REFUSE THE SWITCH' in lines[0]) == (not keys) \
                and ('approved to leave' in text) == bool(keys), (keys, lines)
            assert 'Not on J1300+1000 (1 detection, RA 195.0000 Dec +10.0000 deg): was part of a source labeled real' in text, lines
        with open(f'{old}/{JV}/judgements.jsonl', 'a') as f:                     # a page is writing its line, or was stopped then
            f.write('{"action": "classi')
        lines = deep.labels_describe('U', 'Run_P3SX')
        assert len(lines) == 1 and 'WOULD REFUSE THE SWITCH' in lines[0] and 'line 3 (the last): not a whole record' in lines[0], lines
    finally:
        versions.served, versions.work_path = real


def test_the_parts_of_a_labeled_source():
    """a source labeled real that is several rows now: the report names every other row that holds a detection of it, with their number,
    its position and what it shows; also after two labeled rows became one that comes apart again, and on the way back"""
    R, P, Q = 'J1300+1000', 'J1300+1001', 'J1300+1002'
    D3_ = 'VD_05h_2025-01-07_23MHz_0007', 195.02, 10.0

    def parts(moved):
        return [(x['id'], x['label'], x['of'], x['kept'], [(*y[:2], round(y[2], 3), *y[3:]) for y in x['parts']]) for x in moved['parts']]
    old = version('Run_P3SX', [row(R, D1, D2, D3_), row('J1000+1000', A, B_, C1)], {JV: [label(R, 'real'), label('J1000+1000', 'FP')]})
    new, moved = passed(old, [row(P, D1, D2), row(Q, D3_), row('J1000+1000', A, B_), row('J1200+1000', C1)])      # (the FP: named nowhere)
    assert parts(moved) == [(R, 'real', 3, {P: 2}, [(Q, 1, 195.02, 10.0, '')])], moved['parts']
    assert not journals.moved_refusals(moved, ()) and not moved['off'], moved
    assert parts(passed(new, [row(P, D1, D2), row(Q, D3_)])[1]) == []                                          # said once
    # two labeled rows are one and come apart: the part without a label is named; so is one that has another label
    old = version('Run_P3SX', [row(P, D1, D2), row(Q, D3_)], {JV: [label(P, 'real'), label(Q, 'lean-real')]})
    one, moved = passed(old, [row(R, D1, D2, D3_)])
    assert ambiguous(one) == {R: ['lean-real', 'real']} and not moved['parts'], moved
    judged(one, label(R, 'probably-real'))
    two, moved = passed(one, [row(P, D1, D2), row(Q, D3_, A)])
    assert parts(moved) == [(R, 'probably-real', 3, {P: 2}, [(Q, 1, 195.02, 10.0, '')])], moved['parts']
    old = version('Run_P3SX', [row(R, D1, D2, D3_), row('J1000+1000', A)], {JV: [label(R, 'real'), label('J1000+1000', 'FP')]})
    new, moved = passed(old, [row(P, D1, D2), row(Q, D3_, A)])
    assert parts(moved) == [(R, 'real', 3, {P: 2}, [(Q, 1, 195.02, 10.0, 'FP')])], moved['parts']
    assert any(x.endswith(f'Not on {Q} (1 detection, RA 195.0200 Dec +10.0000 deg, shows FP): was part of a source labeled real')
               for x in journals.moved_text(moved)), journals.moved_text(moved)
    # the way back: a label of real type given on a row whose detections are two rows of the version before
    old = version('Run_P3SX', [row(P, D1, D2), row(Q, D3_)], {JV: [label('J1000+1000', 'FP')]})
    new, _ = passed(old, [row(R, D1, D2, D3_)])
    judged(new, label(R, 'real'))
    moved = gone_back(old, [new])
    assert parts(moved) == [(R, 'real', 3, {P: 2}, [(Q, 1, 195.02, 10.0, '')])] and on_rows(old)[P][0] == 'real', moved
    assert any('was part of a source labeled real' in x for x in journals.moved_text(moved, back=True))
    # not when a label given on a later version has replaced it
    old = served_first([row(P, D1, D2), row(Q, D3_)], {JV: [label('J1000+1000', 'FP')]})
    two, _ = passed(old, [row(R, D1, D2, D3_)])
    judged(two, label(R, 'real'))
    three, _ = passed(two, [row(R, D1, D2, D3_)])
    judged(three, label(R, 'uncertain'))
    assert not gone_back(old, [two, three])['parts'] and on_rows(old)[P][0] == 'uncertain', on_rows(old)


def test_a_line_sent_twice():
    """the reviewer's line twice, sent within one second: the number of the last one names it in the carried lines and in the id of a
    parked label, as the check of the carried lines reads it"""
    X, Y, Z, twice = 'J1000+1000', 'J1100+1000', 'J1000+1001', [label('J1000+1000', 'FP')] * 2
    old = version('Run_P3SX', [row(X, A), row(Y, B_)], {JV: twice + [label(Y, 'uncertain')]})
    new, _ = passed(old, [row(X, B_)])                     # its row leaves, and its id names another source
    assert on_rows(new) == {f'{X} (no page row, line 2)': ('FP', X, 2), X: ('uncertain', Y, 3)}, on_rows(new)
    last, moved = passed(new, [row(X, B_)])
    assert journal(last) == journal(new) and [x['id'] for x in moved['off']] == [f'{X} (no page row, line 2)'], moved
    new, _ = passed(old, [row(Z, A), row(Y, B_)])
    assert on_rows(new) == {Z: ('FP', X, 2), Y: ('uncertain', None, None)}, on_rows(new)
    judged(new, *[label(Z, 'real')] * 2)
    gone_back(old, [new])
    assert on_rows(old)[X] == ('real', Z, 4), on_rows(old)       # (brought once)


def test_a_line_that_is_not_whole():
    """a label file whose last line is cut off: a pass, the way back and the served-removals gate refuse, naming the file and the line;
    nothing is written"""
    for J, name in ((JV, 'judgements.jsonl'), (JV, GS.MERGE_CONFLICTS)):
        old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real')]})
        new, _ = passed(old, NOW)
        judged(new, label('J1000+1001', 'FP'))
        for cut, ask in ((old, lambda: journals.moved_labels(old, new, (JV,))), (new, lambda: journals.moved_labels(old, new, (JV,))),
                         (new, lambda: journals.returned_labels(old, [new], (JV,))), (old, lambda: journals.returned_labels(old, [new], (JV,))),
                         (old, lambda: PL.labels(old, journals.deep_catalogs))):
            path = f'{cut}/{J}/{name}'
            before = journals._lines(path)
            with open(path, 'a') as f:
                f.write('{"action": "classify", "sco')
            try:
                ask()
            except Refusal as e:
                assert f'{path}, line {len(before) + 1} (the last): not a whole record' in str(e) and 'nothing was written' in str(e), e
            else:
                raise AssertionError(f'not refused: {path}')
            assert journals.lacking(new, old, (JV,)), 'the question whether a label was given since needs no whole last line'
            assert journals._lines(path) == before + ['{"action": "classify", "sco']
            with open(path, 'w') as f:
                f.write(''.join(x + '\n' for x in before))


def test_labels_through_two_passes():
    """a second pass: a copy goes on as the label it repeats, by its id and line; a label given on a copy's row since is the row's"""
    old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real'), label('J1200+1000', 'FP'), label('J1300+1000', 'lean-real')]})
    new, _ = passed(old, NOW)
    judged(new, label('J1200+1001', 'probably-real'))
    n = len(journal(new).splitlines())
    last, _ = passed(new, [row('J1000+1002', A), row('J1200+1003', C1), row('J1200+1002', C2), row('J1300+1000', D1, D2),
                           row('J1300+1003', D3)])
    assert on_rows(last) == {'J1000+1002': ('real', 'J1000+1000', 1), 'J1200+1003': ('probably-real', 'J1200+1001', n),
                             'J1200+1002': ('FP', 'J1200+1000', 2), 'J1300+1000': ('lean-real', 'J1300+1000', 3)}, on_rows(last)


def test_a_label_as_old_as_it_was_given():
    """which of two labels of one source is the later: a copy counts from the line of the label it repeats, and a label repeated with its
    note corrected from the line it was given on; the copy of that names the line that says it now"""
    first, later = label('J1000+1000', 'FP'), label('J0959+1000', 'real', ra='150.0', dec='10.0')
    copy = dict(first, source_id='J1000+1001', carried_from_source='J1000+1000', carried_ts='2026-12-20T00:00:00Z', **{GS.COPIED_LINE: 1})
    old = named_before([row('J0959+1000', A)], NOW, [first, later, copy])
    new, _ = passed(old, [row('J1000+1002', A), row('J1100+1000', B_)])
    assert on_rows(new)['J1000+1002'] == ('real', 'J0959+1000', 2), on_rows(new)
    note = dict(first, judge_note='seen again', note_correction_ts='2026-12-02T00:00:00Z')
    old = named_before([row('J0959+1000', A)], WAS, [first, later, note])
    new, _ = passed(old, NOW)
    assert on_rows(new) == {'J1000+1001': ('real', 'J0959+1000', 2)}, on_rows(new)
    old = version('Run_P3SX', WAS, {JV: [first, label('J1100+1000', 'FP'), note]})
    new, _ = passed(old, NOW)
    assert on_rows(new) == {'J1000+1001': ('FP', 'J1000+1000', 3), 'J1100+1000': ('FP', None, None)}, on_rows(new)
    assert GS._latest_state(f'{new}/{JV}/judgements.jsonl')['J1000+1001']['judge_note'] == 'seen again'


def test_a_label_without_a_row_is_parked():
    """a label whose row left while another source has its name now: kept under an id of its own that is made of the reviewer's id and
    line, the same through further passes, reported by name in each; it shows again when its source returns, by the detections it was
    given on, unless that row shows a later label, a later retraction or labels that disagree"""
    X, Y, park = 'J1000+1000', 'J1100+1000', 'J1000+1000 (no page row, line 1)'
    one = served_first([row(X, A), row(Y, B_)], {JV: [label(X, 'real', ra='150.0', dec='10.0'), label(Y, 'FP')]})
    two, moved = passed(one, [row(X, B_)])
    assert on_rows(two) == {park: ('real', X, 1), X: ('FP', Y, 2)}, on_rows(two)
    r = moved['copies'][JV][1]
    assert (r['source_id'], r['last_page'], r['src_ra'], r['carried_from_source'], r[GS.COPIED_LINE]) == (park, X, '150.0', X, 1), r
    assert any(x.endswith(f'its id names another source\'s row: kept as {park}') for x in journals.moved_text(moved)), moved
    for rows in ([row(X, B_)], [row(Y, B_)], [row(X, B_), row(Y, C1)]):
        n = len(journal(two).splitlines())
        two, moved = passed(two, rows)
        assert on_rows(two)[park] == ('real', X, 1) and [x['id'] for x in moved['off']] == [park], (on_rows(two), moved)
        assert not any(park == r['source_id'] for r in moved['copies'].get(JV, [])) and '(no page row, line 1) (no' not in journal(two), n
    back, moved = passed(two, [row('J1000+1005', A), row(Y, B_)])
    assert on_rows(back) == {'J1000+1005': ('real', X, 1), Y: ('FP', Y, 2)} and not moved['off'], on_rows(back)


def test_a_parked_label_has_the_place_of_its_last_row():
    """a label whose row got a new name and a new position, and left then: it comes back by the detections of that row, also where its
    position alone would leave two rows to choose from"""
    X, Y, Z = 'J1000+1000', 'J1100+1000', 'J1200+1000'
    A2, near = det(8, 150.02, night='2025-01-09'), det(9, 150.03, night='2025-01-10')
    one = served_first([row(X, A)], {JV: [label(X, 'real', ra='150.0', dec='10.0')]})
    two, _ = passed(one, [row(Y, A2, A)])
    three, moved = passed(two, [row(Y, B_)])
    r = [r for r in moved['copies'][JV] if GS.is_parked(r['source_id'])][0]
    assert (r['last_page'], float(r['src_ra']), r['carried_from_source']) == (Y, 150.02, X), r
    four, moved = passed(three, [row(Z, A), row('J1300+1000', near)])
    assert on_rows(four) == {Z: ('real', X, 1)} and not moved['off'], (on_rows(four), moved)


def test_a_parked_label_and_the_row_that_holds_its_detections():
    """a parked label does not come back onto a row that holds detections of another source too: reported with the numbers. Onto a
    part of its source it does, unless what that part shows is later or AMBIGUOUS"""
    X, Y, Z, W_ = 'J1200+1000', 'J1100+1000', 'J1300+1000', 'J1200+1005'
    real, park = label(X, 'real', ra='180.0', dec='10.0'), X + ' (no page row, line %d)'

    def parked(labels, n):
        """X's row left; then a row of the detections of the other labeled ones holds one of its two detections too"""
        one = served_first([row(X, C1, C2), row(Y, B_), row(Z, D1)], {JV: labels})
        two, _ = passed(one, [row(X, B_, D1)])
        three, moved = passed(two, [row(X, B_, D1, C1)])
        assert on_rows(three)[park % n] == ('real', X, n) and [(x['id'], x['why']) for x in moved['off']] == [
            (park % n, f'the page row {X} holds 1/2 of its detections and 2 that other page rows showed before')], (on_rows(three), moved)
        assert any(f'{park % n} (real: the page row {X} holds 1' in x for x in journals.moved_text(moved)), journals.moved_text(moved)
        return three
    three = parked([real, label(Y, 'FP')], 1)
    judged(three, label(X, 'uncertain'))
    back, moved = passed(three, [row(W_, C1)])             # that row's label is the later one
    assert on_rows(back)[park % 1] == ('real', X, 1) and on_rows(back)[W_][0] == 'uncertain', on_rows(back)
    assert [x['id'] for x in moved['off']] == [park % 1] and not ambiguous(back), moved
    judged(three, retract(X))
    back, moved = passed(three, [row(W_, C1)])
    assert on_rows(back) == {park % 1: ('real', X, 1)} and [x['id'] for x in moved['off']] == [park % 1], on_rows(back)
    # the later of the two is the parked one: the row's label and it disagree
    back, moved = passed(parked([label(Y, 'FP'), real], 2), [row(W_, C1)])
    assert ambiguous(back) == {W_: ['FP', 'real']} and not moved['off'] and on_rows(back) == {}, (ambiguous(back), moved)
    # and no parked label settles, or is added to, rows that disagree
    back, moved = passed(parked([label(Y, 'FP'), label(Z, 'uncertain'), real], 3), [row(W_, C1)])
    assert ambiguous(back) == {W_: ['FP', 'uncertain']} and [x['id'] for x in moved['off']] == [park % 3], (ambiguous(back), moved)
    # its source again, all of it or a part, with a detection that no version has shown before: a new night takes no label away
    one = served_first([row(X, C1, C2), row(Y, B_)], {JV: [real]})
    two, _ = passed(one, [row(X, B_)])
    for back_, n in ((row(W_, C1, C2, D1), 2), (row(W_, C1, D1), 1)):
        last, moved = passed(two, [back_])
        assert on_rows(last) == {W_: ('real', X, 1)} and not moved['off'] and GS._latest_state(f'{last}/{JV}/judgements.jsonl')[W_][
            'shared_detections'] == f'{park % 1}:{n}/2', (on_rows(last), moved)
    # ... but one that another source showed, in the version served or in an earlier one, does
    for back_ in (row(W_, C1, C2, B_), row(W_, C1, C2, D1, B_)):
        last, moved = passed(two, [back_])
        assert on_rows(last)[park % 1] == ('real', X, 1) and W_ not in on_rows(last) and moved['off'][0]['why'] == (
            f'the page row {W_} holds 2/2 of its detections and 1 that other page rows showed before'), (on_rows(last), moved)
    three, _ = passed(two, [row('J1500+1000', D2)])
    last, moved = passed(three, [row(W_, C1, C2, B_)])
    assert on_rows(last) == {park % 1: ('real', X, 1)} and 'and 1 that other page rows showed before' in moved['off'][0]['why'], moved


def test_a_source_that_comes_back_under_its_own_name():
    """a source that left and is back with its detections and one of a new night shows its label again, under its own old name too"""
    X, Y = 'J1300+1000', 'J1100+1000'
    one = served_first([row(X, D1, D2, D3), row(Y, B_)], {JV: [label(X, 'real', ra='195.0', dec='10.0')]})
    two, moved = passed(one, [row(Y, B_)])
    assert on_rows(two) == {X: ('real', None, None)} and [x['row'] for x in moved['lost']] == [X], (on_rows(two), moved)
    for name in (X, 'J1300+1001'):
        new, moved = passed(two, [row(Y, B_), row(name, D1, D2, D3, det(9, 195.0, night='2025-01-09'))])
        assert {k: v[0] for k, v in on_rows(new).items()} == {name: 'real'} and not moved['off'] + moved['lost'], (on_rows(new), moved)


def test_labels_without_a_row_that_disagree():
    """a row that shows labels that disagree, and leaves: they are kept together, under the lines of both"""
    one = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real', ts='2026-11-01T00:00:00Z'),
                                         label('J1100+1000', 'FP', ts='2026-11-02T00:00:00Z')]})
    two, _ = passed(one, [row('J1000+1000', A, B_), row('J1200+1000', C1)])
    three, moved = passed(two, [row('J1000+1000', C1)])
    park = 'J1100+1000 (no page row, line 1, 2)'
    assert ambiguous(three) == {park: ['FP', 'real']} and GS.is_parked(park) and on_rows(three) == {}, (ambiguous(three), on_rows(three))
    assert [(x['id'], x['label']) for x in moved['lost']] == [('J1000+1000', 'real|FP')], moved
    four, moved = passed(three, [row('J1200+1000', C1)])
    assert ambiguous(four) == {park: ['FP', 'real']} and [x['id'] for x in moved['off']] == [park], (ambiguous(four), moved)
    from exopipe.phase3.lib.serve import page_labels as PL              # it is no label of a page row that the gate has to ask about
    assert ambiguous(two) and {x.row for x in PL.labels(two, journals.deep_catalogs, journals.deep_positions)} == {'J1000+1000'}
    assert PL.labels(three, journals.deep_catalogs, journals.deep_positions) == [], three


def test_the_gates_placing_only_at_the_first_pass():
    """a label that no row has the id of, near a row that was on the pages before: a version that no pass has made shows it on that row,
    by the rule of the served-removals gate; after a pass it has no row, and stays so"""
    far = label('J1059+1000', 'uncertain', ra='165.0', dec='10.0')
    old = version('Run_P3SX', WAS, {JV: [far]})
    assert not journals._been_through(old)
    new, moved = passed(old, NOW)
    assert journals._been_through(new) and on_rows(new) == {'J1100+1000': ('uncertain', 'J1059+1000', 1)}, on_rows(new)
    judged(new, dict(far, source_id='J1058+1000'))
    last, moved = passed(new, NOW)
    assert set(on_rows(last)) == {'J1100+1000', 'J1058+1000'} and [x['id'] for x in moved['off']] == ['J1058+1000'], on_rows(last)
    # the row that the gate finds leaves: the label keeps its line, and is asked about by the name of the row
    old = version('Run_P3SX', WAS, {JV: [dict(far, judge_confidence='real')]})
    new, moved = passed(old, [NOW[0]])
    assert [(x['id'], x['row']) for x in moved['lost']] == [('J1059+1000', 'J1100+1000')] and not moved['copies'], moved


def test_rows_that_became_one():
    """rows with different verdicts that are one row now: the row shows both (AMBIGUOUS), no copy; with one verdict a copy of the
    later label"""
    one = [row('J1050+1000', A, B_)]
    old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real'), label('J1100+1000', 'FP')]})
    new, moved = passed(old, one)
    assert on_rows(new) == {} and not journals.moved_refusals(moved, ()), moved
    assert ambiguous(new) == {'J1050+1000': ['FP', 'real']}, ambiguous(new)
    assert any('J1050+1000 is AMBIGUOUS, its labels disagree: J1000+1000 real, J1100+1000 FP' in x for x in journals.moved_text(moved))
    # a second pass renames the row, a third splits it: its conflict goes with it, and with each half
    last, moved = passed(new, [row('J1051+1000', A, B_)])
    assert ambiguous(last) == {'J1051+1000': ['FP', 'real']}, ambiguous(last)
    split, moved = passed(last, [row('J1050+1000', A), row('J1052+1000', B_)])
    assert ambiguous(split) == {'J1050+1000': ['FP', 'real'], 'J1052+1000': ['FP', 'real']}, ambiguous(split)
    # a label settles it; taken back in a later version, the page shows nothing: the verdicts were replaced by it
    judged(last, label('J1051+1000', 'uncertain'))
    after, _ = passed(last, [row('J1051+1000', A, B_)])
    assert on_rows(after)['J1051+1000'][0] == 'uncertain' and not ambiguous(after), ambiguous(after)
    judged(after, retract('J1051+1000'))
    assert not ambiguous(after) and not on_rows(after)
    # a conflict of one verdict, given twice, stays one; and a retraction does not take the label of the other row away
    same = [dict(judge_confidence='FP', judge_fp_reason='', judge_fp_reason_2='', source=s, ts=t) for s, t in (('J1', '1'), ('J2', '2'))]
    old = version('Run_P3SX', WAS, {JV: [label('J1100+1000', 'FP')]})
    with open(f'{old}/{JV}/{GS.MERGE_CONFLICTS}', 'w') as f:
        f.write(json.dumps(dict(source_id='J1000+1000', group_identity_id='', verdicts=same)) + '\n')
    assert ambiguous(passed(old, one)[0]) == {'J1050+1000': ['FP', 'FP', 'FP']}
    old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real'), label('J1100+1000', 'FP'), retract('J1100+1000')]})
    assert on_rows(passed(old, one)[0]) == {'J1050+1000': ('real', 'J1000+1000', 1)}
    # also when the row shows one of them under its own id
    old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'FP'), label('J1300+1000', 'real')]})
    kept, moved = passed(old, [row('J1300+1001', D1, D2), row('J1300+1000', D3, A)])
    assert not ambiguous(kept) and on_rows(kept) == {'J1300+1001': ('real', 'J1300+1000', 2),
                                                     'J1300+1000': ('FP', 'J1000+1000', 1)}, on_rows(kept)
    old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'FP'), label('J1300+1000', 'real')]})
    kept, moved = passed(old, [row('J1300+1000', D1, D2, D3, A)])
    assert ambiguous(kept) == {'J1300+1000': ['FP', 'real']}, (ambiguous(kept), moved)
    old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'FP'), label('J1100+1000', 'FP')]})
    new, _ = passed(old, one)
    assert on_rows(new) == {'J1050+1000': ('FP', 'J1100+1000', 2)}, on_rows(new)


def test_a_real_label_without_a_row():
    """a label "real" whose row has no successor refuses, by name, unless it is approved and was there when that was asked; one of
    another verdict, lean-real and probably-real too, and one that had no row before, are reported"""
    old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real'), label('J1100+1000', 'FP'), label('J1700+1000', 'lean-real')]})
    new, moved = passed(old, NOW[2:])
    why = journals.moved_refusals(moved, ())
    assert len(why) == 1 and why[0].startswith(f'J1000+1000 (real, {JV}): no page row'), why
    ok = {f'{JV}:J1000+1000': ('R-TEST', None)}
    assert not journals.moved_refusals(moved, ok) and not journals.moved_refusals(moved, ok, known=moved)
    for other in ('V/23MHz:J1000+1000', f'{JV}:J1100+1000', 'judgements_I:J1000+1000'):
        assert journals.moved_refusals(moved, {other: ('R-TEST', None)}) == why, other
    late = journals.moved_refusals(moved, ok, known=dict(moved, lost=[]))
    # one stored under an older name: its approval names the page row that shows it, as the gate's does (served_removals.judge)
    under = version('Run_P3SX', WAS, {JV: [label('J0959+1000', 'real', ra='150.0', dec='10.0')]})
    _new, moved_ = passed(under, NOW[2:])
    assert [(x['id'], x['row']) for x in moved_['lost']] == [('J0959+1000', 'J1000+1000')], moved_['lost']
    assert not journals.moved_refusals(moved_, ok) and len(journals.moved_refusals(moved_, {f'{JV}:J0959+1000': ('R-TEST', None)})) == 1, moved_
    assert len(late) == 1 and 'approved before this label was given' in late[0], late
    text = '\n'.join(journals.moved_text(moved))
    assert '1 of rows that leave the pages: 1 FP; J1100+1000' in text, text
    assert '1 shown by no page row before either: 1 lean-real; J1700+1000 (lean-real)' in text, text
    for conf in SOFT:
        _new, moved = passed(version('Run_P3SX', WAS, {JV: [label('J1000+1000', conf)]}), NOW[2:])
        assert not moved['lost'] and not journals.moved_refusals(moved, ()) and f'1 of rows that leave the pages: 1 {conf}; J1000+1000 ({conf})' \
            in '\n'.join(journals.moved_text(moved)), (conf, moved)
    os.rename(f'{old}/{JV}', f'{old}/judgements_other')
    try:
        journals.moved_labels(old, new, ('judgements_other',))
    except Refusal as e:
        assert 'gives no Stokes' in str(e), e
    else:
        raise AssertionError('a journal of no known Stokes was not refused')


def gone_back(run, served):
    """the lines of returned_labels written to ``run``: no line changes, the reviewer's come first and as they are, a second run adds
    nothing. Returns its answer."""
    before = journal(run)
    moved = journals.returned_labels(run, served, (JV,))
    journals.write_moved(run, moved)
    text = journal(run)
    given = moved['given'].get(JV, [])
    assert text.startswith(before) and text[len(before):].splitlines()[:len(given)] == given, text
    assert ST.copies_repeat_their_line(f'{run}/{JV}/judgements.jsonl')[0]
    again = journals.returned_labels(run, served, (JV,))
    assert not any(again[k] for k in ('given', 'given_conflicts', 'copies', 'conflicts')), again
    return moved


def test_the_way_back_of_an_in_place_pass():
    """an earlier version served again shows what it showed, but for the sources the reviewer wrote about since: their labels and
    retractions go to its rows of the same detections; what the pass wrote stays behind"""
    X, Y, Z = 'J1000+1000', 'J1100+1000', 'J1200+1000'

    def world():
        old = version('Run_P3SX', [row(X, A), row(Y, B_), row(Z, C1)], {JV: [label(X, 'real'), label(Y, 'FP')]})
        return old, passed(old, [row(Y, A), row(X, B_), row(Z, C1)])[0]      # X and Y change places
    old, new = world()
    was, moved = journal(old), gone_back(old, [new])
    assert journal(old) == was and moved == journals._nothing(), moved      # nothing written since: nothing to bring
    judged(new, label(Y, 'FP', 'bilobe'))                                   # A, whose name is X in the version before
    gone_back(old, [new])
    assert {k: v[0] for k, v in on_rows(old).items()} == {X: 'FP', Y: 'FP'}, on_rows(old)
    assert GS._latest_state(f'{old}/{JV}/judgements.jsonl')[Y].get('judge_fp_reason') == '', 'Y shows the label of X'
    old, new = world()
    judged(new, retract(X), label(Z, 'uncertain'))                          # B_'s label taken back; one on a row of the same name
    moved = gone_back(old, [new])
    assert {k: v[0] for k, v in on_rows(old).items()} == {X: 'real', Z: 'uncertain'}, on_rows(old)
    assert [len(x) for x in journals._files(old, JV)[1:]] == [1] and moved['conflicts'][JV][0]['brought'] == [[3, 4], [1, 0]], moved
    # the next pass goes on from there
    last, _ = passed(old, [row('J1000+1007', A), row(X, B_), row(Y, C1)])
    assert {k: v[0] for k, v in on_rows(last).items()} == {'J1000+1007': 'real', Y: 'uncertain'}, on_rows(last)


def test_the_banner_of_labels_that_disagreed():
    """the page of a row says AMBIGUOUS while the record of its disagreeing labels is open, not when a later pass has ended it; the record
    of what a way back brought is no page's, also not of one whose identity is not known"""
    X, Y = 'J1000+1000', 'J1100+1000'

    def banner(run, sid, gids=('',)):
        real = LI.conflicts_path, LI.held_verdicts
        LI.conflicts_path = lambda page: f'{run}/{JV}/merge_conflicts.jsonl'
        LI.held_verdicts = lambda page, s0: [r for k, r in GS._latest_state(f'{run}/{JV}/judgements.jsonl').items() if k == s0]
        try:
            return LI.ambiguous_html(None, sid, list(gids))
        finally:
            LI.conflicts_path, LI.held_verdicts = real
    one = version('Run_P3SX', [row(X, A), row(Y, B_)], {JV: [label(X, 'real', ts='1'), label(Y, 'FP', ts='2')]})
    two, _ = passed(one, [row(X, A, B_)])
    text = banner(two, X)
    assert 'AMBIGUOUS' in text and text.count('<li>') == 2 and '>real<' in text and '>FP<' in text, text
    three, moved = passed(two, [row(Y, A, B_), row(X, C1)])
    assert [r['verdicts'] for r in moved['conflicts'][JV] if r['source_id'] == X] == [[]], moved['conflicts']
    assert banner(three, X) == '' and 'AMBIGUOUS' in banner(three, Y), (banner(three, X), banner(three, Y))
    judged(three, label(X, 'uncertain', ts='3'))
    moved = gone_back(two, [three])
    assert [r for r in moved['conflicts'][JV] if r.get('brought')][0]['source_id'] == '', moved['conflicts']
    assert banner(two, X) == text and banner(two, 'J1500+1000') == '', (banner(two, X), banner(two, 'J1500+1000'))


def test_the_way_back_and_labels_that_disagreed():
    """a row whose labels disagreed, settled by a label before the pass: the way back leaves its record. And a label without a row in the
    earlier version that a later one's reviewer replaced on its source's row, whose labels disagreed then, does not come back"""
    X, Y, Z = 'J1000+1000', 'J1100+1000', 'J1200+1000'
    one = version('Run_P3SX', [row(X, A), row(Y, B_), row(Z, C1)], {JV: [label(X, 'real', ts='1'), label(Y, 'FP', ts='2')]})
    two, _ = passed(one, [row(X, A, B_), row(Z, C1)])
    judged(two, label(X, 'uncertain', ts='3'))
    three, _ = passed(two, [row(X, A, B_), row(Z, C1)])
    judged(three, label(Z, 'FP', ts='4'))
    moved = gone_back(two, [three])
    assert [r['source_id'] for r in moved['conflicts'][JV]] == [''] and not ambiguous(two), moved
    judged(two, retract(X))
    assert ambiguous(two) == {X: ['FP', 'real']}, 'the page of that version as it was before the label'
    zero = served_first([row(X, A, C1), row(Y, B_)], {JV: [label(Y, 'FP', ts='1'), label(X, 'real', ra='150.0', dec='10.0', ts='2')]})
    one, _ = passed(passed(zero, [row(X, B_)])[0], [row(X, B_, A)])
    two, _ = passed(one, [row(Z, A)])
    assert set(on_rows(one)) == {X, 'J1000+1000 (no page row, line 2)'}, on_rows(one)
    assert ambiguous(two) == {Z: ['FP', 'real']}, ambiguous(two)
    judged(two, label(Z, 'uncertain', ts='3'))
    three, _ = passed(two, [row(Z, A)])
    judged(three, dict(retract(Z), ts='4'))
    gone_back(two, [three])
    assert not on_rows(two) and not ambiguous(two), (on_rows(two), ambiguous(two))
    pointed(two)
    gone_back(one, [two, three, two])
    assert not on_rows(one) and not ambiguous(one), (on_rows(one), ambiguous(one))


def test_the_way_back_killed_between_its_two_files():
    """a way back that is killed after the first of a journal's two label files is written ends, run again, as one that was not:
    whether a record of disagreeing labels, a label, both, or both and the label disagrees with what the row there has was given since"""
    X, Y, Z, HID, A2 = 'J1000+1000', 'J1100+1000', 'J1200+1000', 'J1000+1001', det(8, 150.0, night='2025-01-09')

    def told(run):
        return on_rows(run), ambiguous(run)
    for since in ('record', 'label', 'both', 'labels'):
        ends = []
        for kill in (False, True):
            labels = [label(HID, 'real', ra='150.0', dec='10.0', ts='1')]
            if since == 'labels':                          # an older one than the row's own, which replaced it
                labels = [dict(labels[0], judge_confidence='lean-FP'), label(X, 'FP', ts='2')]
            two = since == 'labels'                        # the source is two rows later
            old = served_first([row(X, A, *[A2] * two)], {JV: labels})
            new, _ = passed(old, [row(Y, A), *[row(Z, A2)] * two])
            assert on_rows(new)[Y][:2] == (labels[-1]['judge_confidence'], labels[-1]['source_id']), on_rows(new)
            verdicts = [dict(judge_confidence=v, judge_fp_reason='', judge_fp_reason_2='', source=s, ts=t)
                        for v, s, t in (('real', HID, '1'), ('FP', Y, '5'))]
            if since != 'label':
                with open(f'{new}/{JV}/{GS.MERGE_CONFLICTS}', 'a') as f:             # a label that met another one on the page (post)
                    f.write(json.dumps(dict(ts='5', origin='post', source_id=Y, run_id='Run_P3SX', verdicts=verdicts)) + '\n')
            if since != 'record':
                judged(new, label(Y, 'uncertain', ts='6'))
            if kill:
                write, n = journals._write_lines, []

                def killed(path, lines):
                    if n:
                        raise KeyboardInterrupt
                    n.append(write(path, lines) or path)
                journals._write_lines = killed
                try:
                    journals.write_moved(old, journals.returned_labels(old, [new], (JV,)))
                    assert False, 'one file only was written'
                except KeyboardInterrupt:
                    assert journals.lacking(new, old, (JV,)), n
                finally:
                    journals._write_lines = write
            gone_back(old, [new])
            ends.append(told(old))
        assert ends[0] == ends[1], ends
        assert ends[0] == dict(record=({}, {X: ['FP', 'real']}), label=({X: ('uncertain', Y, 2)}, {}), both=({X: ('uncertain', Y, 2)}, {}),
                               labels=({X: ('FP', None, None)}, {X: ['FP', 'uncertain']}))[since], (since, ends)


def test_the_way_back_and_a_label_beside_another():
    """a label at the position of a row with a label of its own, which the first pass left without a row: a label given since on that
    row's source replaces the row's own label in the version before, not that one"""
    X, Y, HID = 'J1000+1000', 'J1100+1000', 'J1000+1001'
    old = served_first([row(X, A)], {JV: [label(X, 'FP'), label(HID, 'real', ra='150.0', dec='10.0')]})
    new, _ = passed(old, [row(Y, A)])
    judged(new, label(Y, 'uncertain'))
    gone_back(old, [new])
    assert on_rows(old) == {X: ('uncertain', Y, 3), HID: ('real', None, None)}, on_rows(old)


def test_the_way_back_without_a_row():
    """a label given on a row whose source the earlier version does not have: kept and reported, under an id of its own when its id
    is another source's row there; the next pass puts it on its source's row again"""
    X, Y = 'J1000+1000', 'J1100+1000'
    for name, kept in ((Y, 'J1100+1000 (no page row, line 2)'), ('J1200+1000', 'J1200+1000')):
        old = version('Run_P3SX', [row(X, A), row(Y, B_)], {JV: [label(Y, 'FP')]})
        new, _ = passed(old, [row(X, A), row(name, C1)])
        judged(new, label(name, 'real', ra='180.0', dec='10.0'))
        moved = gone_back(old, [new])
        assert on_rows(old)[Y][0] == 'FP' and on_rows(old)[kept][0] == 'real' and X not in on_rows(old), on_rows(old)
        assert [x['id'] for x in moved['off']] == [name], moved
        assert any(f'given since on rows that this version does not have: 1 real; {name} (real)' in x
                   for x in journals.moved_text(moved, back=True)), journals.moved_text(moved, back=True)
        last, moved = passed(old, [row(X, A), row(Y, B_), row('J1200+1009', C1, C2)])
        assert {k: v[0] for k, v in on_rows(last).items()} == {Y: 'FP', 'J1200+1009': 'real'}, on_rows(last)


def test_the_copies_stay_in_their_version():
    """append_between and merge_old_first copy the lines given on the later version to the earlier one, not the carried ones"""
    for back in (journals.append_between, journals.merge_old_first):
        old = version('Run_P3SX', WAS, {JV: [label('J1000+1000', 'real')]})
        new, _ = passed(old, NOW)
        judged(new, label('J1100+1000', 'FP'))
        later = journal(new)
        assert back(new, old, [JV]) == {JV: 1} and on_rows(old) == {'J1000+1000': ('real', None, None), 'J1100+1000': ('FP', None, None)}
        assert journals.append_between(old, new, [JV]) == {JV: 0} and journal(new) == later


def test_a_carried_line_of_another_label():
    """copies_repeat_their_line fails on a carried line whose line, id, verdict or time is not that of the one it names, on a parked copy
    under an id of another line, and on a retraction for one that is none"""
    old = version('Run_P3SX', WAS, {JV: [label(sid, 'real', ts='2026-11-01T00:00:00Z') for sid in ('J1000+1000', 'J1100+1000')]})
    new, _ = passed(old, NOW)
    path, lines = f'{new}/{JV}/judgements.jsonl', journal(new).splitlines()
    end, copy = map(json.loads, lines[2:])
    assert (end['action'], end['carried_as'], copy['source_id']) == ('retract', 'moved', 'J1000+1001'), lines
    for bad in ({GS.COPIED_LINE: 2}, {GS.COPIED_LINE: 3}, {GS.COPIED_LINE: 0}, dict(judge_confidence='FP'), dict(ts='2026-11-02T00:00:00Z'),
                dict(carried_from_source='J1100+1000'), dict(source_id='J1000+1000 (no page row, line 2)'),
                dict(end, carried_as='retracted'), dict(end, carried_from_source='J1100+1000'), dict(end, carried_as='')):
        with open(path, 'w') as f:
            f.write('\n'.join(lines[:2] + [json.dumps(dict(copy, **bad))]) + '\n')
        ok, n, why = ST.copies_repeat_their_line(path)
        assert not ok and n == 1 and 'line 3 (J1000+100' in why, (bad, why)
    for good in ({}, dict(source_id='J1000+1000 (no page row, line 1)'), end):
        with open(path, 'w') as f:
            f.write('\n'.join(lines[:2] + [json.dumps(dict(copy, **good))]) + '\n')
        assert ST.copies_repeat_their_line(path)[0], good
    with open(path, 'w') as f:                                          # the line it names is a carried one
        f.write('\n'.join(lines + [json.dumps(dict(copy, source_id='J1', carried_from_source='J1000+1001',
                                                   **{GS.COPIED_LINE: 4}))]) + '\n')
    assert not ST.copies_repeat_their_line(path)[0]
    with open(path, 'w') as f:                                          # the line it names stands after it
        f.write('\n'.join([lines[1], json.dumps(dict(copy, **{GS.COPIED_LINE: 3})), lines[0]]) + '\n')
    assert not ST.copies_repeat_their_line(path)[0]


def test_readers_of_a_journal_with_a_parked_label():
    """a parked label is no page row to those who read the journals: the served-removals gate neither places it nor lists it as a label
    without a row, the count of judged ids leaves carried lines out, and what an id says has the retractions"""
    from exopipe.phase3.lib.calibrate import cuts
    from exopipe.phase3.lib.status import steps_serveddiff as SD
    X, Y, park = 'J1000+1000', 'J1100+1000', 'J1000+1000 (no page row, line 1)'
    old = version('Run_P3SX', [row(X, A), row(Y, B_)], {JV: [label(X, 'real', ra='150.0', dec='10.0'), label(Y, 'FP')]})
    new, _ = passed(old, [row(X, B_), row(Y, det(9, 150.0, night='2025-01-09'))])       # Y is at the position of the parked label now
    assert park in on_rows(new), on_rows(new)
    on = PL.labels(new, journals.deep_catalogs, journals.deep_positions)
    assert on == [PL.Label('V', X, 'FP', JV, X, True, None)], on
    pattern = '{run}/judgements_{S}/judgements.jsonl'
    want = {('V', park): 'real', ('V', X): 'FP'}
    assert cuts.judgements(new, pattern, ('V',)) == cuts.judged_labels(new, pattern, ('V',)) == want, cuts.judgements(new, pattern, ('V',))
    assert cuts.judgements(new, pattern, ('V',), carried=False) == {('V', X): 'real', ('V', Y): 'FP'}
    assert {k: v for k, v in SD.judgements(new).items() if k[0] == 'V'} == want, SD.judgements(new)
    for check in (ST.parses_append_only, ST.copies_repeat_their_line):
        assert check(f'{new}/{JV}/judgements.jsonl')[0]
    # another carry starts from it: the label goes nowhere, and nothing refuses for its id
    _out, at, row_of, _newest = GS._placed_judgements(journals._lines(f'{new}/{JV}/judgements.jsonl'), GS._latest_state(
        f'{new}/{JV}/judgements.jsonl'), {X, Y}, journals.deep_catalogs(new, 'V'))
    assert park not in at and park not in row_of, (at, row_of)


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    for n, f in tests:
        f()
        print('ok', n)
    print(f'ALL {len(tests)} TESTS PASSED (scratch {TOP})')


if __name__ == '__main__':
    main()
