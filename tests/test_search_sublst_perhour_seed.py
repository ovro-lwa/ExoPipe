#!/usr/bin/env python3
"""STANDING TEST - the seed of a per-hour (one night) 10-minute search: `exopipe3 search --tier sublst --epochs <LST>_<date>`.

The per-hour mode copies the published cell's cumulative records into the new attempt, the engine appends the night's rows,
and the publish copies the attempt's files over the published ones. Two records were missing from the seed (found
2026-11-11):

  size_rule.json            the size / axis rule the published ledger was searched under. Without it the engine reads the
                            seeded ledger as production's rule and refuses every cell searched under the envelope rule
                            ('one rule per run', lib/search/size_rule.write_run_record).
  search_table_record.csv   every verdict of the search's bright-source table. Without it the publish left the cell with
                            the one night's rows.

  seed      the seed copies both, byte for byte, with the five items it copied before; items the published cell lacks are
            skipped; a second seed changes nothing; a short copy is tried once more and then refused
  rule      with the seed the engine's own check (write_run_record) accepts the attempt and without the record it refuses:
            the defect and its repair, on the engine's function
  append    the night's rows appended to the seeded table record and published leave BOTH nights' rows in the cell
  header    the preflight gate refuses a published gate ledger, image ledger or table record with another column set,
            exactly where the engine's own append (deep_search._append_locked, run here from its source) would refuse at
            the END of the search, and an empty one; its column lists are the engine's
  publish   the publish's own file list carries the two records to the published cell
  wiring    detect() seeds through seed_attempt, and the per-hour plan holds the gate after the size-rule gate
  guard     two per-hour searches of one cell: the cell's lease admits one holder at a time (another Stokes, or another
            published root, is another lease); at the publish a published record that changed, appeared or vanished since
            the seed is named and refuses; run_unit takes the lease before the unit and checks before publish()

Synthetic files only, each test in its own temporary directory. Run standalone:
    python tests/test_search_sublst_perhour_seed.py [test_name ...]
"""
import ast
import csv
import fcntl
import filecmp
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.core.record import Refusal                 # noqa: E402
from exopipe.phase3.lib.search import gate_population as GP    # noqa: E402
from exopipe.phase3.lib.search import size_rule as SZ          # noqa: E402
from exopipe.phase3.lib.search import tests as ST              # noqa: E402
from exopipe.phase3.lib.search import tier_sublst as TS        # noqa: E402

STEP = os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'tier_sublst.py')
ENGINE = os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_search.py')
OLD_SEED = ('master_catalog.csv', 'v_deep_ledger.csv', 'v_deep_images.csv', 'sigstack', 'refusals')
NEW_SEED = (SZ.RUN_RECORD, 'search_table_record.csv', GP.FILE)
LABEL = 'SLSTB_03h_73MHz_V'
LABEL_DIR = f'Run_{LABEL}'


def _env(md5='e184ac13f6eb0123456789abcdef0123'):
    """Stand-in for the size rule's envelope product: what size_rule.run_record reads of it."""
    return types.SimpleNamespace(source='/nowhere/size_envelope_10min.json', md5=md5, full_band='off')


def _table_rows(date, n=3):
    return [['03h', '73MHz', 'V', date, f'{45.0 + i:.4f}', '30.0000', str(100 + i), '200', '7.5', 'kept', '']
            + [''] * (len(ST.STR_COLS) - 11) for i in range(n)]


def _csv_text(cols, date='2024-12-19'):
    return ','.join(cols) + '\n' + ','.join(['03h', '73MHz', 'V', date] + ['1'] * (len(cols) - 4)) + '\n'


def _published(root, table=True, record=True, header=None, populations=True):
    """A published run directory of one cell holding night 2024-12-19, searched under the envelope rule (record=True: its
    gate ledger carries the size rule's columns) or under production's. header: another header for the table's record."""
    rd = os.path.join(root, 'pub', 'transients', LABEL_DIR)
    os.makedirs(os.path.join(rd, 'sigstack'))
    os.makedirs(os.path.join(rd, 'refusals'))
    gled = list(ST.GLED_COLS) + (list(ST.GLED_COLS_SIZE) if record else [])
    for name, text in (('master_catalog.csv', 'source_id,date\ns1,2024-12-19\n'),
                       ('v_deep_ledger.csv', _csv_text(gled)),
                       ('v_deep_images.csv', _csv_text(ST.GIMG_COLS)),
                       (os.path.join('sigstack', 'sigstack_03h_73MHz_V_w0.fits'), 'stand-in for a sigma-stack map\n'),
                       (os.path.join('refusals', '03h_73MHz_V_night_excluded.csv'), 'date,why\n')):
        with open(os.path.join(rd, name), 'w') as f:
            f.write(text)
    frames = [f'2024-12-19T{w:02d}' for w in range(6)]                  # the populations its whole-cell search recorded
    os.makedirs(os.path.join(root, 'no_populations'), exist_ok=True)
    GP.append(rd if populations else os.path.join(root, 'no_populations'), [GP.row('03h', '73MHz', g, frames, 0.25, 2.0 if g != 'beam' else 1.5, 5, 'applied', 'search', '20261101T000000')
                   for g in (GP.TIER_GATES['I'], GP.TIER_GATES['V'], 'beam')])
    if populations:
        os.remove(os.path.join(rd, GP.FILE + '.lock'))
    if record:
        SZ.write_run_record(os.path.join(root, 'rec_src'), _env())      # the engine's own writer, in an empty directory
        shutil.copy2(os.path.join(root, 'rec_src', SZ.RUN_RECORD), os.path.join(rd, SZ.RUN_RECORD))
    if table:
        with open(os.path.join(rd, 'search_table_record.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header or ST.STR_COLS)
            w.writerows(_table_rows('2024-12-19') if header is None else [['x'] * len(header)])
    return rd


def _engine_function(name):
    """A function of the engine, compiled from its source alone (importing the engine reads the site configuration)."""
    tree = ast.parse(open(ENGINE).read())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(fn) == 1, f'{name}: {len(fn)} definitions in {ENGINE}'
    ns = dict(csv=csv, fcntl=fcntl, os=os)
    exec(compile(ast.Module(body=fn, type_ignores=[]), ENGINE, 'exec'), ns)
    return ns[name]


def _engine_literal(name):
    tree = ast.parse(open(ENGINE).read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.literal_eval(n.value)
    raise AssertionError(f'{name} not assigned at module level in {ENGINE}')


def test_seed_names_hold_the_two_records():
    names = TS.per_hour_seed_names()
    assert names[:len(OLD_SEED)] == OLD_SEED, names               # what was seeded before, unchanged and first
    assert set(names) == set(OLD_SEED) | set(NEW_SEED), names
    assert SZ.RUN_RECORD == 'size_rule.json'
    assert len(set(names)) == len(names)


def test_seed_copies_every_item_byte_for_byte():
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        src = _published(root)
        dst = os.path.join(root, 'attempt', 'transients', LABEL_DIR)
        done = TS.seed_attempt(src, dst)
        assert done == list(TS.per_hour_seed_names()), done
        for name in OLD_SEED[:3] + NEW_SEED:
            assert filecmp.cmp(os.path.join(src, name), os.path.join(dst, name), shallow=False), name
        for sub in ('sigstack', 'refusals'):
            cmp_ = filecmp.dircmp(os.path.join(src, sub), os.path.join(dst, sub))
            assert not cmp_.left_only and not cmp_.right_only and not cmp_.diff_files, sub
        assert sorted(os.listdir(dst)) == sorted(os.listdir(src))       # nothing else, no temporary file left
        again = TS.seed_attempt(src, dst)                               # a retried unit: same result
        assert again == done and sorted(os.listdir(dst)) == sorted(os.listdir(src))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_seed_skips_what_the_published_cell_lacks():
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        src = _published(root, table=False, record=False, populations=False)   # a cell searched under production's rule, before the
        dst = os.path.join(root, 'attempt', 'run')                      # table record existed
        done = TS.seed_attempt(src, dst)
        assert done == list(OLD_SEED), done
        assert not os.path.exists(os.path.join(dst, SZ.RUN_RECORD))
        assert not os.path.exists(os.path.join(dst, 'search_table_record.csv'))
        assert not os.path.exists(os.path.join(dst, GP.FILE))
        why = TS.gate_population_refusal(src, '03h', '73MHz')            # the plan refuses an append to it, before the work
        assert why and 'run the full search of the cell first' in why, why
        assert TS.gate_population_refusal(_published(os.path.join(root, 'with')), '03h', '73MHz') is None
        empty = os.path.join(root, 'none')
        os.makedirs(empty)
        assert TS.seed_attempt(empty, os.path.join(root, 'attempt2')) == []
        assert os.path.isdir(os.path.join(root, 'attempt2'))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_seed_refuses_a_short_copy():
    real = TS.copy_tree
    for bad_tries, refused in ((1, False), (2, True)):               # short once: tried again; short twice: refused
        root = tempfile.mkdtemp(prefix='perhour_seed_')
        calls = []

        def short(a, b, _n=bad_tries, _calls=calls):
            real(a, b)
            if os.path.basename(a) == 'v_deep_ledger.csv':
                _calls.append(a)
                if len(_calls) <= _n:
                    with open(b, 'r+b') as f:                         # what Lustre did: the copy ends early, no error
                        f.truncate(os.path.getsize(a) // 2)
        try:
            src = _published(root)
            dst = os.path.join(root, 'attempt', 'run')
            TS.copy_tree = short
            try:
                done = TS.seed_attempt(src, dst)
                assert not refused, 'a ledger copied short twice was seeded'
                assert done == list(TS.per_hour_seed_names()) and len(calls) == 2
                assert filecmp.cmp(os.path.join(src, 'v_deep_ledger.csv'), os.path.join(dst, 'v_deep_ledger.csv'), shallow=False)
            except Exception as e:                                    # noqa: BLE001 - the step's Refusal
                assert refused and type(e).__name__ == 'Refusal' and 'copied short twice' in str(e), repr(e)
        finally:
            TS.copy_tree = real
            shutil.rmtree(root, ignore_errors=True)
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:                                                             # a file missing from a copied directory is short too
        src = _published(root)
        dst = os.path.join(root, 'attempt', 'run')
        TS.seed_attempt(src, dst)
        os.unlink(os.path.join(dst, 'sigstack', 'sigstack_03h_73MHz_V_w0.fits'))
        assert TS._short_copies(os.path.join(src, 'sigstack'), os.path.join(dst, 'sigstack'))
        assert not TS._short_copies(os.path.join(src, 'refusals'), os.path.join(dst, 'refusals'))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_engine_accepts_the_seeded_attempt_and_refused_without_the_record():
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        src = _published(root)
        # the defect: the five old items only - a ledger without its record reads as production's rule
        old = os.path.join(root, 'attempt_old')
        os.makedirs(old)
        for name in OLD_SEED:
            TS.copy_tree(os.path.join(src, name), os.path.join(old, name))
        assert SZ.read_run_record(old)['rule'] == 'production'
        try:
            SZ.write_run_record(old, _env())
            raise AssertionError('an envelope search of a ledger without its size-rule record was not refused')
        except SZ.RuleRefusal as e:
            assert 'one rule per run' in str(e), e
        # the repair: the seeded attempt carries the published cell's rule and the engine accepts it
        new = os.path.join(root, 'attempt_new')
        TS.seed_attempt(src, new)
        assert SZ.same_rule(SZ.read_run_record(new), SZ.read_run_record(src))
        before = open(os.path.join(new, SZ.RUN_RECORD), 'rb').read()
        rec = SZ.write_run_record(new, _env())
        assert rec['rule'] == 'envelope' and open(os.path.join(new, SZ.RUN_RECORD), 'rb').read() == before
        # another envelope product than the published cell's still refuses: the seed admits no second rule
        try:
            SZ.write_run_record(new, _env(md5='ffffffffffffffffffffffffffffffff'))
            raise AssertionError('a second envelope product was accepted in one run directory')
        except SZ.RuleRefusal:
            pass
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_publish_keeps_both_nights_in_the_table_record():
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        append = _engine_function('_append_locked')
        src = _published(root)
        dst = os.path.join(root, 'attempt', 'run')
        TS.seed_attempt(src, dst)
        append(os.path.join(dst, 'search_table_record.csv'), ST.STR_COLS, _table_rows('2024-12-27', n=2))   # the engine's append
        TS.copy_tree(os.path.join(dst, 'search_table_record.csv'), os.path.join(src, 'search_table_record.csv'))   # the publish
        rows = list(csv.reader(open(os.path.join(src, 'search_table_record.csv'), newline='')))
        assert rows[0] == list(ST.STR_COLS)
        dates = [r[3] for r in rows[1:]]
        assert dates == ['2024-12-19'] * 3 + ['2024-12-27'] * 2, dates
        # without the seed the same two steps leave the one night only (the defect)
        bare = os.path.join(root, 'attempt_bare')
        os.makedirs(bare)
        append(os.path.join(bare, 'search_table_record.csv'), ST.STR_COLS, _table_rows('2024-12-27', n=2))
        rows = list(csv.reader(open(os.path.join(bare, 'search_table_record.csv'), newline='')))
        assert [r[3] for r in rows[1:]] == ['2024-12-27'] * 2
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_gate_columns_are_the_engines():
    assert _engine_literal('STR_COLS') == list(ST.STR_COLS)
    assert _engine_literal('GIMG_COLS') == list(ST.GIMG_COLS)
    # the engine: GLED_COLS = [the 28 columns] (its first assignment), GLED_COLS_V1 = list(GLED_COLS), then
    # GLED_COLS = GLED_COLS_V1 + GLED_COLS_TABLE
    assert _engine_literal('GLED_COLS') + _engine_literal('GLED_COLS_TABLE') == list(ST.GLED_COLS)
    assert list(SZ.GLED_COLS_SIZE) == list(ST.GLED_COLS_SIZE)         # the engine imports the size rule's columns from size_rule
    for record in (True, False):
        root = tempfile.mkdtemp(prefix='perhour_seed_')
        try:
            want = TS.appended_headers(_published(root, record=record))
            assert want == {'v_deep_ledger.csv': list(ST.GLED_COLS) + (list(ST.GLED_COLS_SIZE) if record else []),
                            'v_deep_images.csv': list(ST.GIMG_COLS), 'search_table_record.csv': list(ST.STR_COLS)}
        finally:
            shutil.rmtree(root, ignore_errors=True)


def test_header_gate_refuses_where_the_engine_append_would():
    append = _engine_function('_append_locked')
    changes = (('the engine\'s columns', lambda c: list(c), False),
               ('one column fewer (a record of older code)', lambda c: list(c[:-1]), True),
               ('one column renamed', lambda c: list(c[:-1]) + ['other'], True),
               ('two columns swapped', lambda c: [c[1], c[0]] + list(c[2:]), True))
    for record in (True, False):                                      # a cell under the envelope rule, one under production's
        for name in ('v_deep_ledger.csv', 'v_deep_images.csv', 'search_table_record.csv'):
            for what, change, refused in changes:
                root = tempfile.mkdtemp(prefix='perhour_seed_')
                try:
                    rd = _published(root, record=record)
                    cols = TS.appended_headers(rd)[name]
                    header = change(cols)
                    with open(os.path.join(rd, name), 'w') as f:
                        f.write(_csv_text(header))
                    why = TS.append_header_refusal(rd)
                    assert (why is not None) == refused, (name, what, why)
                    if refused:
                        assert name in why and str(len(header)) in why and '--fresh' in why, why
                    try:
                        append(os.path.join(rd, name), cols, [['03h', '73MHz', 'V', '2024-12-27'] + ['1'] * (len(cols) - 4)])
                        engine_refused = False
                    except RuntimeError:
                        engine_refused = True
                    assert engine_refused == refused, (name, what)    # gate and engine agree
                finally:
                    shutil.rmtree(root, ignore_errors=True)
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:                                                             # the gate ledger's columns follow the cell's own rule
        rd = _published(root, record=True)
        with open(os.path.join(rd, 'v_deep_ledger.csv'), 'w') as f:
            f.write(_csv_text(ST.GLED_COLS))                         # an envelope cell whose ledger lacks the rule's columns
        assert 'v_deep_ledger.csv' in (TS.append_header_refusal(rd) or '')
    finally:
        shutil.rmtree(root, ignore_errors=True)
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        rd = _published(root, table=False)
        assert TS.append_header_refusal(rd) is None                    # no table record yet: the engine starts one
        p = os.path.join(rd, 'search_table_record.csv')
        open(p, 'w').close()                                           # an EMPTY record: the engine would append rows with no
        why = TS.append_header_refusal(rd)                             # header (shown below), so the gate refuses it
        assert why and 'is empty' in why and 'search_table_record.csv' in why, why
        append(p, ST.STR_COLS, _table_rows('2024-12-27', n=1))
        assert next(csv.reader(open(p, newline=''))) != list(ST.STR_COLS)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_seed_upgrades_an_older_ledger_header():
    """A published gate ledger with the pre-2026-10-17 header (GLED_COLS_V1, 28 columns: every published 10-minute search)
    under production's size rule is not refused by the plan's gate; the seed COPY is upgraded to the engine's 38 columns,
    the published rows padded with empty fields, after seed_state (the publish still compares the published record with
    what was seeded); the engine then appends under it. Any other older header is still refused, an upgrade of a ledger
    with a row of another field count refuses, and an envelope cell's V1 ledger is not upgraded (per-hour trial of 10h
    2026-12-12: all 36 cells refused at epoch.appended_headers)."""
    append = _engine_function('_append_locked')
    v1 = list(ST.GLED_COLS_V1)
    assert list(ST.GLED_COLS)[:len(v1)] == v1 and len(ST.GLED_COLS) == len(v1) + 10
    rows = [['03h', '73MHz', 'V', '2024-12-19'] + [str(i)] * (len(v1) - 4) for i in range(3)]
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        rd = _published(root, record=False)
        p = os.path.join(rd, 'v_deep_ledger.csv')
        with open(p, 'w', newline='') as f:
            csv.writer(f).writerows([v1] + rows)
        before = open(p, 'rb').read()
        assert TS.append_header_refusal(rd) is None, TS.append_header_refusal(rd)
        dst = os.path.join(root, 'att', 'transients', LABEL_DIR)
        TS.seed_attempt(rd, dst)
        state = TS.seed_state(dst)
        assert TS.upgrade_seeded_headers(dst) == [('v_deep_ledger.csv', 28, 38, 3)]
        got = list(csv.reader(open(os.path.join(dst, 'v_deep_ledger.csv'), newline='')))
        assert got[0] == list(ST.GLED_COLS) and got[1:] == [r + [''] * 10 for r in rows], got[:2]
        assert open(p, 'rb').read() == before                           # the published record itself is untouched
        assert TS.seed_changed(rd, state) is None                       # the publish's check still holds
        assert TS.upgrade_seeded_headers(dst) == []                     # once only
        append(os.path.join(dst, 'v_deep_ledger.csv'), list(ST.GLED_COLS),
               [['03h', '73MHz', 'V', '2024-12-27'] + ['1'] * (len(ST.GLED_COLS) - 4)])
        assert len(list(csv.reader(open(os.path.join(dst, 'v_deep_ledger.csv'), newline='')))) == 5
        # a row of another field count: refused, the copy unchanged
        with open(p, 'w', newline='') as f:
            csv.writer(f).writerows([v1] + rows + [rows[0][:-1]])
        TS.seed_attempt(rd, dst)
        was = open(os.path.join(dst, 'v_deep_ledger.csv'), 'rb').read()
        try:
            TS.upgrade_seeded_headers(dst)
            raise AssertionError('a ledger row with 27 fields under a 28-column header was upgraded')
        except Exception as e:                                          # noqa: BLE001 - core.record.Refusal
            assert type(e).__name__ == 'Refusal' and 'line 5' in str(e), e
        assert open(os.path.join(dst, 'v_deep_ledger.csv'), 'rb').read() == was
    finally:
        shutil.rmtree(root, ignore_errors=True)
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:                                                                # an envelope cell: a V1 ledger is refused, not upgraded
        rd = _published(root, record=True)
        with open(os.path.join(rd, 'v_deep_ledger.csv'), 'w', newline='') as f:
            csv.writer(f).writerows([v1] + rows)
        assert 'v_deep_ledger.csv' in (TS.append_header_refusal(rd) or '')
        assert TS.upgrade_seeded_headers(rd) == []
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_seed_upgrades_the_published_deep_ledger_header():
    """Every published DEEP gate ledger is GLED_COLS_V1 + the size rule's columns (36, envelope); the engine writes the 10
    table columns between the two (46), so the old header is a subsequence, not a prefix. It is upgradable (one of the two
    pairs), each row's values land under their own column names, the table columns empty; the engine then appends under its
    46 columns. A size-rule-1 header (no size_role) or a reordered one is not upgradable (refactor chat 2026-12-15, the
    scratch first-hour check of the per-hour deep search)."""
    append = _engine_function('_append_locked')
    old = list(ST.GLED_COLS_V1) + list(ST.GLED_COLS_SIZE)
    new = list(ST.GLED_COLS) + list(ST.GLED_COLS_SIZE)
    assert TS.in_order(old, new) and new[:len(old)] != old and not TS.in_order(new, old)
    assert not TS.in_order(['a', 'a'], ['a', 'b']) and not TS.in_order(['b', 'a'], ['a', 'b']) and TS.in_order([], ['a'])
    rows = [[f'{c}{i}' for c in old] for i in range(3)]                  # each value names its column: misplacement shows
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        rd = _published(root, record=True)
        p = os.path.join(rd, 'v_deep_ledger.csv')
        with open(p, 'w', newline='') as f:
            csv.writer(f).writerows([old] + rows)
        assert TS.appended_headers(rd)['v_deep_ledger.csv'] == new
        assert TS.append_header_refusal(rd) is None, TS.append_header_refusal(rd)
        assert TS.upgrade_seeded_headers(rd) == [('v_deep_ledger.csv', 36, 46, 3)]
        got = list(csv.DictReader(open(p, newline='')))
        for i, r in enumerate(got):
            assert all(r[c] == f'{c}{i}' for c in old), [c for c in old if r[c] != f'{c}{i}']
            assert all(r[c] == '' for c in ST.GLED_COLS_TABLE)
        append(p, new, [[f'{c}N' for c in new]])
        assert list(csv.DictReader(open(p, newline='')))[-1] == {c: f'{c}N' for c in new}
        for header in (list(ST.GLED_COLS_V1) + list(ST.GLED_COLS_SIZE_V1), [old[1], old[0]] + old[2:]):
            with open(p, 'w', newline='') as f:
                csv.writer(f).writerows([header] + [r[:len(header)] for r in rows])
            assert 'v_deep_ledger.csv' in (TS.append_header_refusal(rd) or ''), header[:3]
            assert TS.upgrade_seeded_headers(rd) == []
    finally:
        shutil.rmtree(root, ignore_errors=True)

def test_cutout_check_near_the_horizon():
    """The fit stage's cutout check places the cutout on the frame through its CENTRE pixel: a detection near the horizon,
    whose cutout corner lies off the sky (the projection gives no position there), is checked like any other instead of
    raising on NaN (10h Red I 2026-12-12, per-hour scratch run 2026-12-14); a cutout off the frame grid, with other pixels
    or not centred on the detection is still named, and so is one whose scale is wrong around a right centre pixel (review of
    PR 232, finding 4: the centre alone fixes the grid's offset only)."""
    import warnings
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    n, half, z = 161, 10, 80                              # frame size, cutout half-width, zenith pixel (0-based)
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---SIN', 'DEC--SIN']
    w.wcs.crval = [150.0, 37.2]
    w.wcs.crpix = [z + 1.0, z + 1.0]
    w.wcs.cdelt = [-1.0, 1.0]                             # horizon 1 / (1 deg in rad) = 57.3 px from the zenith pixel
    yy, xx = np.mgrid[0:n, 0:n]
    d = np.random.default_rng(7).normal(size=(n, n))
    d[np.hypot(xx - z, yy - z) > 57.0] = np.nan

    def cut(xd, yd, shift=0.0, alter=False, scale=1.0):
        wc = w.deepcopy()
        wc.wcs.crpix = [w.wcs.crpix[0] - (xd - half) + shift, w.wcs.crpix[1] - (yd - half)]
        if scale != 1.0:                                  # the scale wrong by `scale` around the cutout's centre pixel
            wc.wcs.crpix = [half + 1.0 - (half + 1.0 - c) / scale for c in wc.wcs.crpix]
            wc.wcs.cdelt = [c * scale for c in w.wcs.cdelt]
        data = d[yd - half:yd + half + 1, xd - half:xd + half + 1].copy()
        if alter:
            data[half, half] += 1.0
        p = os.path.join(t, f'cut_{xd}_{yd}_{shift}_{alter}_{scale}.fits')
        fits.PrimaryHDU(data, header=wc.to_header()).writeto(p)
        return p, wc

    with tempfile.TemporaryDirectory() as t, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        xd, yd = z - 50, z                                # 50 px from the zenith pixel: about 29 deg elevation
        p, wc = cut(xd, yd)
        assert np.isnan(wc.pixel_to_world_values(0, 0)).any()              # the premise: the corner is off the sky
        ra, dec = [float(v) for v in w.pixel_to_world_values(xd, yd)]
        assert TS.cutout_check(d, w, p, ra, dec) == '', TS.cutout_check(d, w, p, ra, dec)
        xi, yi = z + 20, z - 15                           # an interior detection: unchanged
        pi, _ = cut(xi, yi)
        rai, deci = [float(v) for v in w.pixel_to_world_values(xi, yi)]
        assert TS.cutout_check(d, w, pi, rai, deci) == ''
        assert TS.cutout_check(d, w, cut(xd, yd, shift=0.5)[0], ra, dec).startswith('cutout grid is not the frame grid')
        assert TS.cutout_check(d, w, cut(xd, yd, alter=True)[0], ra, dec).startswith('cutout pixels differ from the frame')
        for x_, y_, r_, d_ in ((xd, yd, ra, dec), (xi, yi, rai, deci)):
            ps, ws = cut(x_, y_, scale=1.01)
            assert np.allclose(ws.pixel_to_world_values(half, half), w.pixel_to_world_values(x_, y_))   # the centre is right
            assert TS.cutout_check(d, w, ps, r_, d_).startswith('cutout grid is not the frame grid'), \
                TS.cutout_check(d, w, ps, r_, d_)
        ra3, dec3 = [float(v) for v in w.pixel_to_world_values(xd + 3, yd)]
        assert TS.cutout_check(d, w, p, ra3, dec3).startswith('the detection is not where the search cut its cutout')
        assert TS.cutout_check(d, w, os.path.join(t, 'none.fits'), ra, dec) == 'no search cutout'


def test_cutout_check_edge_clipped_cutout():
    """A detection within the cutout half-size of the frame's edge has a cutout the search clipped at that edge
    (candidates._cutout: [x - half, x + half] clipped to the frame), so its centre is not the detection: with the
    search's half-size given, the check expects the detection where the search cut and passes it (07h 36-50 MHz I
    2026-12-12, refused as off centre: 101 x 103 px cutouts of detections 49 columns from the right edge of a 2358 px
    frame); a detection elsewhere in that cutout, or a narrow cutout away from every edge, is still refused."""
    import warnings
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    from exopipe.phase3.lib.search import candidates as C
    n = 161
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---SIN', 'DEC--SIN']
    w.wcs.crval = [150.0, 37.2]
    w.wcs.crpix = [81.0, 81.0]
    w.wcs.cdelt = [-0.25, 0.25]                           # 5 deg cutouts are 21 px; the whole frame is on the sky
    hdr = w.to_header()
    half = C.cutout_half_pix(hdr)
    assert half == 10
    d = np.random.default_rng(11).normal(size=(n, n)).astype(np.float32)      # float32 frames, as the cutter writes
    with tempfile.TemporaryDirectory() as t, warnings.catch_warnings():
        warnings.simplefilter('ignore')

        def write(x, y):                                  # the search's own cutter
            rc, _mc, rh = C._cutout(d, d, x, y, hdr)
            p = os.path.join(t, f'cut_{x}_{y}.fits')
            fits.PrimaryHDU(rc, header=rh).writeto(p)
            return p, rc.shape

        for x, y, shape in ((n - 1 - 4, 80, (21, 15)), (3, 80, (21, 14)), (80, n - 1 - 2, (13, 21)),
                            (n - 1 - 4, 2, (13, 15)), (80, 80, (21, 21))):
            p, got = write(x, y)
            assert got == shape, (x, y, got)                                   # the premise: clipped at the edge
            ra, dec = [float(v) for v in w.pixel_to_world_values(x, y)]
            got_check = TS.cutout_check(d, w, p, ra, dec, half=half)
            assert got_check == '', (x, y, got_check)
            if got != (21, 21):
                assert TS.cutout_check(d, w, p, ra, dec).startswith('the detection is not where the search cut'), (x, y)
            r3, d3 = [float(v) for v in w.pixel_to_world_values(x - 3, y)]
            assert TS.cutout_check(d, w, p, r3, d3, half=half).startswith('the detection is not where the search cut')
        p = os.path.join(t, 'narrow.fits')                # 15 px wide, away from every edge: not a cut of the search
        fits.PrimaryHDU(d[70:91, 72:87].copy(), header=w[70:91, 72:87].to_header()).writeto(p)
        ra, dec = [float(v) for v in w.pixel_to_world_values(79, 80)]
        assert TS.cutout_check(d, w, p, ra, dec, half=half).startswith('the detection is not where the search cut'), \
            TS.cutout_check(d, w, p, ra, dec, half=half)
        for x, width in ((0, half), (n - half, half)):     # half px wide at an edge, the detection on its outer pixel
            p = os.path.join(t, f'edge_{x}.fits')        # (review of PR 259, nit a): the search never cuts it
            fits.PrimaryHDU(d[70:91, x:x + width].copy(), header=w[70:91, x:x + width].to_header()).writeto(p)
            xo = 0 if x == 0 else n - 1
            ra, dec = [float(v) for v in w.pixel_to_world_values(xo, 80)]
            assert TS.cutout_check(d, w, p, ra, dec, half=half).startswith('the detection is not where the search cut')
        p = os.path.join(t, 'whole.fits')                # a frame no wider than the window: the cutter takes all of it
        fits.PrimaryHDU(d.copy(), header=w.to_header()).writeto(p)
        ra, dec = [float(v) for v in w.pixel_to_world_values(n // 2, n // 2)]
        assert TS.cutout_check(d, w, p, ra, dec, half=n) == '', TS.cutout_check(d, w, p, ra, dec, half=n)

def test_publish_file_list_carries_the_two_records():
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        src = _published(root)
        attempt = os.path.join(root, 'attempt')
        TS.seed_attempt(src, os.path.join(attempt, 'transients', LABEL_DIR))
        plan = dict(label=LABEL, cell='03h_73MHz', arm='A', date='2024-12-27', publish=os.path.join(root, 'pub'))
        pairs = dict(TS._publish_files(plan, attempt))                 # the publish's own list (search_sublst.PUBLISH_ITEMS)
        for name in NEW_SEED + ('v_deep_ledger.csv', 'v_deep_images.csv', 'master_catalog.csv'):
            a = os.path.join(attempt, 'transients', LABEL_DIR, name)
            assert pairs.get(a) == os.path.join(root, 'pub', 'transients', LABEL_DIR, name), (name, pairs.get(a))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_detect_seeds_through_seed_attempt_and_the_plan_holds_the_gate():
    tree = ast.parse(open(STEP).read())
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    calls = [n for n in ast.walk(funcs['detect']) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
             and getattr(n.value.func, 'id', '') == 'seed_attempt']
    assert len(calls) == 1, 'detect() must seed the attempt through seed_attempt, once, and keep what it returns (the note)'
    for n in ast.walk(funcs['detect']):                                # no second, private list of seeded names in detect()
        assert not (isinstance(n, ast.Constant) and n.value == 'v_deep_ledger.csv'), 'detect() names seeded files itself'
    holders = [name for name, f in funcs.items()
               if any(isinstance(n, ast.Constant) and n.value == 'epoch.appended_headers' for n in ast.walk(f))]
    assert len(holders) == 1 and holders[0] != 'detect', holders       # in the plan (before any work), not in detect()
    lines = {}
    for n in ast.walk(funcs[holders[0]]):
        if isinstance(n, ast.Constant) and n.value in ('epoch.size_rule_of_the_base', 'epoch.appended_headers'):
            lines[n.value] = n.lineno
    assert lines['epoch.size_rule_of_the_base'] < lines['epoch.appended_headers'], lines
    gate_calls = [n for n in ast.walk(funcs[holders[0]])
                  if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'append_header_refusal']
    assert len(gate_calls) == 1
    # the frozen gate populations and the admission of a night outside the window Masters are gates of the same plan, in
    # this order, each read through its one function; what the plan admits reaches the engine through detect() and the child
    order = ('epoch.published_attempt', 'epoch.not_yet_searched', 'epoch.size_rule_of_the_base',
             'epoch.frozen_gate_populations', 'epoch.nonmember_tree_entry', 'epoch.nonmember_i_sanity_value',
             'epoch.appended_headers')
    at = {}
    for n in ast.walk(funcs[holders[0]]):
        if isinstance(n, ast.Constant) and n.value in order:
            assert n.value not in at, f'{n.value} named twice in the plan'
            at[n.value] = n.lineno
    assert [at[g] for g in order] == sorted(at[g] for g in order) and len(at) == len(order), at
    for fn in ('gate_population_refusal', 'nonmember_admission'):
        assert len([n for n in ast.walk(funcs[holders[0]])
                    if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == fn]) == 1, fn
    src = open(STEP).read()
    assert "plan['nonmember_nights'] = {date: nm['value']}" in src
    assert "nonmember_nights=plan.get('nonmember_nights')," in src                 # detect() -> the engine child's arguments
    assert "if a.get('nonmember_nights'):\n            kw['nonmember_nights'] = a['nonmember_nights']\n" in src   # the child
    eng = open(ENGINE).read()
    assert "cadence='deep', nonmember_nights=None):" in eng
    assert "and _kd(d) not in _nm10):" in eng and "_wr = {**_wr, **_nm10}" in eng
    # a night handed as a non-member and found in the co-add record refuses over EVERY row of weights.csv (with a value or
    # not) and BEFORE the minimum-nights branch of the Stokes I sanity gate: the provenance gate above exempts the night
    # whatever that branch does (code review of pull request 30)
    i_nm = eng.index("_nmw = sorted(set(_nm10) & {r['date'] for r in _wrows})")
    i_min = eng.index("Stokes I sanity gate, nights with a qa3 rms")
    assert i_nm < eng.index("handed as outside the window Masters are in the co-add record") < i_min


def test_detect_upgrades_the_seed_after_its_state_and_before_the_engine():
    """detect() (review of PR 232, finding 3): seed_attempt, then seed_state, then upgrade_seeded_headers on the same attempt
    directory, then the engine (legacy_call), each once. Upgraded before seed_state, the publish would compare the published
    28-column file with the hash of the upgraded copy and refuse every per-hour append to an older cell, after the search;
    not upgraded, the engine would refuse the append at the end of the search."""
    tree = ast.parse(open(STEP).read())
    det = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'detect'][0]
    at = {}
    for n in ast.walk(det):
        if isinstance(n, ast.Call) and getattr(n.func, 'id', '') in ('seed_attempt', 'seed_state', 'upgrade_seeded_headers',
                                                                      'drop_own_refusals', 'legacy_call'):
            assert n.func.id not in at, f'{n.func.id} called twice in detect()'
            at[n.func.id] = (n.lineno, ast.dump(n.args[0]) if n.args else None)
    order = ('seed_attempt', 'seed_state', 'upgrade_seeded_headers', 'drop_own_refusals', 'legacy_call')
    assert set(at) == set(order), at
    assert [at[k][0] for k in order] == sorted(at[k][0] for k in order), at
    assert at['seed_state'][1] == at['upgrade_seeded_headers'][1] == at['drop_own_refusals'][1], ('different directories', at)


def test_seed_state_names_a_record_changed_since_the_seed():
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        src = _published(root, table=False)                            # the published cell has no table record yet
        dst = os.path.join(root, 'attempt', 'transients', LABEL_DIR)
        TS.seed_attempt(src, dst)
        state = TS.seed_state(dst)
        assert set(state) == set(TS.per_hour_seed_names()) - {'sigstack', 'refusals'}, state
        assert state['search_table_record.csv'] is None and all(v for k, v in state.items() if k != 'search_table_record.csv')
        assert TS.seed_changed(src, state) is None                     # nothing published meanwhile
        with open(os.path.join(dst, 'v_deep_ledger.csv'), 'a') as f:   # the engine appends to the ATTEMPT: not a change
            f.write('03h,73MHz,V,2024-12-27\n')
        assert TS.seed_changed(src, state) is None
        with open(os.path.join(src, 'v_deep_images.csv'), 'a') as f:   # another search published a night
            f.write('03h,73MHz,V,2024-12-23\n')
        why = TS.seed_changed(src, state)
        assert why and 'v_deep_images.csv' in why and 'changed after this attempt was seeded' in why, why
        src2 = _published(os.path.join(root, 'two'), table=False)
        dst2 = os.path.join(root, 'two', 'attempt', 'transients', LABEL_DIR)
        TS.seed_attempt(src2, dst2)
        state2 = TS.seed_state(dst2)
        with open(os.path.join(src2, 'search_table_record.csv'), 'w') as f:
            f.write(','.join(ST.STR_COLS) + '\n')
        why = TS.seed_changed(src2, state2)
        assert why and 'search_table_record.csv' in why and 'did not exist' in why, why
        os.remove(os.path.join(src2, 'search_table_record.csv'))
        os.remove(os.path.join(src2, 'master_catalog.csv'))
        why = TS.seed_changed(src2, state2)
        assert why and 'master_catalog.csv' in why and 'is gone' in why, why
        assert 'no record' in TS.seed_changed(src, None)               # an attempt without a seed record never publishes
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_cell_lease_admits_one_search_of_a_cell_at_a_time():
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        lr = os.path.join(root, 'leases')
        plan = dict(cell='03h_73MHz', stokes='V', publish=os.path.join(root, 'pub', 'search_B', '03h_73MHz_V'))
        a = TS.cell_lease(lr, plan, 'sublst-B_03h_73MHz_V_2024-12-19')
        b = TS.cell_lease(lr, plan, 'sublst-B_03h_73MHz_V_2024-12-27')
        assert a.capacity == 1 and a.dir == b.dir
        ok, _ = a.try_acquire()
        assert ok
        ok, live = b.try_acquire()                                     # the same cell and Stokes: refused while a holds it
        assert not ok and [h.get('unit') for h in live] == ['sublst-B_03h_73MHz_V_2024-12-19'], live
        other_stokes = TS.cell_lease(lr, dict(plan, stokes='I'), 'u')
        other_root = TS.cell_lease(lr, dict(plan, publish=os.path.join(root, 'parity', 'search_B', '03h_73MHz_V')), 'u')
        assert len({a.dir, other_stokes.dir, other_root.dir}) == 3
        for other in (other_stokes, other_root):
            ok, _ = other.try_acquire()
            assert ok
            other.release()
        a.release()
        ok, _ = b.try_acquire()                                        # released: the second search goes on
        assert ok
        b.release()
        link = os.path.join(root, 'pub_link')                          # another spelling of the same published directory
        os.symlink(os.path.join(root, 'pub'), link)
        assert TS.cell_lease(lr, dict(plan, publish=os.path.join(link, 'search_B', '03h_73MHz_V')), 'u').dir == a.dir
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_held_cell_lease_is_taken_and_released():
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    saved = TS.lease_root
    TS.lease_root = lambda out_root: os.path.join(out_root, '_leases')       # never the configured (production) root
    try:
        run = types.SimpleNamespace(dry_run=False, out_root=root)
        full = dict(cell='03h_73MHz', stokes='V', publish=os.path.join(root, 'pub', 'search_B', '03h_73MHz_V'),
                    date='2024-12-27', refuse='', noinput='')
        for case in (dict(full, refuse='x'), dict(full, noinput='x')):
            with TS.held_cell_lease(run, case, 'u', ['detect', 'publish']) as lease:
                assert lease is None, case                             # a unit that will not seed
        with TS.held_cell_lease(types.SimpleNamespace(dry_run=True, out_root=root), full, 'u', ['detect']) as lease:
            assert lease is None
        with TS.held_cell_lease(run, full, 'u', ['fit', 'verify']) as lease:
            assert lease is None                                       # no detect: nothing is seeded or published
        for case in (full, dict(full, date='')):                       # a per-hour search and a full pass both hold it
            other = TS.cell_lease(TS.lease_root(root), case, 'other')
            with TS.held_cell_lease(run, case, 'u', ['detect', 'publish']) as lease:
                assert lease is not None and os.path.isfile(lease.path), case
                ok, live = other.try_acquire()
                assert not ok and [h.get('unit') for h in live] == ['u'], live
            assert not os.path.exists(lease.path)                      # released at the end of the block
            ok, _ = other.try_acquire()
            assert ok
            other.release()
            try:
                with TS.held_cell_lease(run, case, 'u', ['detect']) as lease:
                    raise KeyError('the unit failed')
            except KeyError:
                pass
            assert not os.path.exists(lease.path)                      # and when the unit raises
    finally:
        TS.lease_root = saved
        shutil.rmtree(root, ignore_errors=True)


def _stubbed_unit(root, changed, resume_ok=False, lose_lease=False):
    """run_unit of one per-hour unit with the plan, the engine and the publish replaced by stand-ins that record their
    calls. Returns (calls, the run's unit record status, the lease holders seen by the engine)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    calls, seen = [], {}
    pub = os.path.join(root, 'pub', 'search_B', '03h_73MHz_V')

    def preflight(args, run, cell, lst, band, stokes, date):
        calls.append('plan')
        return dict(cell=cell, stokes=stokes, publish=pub, label=LABEL, date=date, refuse='', noinput='', gates=[], tree='t',
                    coadd='c', windows=[], excluded_nights=[], phase2_refused={}, included_dates=[date], admitted=[date], inputs=[])

    def detect(run, u, plan, attempt):
        calls.append('detect')
        ldir = TS.cell_lease(TS.lease_root(run.out_root), plan, 'x').hdir
        seen['holders'] = sorted(os.listdir(ldir))
        seen['attempt'] = attempt
        plan['seed_state'] = {'v_deep_images.csv': 'md5-at-the-seed'}
        if lose_lease:
            for f in seen['holders']:
                os.remove(os.path.join(ldir, f))
        return dict(summary='stand-in', rc=0, image_rows=1)

    def publish(u, run, plan, attempt):
        calls.append('publish')
        return pub, (lambda: calls.append('rollback'))

    def seed_changed(run_dir, state):
        calls.append('seed_changed')
        assert state == {'v_deep_images.csv': 'md5-at-the-seed'}
        return changed

    names = dict(preflight=preflight, detect=detect, publish=publish, seed_changed=seed_changed,
                 lease_root=lambda out_root: os.path.join(out_root, '_leases'), make_lease=lambda *a, **k: None,
                 wait_free=lambda *a, **k: None, products=lambda *a, **k: [])
    saved = {k: getattr(TS, k) for k in names}
    run = record.Run('search', ['test'], os.path.join(root, 'out'), CFG, config_sections=None)
    if resume_ok:
        run.resume, run.resume_check = True, (lambda unit, inputs, admitted: (calls.append('resume') or len(calls) > 2, 'r'))
    for k, v in names.items():
        setattr(TS, k, v)
    try:
        args = types.SimpleNamespace(sublst_arm='B', replay_attempt=None, sublst_keep_attempt=False)
        try:
            TS.run_unit(args, run, '03h_73MHz', '03h', '73MHz', 'V', '2024-12-27', ['detect', 'publish'],
                        os.path.join(root, 'work'))
        except record.Refusal as e:
            seen['refusal'] = str(e)
    finally:
        for k, v in saved.items():
            setattr(TS, k, v)
    u = run.units[-1] if getattr(run, 'units', None) else None
    seen['status'], seen['reason'] = getattr(u, 'status', None), getattr(u, 'reason', '') or seen.get('refusal', '')
    seen['left'] = sorted(f for _d, _s, fs in os.walk(os.path.join(root, 'out', '_leases')) for f in fs if f.endswith('.json'))
    return calls, seen


def test_run_unit_plans_under_the_lease_and_refuses_a_changed_record():
    root = tempfile.mkdtemp(prefix='perhour_seed_')
    try:
        calls, seen = _stubbed_unit(os.path.join(root, 'a'), changed=None)
        assert calls == ['plan', 'plan', 'detect', 'seed_changed', 'publish'], calls     # planned again under the lease
        assert len(seen['holders']) == 1 and not seen['left'], seen                       # held at the engine, released after
        assert os.path.basename(seen['attempt']).startswith('03h_73MHz_V_2024-12-27_'), seen['attempt']
        calls, seen = _stubbed_unit(os.path.join(root, 'b'), changed='the image ledger changed after this attempt')
        assert calls == ['plan', 'plan', 'detect', 'seed_changed'], calls                 # never published
        assert 'NOT published' in seen['reason'] and not seen['left'], seen
        calls, seen = _stubbed_unit(os.path.join(root, 'c'), changed=None, lose_lease=True)
        assert calls == ['plan', 'plan', 'detect'], calls                                 # the lease was lost: no publish
        assert 'no longer holds the lease' in seen['reason'], seen
        calls, seen = _stubbed_unit(os.path.join(root, 'd'), changed=None, resume_ok=True)
        assert calls == ['plan', 'resume', 'resume'], calls       # done by the other run meanwhile: skipped under the lease
        assert seen['status'] == 'skipped-valid' and not seen['left'], seen
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_run_unit_holds_the_lease_and_checks_before_the_publish():
    tree = ast.parse(open(STEP).read())
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    def calls(fn, name):
        return [n for n in ast.walk(funcs[fn]) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == name]
    lease, unit_with = calls('run_unit', 'held_cell_lease'), None
    assert len(lease) == 1
    for n in ast.walk(funcs['run_unit']):                              # the with statement that opens the unit's record
        if isinstance(n, ast.With) and any(isinstance(i.context_expr, ast.Call) and getattr(i.context_expr.func, 'attr', '')
                                           == 'unit' for i in n.items):
            unit_with = n
    assert unit_with is not None and lease[0].lineno < unit_with.lineno          # taken before the unit starts
    assert getattr(unit_with.items[0].context_expr, 'id', '') == 'held'            # and released when the unit ends
    check, pub = calls('run_unit', 'seed_changed'), calls('run_unit', 'publish')
    assert len(check) == 1 and len(pub) == 1 and check[0].lineno < pub[0].lineno
    assert len(calls('detect', 'seed_state')) == 1
    state_line = calls('detect', 'seed_state')[0].lineno
    assert calls('detect', 'seed_attempt')[0].lineno < state_line < calls('detect', 'legacy_call')[0].lineno   # before the engine


def test_several_units_refused_when_the_fit_stage_forks():
    """--workers > 1 with the fit stage refuses before any unit is read: fit_sidecar forks a process pool per unit, and a fork
    while another unit's thread holds a lock (astropy's lazyproperty lock in a FITS read) left the children waiting forever
    (the scratch run of 2026-12-14, 50 minutes). One unit, no fit stage, or a fit without a pool still runs."""
    c = TS.cfg()
    saved_expand, saved_nproc, saved_gb = TS.expand_units, c.search_sublst.FIT_NPROC, TS.gate_backfill

    class Reached(Exception):
        pass

    def reached(args):
        raise Reached('units')

    def go(**kw):
        a = types.SimpleNamespace(**dict(dict(inject=None, stages=None, workers=None), **kw))
        try:
            TS.run(a, types.SimpleNamespace(out_root='/nowhere/scratch_out', dry_run=True))
        except Reached:
            return 'reached the units'
        except Exception as e:                    # noqa: BLE001
            return str(e)
        return 'returned'
    try:
        TS.expand_units = reached
        TS.gate_backfill = lambda args, run: 'gate-backfill ran'        # its units run one after another and fork nothing
        assert go(workers=4, stages='gate-backfill') == 'returned'
        msg = go(workers=2)
        assert msg.startswith('--workers 2: the fit stage forks') and 'one unit per process' in msg, msg
        assert go(workers=3, stages='fit,verify').startswith('--workers 3: the fit stage forks')
        assert go(workers=2, stages='preflight,detect') == 'reached the units'
        assert go(workers=1) == 'reached the units' and go() == 'reached the units'
        c.search_sublst.FIT_NPROC = 1
        assert go(workers=2) == 'reached the units'
    finally:
        TS.expand_units, c.search_sublst.FIT_NPROC, TS.gate_backfill = saved_expand, saved_nproc, saved_gb


OWN = [f'2026-12-11T{w:02d}' for w in range(6)]             # the windows the append searches
OLD, NEW = '20261219T043544', '20261225T220544'            # two earlier searches of the whole cell


def _refusals(root, plan_date='2026-12-11'):
    """A published cell whose earlier searches wrote the night 2026-12-11 down as refused, and an attempt's copy of it."""
    pub, att = os.path.join(root, 'pubcell'), os.path.join(root, 'att')
    ref = os.path.join(pub, 'transients', LABEL_DIR, 'refusals')
    os.makedirs(ref)
    row = '03h,73MHz,{},{},{}\n'.format
    stale = '"not a constituent, and absent from the record (weights.csv)"'
    files = {'stale_input': [row(w, stale, t) for t in (OLD, NEW) for w in ['2026-12-10T00'] + OWN],
             'searchtier': [row(OWN[2], 'coverage 0.61', NEW)],                                   # only the night's own
             'sanity_V': [row('2025-01-04T03', 'rms 3.1', NEW)],                                  # none of the night's
             'datadecisions': [row(OWN[0], 'excluded', NEW)],                                     # a record, not a refusal
             'extraction_V': [f'03h,73MHz,{w},V,too few pixels,{NEW},2026-12-25T23:00:00Z\r\n' for w in ('2025-01-04T01', OWN[5])]}
    for kind, lines in files.items():
        with open(os.path.join(ref, f'03h_73MHz_{kind}_excluded.csv'), 'w', newline='') as f:
            f.write(''.join(lines))
    with open(os.path.join(ref, '03h_Red_stale_input_excluded.csv'), 'w') as f:                   # another cell's
        f.write(row(OWN[0], stale, NEW))
    shutil.copytree(pub, att)
    plan = dict(publish=pub, label=LABEL, cell='03h_73MHz', arm='B', unit='x', date=plan_date, included_dates=OWN,
                lst='03h', band='73MHz', stokes='V', coadd=os.path.join(root, 'coadd'), tree=os.path.join(root, 'tree'))
    return plan, att, ref, os.path.join(att, 'transients', LABEL_DIR, 'refusals'), files


def _read(d):
    out = {}
    for n in sorted(os.listdir(d)):
        with open(os.path.join(d, n), newline='') as f:
            out[n] = f.read()
    return out


def test_an_append_takes_its_own_windows_out_of_the_copied_refusals():
    """The night's windows leave the attempt's copy, every other line stays byte for byte, the published record and the
    exclusions' record are not touched, and the content tests hold the windows no longer for refused."""
    with tempfile.TemporaryDirectory() as root:
        _plan, att, ref, new, files = _refusals(root)
        before, run_dir = _read(ref), os.path.dirname(new)
        assert set(OWN) <= ST.refused_dates(run_dir, 'V')[0]                                 # the case is the real one
        assert TS.drop_own_refusals(run_dir, '03h_73MHz', OWN, ()) == {'stale_input': 12, 'searchtier': 1, 'extraction_V': 1}
        assert _read(ref) == before
        want = dict(before)
        del want['03h_73MHz_searchtier_excluded.csv']
        want['03h_73MHz_stale_input_excluded.csv'] = files['stale_input'][0] + files['stale_input'][7]
        want['03h_73MHz_extraction_V_excluded.csv'] = files['extraction_V'][0]
        assert _read(new) == want
        os.remove(os.path.join(new, '03h_Red_stale_input_excluded.csv'))                          # (the readers take every file)
        assert not set(OWN) & ST.refused_dates(run_dir, 'V')[0]
        assert '2026-12-10T00' in ST.refused_dates(run_dir, 'V')[0]
        assert TS.drop_own_refusals(run_dir, '03h_73MHz', OWN, ()) == {}


def test_an_append_that_would_leave_an_older_search_as_the_newest_is_refused():
    with tempfile.TemporaryDirectory() as root:
        ref = os.path.join(root, 'refusals')
        os.makedirs(ref)
        p = os.path.join(ref, '03h_73MHz_stale_input_excluded.csv')
        old = f'03h,73MHz,2026-12-10T00,x,{OLD}\n'
        for other, excluded, refuse in ((old, [], True), (old, ['2026-12-09'], True), (old, ['2026-12-10'], False),   # not carried
                                        (f'03h,73MHz,2026-12-10T00,x,{NEW}\n', [], False), ('', [], False)):
            with open(p, 'w') as f:
                f.write(f'{other}03h,73MHz,{OWN[0]},x,{NEW}\n')
            try:
                TS.drop_own_refusals(root, '03h_73MHz', OWN, excluded)
                assert not refuse, 'an older search left as the newest was accepted'
            except Refusal as e:
                assert refuse and OLD in str(e) and NEW in str(e), e
            assert os.path.exists(p) == bool(other)
        for kind in sorted(ST.REFUSAL_KINDS):                     # an older row of a kind the engine never carries is no reason
            for q in os.listdir(ref):
                os.remove(os.path.join(ref, q))
            q = os.path.join(ref, f'03h_73MHz_{kind}_excluded.csv')
            with open(q, 'w') as f:
                f.write(f'03h,73MHz,2026-12-10T00,V,x,{OLD},2026-12-19T05:00:00Z\n' if kind.startswith('extraction') else old)
            if kind != 'stale_input':
                with open(p, 'w') as f:
                    f.write(f'03h,73MHz,{OWN[0]},x,{NEW}\n')
            else:
                with open(p, 'a') as f:
                    f.write(f'03h,73MHz,{OWN[0]},x,{NEW}\n')
            try:
                TS.drop_own_refusals(root, '03h_73MHz', OWN, ())
                assert kind not in GP.CARRIED_GATES, kind
            except Refusal:
                assert kind in GP.CARRIED_GATES, kind
        with open(ENGINE) as f:                                    # the kinds are the engine's
            tree = ast.parse(f.read())
        named = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'carried_refusals':
                named |= {n.args[2].value} if isinstance(n.args[2], ast.Constant) else {
                    c.value for m in ast.walk(tree) if isinstance(m, ast.For) and getattr(m.target, 'id', '') == n.args[2].id
                    for c in m.iter.elts}
        assert named == set(GP.CARRIED_GATES), named


def test_publish_removes_an_emptied_refusal_record_and_the_rollback_brings_it_back():
    with tempfile.TemporaryDirectory() as root:
        plan, att, ref, new, _files = _refusals(root)
        before = _read(ref)
        TS.drop_own_refusals(os.path.dirname(new), '03h_73MHz', OWN, ())
        after = _read(new)
        run = types.SimpleNamespace(out_root=os.path.join(root, 'out'))
        u = types.SimpleNamespace(meta={}, note=lambda m: None)
        window = TS.append_window(run, plan, att)                       # what the verify after the publish compares with
        assert window['removed'] == {f'transients/{LABEL_DIR}/refusals/03h_73MHz_searchtier_excluded.csv'}, window['removed']
        _pub, rollback = TS.publish(u, run, plan, att)
        now = TS.cell_manifest(plan['publish'], 2)
        assert TS.window_changes(window['pre'], now, window['written'], window['removed']) == []
        assert _read(ref) == after and '03h_73MHz_searchtier_excluded.csv' not in after
        rollback()
        assert _read(ref) == before
        # a record of other windows that is missing in the attempt: nothing is published
        os.remove(os.path.join(new, '03h_73MHz_sanity_V_excluded.csv'))
        try:
            TS.publish(u, run, plan, att)
            raise AssertionError('a missing record of other windows was accepted')
        except Refusal as e:
            assert 'sanity_V' in str(e) and 'nothing is published' in str(e), e
        assert _read(ref) == before
        # the search of the whole cell (no date) replaces nothing here: its publish keeps to its own rule
        assert TS.emptied_refusals(dict(plan, date=None), att) == []


def _all_tests():
    return sorted((n, f) for n, f in globals().items() if n.startswith('test_') and callable(f))


def main(argv):
    names = argv or [n for n, _ in _all_tests()]
    unknown = sorted(set(names) - {n for n, _ in _all_tests()})
    if unknown:
        print(f'no such test: {", ".join(unknown)}')
        return 2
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
    total = len([n for n, _ in _all_tests() if n in names])
    print(f'{total - fails}/{total} passed')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
