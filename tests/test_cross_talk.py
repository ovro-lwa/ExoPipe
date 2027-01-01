"""The files of the nightly cross-talk recording: what an hour waits for, and which file each subband's plan names (exopipe/phase1/cross_talk.py)."""
import hashlib
import json
import os
import types

import pytest

from exopipe.phase1 import cross_talk as X

NIGHT, DAY = 'night.mat', 86400
SHA = {NIGHT: 'a' * 64, 'other.mat': 'b' * 64}


def write(root, night, passed=('73MHz',), failed=(), settings=NIGHT, sha=None, **over):
    d = root / night
    d.mkdir(parents=True)
    rows = []
    for sb in passed:
        (d / f'{sb}.npz').write_bytes(f'{night} {sb}'.encode())
        rows.append({'subband': sb, 'pass': True, 'file': f'/elsewhere/{sb}.npz',
                     'sha256': hashlib.sha256(f'{night} {sb}'.encode()).hexdigest()})
    rows += [{'subband': sb, 'pass': False, 'reason': f'{sb} was bad'} for sb in failed]
    rec = dict({'night': night.replace('-', ''), 'night_settings_file': f'/opsdata/{settings}', 'night_settings_sha256': sha or SHA[settings],
                'subbands': rows}, **over)
    (d / 'record.json').write_text(json.dumps(rec))


def test_an_hour_waits_for_its_record_until_the_hour_set(tmp_path):
    t = X._midnight('2027-01-02')
    assert '2027-01-02 yet (awaited until 6 h UTC)' in X.waits(str(tmp_path), '2027-01-02', 6, t + 3 * 3600)
    assert X.waits(str(tmp_path), '2027-01-02', 6, t + 6 * 3600) is None
    write(tmp_path, '2027-01-02')
    assert X.waits(str(tmp_path), '2027-01-02', 6, t + 3 * 3600) is None


@pytest.mark.parametrize('text, said', [('{"night": ', 'cannot be read'), (None, 'cannot be read'), ('[1]', 'holds no list of subbands'),
                                        ('{"night": "20270102"}', 'holds no list of subbands'),
                                        ('{"night": "20270102", "subbands": [1]}', 'holds no list of subbands'),
                                        ('{"night": "20270101", "subbands": []}', 'is of the night 20270101')])
def test_a_record_that_cannot_be_used_is_no_record(tmp_path, text, said):
    write(tmp_path, '2027-01-01')
    (tmp_path / '2027-01-02').mkdir()
    p = tmp_path / '2027-01-02' / 'record.json'
    p.write_text(text) if text else p.mkdir()                                        # a folder: an OSError as without the right to read
    with pytest.raises(RuntimeError, match=said):
        X.record(str(tmp_path), '2027-01-02')
    assert said in X.waits(str(tmp_path), '2027-01-02', 6, X._midnight('2027-01-02'))
    got = X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'last-passing')
    assert got['night'] == '2027-01-01' and said in got['reason']


def test_the_file_of_the_hours_own_night_first(tmp_path):
    for n in ('2027-01-01', '2027-01-02', '2027-01-03'):
        write(tmp_path, n)
    got = X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'last-passing')
    assert got == {'night': '2027-01-02', 'path': str(tmp_path / '2027-01-02' / '73MHz.npz'), 'own': True, 'reason': None,
                   'sha256': hashlib.sha256(b'2027-01-02 73MHz').hexdigest(), 'settings_file': NIGHT, 'settings_sha256': SHA[NIGHT]}


def test_a_failed_subband_takes_the_newest_earlier_night_or_none_never_a_later_one(tmp_path):
    write(tmp_path, '2026-12-30'), write(tmp_path, '2026-12-31'), write(tmp_path, '2027-01-01', failed=('73MHz',), passed=())
    write(tmp_path, '2027-01-02', failed=('73MHz',), passed=('46MHz',)), write(tmp_path, '2027-01-03')
    got = X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'last-passing')
    assert (got['night'], got['own']) == ('2026-12-31', False) and got['reason'] == '2027-01-02: 73MHz was bad; 2027-01-01: 73MHz was bad'
    assert X.choose(str(tmp_path), '2027-01-02', '46MHz', NIGHT, 'none')['own']
    assert X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'none') == {'path': None, 'own': False, 'reason': '2027-01-02: 73MHz was bad'}


def test_a_night_without_a_recording(tmp_path):
    write(tmp_path, '2026-12-31')
    got = X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'last-passing')
    assert got['night'] == '2026-12-31' and got['reason'] == '2027-01-02: no recording'
    assert X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'none') == {'path': None, 'own': False, 'reason': '2027-01-02: no recording'}
    assert X.choose(str(tmp_path / 'nowhere'), '2027-01-02', '73MHz', NIGHT, 'last-passing')['path'] is None


@pytest.mark.parametrize('night', ['2027-01-02', '2027-01-01'])
def test_the_record_of_a_failed_night_ends_the_wait_and_gives_no_file(tmp_path, night):
    """as cross_talk_nightly_wait_and_reduce writes it: no analog settings, every subband pass false with the same reason"""
    write(tmp_path, '2026-12-31')
    write(tmp_path, night, passed=(), night_settings_file=None, night_settings_sha256=None,
          subbands=[{'subband': '73MHz', 'pass': False, 'reason': 'the driver skipped the night'}])
    assert X.waits(str(tmp_path), night, 6, X._midnight(night)) is None
    got = X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'last-passing')
    assert got['night'] == '2026-12-31' and f'{night}: the driver skipped the night' in got['reason']


def test_files_of_other_analog_settings_are_not_taken(tmp_path):
    write(tmp_path, '2026-12-30'), write(tmp_path, '2026-12-31', settings='other.mat'), write(tmp_path, '2027-01-01', sha='c' * 64)
    write(tmp_path, '2027-01-02', passed=(), failed=('73MHz',))
    got = X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'last-passing')        # 01-01: the same name, another content
    assert got['night'] == '2026-12-30' and 'other.mat' in got['reason'] and 'cccccccccccc' in got['reason']
    got = X.choose(str(tmp_path), '2027-01-02', '73MHz', 'lowfreq.mat', 'last-passing')
    assert got['path'] is None and 'the hour has lowfreq.mat' in got['reason']


@pytest.mark.parametrize('fault', ['file', 'content', 'sha256', 'pass'])
def test_a_row_without_its_file_checksum_or_pass_is_not_taken(tmp_path, fault):
    write(tmp_path, '2027-01-02')
    assert X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'last-passing')['own']
    p = tmp_path / '2027-01-02' / 'record.json'
    rec = json.loads(p.read_text())
    if fault == 'file':
        os.remove(tmp_path / '2027-01-02' / '73MHz.npz')
    elif fault == 'content':
        (tmp_path / '2027-01-02' / '73MHz.npz').write_text('others')
    else:
        rec['subbands'][0][fault] = {'sha256': 'abc', 'pass': 'yes'}[fault]
        p.write_text(json.dumps(rec))
    assert X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'last-passing')['path'] is None


def test_an_unknown_word_for_a_failed_night_is_refused(tmp_path):
    with pytest.raises(ValueError, match='not one of'):
        X.choose(str(tmp_path), '2027-01-02', '73MHz', NIGHT, 'newest')


def test_the_settings_of_most_of_the_hour(tmp_path):
    log = tmp_path / 'log'
    log.write_bytes(b'Thu\t1000\tpipeline\tday.mat\t1.0\nbroken line\nby hand\tsoon\tgh\tx.mat\t1\n\xff\t5\nThu\t5000\tpipeline\t/x/p1.mat\t1\n'
                    b'Thu\t6000\tpipeline\tp2.mat\t1.0\nThu\t7000\tpipeline\t/x/night.mat\t1.0\n')
    got = [X.settings_of(a, a + 3600, str(log)) for a in (900, 1000, 3000, 5300, 6900, 90000)]      # 5300: patterns first, night.mat longest
    assert got == ['day.mat', 'day.mat', 'day.mat', 'night.mat', 'night.mat', 'night.mat']
    with pytest.raises(RuntimeError, match='names no settings'):
        X.settings_of(0, 1000, str(log))


def test_the_driver_waits_and_hands_the_folder_to_the_plan(monkeypatch, tmp_path):
    from exopipe.phase3.core import front
    fr = types.SimpleNamespace(CROSS_TALK_ROOT='', CROSS_TALK_UNTIL_H=6.0)
    monkeypatch.setattr(front, '_cfg', lambda: types.SimpleNamespace(front=fr))
    assert front.cross_talk_wait('04h', '2027-01-02') is None                        # switched off
    fr.CROSS_TALK_ROOT = str(tmp_path)
    monkeypatch.setattr(X.time, 'time', lambda: X._midnight('2027-01-02') + 3 * 3600)
    assert front.cross_talk_wait('04h', '2027-01-02').startswith(f'{front.NO_CROSS_TALK}: none in ')
    write(tmp_path, '2027-01-02')
    assert front.cross_talk_wait('04h', '2027-01-02') is None
