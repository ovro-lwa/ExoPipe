#!/usr/bin/env python3
"""The outside programs v2 runs are the reviewed versions (core/outside_code.py, config/outside_code_pins.json).

Data free, on stub programs and a stub list:
  - a listed program that differs on disk is refused before its child starts (core/legacy.run); the same version runs; a
    program that the list does not name runs whatever its content, and so does a copy of a listed one at another path;
  - a unit that wrote a good output is refused at its end when a child loaded a listed neighbor in another version, when the
    process itself executed one, and when a listed file ran in two versions; with the listed versions it is done;
  - a unit refused or without output for its own reason keeps that reason;
  - a malformed or unreadable list raises; --write renews exactly the hashes that differ and refuses with a missing program;
  - the list names every stage program of the one-hour catalog (config catalog.*.STAGE_SCRIPTS) and the Stokes V wrapper.
Where the listed files exist (the cluster): each is on disk in the listed version.
Run: python tests/test_outside_code.py"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

from exopipe.phase3.config import CFG                          # noqa: E402
from exopipe.phase3.core import legacy, outside_code, record   # noqa: E402

FAILED = []


def check(ok, text):
    print(('PASS ' if ok else 'FAIL ') + text)
    if not ok:
        FAILED.append(text)


def sha1(path):
    with open(path, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()


class Stub:
    """Stub outside programs: main.py imports neighbor.py, both listed; loose.py is not listed."""

    def __enter__(self):
        self.d = tempfile.mkdtemp(prefix='test_outside_code_')
        self.ops = os.path.join(self.d, 'exopipe_ops')
        os.makedirs(self.ops)
        self.main = self.write('main.py', 'import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n'
                                          'import neighbor\nopen(sys.argv[1], "w").write("ran")\n')
        self.neighbor = self.write('neighbor.py', 'X = 1\n')
        self.loose = self.write('loose.py', 'import sys\nopen(sys.argv[1], "w").write("ran")\n')
        self.list = os.path.join(self.d, 'pins.json')
        self.pin(self.main, self.neighbor)
        self.patches = [mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [self.ops]),
                        mock.patch.object(CFG.site, 'PYTHON', {'default': sys.executable}),
                        mock.patch.object(outside_code, 'PINS_FILE', self.list)]
        for p in self.patches:
            p.start()
        outside_code.pins.cache_clear()
        return self

    def write(self, rel, text):
        p = os.path.join(self.ops, rel)
        with open(p, 'w') as f:
            f.write(text)
        return p

    def pin(self, *paths):
        with open(self.list, 'w') as f:
            json.dump({'roots': {self.ops: {os.path.basename(p): sha1(p) for p in paths}}}, f)
        outside_code.pins.cache_clear()

    def unit(self, body, name='u'):
        """The unit's (status, reason) after ``body(u, path of its output)``."""
        run = record.Run('t_outside', ['t'], os.path.join(self.d, 'out'), CFG)
        with run.unit(name) as u:
            o = os.path.join(self.d, f'{name}.txt')
            body(u, o)
            if os.path.exists(o):
                u.add_output(o, 'other', test=False)
        return u.status, u.reason

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()
        outside_code.pins.cache_clear()
        for p in [p for p in record._CODE_RAN if p.startswith(self.d + '/')]:
            record._CODE_RAN.pop(p, None)
            record._SCRIPTS.pop(p, None)
        shutil.rmtree(self.d, ignore_errors=True)


def refused(f, *a, **k):
    try:
        f(*a, **k)
    except record.Refusal as e:
        return str(e)
    return None


def test_before_the_start():
    with Stub() as s:
        o = os.path.join(s.d, 'o')
        res = legacy.run(s.main, [o])
        check(res.ok and os.path.exists(o), 'the listed version runs')
        os.remove(o)
        s.write('main.py', 'import sys\nopen(sys.argv[1], "w").write("other")\n')
        why = refused(legacy.run, s.main, [o])
        check(why and 'main.py' in why and 'reviewed version' in why, f'a changed listed program is refused, named: {why}')
        check(not os.path.exists(o), 'and its child never started')
        check(legacy.run(s.loose, [o]).ok, 'a program that the list does not name runs')
        copy = os.path.join(s.d, 'main.py')
        shutil.copy(s.main, copy)
        check(legacy.run(copy, [o]).ok, 'a changed copy at another path is not judged')
        why = refused(legacy.run, 'main.py', [o], cwd=s.ops)
        check(why, 'a relative path is judged from the child\'s folder')


def test_at_the_units_end():
    with Stub() as s:
        def child(u, o):
            legacy.run(s.main, [o], unit=u)
        st = s.unit(child, 'same')
        check(st == ('done', ''), f'listed versions: the unit is done {st}')
        s.write('neighbor.py', 'X = 2\n')
        st = s.unit(child, 'neighbor')
        check(st[0] == 'refused' and 'neighbor.py' in st[1], f'a changed neighbor of the child refuses the unit: {st}')
        s.pin(s.main)
        st = s.unit(child, 'unlisted')
        check(st == ('done', ''), f'a changed file that the list does not name: done {st}')


def test_in_this_process():
    with Stub() as s:
        def own(u, o):
            spec = importlib.util.spec_from_file_location('outside_neighbor', s.neighbor)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            with open(o, 'w') as f:
                f.write('x')
        check(s.unit(own, 'own')[0] == 'done', 'a listed module executed by the process itself: done')
        s.write('neighbor.py', 'X = 3  # other\n')
        shutil.rmtree(os.path.join(s.ops, '__pycache__'), ignore_errors=True)
        st = s.unit(own, 'own2')
        check(st[0] == 'refused' and 'mixed:' in st[1], f'two versions in one process: refused {st}')

        def nothing(u, o):
            pass
        check(s.unit(nothing, 'none')[0] == 'no-input', 'a unit without output keeps its own outcome')

        def refuses(u, o):
            u.refuse('its own reason')
        check(s.unit(refuses, 'ref') == ('refused', 'its own reason'), 'a refused unit keeps its own reason')


def test_the_list():
    with Stub() as s:
        for text, what in (('{"roots": {"%s": {"main.py": "123"}}}' % s.ops, 'a short hash'), ('{"roots": {}}', 'an empty list'),
                           ('not json', 'an unreadable list')):
            with open(s.list, 'w') as f:
                f.write(text)
            outside_code.pins.cache_clear()
            try:
                legacy.run(s.main, [os.path.join(s.d, 'x')])
                ok = False
            except ValueError:
                ok = True
            check(ok, f'{what} raises')
        s.pin(s.main, s.neighbor)
        def tool(*argv):
            with contextlib.redirect_stdout(io.StringIO()):
                return outside_code.main(list(argv))
        check(tool() == 0, 'nothing differs: 0')
        old = sha1(s.main)
        s.write('neighbor.py', 'X = 4\n')
        check(tool() == 1, 'a difference: 1')
        tool('--write')
        with open(s.list) as f:
            new = json.load(f)['roots'][s.ops]
        check(new == {'main.py': old, 'neighbor.py': sha1(s.neighbor)}, '--write renews the hash that differs, no other')
        os.remove(s.neighbor)
        outside_code.pins.cache_clear()
        check(tool('--write') == 2, '--write refuses with a missing program')


def test_the_real_list():
    outside_code.pins.cache_clear()
    names = {os.path.basename(p) for p in outside_code.pins()}
    need = set(CFG.catalog_incremental.STAGE_SCRIPTS.values()) | {CFG.catalog_incremental.BUILDER, CFG.catalog_incremental.ASTROM_MODULE,
                                                             os.path.basename(CFG.search_fpgate.WRAPPER)}
    check(need <= names, f'the list names every stage program of the one-hour catalog; missing: {sorted(need - names)}')
    here = [p for p in outside_code.pins() if os.path.isfile(p)]
    if not here:
        print('note: the listed files are not on this machine')
        return
    d = outside_code.differing({p: sha1(p) for p in outside_code.pins() if os.path.isfile(p)})
    check(len(here) == len(outside_code.pins()) and not d, f'{len(here)} of {len(outside_code.pins())} listed programs are here, '
                                                           f'in the listed version: {d}')


def main():
    for t in (test_before_the_start, test_at_the_units_end, test_in_this_process, test_the_list, test_the_real_list):
        t()
    print(f'{"FAILED" if FAILED else "all checks passed"}: {len(FAILED)} check(s) failed')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
