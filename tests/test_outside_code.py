#!/usr/bin/env python3
"""The outside programs v2 runs are the reviewed versions (core/outside_code.py, config/outside_code_pins.json).

Data free, on stub programs and a stub list:
  - when a listed file on disk is another version, no outside program starts (core/legacy.run), also when the changed file is
    not the one started: a wrapper of it, a module that only a forked worker imports; with the listed versions they run;
  - a unit that used outside code is refused at its end when a listed file changed, and when it ran a version that was put back
    meanwhile; a unit without outside code is not held up; a refused unit keeps its own reason; a no-input one is judged too;
  - a process that ran two listed versions of one file goes on; no program outside core/legacy.run is recorded before it is checked;
  - both search steps ask before they publish, before the first file is moved or copied;
  - a program in the listed directories that no part of the list names does not start, nor one that is only named (not_started);
  - a refused start leaves no trace in the process; a file that cannot be read once is tried again; the refusal of a changed
    program is none of a cell (runner.cell_refusals), so the chain stops and no cell is left out;
  - a malformed or unreadable list refuses; --accept adds a version, --write renews and completes the list and refuses with a
    missing program; a module that a listed program imports is named when the list lacks it;
  - the list names every stage program of the one-hour catalog (config catalog.*.STAGE_SCRIPTS) and the Stokes V wrapper.
Where the listed files exist (the cluster): each is on disk in a listed version, and no program that they import or name, or that the
settings name, is missing.
Run: python tests/test_outside_code.py"""
import ast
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
from exopipe.phase3.core import legacy, outside_code, record, runner   # noqa: E402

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
        self.pin(self.main, self.neighbor, not_checked={self.ops: {'loose.py': 'a page'}})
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

    def pin(self, *paths, **parts):
        with open(self.list, 'w') as f:
            json.dump(dict({'roots': {self.ops: {os.path.basename(p): sha1(p) for p in paths}}}, **parts), f)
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
        wrap = os.path.join(s.d, 'wrap.py')                 # as lib/catalog/wraps: a program of this repository runs the listed one
        with open(wrap, 'w') as f:
            f.write(f'import runpy, sys\nrunpy.run_path({s.main!r}, run_name="__main__")\n')
        check(legacy.run(s.main, [o]).ok and legacy.run(wrap, [o]).ok, 'the listed versions run, also behind a wrapper')
        os.remove(o)
        s.write('neighbor.py', 'X = 2\n')
        for what, prog, kw in (('the program that imports it', s.main, {}), ('a wrapper', wrap, {}), ('a program not listed', s.loose, {}),
                               ('a relative path', 'main.py', {'cwd': s.ops}), ('python -c', '-c', {})):
            why = refused(legacy.run, prog, ['pass'] if prog == '-c' else [o], **kw)
            check(why and 'neighbor.py' in why and 'reviewed' in why and 'no child started' in why, f'a changed listed file: {what} does not start: {why}')
        check(not os.path.exists(o), 'and no child ran')
        s.write('neighbor.py', 'X = 1\n')
        with open(s.main) as f:
            text = f.read()
        s.write('main.py', text + '# another version\n')
        check('main.py is' in (refused(legacy.run, s.main, [o]) or ''), 'a changed program itself does not start')
        s.write('main.py', text)
        st = s.unit(lambda u, o: legacy.run(s.main, [o], unit=u), 'after')
        check(st == ('done', ''), f'put back: it runs again, and the refused starts left no trace: {st}')


def test_a_program_in_no_part_of_the_list():
    from exopipe.phase3.lib.serve import scripts
    with Stub() as s:
        o = os.path.join(s.d, 'o')
        new = s.write('new.py', 'import sys\nopen(sys.argv[-1], "w").write("ran")\n')
        os.makedirs(os.path.join(s.ops, 'pages'))
        page = s.write('pages/draw.py', 'import sys\nopen(sys.argv[1], "w").write("ran")\n')
        check(legacy.run(s.loose, [o]).ok, 'not_checked: it runs')
        for what, call in (('by its path', lambda: legacy.run(new, [o])), ('by a relative path', lambda: legacy.run('new.py', [o], cwd=s.ops)),
                           ('as an argument', lambda: legacy.run('-c', ['pass', new, o])), ('in a folder', lambda: legacy.run(page, [o]))):
            os.path.exists(o) and os.remove(o)
            why = refused(call)
            check(why and 'in no part of the list' in why and not os.path.exists(o), f'{what}: not started: {why}')
        with mock.patch.object(scripts, 'path', lambda name: new), mock.patch.object(scripts, 'ops_root', lambda: s.ops):
            why = refused(scripts.run_shell, 'x', [o])
        check(why and 'in no part of the list' in why, f'a serve script: {why}')
        s.pin(s.main, s.neighbor, not_checked={s.ops: {'pages/': 'pages'}}, not_started={s.ops: ['new.py']})
        check(legacy.run(page, [o]).ok, 'not_checked names its folder: it runs')
        check('in no part' in (refused(legacy.run, new, [o]) or ''), 'not_started: not started')
        with mock.patch.object(outside_code, '_repo', lambda: s.ops + '/'):
            check(outside_code.unknown([new]) == [], 'a program of this repository in a listed directory is not judged')


def test_read_errors():
    with Stub() as s:
        o, real, fails, slept = os.path.join(s.d, 'o'), outside_code.differing, [], []

        def flaky(loaded=None):
            if fails:
                raise fails.pop()
            return real(loaded)
        with mock.patch.object(outside_code, 'differing', flaky), mock.patch.object(outside_code.time, 'sleep', slept.append):
            fails[:] = [OSError(116, 'Stale file handle')] * 2
            check(legacy.run(s.main, [o]).ok and len(slept) == 2, f'two read errors: tried again, and it runs {slept}')
            fails[:] = [OSError(116, 'Stale file handle')] * 3
            why = refused(legacy.run, s.main, [o])
            check(why and outside_code.NAME in why and 'Stale' in why, f'three: refused: {why}')


def test_no_cell_is_left_out_for_it():
    with Stub() as s:
        s.write('neighbor.py', 'X = 2\n')
        why = s.unit(lambda u, o: legacy.run(s.main, [o], unit=u), 'cell')[1]
        s.pin(s.main, s.neighbor)
        new = s.write('new.py', '')
        why2 = s.unit(lambda u, o: legacy.run(new, [o], unit=u), 'cell2')[1]
        with mock.patch.object(outside_code, 'PINS_FILE', os.path.join(s.d, 'absent.json')), mock.patch.object(outside_code.time, 'sleep'):
            outside_code.pins.cache_clear()
            why3 = s.unit(lambda u, o: legacy.run(s.main, [o], unit=u), 'cell3')[1]

    def cells(*reasons):
        return runner.cell_refusals({'rc': 2, 'unit_exit': 2, 'refusals_outside_units': 0, 'units': [
            {'unit': f'c{i}', 'cell': f'c{i}', 'status': 'refused', 'reason': r} for i, r in enumerate(reasons)]}, 2)
    check(len(cells('the frame is empty', 'no beam') or []) == 2, 'two cells refused for their own reasons are left out')
    for w in (why, why2, why3):
        check(w and cells('the frame is empty', w) is None, f'one refused for an outside program stops the step: {w}')


def test_at_the_units_end():
    with Stub() as s:
        def child(u, o):
            legacy.run(s.main, [o], unit=u)
        check(s.unit(child, 'same') == ('done', ''), 'listed versions: the unit is done')

        def changed(u, o):                                  # edited while the child runs, by nobody it knows
            child(u, o)
            s.write('neighbor.py', 'X = 2\n')
        st = s.unit(changed, 'during')
        check(st[0] == 'refused' and 'neighbor.py is' in st[1], f'changed during the unit: {st}')
        st = s.unit(lambda u, o: None, 'none')
        check(st[0] == 'refused' and 'neighbor.py' in st[1], f'no output in a process that used outside code: {st}')

        def refuses(u, o):
            u.refuse('its own reason')
        def nothing(u, o):
            child(u, o)
            raise record.NoInput('no candidate')
        st = s.unit(nothing, 'nothing')
        check(st[0] == 'refused' and 'neighbor.py' in st[1], f'no input found by a changed program: {st}')
        check(s.unit(refuses, 'ref') == ('refused', 'its own reason'), 'a refused unit keeps its own reason')
        s.write('neighbor.py', 'X = 1\n')
        check(s.unit(child, 'back') == ('done', ''), 'put back, and never run in the other version: done')


def test_a_unit_without_outside_code():
    with Stub() as s:
        s.write('neighbor.py', 'X = 2\n')

        def plain(u, o):
            with open(o, 'w') as f:
                f.write('a report')
        with mock.patch.dict(record._CODE_RAN, clear=True):
            record._CODE_RAN[os.path.abspath(__file__)] = [sha1(__file__)[:12]]
            check(s.unit(plain, 'report') == ('done', ''), 'a unit that used no outside code is done, whatever changed')
            check(s.unit(lambda u, o: None, 'none')[0] == 'no-input', 'and one without output keeps its outcome')


def test_what_counts_as_outside():
    """The jobs run copies of this repository that lie in a listed directory (exopipe_ops/jobs/_code)."""
    above = os.path.dirname(REPO)
    with Stub() as s:
        with open(s.list, 'w') as f:
            json.dump({'roots': {above: {'x.py': '0' * 40}}}, f)
        check(not outside_code.used([os.path.join(REPO, 'exopipe', 'a.py'), '/usr/lib/b.py', None]), 'this repository is not outside')
        check(outside_code.used([os.path.join(above, 'other', 'a.py')]), 'a neighbor of it in the listed directory is')


def test_a_version_put_back():
    with Stub() as s:
        def own(u, o):
            spec = importlib.util.spec_from_file_location('outside_neighbor', s.neighbor)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            with open(o, 'w') as f:
                f.write('x')
        check(s.unit(own, 'own')[0] == 'done', 'a listed module executed by the process itself: done')

        def back(u, o):
            for text in ('X = 3  # other\n', 'X = 1\n'):
                s.write('neighbor.py', text)
                shutil.rmtree(os.path.join(s.ops, '__pycache__'), ignore_errors=True)
                own(u, o)
        st = s.unit(back, 'back')
        check(st[0] == 'refused' and 'neighbor.py ran as' in st[1] and 'neighbor.py is' not in st[1],
              f'another version ran and was put back: refused {st}')


def test_two_accepted_versions_in_one_process():
    """A process that ran the version before an accepted installation and the one after it goes on; an unknown one stops it."""
    with Stub() as s:
        old = sha1(s.neighbor)
        s.write('neighbor.py', 'X = 2\n')
        new = sha1(s.neighbor)
        s.write('neighbor.py', 'X = 1\n')

        def body(u, o):
            for x in (1, 2, 1):
                s.write('neighbor.py', f'X = {x}\n')
                legacy.run(s.main, [o], unit=u)
        for listed, want in (([old, new], 'done'), ([old], 'refused')):
            with open(s.list, 'w') as f:
                json.dump({'roots': {s.ops: {'main.py': sha1(s.main), 'neighbor.py': listed}}}, f)
            outside_code.pins.cache_clear()
            s.write('neighbor.py', 'X = 1\n')
            try:
                st = s.unit(body, f'n{len(listed)}')
            except record.Refusal as e:
                st = ('refused', str(e))
            check(st[0] == want, f'versions listed {len(listed)}: {st}')
        got = record.ran_hash(['mixed:' + old[:12] + ',' + new[:12], new[:12]])
        check(got == f'mixed:{old[:12]},{new[:12]}', f'each version is named once: {got}')


def test_a_refused_start_leaves_no_trace():
    """Every start outside core/legacy.run goes through outside_code.started: checked first, recorded after."""
    from exopipe.phase3.lib.serve import scripts
    with Stub() as s:
        runner_file = s.write('runner.py', 'import runpy, sys\nsys.argv = sys.argv[1:]\nrunpy.run_path(sys.argv[0], run_name="__main__")\n')
        s.pin(s.main, s.neighbor, runner_file)
        with mock.patch.object(scripts, 'path', lambda name: s.main):
            s.write('main.py', 'print("another version")\n')
            for what, f in (('run_through', lambda: scripts.run_through(runner_file, 'x', [os.path.join(s.d, 'o')], cwd=s.ops)),
                            ('run_shell', lambda: scripts.run_shell('x', [])), ('started', lambda: outside_code.started(s.main))):
                why = refused(f)
                check(why and outside_code.NAME in why and s.main not in record._CODE_RAN, f'{what}: refused and not recorded: {why}')
    lib = os.path.join(REPO, 'exopipe', 'phase3', 'lib')
    direct = [os.path.relpath(os.path.join(d, n), lib) for d, _, fs in os.walk(lib) for n in fs if n.endswith('.py')
              for t in [open(os.path.join(d, n), encoding='utf-8').read()] if 'inplace_script(' in t]
    check(direct == ['search/deep_search.py'], f'only the engine, a checked child, records a program by itself: {direct}')


def test_before_a_search_publishes():
    """Read from the code: the call stands in the function that publishes, before anything is moved, copied or registered."""
    for rel, fn, after in (('lib/search/deep_step.py', 'after_detect', ('stage_publish', 'register_row')),
                           ('lib/search/tier_sublst.py', None, ('publish',)), ('lib/search/tier_snapshot.py', 'ship', ('atomic_many', 'move'))):
        with open(os.path.join(REPO, 'exopipe', 'phase3', rel)) as f:
            tree = ast.parse(f.read())
        funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        name = lambda c: getattr(c.func, 'attr', getattr(c.func, 'id', ''))                            # noqa: E731
        lines = lambda n, what: [c.lineno for c in ast.walk(n) if isinstance(c, ast.Call) and name(c) in what]   # noqa: E731
        home = [n for n in funcs if (n.name == fn if fn else lines(n, after)) and lines(n, ('refuse_changed',))]
        check(len(home) == 1, f'{rel}: one function publishes and asks: {[n.name for n in home]}')
        at = lines(home[0], ('refuse_changed',))
        given = [ast.unparse(a) if hasattr(ast, 'unparse') else getattr(getattr(a, 'func', None), 'attr', '') for c in ast.walk(home[0])
                 if isinstance(c, ast.Call) and name(c) == 'refuse_changed' for a in c.args[1:]]
        check(len(given) == 1 and '_loaded_code' in given[0], f'{rel}: also with the versions that ran: {given}')
        moves = lines(home[0], after + (('rename',) if fn is None else ()))
        check(len(at) == 1 and moves and at[0] < min(moves), f'{rel}: asked at line {at}, published at {moves}')
        others = [n.name for n in funcs if n is not home[0] and n.name not in after and lines(n, after)]
        # a rebase's earlier steps go to its own private folder (out=inter); its last one through after_detect
        if fn != 'ship':
            check(others == (['_rebase_steps'] if fn else []), f'{rel}: nobody else publishes: {others}')


def test_the_list():
    with Stub() as s:
        for text, what in (('{"roots": {"%s": {"main.py": "123"}}}' % s.ops, 'a short hash'), ('{"roots": {}}', 'an empty list'),
                           ('{"roots": {"%s": {"main.py": []}}}' % s.ops, 'no version'), ('not json', 'an unreadable list')):
            with open(s.list, 'w') as f:
                f.write(text)
            outside_code.pins.cache_clear()
            why = refused(legacy.run, s.main, [os.path.join(s.d, 'x')])
            check(why and 'cannot be checked' in why, f'{what} refuses: {why}')
        s.pin(s.main, s.neighbor)

        def tool(*argv):
            out = io.StringIO()
            outside_code.pins.cache_clear()
            with contextlib.redirect_stdout(out):
                rc = outside_code.main(list(argv))
            outside_code.pins.cache_clear()
            return rc, out.getvalue()

        def listed():
            with open(s.list) as f:
                return json.load(f)['roots'][s.ops]
        main1, old, new = sha1(s.main), sha1(s.neighbor), os.path.join(s.d, 'new.py')
        check(tool()[0] == 0, 'nothing differs: 0')
        with open(new, 'w') as f:
            f.write('X = 4\n')
        check(tool('--accept', f'{s.neighbor}={new}')[0] == 0 and listed() == {'main.py': main1, 'neighbor.py': sorted([old, sha1(new)])},
              '--accept adds the new version beside the present one')
        ran = []
        for src in (None, new):                             # before and after the installation nothing stops
            if src:
                shutil.copy(src, s.neighbor)
            ran.append(legacy.run(s.main, [os.path.join(s.d, 'y')]).ok)
        check(ran == [True, True], 'both versions run')
        tool('--write')
        check(listed() == {'main.py': main1, 'neighbor.py': sha1(new)}, '--write leaves the version on disk')
        s.write('neighbor.py', 'X = 5\n')
        check(tool()[0] == 1, 'a difference: 1')
        s.write('late.py', 'Y = 1\n')
        s.write('neighbor.py', 'def f():\n    import late\n')
        rc, out = tool()
        check(rc == 1 and 'late.py is not listed' in out, f'an imported module that the list lacks is named: {out.strip()}')
        tool('--write')
        check(set(listed()) == {'main.py', 'neighbor.py', 'late.py'} and tool()[0] == 0, '--write completes the list')
        repo = os.path.join(s.d, 'repo')
        os.makedirs(os.path.join(repo, 'exopipe', 'phase3'))
        with open(os.path.join(repo, 'exopipe', 'phase3', 'conf.py'), 'w') as f:
            f.write(f'"""main.py"""\nA, B, C = "tool.py", "{s.ops}/tool2.py", "see tool3.py"\n'
                    f'D, E = "{{ops}}/tool4.py", "bash {s.ops}/tool5.sh"\n')
        for n in ('tool.py', 'tool2.py', 'tool3.py', 'tool4.py', 'tool5.sh'):
            s.write(n, '')
        with mock.patch.object(outside_code, '_repo', lambda: repo + '/'):
            out = tool()[1]
        check('tool.py is not listed; exopipe/phase3/conf.py names it' in out and 'tool2.py is' in out and 'tool3.py' not in out
              and 'tool4.py is' in out and 'tool5.sh is' in out,
              f'a program that the settings name is reported: {out.strip()}')
        s.write('neighbor.py', '"""see tool.py"""\ndef f():\n    """tool.py"""\n    import late\n')
        check('tool.py' not in tool()[1], 'a program named in a docstring is not named')
        with open(new, 'w') as f:
            f.write('import subprocess\nsubprocess.run(["python", "-c", "import more"])\nsubprocess.run(["python", f"{0}/tool.py"])\n')
        s.write('more.py', '')
        rc, out = tool('--accept', f'{s.neighbor}={new}')
        check('tool.py is not listed' in out and 'names it' in out and 'more.py is not listed' in out and 'imports it' in out,
              f'--accept looks at what the new version imports and names: {out.strip()}')
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                rc = tool('--write', '--accept', f'{s.neighbor}={new}')
            except SystemExit as e:
                rc = e.code
        check(rc == 2, '--write and --accept together are refused')
        os.remove(s.neighbor)
        before = listed()
        check(tool('--write')[0] == 2 and listed() == before, '--write refuses with a missing program and writes nothing')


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
    d = outside_code.differing({p: sha1(p) for p in here})
    check(len(here) == len(outside_code.pins()) and not d, f'{len(here)} of {len(outside_code.pins())} listed programs are here, '
                                                           f'in a listed version: {d}')
    more = outside_code.unlisted()
    check(not more, f'everything that they import or name, or the settings name, is in the list: {sorted(more)}')


def main():
    for t in (test_before_the_start, test_a_program_in_no_part_of_the_list, test_read_errors, test_no_cell_is_left_out_for_it,
              test_at_the_units_end, test_a_unit_without_outside_code, test_what_counts_as_outside, test_a_version_put_back,
              test_two_accepted_versions_in_one_process, test_a_refused_start_leaves_no_trace,
              test_before_a_search_publishes, test_the_list, test_the_real_list):
        t()
    print(f'{"FAILED" if FAILED else "all checks passed"}: {len(FAILED)} check(s) failed')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
