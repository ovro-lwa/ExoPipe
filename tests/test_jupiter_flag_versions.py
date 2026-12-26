"""Gate J30 (the Jupiter check of flagged integrations runs tested code only) knows two versions of the QA module by name:
production's and this package's own, which differs only in WHEN the output root is read (#214). A third version is refused, by the
gate and by the content test. This package's own files must be the pinned ones, so a later edit of them fails here first.
No cluster data: python tests/test_jupiter_flag_versions.py"""
import hashlib
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from exopipe.phase1 import jupiter_flag_backfill as jfb      # noqa: E402
from exopipe.phase1 import jupiter_flag_qa as jfq            # noqa: E402
from exopipe.phase3.config import CFG                        # noqa: E402
from exopipe.phase3.core.record import Refusal               # noqa: E402
from exopipe.phase3.lib.jupiter import flag                  # noqa: E402
from exopipe.phase3.lib.jupiter import tests as jtests       # noqa: E402

TOOL, QA = (os.path.join(ROOT, 'exopipe', 'phase1', f'jupiter_flag_{n}.py') for n in ('backfill', 'qa'))
# this package's text -> production's (each must occur once)
TO_PRODUCTION = (
    ('phase1_flagged"   # read when called: phase_roots may set it\n', 'phase1_flagged"\n'),
    ('subband, root=None):\n    """<root>/<lst>/<date>/<run>/<subband>; root None = JOVIAN_ROOT as it is when called '
     '(exopipe.common.phase_roots sets it\n    from EXOPIPE_JUPITER_ROOT in the driver front end\'s refactor window)."""\n'
     '    return os.path.join(root or JOVIAN_ROOT, lst,', 'subband, root=JOVIAN_ROOT):\n    return os.path.join(root, lst,'))


def sha(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def gate(tool, qa):
    """The refusal's text, '' where the gate passes."""
    F = CFG.jupiter_flag
    old = F.TOOL, F.QA_MODULE
    F.TOOL, F.QA_MODULE = tool, qa
    try:
        flag.code_gate()
        return ''
    except Refusal as e:
        return str(e)
    finally:
        F.TOOL, F.QA_MODULE = old


def content(folder, tool=None, qa=None):
    """The detail line of the content test on an empty folder, with the modules' files as given."""
    old = jfb.__file__, jfq.__file__
    jfb.__file__, jfq.__file__ = tool or old[0], qa or old[1]
    try:
        ok, _, detail = jtests.flagged_verify_tree(folder)
        assert not ok                                        # an empty folder never passes
        return detail
    finally:
        jfb.__file__, jfq.__file__ = old


def main():
    F = CFG.jupiter_flag
    with tempfile.TemporaryDirectory(prefix='jfv_') as d:
        def write(name, text):
            p = os.path.join(d, name)
            with open(p, 'w', encoding='utf-8', newline='') as fh:
                fh.write(text)
            return p
        with open(QA, encoding='utf-8', newline='') as fh:
            own = fh.read()
        prod = own
        for a, b in TO_PRODUCTION:
            assert prod.count(a) == 1, a
            prod = prod.replace(a, b)
        production, third = write('production.py', prod), write('third.py', own.replace('DETECT_SNR = 10.0', 'DETECT_SNR = 9.0'))
        empty = os.path.join(d, 'empty')
        os.mkdir(empty)
        assert sha(TOOL) == F.TOOL_SHA256 and sha(QA) == F.QA_SHA256_V2, "this package's own files are not the pinned versions"
        assert sha(production) == F.QA_SHA256 != F.QA_SHA256_V2, 'the two versions differ in more than the output root'
        assert sha(third) not in (F.QA_SHA256, F.QA_SHA256_V2)
        assert {'QA_SHA256', 'QA_SHA256_V2'} <= set(F.PROTECTED_KEYS)
        for qa in (QA, production):
            assert gate(TOOL, qa) == '', qa
            assert content(empty, qa=qa).startswith(f'{empty} holds no '), qa
        for tool, qa, bad in ((TOOL, third, third), (third, QA, third), (production, QA, production), (QA, QA, QA),
                              (TOOL, TOOL, TOOL), (TOOL, os.path.join(d, 'absent.py'), os.path.join(d, 'absent.py'))):
            assert f'tested code only: {bad} is not the tested version' in gate(tool, qa), (tool, qa)
        for kw in (dict(qa=third), dict(tool=third), dict(tool=production), dict(tool=QA), dict(qa=TOOL)):
            assert content(empty, **kw) == f'{list(kw.values())[0]} is not a tested version (sha256 not pinned; gate J30)', kw
    print('PASS: two named versions of the QA module, no third; the gate and the content test agree')


if __name__ == '__main__':
    main()
