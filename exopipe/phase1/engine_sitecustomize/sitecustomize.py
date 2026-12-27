"""v2's safe copies (exopipe/_safe_copy.py) in every Python process of the GPU engine: engine_step.py puts this folder on
PYTHONPATH. The engine moves its images to Lustre with shutil.move, which checks nothing and then deletes the original; with
this, a short copy is refused and the original kept. A process that cannot install them does not start. Python 3.6+."""
import importlib.util
import os
import sys

try:
    _spec = importlib.util.spec_from_file_location('exopipe_safe_copy', os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', '..', '_safe_copy.py'))
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    _module.install()
except BaseException as e:                                        # noqa: B036 - whatever it is, no unchecked copy
    sys.stderr.write(f'SAFE-COPY: not installed, this process does not start: {e!r}\n')
    sys.stderr.flush()
    os._exit(97)
