#!/usr/bin/env python3
"""The image size and pixel scale of each subband in v2's CPU Phase 1 (exopipe/phase1/image_grid.py).

Before: every subband was imaged with the lists of pipeline_config as they stand, 4096 x 4096 pixels at 0.03125 deg, while
production replaces both per subband.

1. The wsclean commands of the pilot snapshot and of all seven science images, evaluated from process_subband's own source for
   each of the 15 subbands, carry the size and scale of the archived images, and differ from pipeline_config's lists in
   nothing else.  This covers both places that build the arguments: process_subband (the snapshot) and hour_v_step.imaging_args
   (the science images).
2. A subband without a grid is refused in both places, never imaged on another subband's grid.
3. Arguments without one -size and one -scale are an error.
4. The table equals phase2_config.NEW_IMAGE_PARAMS, the grids Phase 2 is written for.
Data-free: neither process_subband nor casacore is imported."""
import ast
import copy
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
from exopipe.common import phase2_config, pipeline_config as config            # noqa: E402
from exopipe.common.exclusions import SubbandRefusal                           # noqa: E402
from exopipe.phase1 import hour_v_step, image_grid                             # noqa: E402

# Read on 2026-12-26 from the wsclean commands in the HISTORY of the archived images of LST 10h 2024-12-29
# (Run_20260331_171539) and LST 12h 2025-01-03 (Run_20260622_014323): 510 science images (every interval of all seven kinds)
# and three pilot snapshots per subband and hour; both hours agree in every subband.  '-size N N', '-scale S'
ARCHIVE = {'18MHz': ('1507', '0.0767'), '23MHz': ('1507', '0.0767'), '27MHz': ('1507', '0.0767'),
           '32MHz': ('1507', '0.0767'), '36MHz': ('1507', '0.0767'),
           '41MHz': ('2357', '0.049'), '46MHz': ('2357', '0.049'), '50MHz': ('2357', '0.049'),
           '55MHz': ('2357', '0.049'), '59MHz': ('2357', '0.049'),
           '64MHz': ('3122', '0.037'), '69MHz': ('3122', '0.037'), '73MHz': ('3122', '0.037'),
           '78MHz': ('3122', '0.037'), '82MHz': ('3122', '0.037')}


def _command_source(target):
    """The one expression process_subband.run_stage_image assigns to target (cmd_pilot: the snapshot; cmd: a science image)"""
    with open(os.path.join(ROOT, 'exopipe', 'phase1', 'process_subband.py'), encoding='utf-8') as f:
        tree = ast.parse(f.read())
    stage = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_stage_image'][0]
    found = [n.value for n in ast.walk(stage) if isinstance(n, ast.Assign)
             and [getattr(t, 'id', None) for t in n.targets] == [target]]
    assert len(found) == 1, (target, len(found))
    return compile(ast.Expression(found[0]), target, 'eval')


def _commands(subband):
    """[(the list in pipeline_config, the command process_subband runs)] of the subband: the snapshot, then every science image"""
    ns = dict(os=types.SimpleNamespace(environ={}), config=config, image_grid=image_grid, hour_v_step=hour_v_step,
              subband_val=subband, wsclean_j=1, wsclean_j_pilot=1, n_ints=2, concat_ms='x.ms', pilot_path='p', full_path='f')
    out = [(config.SNAPSHOT_PARAMS['args'], eval(_command_source('cmd_pilot'), dict(ns)))]
    science = _command_source('cmd')
    return out + [(step['args'], eval(science, dict(ns, step=step))) for step in config.IMAGING_STEPS]


@pytest.mark.parametrize('subband', sorted(ARCHIVE))
def test_every_command_has_the_archived_grid(subband):
    before = copy.deepcopy((config.SNAPSHOT_PARAMS, config.IMAGING_STEPS))
    npix, scale = ARCHIVE[subband]
    commands = _commands(subband)
    assert len(commands) == 1 + 7
    for listed, cmd in commands:
        i, j = cmd.index('-size'), cmd.index('-scale')
        assert (cmd[i + 1:i + 3], cmd[j + 1]) == ([npix, npix], scale), (subband, cmd)
        assert cmd.count('-size') == cmd.count('-scale') == 1, cmd
        # nothing else of the list changes, nor its order ('wsclean', '-j', '1' come first)
        k, m = listed.index('-size'), listed.index('-scale')
        want = list(listed)
        want[k + 1:k + 3], want[m + 1] = [npix, npix], scale
        assert cmd[:3] == ['wsclean', '-j', '1'] and cmd[3:3 + len(want)] == want, cmd
    assert (config.SNAPSHOT_PARAMS, config.IMAGING_STEPS) == before, "pipeline_config's lists were changed in place"


def test_the_subbands_are_the_15_of_the_configuration():
    assert set(image_grid.GRID) - {'13MHz'} == set(ARCHIVE) == set(phase2_config.ALL_SUBBANDS) and len(ARCHIVE) == 15


def test_13mhz_has_the_grid_of_18mhz():
    """No archived CPU image has 13 MHz; the size is that of production's GPU images (LST 00h, 2026-12-26: 1508 pixels, 0.0767 deg)"""
    assert image_grid.GRID['13MHz'] == image_grid.GRID['18MHz'] == (1507, 0.0767)


@pytest.mark.parametrize('subband', ['12MHz', '60MHz', '18', '', None])
def test_a_subband_without_a_grid_is_refused(subband):
    builders = [lambda: image_grid.grid_args(config.SNAPSHOT_PARAMS['args'], subband)]
    builders += [lambda s=s: hour_v_step.imaging_args(s, subband) for s in config.IMAGING_STEPS]
    builders += [lambda: _commands(subband)]
    for build in builders:
        with pytest.raises(SubbandRefusal) as e:
            build()
        assert e.value.step == 'image grid' and str(e.value).startswith(f'{subband}: no image grid'), str(e.value)


@pytest.mark.parametrize('args', [['-size', '1', '1'], ['-scale', '1'], [], ['-size', '1', '1', '-scale', '1', '-scale', '2']])
def test_arguments_without_one_grid_are_an_error(args):
    with pytest.raises(ValueError):
        image_grid.grid_args(args, '50MHz')


def test_the_grids_are_those_phase2_is_written_for():
    for subband in phase2_config.ALL_SUBBANDS:
        npix, scale = image_grid.GRID[subband]
        p = phase2_config.NEW_IMAGE_PARAMS[phase2_config.SUBBAND_TO_BAND[subband]]
        assert (npix, scale) == (p['npix'], p['cdelt_deg']), subband


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
