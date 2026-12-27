"""The image grid of each subband: the wsclean -size and -scale of every pilot snapshot and science image, put into the
arguments of pipeline_config.SNAPSHOT_PARAMS and IMAGING_STEPS where a command is built (process_subband, hour_v_step), as
production does (ORCA orca/tasks/subband_tasks.py _patch_size_args, _patch_scale_arg). Free of heavy imports
(tests/test_image_grid.py).

The table is here, not in exopipe/common/pipeline_config.py, whose lists still say 4096 pixels at 0.03125 deg: that file must
stay production's text (dewarp gate G-D0b, lib/dewarp/steps_common.CHILD_PINS), and production replaces the two values as well.
Its values are production's (ORCA orca/resources/subband_config.py _SUBBAND_PIXEL_SIZE, _SUBBAND_PIXEL_SCALE) and phase2_config.
NEW_IMAGE_PARAMS'; 13 MHz, which production's CPU run never images, has the grid of 18 MHz, as in production's GPU run.
wsclean makes an odd size even, so the images written are 1508, 2358 and 3122 pixels on a side."""
from exopipe.common.exclusions import SubbandRefusal     # a refusal here refuses the subband (process_subband records it)

STEP = "image grid"                                      # the gate's name in a refused subband's record

# subband: (pixels on a side, deg per pixel)
GRID = {**dict.fromkeys(('13MHz', '18MHz', '23MHz', '27MHz', '32MHz', '36MHz'), (1507, 0.0767)),
        **dict.fromkeys(('41MHz', '46MHz', '50MHz', '55MHz', '59MHz'), (2357, 0.049)),
        **dict.fromkeys(('64MHz', '69MHz', '73MHz', '78MHz', '82MHz'), (3122, 0.037))}


def grid_args(args, subband):
    """A copy of the wsclean arguments args with the subband's -size and -scale. A subband that is not in GRID is refused
    (production images it on the 64-82 MHz grid); arguments without exactly one -size and one -scale are a ValueError, so no
    command keeps another grid."""
    if subband not in GRID:
        raise SubbandRefusal(f"{subband}: no image grid for this subband (image_grid.GRID has {', '.join(GRID)})", step=STEP)
    args = list(args)
    if args.count('-size') != 1 or args.count('-scale') != 1:
        raise ValueError(f"not exactly one -size and one -scale in the wsclean arguments {args}")
    npix, scale = GRID[subband]
    i, j = args.index('-size'), args.index('-scale')
    args[i + 1:i + 3] = [str(npix), str(npix)]
    args[j + 1] = str(scale)
    return args
