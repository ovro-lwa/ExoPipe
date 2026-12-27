"""The subbands that are imaged and measured, but are in no wideband product and in no search: 13 MHz (13.4-18.0 MHz).

Gregg 2026-12-27: "13 MHz subband imaging had been demonstrated successfully by the peel chat and will enter production. Those
images do not go into wideband products."; it starts with images and photometry only, no search until enough nights exist for
a Master. Phase 2 makes that photometry, because Phase 3's needs a Master (phase2_controller.measure_imaged_only).
phase2_config.ALL_SUBBANDS stays the 15 subbands of 18-82 MHz: it also names the members of Full and the subbands that have
Masters. Only the GPU route images 13 MHz, and an hour without it is complete: it holds up no other subband."""
from exopipe.common import phase2_config

IMAGED_ONLY = ('13MHz',)
IMAGED_SUBBANDS = IMAGED_ONLY + tuple(phase2_config.ALL_SUBBANDS)
