"""Content test of a reconstruction's record beside those of lib/hybrid/tests.py: the sky map its large-scale step started from.

The generation name (hybrid_recon.RECON_GEN) is the same for reconstructions made with the LWA1 survey and with the m-mode map. The
test is registered under the record's own class, because a finished unit is tested again by the classes its unit record lists
(core/record.resume_check, exopipe3 verify): a class of its own would not be in the records written before it."""
import json

from exopipe.phase3.core.validate import content_test


@content_test('hybrid_recon_record')
def recon_sky_map(path, **ctx):
    from exopipe.phase3.lib.hybrid import recon as REC
    with open(path) as f:
        have = REC.sky_map_of(json.load(f).get('prior'))
    return have == REC.SKY_MAP, have, f'sky map of the large-scale prior: {have} (this code: {REC.SKY_MAP})'
