"""Test fixture: a copied deep cell whose records were changed (nights taken out) made consistent with its copied provisional
masters again, as the build without those nights would leave it - each file's NCOADD is the number of nights the records now
hold, and coadd_provisional/PROVENANCE.json (lib/masters/provisional.py, basis 'build') names the files and the records. The
pixels still hold the nights taken out: a test that measures against these files says so itself."""
import os


def identify_copy(cell_dir):
    from astropy.io import fits
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.masters import provisional as PV
    nights = PV.record_nights(cell_dir)
    for st, name in PV.files_of(cell_dir):
        p = os.path.join(cell_dir, PV.DIR, name)
        with fits.open(p, memmap=False) as h:
            data, hdr = h[0].data, h[0].header
        hdr['NCOADD'] = len(nights[st])
        fits.writeto(p, data, hdr, overwrite=True)
    rec = PV.compute(cell_dir, 'build', 'test fixture: copied, NCOADD set to the nights of the changed records')
    record.atomic_write_json(PV.path_of(cell_dir), rec)
    return rec
