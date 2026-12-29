"""Which image a file name says: the taper token of a one-hour or 10-minute image, and the filters built on it.

    Taper     the image with the inner Tukey taper: the one that is searched, aligned and stacked for the survey
    NoTaper   the untapered image
    Taper2    the second tapered CLEAN pass of the hourly recipe
    Diffuse   the hour with its compact sources subtracted from the visibilities

Until 2026-12-27 the image finders of the three phases took every name without "NoTaper" for the tapered image, and their
shell patterns (*Taper*) match all of NoTaper and Taper2 too, so a new kind of image in the same folder could be taken for the
search image (Gregg 2026-12-27: "that's a bug"). A filter asks for the kind it wants with ``of_kind``; ``refuse_other_kinds``
stops a phase at a folder that holds another kind, for the finders that still have the old rule (phase2/cascade_dewarp.py)
and because no product is defined yet that takes the other kinds from these folders."""
import os
import re

KINDS = ('Taper', 'NoTaper', 'Taper2', 'Diffuse')
SURVEY_KINDS = ('Taper', 'NoTaper')                 # the kinds that belong in the folders deep and 10min
SURVEY_FOLDERS = ('deep', '10min')
_TOKEN = re.compile(r'(?:^|[-_])(NoTaper|Taper2|Taper|Diffuse)(?=[-_.]|$)')     # a whole token between - _ . : never a part of one


class OtherImageKind(RuntimeError):
    """A folder of survey images holds an image that is neither the tapered nor the untapered one."""


def taper_kind(path):
    """'Taper', 'NoTaper', 'Taper2' or 'Diffuse': the one such token in the file's name (not in its folders). None when the
    name has none, or more than one: such a name does not say which image it is."""
    found = _TOKEN.findall(os.path.basename(path))
    return found[0] if len(found) == 1 else None


def of_kind(paths, kind='Taper'):
    """The paths whose name says ``kind``, in the order given."""
    if kind not in KINDS:
        raise ValueError(f'{kind!r} is no kind of image: {", ".join(KINDS)}')
    return [p for p in paths if taper_kind(p) == kind]


def refuse_other_kinds(folder, names=None):
    """The FITS files of ``folder`` (``names``: its listing, if the caller has it), sorted. OtherImageKind, naming the files, when
    one is neither a tapered nor an untapered image or does not say which it is."""
    names = sorted(n for n in (os.listdir(folder) if names is None else names) if n.endswith('.fits'))
    bad = [n for n in names if taper_kind(n) not in SURVEY_KINDS]
    if bad:
        raise OtherImageKind(f'{folder}: {len(bad)} of {len(names)} images are neither {" nor ".join(SURVEY_KINDS)} by name, and a '
                             f'finder could take them for the search image: {", ".join(bad[:5])}{" ..." if len(bad) > 5 else ""}')
    return names


def refuse_other_kinds_in(run_dir, scopes, stokes=('I', 'V')):
    """refuse_other_kinds for every folder <run_dir>/<scope>/<I or V>/<deep or 10min> that exists; the number of images."""
    n = 0
    for scope in scopes:
        for s in stokes:
            for folder in SURVEY_FOLDERS:
                d = os.path.join(run_dir, scope, s, folder)
                if os.path.isdir(d):
                    n += len(refuse_other_kinds(d))
    return n
