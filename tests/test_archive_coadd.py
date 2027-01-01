#!/usr/bin/env python3
"""`archive push --class coadd` (lib/archive/coadd.py, the content-test class coadd_archive_copy of lib/archive/tests.py, the opening README of a
new run in lib/archive/readme.py). Data-free: a set of one LST hour and two scopes (one with a striation-corrected co-add) with 4 x 4 pixel
images, its checksum lists, and a mirror archive root under $TMPDIR; the exclusion read and the striation selection stubbed.
  1. the config: the class enabled, 'refuse', in both dispatches; the target a run of its own; every version card and README text in place;
  2. a whole push: a plan writes nothing; an apply without a note citing a ledger row refuses; an apply publishes every file with the recorded
     checksum, the content audit passes, the README opens with the text of archive_push.README_FIRST; a second pass keeps every file and a dry
     run after it reads every installed file;
  3. gates, each refusing before any copy: the installed co-adds' run as target, no target, a target outside Coadd/; a file missing, a foreign
     file, a file of no checksum list, a file changed since its checksum; a wrong version card; a name of another cell; a beam map of another
     kind; a corrected image without a card of its co-add, with another THERMNOI, a model without its name; an excluded night; a foreign
     or a changed file in the target; free space; a production root without the write permission.
Run: python tests/test_archive_coadd.py   (or under pytest)
"""
import hashlib
import os
import shutil
import sys
import tempfile
import types

import numpy as np
from astropy.io import fits

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.config import CFG  # noqa: E402
from exopipe.phase3.core import exclusions  # noqa: E402
from exopipe.phase3.core.record import NoInput, Refusal  # noqa: E402
from exopipe.phase3.lib.archive import coadd as AC  # noqa: E402
from exopipe.phase3.lib.archive import common as K  # noqa: E402
from exopipe.phase3.lib.archive import push as P  # noqa: E402
from exopipe.phase3.lib.archive import tests as AT  # noqa: E402
from exopipe.phase3.lib.mosaic import v3  # noqa: E402

LST, RUN = '18h', 'Run_20261229_000000'
TAIL = 'dewarped_aligned_coadd_LST18h_20250405-20250406_N002.fits'
V = CFG.archive_push.COADD_VERSIONS


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        return str(e)
    raise AssertionError(f'{fn.__name__} did not raise {exc.__name__}')


def names(scope):
    """{kind: name} of the 12 images of a cell."""
    out = {}
    for k in AC.IMAGES:
        st, tap, w = k.split('_')[:3]
        out[k] = (f'{scope}_{st}_deep_{tap}_Robust{"+0.0" if w == "R0" else "-0.75"}_' + ('vclean_' if 'vclean' in k else '') + 'shflux_'
                  + ('pbcorr_' if 'pbcorr' in k else '') + TAIL)
    return out


def image(path, name, stokes='I', drop=(), **cards):
    h = fits.Header()
    base = {'PRODNAME': name, 'NSTACK': 2, 'PBCORR': '_pbcorr_' in name, 'STOKES': stokes, 'HRSCVER': V['HRSCVER'], 'FLUXVER': V['FLUXVER'] + ' = x',
            'THERMNOI': 0.04, 'FLUXREF': '2025-04-05', 'DATE-OBS': '2025-04-05T00:00:00', 'DATE-END': '2025-04-06T00:00:00'}
    for k, v in {**base, **cards}.items():
        if k not in drop:
            h[k] = v
    if stokes == 'V':
        h['LEAKVER'] = V['LEAKVER']
    fits.writeto(path, np.full((4, 4), len(name), np.float32), h, overwrite=True)


class _U:
    def __init__(self, name=''):
        self.name, self.status = name, 'done'
        self.outputs, self.notes, self.meta, self.inputs = [], [], {}, []

    def add_output(self, path, cls, **ctx):
        self.outputs.append((path, cls, ctx))

    def add_input(self, p, extra=None):
        self.inputs.append(p)

    def note(self, s):
        self.notes.append(s)


class _Env:
    """The set in d/set (cells, by_name, tables, dewarp_fields), the corrected co-adds in d/ssub, a mirror archive d/root."""

    def __init__(self):
        self.d = d = tempfile.mkdtemp(prefix='acoadd_')
        self.root, self.set, self.ssub = f'{d}/root', f'{d}/set', f'{d}/ssub'
        os.makedirs(f'{d}/root/Coadd')
        self.bad = {}
        self.old = [(o, k, getattr(o, k)) for o, k in ((CFG.mosaic, 'INPUT_COADD_RUN'), (CFG.mosaic, 'INPUT_COADD_ARCHIVED'), (CFG.mosaic, 'SCOPES'),
                    (CFG.hybrid, 'STRIATION_RESTORED'), (CFG.archive_push, 'COADD_CHECKSUMS'), (CFG.paths, 'FIX_LEDGER'),
                    (exclusions, 'for_tier'), (v3, 'striation_selection'), (K, 'free_space_ok'))]
        for scope in ('78MHz', '82MHz'):
            self.cell(scope)
        for sub, n in (('tables', 'numbers.csv'), ('tables/pb_library', 'pb.fits'), ('dewarp_fields', 'README.md')):
            os.makedirs(f'{self.set}/{sub}', exist_ok=True)
            with open(f'{self.set}/{sub}/{n}', 'w') as f:
                f.write(sub + n)
        self.sums()
        with open(f'{d}/ledger.csv', 'w') as f:
            f.write('id,where,who,status,text\r\nTEST-COADD-PUSH-20261231,x,x,x,x\r\n')
        CFG.mosaic.INPUT_COADD_RUN, CFG.mosaic.SCOPES = f'{self.set}/by_name', ('78MHz', '82MHz')
        CFG.mosaic.INPUT_COADD_ARCHIVED = f'{CFG.paths.PHASE3_ARCHIVE_ROOT}/Coadd/{RUN}'
        CFG.hybrid.STRIATION_RESTORED = self.ssub
        CFG.archive_push.COADD_CHECKSUMS = (f'{self.set}/tables/sums1.txt', f'{d}/sums2.txt')
        CFG.paths.FIX_LEDGER = f'{d}/ledger.csv'
        exclusions.for_tier = lambda tier, fresh=False: types.SimpleNamespace(
            path=None, excluded_constituents=lambda lst, scope, dates: [x for x in self.bad.get((lst, scope), []) if x in dates])
        v3.striation_selection = lambda: {(LST, '78MHz'): ['Taper_R075']}
        K.free_space_ok = lambda root, gb: (gb < 1e6, 10 ** 6)
        self.ctx = types.SimpleNamespace(archive_root=self.root, algo='md5', stamp='20261231T000000Z', dry=False, apply=True, tier='deep',
                                         manifest_dir=self._mdir,
                                         guard_writes=lambda paths, what, allow=None: K.Ctx.guard_writes(None, paths, what, allow))
        self.run = f'{self.root}/Coadd/{RUN}'

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for o, k, v in self.old:
            setattr(o, k, v)
        shutil.rmtree(self.d, ignore_errors=True)

    def _mdir(self, name):
        os.makedirs(f'{self.d}/plans/{name}', exist_ok=True)
        return f'{self.d}/plans/{name}'

    def cell(self, scope):
        c, by = f'{self.set}/{LST}_{scope}/coadd_final', f'{self.set}/by_name/{LST}/{scope}'
        os.makedirs(c)
        os.makedirs(by)
        nn = names(scope)
        for k, n in nn.items():
            image(f'{c}/{k}.fits', n, k[0])
            os.symlink(f'{c}/{k}.fits', f'{by}/{n}')
        for m, (st, rob, peak) in AC.MAPS.items():
            image(f'{c}/{m}_{scope}.fits', nn['I_Taper_R0'].replace('_shflux_', '_pbmap_'), PBSTOKES=st, PBROBUST=str(rob), PBSMEAR=peak, PBRESID='x')
            os.symlink(f'{c}/{m}_{scope}.fits', f'{by}/{m}_{scope}.fits')
        with open(f'{c}/weights.csv', 'w') as f:
            f.write('date,weight,sci_dir,in_master\n2025-04-05,1,x,1\n2025-04-06,1,x,1\n2025-04-07,1,x,0\n')
        with open(f'{c}/provenance_nights.csv', 'w') as f:
            f.write('date,P2RUN,FLUXREF\n2025-04-05,a,b\n')
        if scope == '78MHz':
            s = f'{self.ssub}/{LST}_{scope}'
            os.makedirs(s)
            for p in ('', '_pbcorr'):
                n = AC._corrected_name(nn[f'I_Taper_R075{p}'])
                image(f'{s}/{n}', n)
            n = AC._corrected_name(nn['I_Taper_R075'])[:-5] + AC._MODEL
            image(f'{s}/{n}', n)

    def sums(self):
        """The two lists: relative paths of the cells, absolute ones of the rest (sha256sum's two ways)."""
        with open(f'{self.set}/tables/sums1.txt', 'w') as a, open(f'{self.d}/sums2.txt', 'w') as b:
            for top, f, rel in ((self.set, a, True), (f'{self.set}/tables', b, False), (f'{self.set}/dewarp_fields', b, False), (self.ssub, b, False)):
                for r, _d, ff in os.walk(top):
                    for n in ff:
                        p = f'{r}/{n}'
                        if (rel and '/coadd_final/' not in p) or os.path.islink(p) or n == 'sums1.txt':
                            continue
                        with open(p, 'rb') as h:
                            s = hashlib.sha256(h.read()).hexdigest()
                        f.write(f'{s}  {os.path.relpath(p, self.set) if rel else p}\n')

    def plan(self, scope='78MHz', checksum=True):
        return AC.cell_plan(self.ctx, LST, scope, AC.recorded(), v3.striation_selection(), checksum)[0]

    def push(self, note=('why (TEST-COADD-PUSH-20261231)',), stages=('manifest', 'transfer', 'audit')):
        seen = {}

        def unit_fn(name, body, describe=None):
            u = _U(name)
            try:
                seen[name] = (describe(body(u)), u)
            except (Refusal, NoInput) as e:
                u.status = 'refused'
                seen[name] = ('REFUSED ' + str(e), u)
            return u
        args = types.SimpleNamespace(staging_root=None, round='T1', _stages=stages, lsts=LST, update_note=list(note), resume=False)
        run = types.SimpleNamespace(commit='abc1234', out_root=f'{self.d}/out', step='archive')
        AC.run_coadd(self.ctx, args, run, unit_fn)
        return seen


def test_config():
    c = CFG.archive_push.CLASSES['coadd']
    assert c['enabled'] and c['existing'] == 'refuse' and P.AUDIT_CLASSES['coadd'] == 'archive_manifest'
    assert set(V) == {'HRSCVER', 'FLUXVER', 'LEAKVER'} and 'coadd' in CFG.archive_push.README_TEMPLATES
    with open(os.path.join(REPO, CFG.archive_push.README_FIRST['coadd'])) as f:
        t = f.read()
    assert V['HRSCVER'] in t and 'LIMITS' in t and t.isascii() and max(map(len, t.splitlines())) <= CFG.archive_push.README_WIDTH
    assert len(AC.IMAGES) == 12 and len(AC.MAPS) == 5


def test_readme_texts():
    """Each opening text belongs to the run that the settings name for its class, opens no other run, and is refused while a field is unfilled."""
    from exopipe.phase3.lib.archive import readme as RM
    runs = {'coadd': CFG.mosaic.INPUT_COADD_ARCHIVED, 'hybrid': CFG.hybrid.ARCHIVE_HYBRID, 'mosaic_v3': CFG.mosaic_v3.ARCHIVE_RUN,
            'mosaic_v5': CFG.hybrid_tilefill.FILLED_MOSAIC_RUN}
    assert set(runs) == set(CFG.archive_push.README_FIRST)
    with tempfile.TemporaryDirectory() as d:
        for cls, run in runs.items():
            with open(os.path.join(REPO, CFG.archive_push.README_FIRST[cls]), 'rb') as f:
                t = f.read()
            assert t.isascii() and max(map(len, t.splitlines())) <= CFG.archive_push.README_WIDTH and b'\nLIMITS\n' in t, cls
            here = os.path.join(d, *run.split(os.sep)[-2:])      # a run folder without a README
            if b'@' in t:
                assert 'fields not filled' in _raises(Refusal, RM.first_text, cls, here), cls
            else:
                assert RM.first_text(cls, here + '/') == t, cls
            assert RM.first_text(cls, here + '_2') is None, cls


def test_push_then_keep():
    with _Env() as E:
        E.ctx.apply = False
        seen = E.push(stages=('manifest',))
        assert [k for k in seen] == ['push_coadd_18h_78MHz', 'push_coadd_18h_82MHz', 'push_coadd_run', 'push_coadd_readme'], list(seen)
        assert [seen[k][0] for k in list(seen)[:3]] == ['publish 22', 'publish 19', 'publish 3'], seen
        assert seen['push_coadd_readme'][0].startswith('README section appended') and not os.path.exists(E.run)
        E.ctx.apply = True
        assert 'none given' in _raises(Refusal, E.push, note=()) and not os.path.exists(E.run)
        seen = E.push()
        assert [seen[k][0] for k in list(seen)[:3]] == ['publish 22', 'publish 19', 'publish 3'], seen
        assert not seen['push_coadd_readme'][0].startswith('REFUSED'), seen['push_coadd_readme']
        n = 0
        for _s, u in seen.values():
            for p, cls, ctx in u.outputs:
                for t in [t for t in (AT.mosaic_copy_checksum, AC and AT.coadd_copy_header) if cls == 'coadd_archive_copy']:
                    ok, _v, why = t(p, **ctx)
                    assert ok, (p, why)
                    n += 1
        assert n == 2 * 44, n
        rec = {os.path.basename(k): s for k, s in AC.recorded().items()}
        for r, _d, ff in os.walk(E.run):
            for f in ff:
                if f in rec:
                    assert AC.sums(f'{r}/{f}')['sha256'] == rec[f], f
        with open(f'{E.run}/README.txt') as f:
            t = f.read()
        with open(os.path.join(REPO, CFG.archive_push.README_FIRST['coadd'])) as f:
            assert t.startswith(f.read()) and t.count('UPDATE T1: why (TEST-COADD-PUSH-20261231)') == 1
        assert os.path.exists(f'{E.run}/tables/pb_library/pb.fits') and os.path.exists(f'{E.run}/dewarp_fields/README.md')
        E.ctx.stamp = '20261231T000001Z'
        E.ctx.dry = True                                         # the completeness test: every installed file read, nothing to write
        assert [s for s, _u in E.push().values()][:3] == ['keep 22', 'keep 19', 'keep 3']
        E.ctx.dry = False
        assert [s for s, _u in E.push().values()][:3] == ['keep 22', 'keep 19', 'keep 3']
        p = f"{E.run}/18h/82MHz/{names('82MHz')['V_Taper_R0']}"
        with open(p, 'ab') as f:
            f.write(b'x')
        assert 'is not the file recorded' in _raises(Refusal, E.plan, '82MHz')
        shutil.copyfile(f"{E.set}/18h_82MHz/coadd_final/V_Taper_R0.fits", p)
        open(f'{E.run}/18h/82MHz/other.csv', 'w').close()
        assert 'not of the set' in _raises(Refusal, E.plan, '82MHz')


def test_cleaned_stokes_v_made_again():
    """A cleaned Stokes V pair in a folder of its own, linked in the tree of names: pushed under the co-add's names; half a pair refuses."""
    with _Env() as E:
        nn, by, new = names('82MHz'), f'{E.set}/by_name/{LST}/82MHz', f'{E.d}/vclean/{LST}_82MHz/coadd_final'
        os.makedirs(new)
        for i, k in enumerate(('V_Taper_R0_vclean', 'V_Taper_R0_vclean_pbcorr')):
            h = fits.getheader(f'{E.set}/{LST}_82MHz/coadd_final/{k}.fits')
            fits.PrimaryHDU(np.full((4, 4), 7, np.float32), h).writeto(f'{new}/{k}.fits')
            with open(f'{new}/{k}.fits', 'rb') as f, open(f'{E.d}/sums3.txt', 'a') as g:
                g.write(f'{hashlib.sha256(f.read()).hexdigest()}  {new}/{k}.fits\n')
            CFG.archive_push.COADD_CHECKSUMS = CFG.archive_push.COADD_CHECKSUMS[:2] + (f'{E.d}/sums3.txt',)
            os.remove(f'{by}/{nn[k]}')
            os.symlink(f'{new}/{k}.fits', f'{by}/{nn[k]}')
            if not i:
                assert 'pair in two' in _raises(Refusal, E.plan, '82MHz')
        E.push()
        assert fits.getdata(f"{E.run}/{LST}/82MHz/{nn['V_Taper_R0_vclean_pbcorr']}").max() == 7
        assert sorted(os.listdir(f'{E.run}/{LST}/82MHz')) == sorted(list(nn.values()) + [f'{m}_82MHz.fits' for m in AC.MAPS] + list(AC.TABLES))


def test_target():
    with _Env() as E:
        for t, why in ((None, 'names no run'), (AC.installed_run(), 'installed co-adds'), (f'{E.root}/Coadd/{RUN}', 'not a run'),
                       (f'{CFG.paths.PHASE3_ARCHIVE_ROOT}/Coadd/Run_NEW', 'not a run'), (f'{CFG.paths.PHASE3_ARCHIVE_ROOT}/mosaic/{RUN}', 'not a run')):
            CFG.mosaic.INPUT_COADD_ARCHIVED = t
            assert why in _raises(Refusal, E.push), t
        assert not os.path.exists(E.run)


def test_gates():
    with _Env() as E:
        nn, by, c = names('78MHz'), f'{E.set}/by_name/{LST}/78MHz', f'{E.set}/{LST}_78MHz/coadd_final'
        s = f'{E.ssub}/{LST}_78MHz'
        cor = AC._corrected_name(nn['I_Taper_R075'])

        def refused(why, path, make):
            """make() changes the file at path; the plan refuses with why; the file is put back."""
            keep = open(path, 'rb').read() if os.path.exists(path) else None
            make()
            E.sums()
            msg = _raises(Refusal, E.plan)
            assert why in msg, (why, msg)
            os.remove(path) if os.path.exists(path) else None
            if keep is not None:
                with open(path, 'wb') as f:
                    f.write(keep)
            E.sums()
        E.plan()
        refused('do not exist', f'{c}/I_Taper_R0.fits', lambda: os.remove(f'{c}/I_Taper_R0.fits'))
        lone = f"{by}/{nn['I_Taper_R0']}"
        os.rename(lone, f'{E.d}/link')
        assert '1 file(s) missing' in _raises(Refusal, E.plan)
        os.rename(f'{E.d}/link', lone)
        refused('not of the set', f'{by}/x.fits', lambda: open(f'{by}/x.fits', 'w').close())
        refused('HRSCVER', f'{c}/I_Taper_R0.fits', lambda: image(f'{c}/I_Taper_R0.fits', nn['I_Taper_R0'], HRSCVER='hour-numbers-v2'))
        refused('LEAKVER', f'{c}/V_Taper_R0.fits', lambda: image(f'{c}/V_Taper_R0.fits', nn['V_Taper_R0']))
        refused('not the file name', f'{c}/I_Taper_R0.fits', lambda: image(f'{c}/I_Taper_R0.fits', names('82MHz')['I_Taper_R0']))
        refused('NSTACK', f'{c}/I_Taper_R0.fits', lambda: image(f'{c}/I_Taper_R0.fits', nn['I_Taper_R0'], NSTACK=3))
        pbn = nn['I_Taper_R0'].replace('_shflux_', '_pbmap_')
        far = pbn.replace('LST18h', 'LST19h').replace('_18h_', '_19h_')
        assert far != pbn, pbn
        refused('PRODNAME of 19h 78MHz', f'{c}/PB_deep_78MHz.fits', lambda: image(f'{c}/PB_deep_78MHz.fits', far, PBSTOKES='I', PBROBUST='0', PBSMEAR=False, PBRESID='x'))
        refused('PRODNAME of 18h 82MHz', f'{c}/PB_deep_78MHz.fits', lambda: image(f'{c}/PB_deep_78MHz.fits', pbn.replace('78MHz', '82MHz'), PBSTOKES='I', PBROBUST='0', PBSMEAR=False, PBRESID='x'))
        refused('PBSMEAR', f'{c}/PB_peak_78MHz.fits', lambda: image(f'{c}/PB_peak_78MHz.fits', pbn, PBSTOKES='I', PBROBUST='0', PBSMEAR=False, PBRESID='x'))
        refused("without ['FLUXREF']", f'{s}/{cor}', lambda: image(f'{s}/{cor}', cor, drop=('FLUXREF',)))
        refused('THERMNOI', f'{s}/{cor}', lambda: image(f'{s}/{cor}', cor, THERMNOI=0.05))
        m = cor[:-5] + AC._MODEL
        refused('is not the file name', f'{s}/{m}', lambda: image(f'{s}/{m}', cor))
        refused('holds 2 file(s)', f'{s}/{m}', lambda: os.remove(f'{s}/{m}'))
        refused('without column', f'{c}/weights.csv', lambda: open(f'{c}/weights.csv', 'w').write('date\n2025-04-05\n'))
        E.plan()
        E.bad[(LST, '78MHz')] = ['2025-04-07']                    # not in the co-add: no reason
        E.plan()
        E.bad[(LST, '78MHz')] = ['2025-04-06']
        assert 'excluded in data_decisions.csv' in _raises(Refusal, E.plan)
        E.bad.clear()
        image(f'{c}/I_Taper_R0.fits', nn['I_Taper_R0'], OBJECT='changed')                  # its checksum stays the old one
        assert 'not the file recorded' in _raises(Refusal, E.plan)
        with open(f'{E.set}/tables/sums1.txt') as f:
            t = [x for x in f if not x.endswith('18h_78MHz/coadd_final/I_Taper_R0.fits\n')]
        with open(f'{E.set}/tables/sums1.txt', 'w') as f:
            f.writelines(t)
        assert 'in no checksum list' in _raises(Refusal, E.plan)
        E.sums()
        with open(f'{E.set}/tables/sums1.txt', 'a') as f:                                   # one file, two checksums
            f.write('0' * 64 + '  18h_78MHz/coadd_final/I_Taper_R0.fits\n')
        assert 'two checksums' in _raises(Refusal, E.plan)
        E.sums()
        K.free_space_ok = lambda root, gb: (False, 1)
        assert 'G19' in _raises(Refusal, E.push)
        assert not os.path.exists(E.run)


def test_production_needs_the_permission():
    with _Env() as E:
        E.ctx.archive_root = CFG.paths.PHASE3_ARCHIVE_ROOT
        rows = [dict(unit='u', kind='I', src='x', dst=f'{AC.run_dir(E.ctx)}/x', action='publish', replaces='', md5='')]
        from exopipe.phase3.lib.archive import hybrid as AH
        q = AC.quarantine_dir(E.ctx, 'T1')
        was = CFG.paths.PRODUCTION_WRITES_ALLOWED                # the production allowance holds 'archive:coadd' (Gregg 2027-01-01):
        CFG.paths.PRODUCTION_WRITES_ALLOWED = {k: v for k, v in was.items() if k != 'archive:coadd'}      # taken out for this test
        try:
            assert not CFG.writes_allowed('archive:coadd', rows[0]['dst'])
            AH.apply_unit(E.ctx, _U(), rows, 'T1', cls='coadd', adir=AC.run_dir(E.ctx), qdir=q, qman_name='m', copy_class='coadd_archive_copy')
        except AssertionError:
            raise
        except Exception as e:                                   # noqa: BLE001 - the write guard's own refusal class
            assert 'archive:coadd' in str(e) or 'production' in str(e).lower(), e
        else:
            raise AssertionError('a production write without the permission')
        finally:
            CFG.paths.PRODUCTION_WRITES_ALLOWED = was
        assert CFG.writes_allowed('archive:coadd', rows[0]['dst']) and not CFG.writes_allowed('archive:coadd', CFG.paths.OPS_ROOT + '/x')


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for f in fns:
        f()
        print('PASS', f.__name__)
    print(f'{len(fns)} passed')
