"""Orion-CRC outcome table: labsyspharm/orion-crc ships matlab-sumAllsample-20220710.mat (MATLAB v7.3 table with PFSDays, Recurrence).
Dump every dataset of the HDF5 container so the table columns can be recovered. usage: orion_pfs.py file.mat"""
import sys, h5py, numpy as np
f = h5py.File(sys.argv[1], 'r')
def show(n, o):
    if isinstance(o, h5py.Dataset):
        a = o[()]; s = ''
        if o.dtype.kind in 'uif' and a.size:
            fl = np.asarray(a).ravel()
            if o.dtype == np.uint16 and a.size < 400: s = repr(''.join(chr(c) for c in fl))
            else: s = np.array2string(fl[:80], precision=1, max_line_width=100000)
        print(n, o.shape, o.dtype, dict(o.attrs).get('MATLAB_class', b'').decode() if isinstance(dict(o.attrs).get('MATLAB_class', b''), bytes) else '', s)
f.visititems(show)
# The table columns are stored as consecutive references; variable names ... Recurrence, Death, PFSCensor, OSCensor, PFSDays, OSDays,
# Hypermutant ... and rows C01..C40 (= folders CRC01..CRC40 of the data release). Recurrence is the event indicator the authors pass to
# their Kaplan-Meier code (MatSurv(PFSDays, Recurrence, group)). Only outcome columns are read here.
if len(sys.argv) > 2:
    g = lambda k: np.asarray(f['#refs#/' + k][()]).ravel()
    nm = lambda k: ''.join(chr(c) for c in g(k))
    assert [nm(k) for k in ('9n', 'ao', 'bo', 'co', 'do', 'eo')] == ['Recurrence', 'Death', 'PFSCensor', 'OSCensor', 'PFSDays', 'OSDays']
    rec, dth, cen, pfs, osd = g('Uh'), g('Ai'), g('Bi'), g('Di'), g('Ei')
    assert len(pfs) == 40 and (pfs <= osd).all() and set(rec) <= {0, 1}
    with open(sys.argv[2], 'w') as o:
        o.write('case,pfs_days,recurrence,pfs_censor,os_days,death\n')
        for i in range(40): o.write(f'CRC{i + 1:02d},{int(pfs[i])},{int(rec[i])},{int(cen[i])},{int(osd[i])},{int(dth[i])}\n')
    print('cases', 40, 'recurrences', int(rec.sum()), 'deaths', int(dth.sum()), 'median PFS days', float(np.median(pfs)))
