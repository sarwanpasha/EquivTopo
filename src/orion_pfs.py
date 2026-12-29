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
