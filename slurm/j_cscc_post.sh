./py hnx2npz.py cscc 2>&1 | tail -1
./py hole_fill.py cscc 2>&1 | tail -2
./py cscc_assoc.py > cscc_ext_out.txt 2>&1; tail -5 cscc_ext_out.txt
