./py hnx2npz.py orion 2>&1 | tail -1
./py -u orion_analysis.py > orion_ext_out.txt 2>&1; tail -5 orion_ext_out.txt
