./py hnx2npz.py surgen 2>&1 | tail -1
./py hole_fill.py surgen 2>&1 | tail -2
if [ -f /path/to/scratch/equivTopo_ext/surgen/TILES_COMPLETE ]; then ./py surgen_assoc.py > surgen_ext_out.txt 2>&1; tail -5 surgen_ext_out.txt
else echo "SurGen tiling incomplete: association NOT run (prereg addendum 1: computed once, on the complete cohort)"; fi
