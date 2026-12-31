source ~/EquivTopo/extenv.sh; for d in impress hancock cptac; do ./py more_assoc.py $d > ${d}_more_out.txt 2>&1; tail -n 3 ${d}_more_out.txt; done
