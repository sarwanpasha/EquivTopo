rm -f /path/to/scratch/equivTopo_ext/surgen/TILES_COMPLETE
for pass in 1 2 3; do PT=6 $HNX -u surgen_tiles_remote.py; [ -f /path/to/scratch/equivTopo_ext/surgen/TILES_COMPLETE ] && break; sleep 900; done
