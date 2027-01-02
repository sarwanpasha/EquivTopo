[ -f polyp3d_out.txt ] && { echo "output exists: one run only"; exit 1; }
source ~/EquivTopo/extenv.sh
./py polyp3d.py $EXT/mx/new3d > polyp3d_out.txt 2>&1
