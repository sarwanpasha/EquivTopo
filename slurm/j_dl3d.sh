# public 3D IMC breast models (Kuett et al. 2022), Zenodo 5782846, md5 verified
source ~/EquivTopo/extenv.sh; D=$EXT/mx/imc3d; mkdir -p $D; cd $D
get(){ for k in 1 2 3 4 5 6; do curl -fsSL -C - --retry 5 -o $1 "https://zenodo.org/records/5782846/files/$1?download=1"; [ "$(md5sum < $1 | cut -d' ' -f1)" = $2 ] && { echo "OK $1"; mkdir -p ${1%.zip}; unzip -qn $1 -d ${1%.zip} && echo "UNZIPPED $1"; return; }; [ $k -ge 3 ] && rm -f $1; sleep 20; done; echo "FAILED $1"; }
get LVIBloodBreastCancerModel.zip be7d56085691ab4aafb5c01a89bd7724 & get LVILymphBreastCancerModel.zip 02d412285b6c5f9ca03e12d6775a9901 &
get MainHer2BreastCancerModel.zip 025c64de7f30db1ec769cb5b66afb5a3 & get SecondHer2BreastCancerModel.zip 321837248f53fc7f09adaefc57df2ad9 &
wait; du -sh *; for d in */; do echo "== $d"; find $d -type d | head -12; find $d -type f | sed 's/.*\.//' | sort | uniq -c; find $d -type f ! -name '*.tif*' | head -8; find $d -type f -name '*.tif*' | sed -E 's/[0-9]+/N/g' | sort | uniq -c | sort -rn | head -8; done; echo DL3D_DONE
