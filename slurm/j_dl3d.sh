# public 3D IMC breast models (Kuett et al. 2022), Zenodo 5782846; 8 parallel pieces, md5 verified
# LD_LIBRARY_PATH from the wrapper points to another environment's OpenSSL and breaks curl
source ~/EquivTopo/extenv.sh; unset LD_LIBRARY_PATH; D=$EXT/mx/imc3d; mkdir -p $D/parts; cd $D; hostname; C=100000000
export U=https://zenodo.org/records/5782846/files
piece(){ f=$1; a=$2; b=$3; o=parts/$f.$(printf %012d $a); for k in $(seq 1 30); do [ "$(stat -c %s $o 2>/dev/null)" = $((b-a+1)) ] && return 0; curl -sS -f -L --connect-timeout 20 --speed-limit 5000 --speed-time 60 -r $a-$b -o $o "$U/$f?download=1"; sleep 3; done; echo "PIECE FAILED $o"; }
export -f piece
F="LVILymphBreastCancerModel.zip:02d412285b6c5f9ca03e12d6775a9901 LVIBloodBreastCancerModel.zip:be7d56085691ab4aafb5c01a89bd7724 MainHer2BreastCancerModel.zip:025c64de7f30db1ec769cb5b66afb5a3 SecondHer2BreastCancerModel.zip:321837248f53fc7f09adaefc57df2ad9"
for x in $F; do f=${x%%:*}; m=${x##*:}; n=$(curl -sS -f -L -r 0-0 -D - -o /dev/null "$U/$f?download=1" | tr -d '\r' | grep -i '^content-range' | tail -1 | sed 's#.*/##'); echo "$(date +%T) $f size $n"; [ -n "$n" ] || { echo "NO SIZE $f"; continue; }
  for a in $(seq 0 $C $((n-1))); do b=$((a+C-1)); [ $b -ge $n ] && b=$((n-1)); echo $f $a $b; done | xargs -P 8 -L 1 bash -c 'piece $0 $1 $2'
  cat $(ls parts/$f.* | sort) > $f; [ "$(md5sum < $f | cut -d' ' -f1)" = $m ] && { echo "$(date +%T) MD5_OK $f"; mkdir -p ${f%.zip}; unzip -qn $f -d ${f%.zip} && echo "UNZIPPED $f"; rm -f parts/$f.*; } || echo "MD5_BAD $f"; done
du -sh *; for d in */; do echo "== $d"; find $d -type d | head -12; find $d -type f | sed 's/.*\.//' | sort | uniq -c; find $d -type f ! -name '*.tif*' | head -8; find $d -type f -name '*.tif*' | sed -E 's/[0-9]+/N/g' | sort | uniq -c | sort -rn | head -8; done; echo DL3D_DONE
