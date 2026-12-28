# SurGen SR386 download with integrity gates: drop files without the CZI magic or larger than the server copy, resume the rest,
# never save HTTP error pages (-f), retry refused connections; write DL_COMPLETE only when every file matches the server size.
E=/path/to/scratch/equivTopo_ext/surgen; cd $E; rm -f DL_COMPLETE
export U=https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR386_WSIs
rs(){ curl -sIL --retry 10 --retry-delay 15 --retry-connrefused $U/$1 | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}'; }
one(){ f=$1
  if [ -f wsi/$f ] && [ "$(head -c 10 wsi/$f | tr -d '\0')" != "ZISRAWFILE" ]; then echo "BADHDR $f $(stat -c %s wsi/$f)"; rm -f wsi/$f; fi
  r=$(rs $f); l=$(stat -c %s wsi/$f 2>/dev/null || echo 0)
  if [ -z "$r" ]; then echo "NOSIZE $f"; return; fi
  if [ "$l" -gt "$r" ]; then echo "TOOBIG $f $l > $r"; rm -f wsi/$f; l=0; fi
  if [ "$r" != "$l" ]; then curl -f -s -S -L --retry 30 --retry-delay 30 --retry-connrefused -C - -o wsi/$f $U/$f 2>&1 | tail -n 1 | cut -c1-120
    echo "$f remote=$r before=$l after=$(stat -c %s wsi/$f 2>/dev/null || echo 0)"; fi; }
export -f one rs
for pass in $(seq 1 60); do
  echo "pass $pass $(date)"; cat list.txt | xargs -P 3 -I{} bash -c 'one {}'
  bad=0; for f in $(cat list.txt); do r=$(rs $f); [ -n "$r" ] && [ "$r" == "$(stat -c %s wsi/$f 2>/dev/null || echo 0)" ] || bad=$((bad+1)); done
  echo "after pass $pass: files=$(ls wsi | wc -l) incomplete=$bad $(du -sh wsi | cut -f1)"
  if [ $bad -eq 0 ]; then date > DL_COMPLETE; break; fi; sleep 600
done
echo "SURGEN_DL_END incomplete=$bad"
