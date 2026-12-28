D=/path/to/scratch/equivTopo_ext/hancock; mkdir -p $D; cd $D; export U=https://data.fau.de/public/24/87/322108724
get(){ for t in 1 2 3 4 5 6; do curl -f -s -S -L --retry 20 --retry-delay 30 --retry-connrefused -C - -o $1 $U/$1 && break; sleep 60; done; echo "$1 $(stat -c %s $1 2>/dev/null)"; }
export -f get
for f in StructuredData.zip DataSplits_DataDictionaries.zip TMA_CellDensityMeasurements.zip TMA_Maps.zip WSI_PrimaryTumor_Annotations.zip; do get $f; unzip -q -o $f -d ${f%.zip}; done
find StructuredData DataSplits_DataDictionaries TMA_CellDensityMeasurements -type f | head -n 30
echo WSI_PrimaryTumor_Hypopharynx.zip WSI_PrimaryTumor_Larynx.zip WSI_PrimaryTumor_OralCavity.zip WSI_PrimaryTumor_Oropharynx_Part1.zip WSI_PrimaryTumor_Oropharynx_Part2.zip WSI_PrimaryTumor_CUP.zip | tr ' ' '\n' | xargs -P 6 -I{} bash -c 'get {}'
echo "HANCOCK_DL_DONE $(du -sh . | cut -f1)"; ls -la *.zip
