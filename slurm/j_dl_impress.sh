D=/path/to/scratch/equivTopo_ext/impress; mkdir -p $D; cd $D
for pass in 1 2 3; do
  ~/EquivTopo/py -c "import gdown; fs = gdown.download_folder(id='1fNf-F_aplm6ACJTWO1vGqbb-DdaP4K_r', output='.', quiet=True, resume=True); print('returned', None if fs is None else len(fs))" 2>&1 | tail -n 5
  echo "pass $pass: $(find . -type f | wc -l) files $(du -sh . | cut -f1)"; [ $(find . -name '*_HE.svs' | wc -l) -ge 120 ] && break; sleep 1800
done
echo "IMPRESS_DL_DONE HE=$(find . -name '*_HE.svs' | wc -l) IHC=$(find . -name '*_IHC.svs' | wc -l) other=$(find . -type f ! -name '*.svs' | wc -l)"; find . -type f ! -name '*.svs' | head -n 20
