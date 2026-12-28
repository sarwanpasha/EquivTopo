#!/bin/bash
#SBATCH -J equivTopo_tcga_dl
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 10:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
S=/path/to/scratch/equivTopo_tcga; mkdir -p $S/wsi $S/labels; cd $S
P=/path/to/EquivTopo_work/env/bin/python
# --- labels ---
curl -s "https://www.cbioportal.org/api/studies/coadread_tcga_pan_can_atlas_2018/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY" -o labels/cbio_sample_clinical.json
curl -s -L "https://pancanatlas.xenahubs.net/download/Subtype_Immune_Model_Based.txt.gz" -o labels/immune_subtype.txt.gz
ls -l labels
LD_LIBRARY_PATH=/path/to/EquivTopo_work/env/lib $P - <<'EOF'
import json, collections
d = json.load(open('labels/cbio_sample_clinical.json'))
attrs = collections.Counter(x['clinicalAttributeId'] for x in d); print('n records', len(d)); print([a for a in attrs if 'MSI' in a.upper() or 'SUBTYPE' in a.upper()])
EOF
zcat labels/immune_subtype.txt.gz | head -3
# --- GDC manifest: diagnostic (DX) slides, TCGA-COAD + TCGA-READ, open access ---
cat > q.json <<'EOF'
{"filters":{"op":"and","content":[
 {"op":"in","content":{"field":"cases.project.project_id","value":["TCGA-COAD","TCGA-READ"]}},
 {"op":"in","content":{"field":"data_type","value":["Slide Image"]}},
 {"op":"in","content":{"field":"experimental_strategy","value":["Diagnostic Slide"]}},
 {"op":"in","content":{"field":"access","value":["open"]}}]},
 "fields":"file_id,file_name,file_size,cases.submitter_id","format":"TSV","size":"2000"}
EOF
curl -s -X POST -H "Content-Type: application/json" -d @q.json https://api.gdc.cancer.gov/files -o manifest.tsv
head -3 manifest.tsv; echo "slides: $(($(wc -l < manifest.tsv)-1))"; awk -F'\t' 'NR>1{s+=$NF} END{print "total GB", s/1e9}' manifest.tsv
# --- download (8 parallel streams, resumable) ---
H=$(head -1 manifest.tsv); 
tail -n +2 manifest.tsv | while IFS=$'\t' read -r a b c d; do
  # column order from GDC TSV is alphabetical; find id/name columns robustly
  echo "$a $b $c $d"; done | head -2
LD_LIBRARY_PATH=/path/to/EquivTopo_work/env/lib $P - <<'EOF'
import csv, os, subprocess, concurrent.futures as cf
rows = list(csv.DictReader(open('manifest.tsv'), delimiter='\t'))
print('columns', list(rows[0].keys()))
def get(r):
    fid, fn = r['file_id'], r['file_name']; out = f'wsi/{fn}'
    if os.path.exists(out) and os.path.getsize(out) == int(r['file_size']): return 'skip'
    rc = subprocess.call(['curl', '-s', '-L', '-C', '-', '-o', out, f'https://api.gdc.cancer.gov/data/{fid}'])
    return 'ok' if rc == 0 else f'fail {rc}'
with cf.ThreadPoolExecutor(8) as ex:
    res = list(ex.map(get, rows))
import collections; print(collections.Counter(res))
EOF
du -sh wsi; ls wsi | wc -l
echo TCGA_DL_DONE
