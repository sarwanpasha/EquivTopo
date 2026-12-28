# Patient-level TCGA COAD/READ labels: MSI status (MANTIS >= 0.4 -> MSI-H; else MSIsensor >= 10), immune subtype (Thorsson C1-C6), TMB.
import json, gzip, collections, csv
L='/path/to/scratch/equivTopo_tcga_stad/labels'; W='/path/to/EquivTopo_work'
d=json.load(open(f'{L}/cbio_sample_clinical.json')); P=collections.defaultdict(dict)
for x in d: P[x['patientId']][x['clinicalAttributeId']]=x['value']
imm={}
for l in gzip.open(f'{L}/immune_subtype.txt.gz','rt').read().splitlines()[1:]:
    s,v=l.split('\t'); imm[s[:12]]=v.split('(')[-1].rstrip(')').replace('Immune ','')
rows=[]
for p,a in sorted(P.items()):
    msi=-1
    if 'MSI_SCORE_MANTIS' in a: msi=int(float(a['MSI_SCORE_MANTIS'])>=0.4)
    elif 'MSI_SENSOR_SCORE' in a: msi=int(float(a['MSI_SENSOR_SCORE'])>=10)
    rows.append((p,msi,imm.get(p,''),a.get('TMB_NONSYNONYMOUS',''),a.get('CANCER_TYPE_DETAILED','')))
with open(f'{W}/datasets/stad/labels.tsv','w') as f:
    f.write('patient\tmsi\timmune\ttmb\tcancer\n'); [f.write('\t'.join(map(str,r))+'\n') for r in rows]
print(len(rows),'patients; MSI', collections.Counter(r[1] for r in rows), 'immune', collections.Counter(r[2] for r in rows))
