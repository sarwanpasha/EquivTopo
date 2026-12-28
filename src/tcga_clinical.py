# Fetch patient-level clinical data (survival, stage, age, sex) for TCGA COADREAD PanCancer Atlas from cBioPortal.
import json, urllib.request, collections, csv
W = '/path/to/EquivTopo_work'
url = ('https://www.cbioportal.org/api/studies/coadread_tcga_pan_can_atlas_2018/clinical-data'
       '?clinicalDataType=PATIENT&projection=SUMMARY&pageSize=100000')
d = json.load(urllib.request.urlopen(url, timeout=120))
P = collections.defaultdict(dict)
for x in d:
    P[x['patientId']][x['clinicalAttributeId']] = x['value']
keys = ['OS_MONTHS', 'OS_STATUS', 'DSS_MONTHS', 'DSS_STATUS', 'PFS_MONTHS', 'PFS_STATUS', 'AGE', 'SEX',
        'AJCC_PATHOLOGIC_TUMOR_STAGE', 'PATH_T_STAGE', 'PATH_N_STAGE', 'PATH_M_STAGE', 'SUBTYPE']
with open(f'{W}/datasets/tcga/clinical_patient.tsv', 'w') as f:
    f.write('patient\t' + '\t'.join(keys) + '\n')
    for p, a in sorted(P.items()):
        f.write(p + '\t' + '\t'.join(a.get(k, '') for k in keys) + '\n')
print(len(P), 'patients; attributes seen:', sorted({k for a in P.values() for k in a})[:60])
print('OS_STATUS', collections.Counter(a.get('OS_STATUS', '') for a in P.values()))
print('SUBTYPE', collections.Counter(a.get('SUBTYPE', '') for a in P.values()))
