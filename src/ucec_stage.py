# UCEC: the PanCancer Atlas table has no stage; take FIGO CLINICAL_STAGE from the cBioPortal ucec_tcga study (same patients).
import json, urllib.request, os, shutil, pandas as pd
W = '/path/to/EquivTopo_work'; f = f'{W}/datasets/ucec/clinical_patient.tsv'
if not os.path.exists(f + '.nostage'): shutil.copy(f, f + '.nostage')
d = pd.read_csv(f + '.nostage', sep='\t', dtype=str, keep_default_na=False)
v = json.load(urllib.request.urlopen('https://www.cbioportal.org/api/studies/ucec_tcga/clinical-data?clinicalDataType=PATIENT&attributeId=CLINICAL_STAGE&pageSize=100000', timeout=60))
m = {x['patientId']: x['value'] for x in v}
d['AJCC_PATHOLOGIC_TUMOR_STAGE'] = [m.get(p, '') for p in d['patient']]
d.to_csv(f, sep='\t', index=False)
print(len(d), 'patients; with stage', int((d['AJCC_PATHOLOGIC_TUMOR_STAGE'] != '').sum()), d['AJCC_PATHOLOGIC_TUMOR_STAGE'].str.replace('Stage ', '').str.extract(r'^(IV|III|II|I)')[0].value_counts().to_dict())
