"""CPTAC-COAD labels from the cBioPortal API (study coad_cptac_2019): clinical attributes, RNA and protein values of the pre-specified genes."""
import os, json, urllib.request as U, pandas as pd
A = 'https://www.cbioportal.org/api'; S = 'coad_cptac_2019'; D = os.environ['EXT'] + '/cptac_coad/cbio'; os.makedirs(D, exist_ok=True)
def get(p, body=None):
    r = U.Request(A + p, data=json.dumps(body).encode() if body is not None else None, headers={'Content-Type': 'application/json', 'Accept': 'application/json'})
    return json.load(U.urlopen(r, timeout=120))
for t in ('PATIENT', 'SAMPLE'):
    J = pd.DataFrame(get(f'/studies/{S}/clinical-data?clinicalDataType={t}&projection=SUMMARY&pageSize=10000000'))
    k = 'patientId' if t == 'PATIENT' else 'sampleId'; P = J.pivot_table(index=[k] if t == 'PATIENT' else ['patientId', k], columns='clinicalAttributeId', values='value', aggfunc='first')
    P.to_csv(f'{D}/clinical_{t.lower()}.csv'); print(t, P.shape, list(P.columns))
    for c in P.columns:
        if any(s in c.upper() for s in ('MSI', 'MMR', 'MUTATION_COUNT', 'SAMPLE_TYPE', 'STAGE', 'TMB')): print('  ', c, P[c].value_counts(dropna=False).head(6).to_dict())
M = get(f'/studies/{S}/molecular-profiles'); print([(m['molecularProfileId'], m['molecularAlterationType'], m.get('datatype')) for m in M])
G = {925: 'CD8A', 3002: 'GZMB', 5551: 'PRF1', 3458: 'IFNG', 4283: 'CXCL9', 3627: 'CXCL10'}
for m in M:
    if m['molecularAlterationType'] in ('MRNA_EXPRESSION', 'PROTEIN_LEVEL'):
        try:
            J = pd.DataFrame(get(f"/molecular-profiles/{m['molecularProfileId']}/molecular-data/fetch?projection=SUMMARY", {'entrezGeneIds': list(G), 'sampleListId': S + '_all'}))
            if len(J): P = J.pivot_table(index='sampleId', columns='entrezGeneId', values='value', aggfunc='first').rename(columns=G); P.to_csv(f"{D}/{m['molecularProfileId']}.csv"); print(m['molecularProfileId'], P.shape, list(P.columns))
            else: print(m['molecularProfileId'], 'empty')
        except Exception as e: print(m['molecularProfileId'], 'ERR', str(e)[:100])
