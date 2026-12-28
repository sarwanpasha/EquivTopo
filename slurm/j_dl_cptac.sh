D=/path/to/scratch/equivTopo_ext/cptac_coad; mkdir -p $D; cd $D
~/EquivTopo/py - <<'PY'
from idc_index import IDCClient
c = IDCClient(); i = c.index; s = i[(i.collection_id == 'cptac_coad') & (i.Modality == 'SM')]
s[['PatientID', 'SeriesInstanceUID', 'StudyInstanceUID', 'SeriesDescription', 'series_size_MB']].to_csv('series.csv', index=False)
print('series', len(s), 'patients', s.PatientID.nunique(), 'GB', round(s.series_size_MB.sum() / 1024, 1), flush=True)
try:
    c.download_from_selection(downloadDir='dcm', seriesInstanceUID=list(s.SeriesInstanceUID), dirTemplate='%PatientID/%SeriesInstanceUID')
except TypeError:
    c.download_from_selection(downloadDir='dcm', seriesInstanceUID=list(s.SeriesInstanceUID))
PY
echo "CPTAC_DL_DONE $(du -sh dcm | cut -f1) files=$(find dcm -type f | wc -l)"
