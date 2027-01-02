# Space-map (Han et al. 2026) supplementary cell tables; Deep-STARmap skin tables (Zenodo 16783355, md5 from the API)
source ~/EquivTopo/extenv.sh; unset LD_LIBRARY_PATH; D=$EXT/mx/new3d; mkdir -p $D; cd $D
[ -d Datasets ] || { curl -sS -f -L --retry 8 --retry-all-errors -C - -o s.zip 'https://static-content.springer.com/esm/art%3A10.1038%2Fs41592-026-03310-8/MediaObjects/41592_2026_3310_MOESM8_ESM.zip'; unzip -tq s.zip && unzip -qn s.zip 'Datasets/*'; }
curl -sS -f --retry 8 --retry-all-errors -o meta.json https://zenodo.org/api/records/16783355
python3 -c "import json; [print(f['key'],f['checksum'].split(':')[-1]) for f in json.load(open('meta.json'))['files'] if f['key'].startswith('Skin')]" | while read f m; do for k in 1 2 3 4 5; do [ "$(md5sum < $f 2>/dev/null | cut -d' ' -f1)" = $m ] && { echo MD5_OK $f; break; }; curl -sS -f -L -o $f "https://zenodo.org/records/16783355/files/$f?download=1"; done; done
ls -la . Datasets; cd ~/EquivTopo; ./py new3d_look.py $D > new3d_look_out.txt 2>&1
