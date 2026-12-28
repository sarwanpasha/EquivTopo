"""Orion-CRC crops (H&E + same-section IF) -> H&E PNGs at 0.5 um/px for HoVer-NeXt + the IF channels needed by prereg_external.txt (1)."""
import os, io, numpy as np, pyarrow.parquet as pq, tifffile
from PIL import Image
E = '/path/to/scratch/equivTopo_ext/orion'; W = '/path/to/EquivTopo_work'; D = f'{W}/datasets/orion'
os.makedirs(f'{D}/png05', exist_ok=True); os.makedirs(f'{D}/ifc', exist_ok=True)
KEEP = ['Hoechst', 'CD45', 'CD8a', 'CD3e', 'E-cadherin', 'Pan-CK']
n = 0
for sp in ['train', 'val', 'test']:
    p = pq.ParquetFile(f'{E}/{sp}.parquet')
    for b in p.iter_batches(batch_size=8, columns=['id', 'image', 'image_if', 'channel_names', 'case', 'mpp_x']):
        for r in b.to_pylist():
            name = f"{r['case']}__{r['id']}"
            im = Image.open(io.BytesIO(r['image'])).convert('RGB'); s = r['mpp_x'] / 0.5
            im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS).save(f'{D}/png05/{name}.png')
            a = tifffile.imread(io.BytesIO(r['image_if'])); ch = list(r['channel_names'])
            np.savez_compressed(f'{D}/ifc/{name}.npz', x=np.stack([a[ch.index(k)] for k in KEEP]), mpp=r['mpp_x'], hw=np.array(im.size[::-1]))
            n += 1
            if n % 500 == 0:
                print(n, name, a.shape, im.size, flush=True)
import glob
L = sorted(glob.glob(f'{D}/png05/*.png')); open(f'{D}/png05_list.txt', 'w').write('\n'.join(L) + '\n'); print('tiles', len(L), 'crops', n)
