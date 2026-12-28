"""MoNuSAC (40x, ~0.25 um/px): 4 organs, nuclei 1=Epithelial 2=Lymphocyte 3=Macrophage 4=Neutrophil (0=Ambiguous -> ignore).
Graph label = organ; node label = nucleus class; group = patient. Tiles of 128 um (512 px); images smaller than one tile are used whole."""
import glob, numpy as np
from hf_parse import _rows, _img, _centroids, _tiles
MPP = 0.25
ORG = ["Breast", "Kidney", "Lung", "Prostate"]


def items(D, tile=None):
    out = []; t = int(round(128 / MPP))
    for f in sorted(glob.glob(f"{D}/monusac/**/*.parquet", recursive=True)):
        split = "test" if "test" in f else "train"
        for k, r in enumerate(_rows(f)):
            im = _img(r["image"]); Wd, H = im.size
            pos = _centroids(r["instances"]); cat = np.asarray(r["categories"], int)
            ok = np.isfinite(pos).all(1); pos, cat = pos[ok], cat[ok]
            ny = np.where(cat > 0, cat - 1, -1)
            ct = np.where(cat > 0, cat - 1, 4)  # ambiguous as its own input type (5 input types)
            tiles = _tiles(pos, np.stack([ct, ny], 1), H, Wd, t) if (H >= t and Wd >= t) else [(pos, np.stack([ct, ny], 1), [0, 0])]
            for p, c, xy in tiles:
                out.append((p * MPP, c[:, 0], c[:, 1], int(r["tissue"]), str(r["patient"]), dict(src_split=split, img=k, tile=xy)))
    meta = dict(name="monusac", mpp=MPP, n_ct=5, n_node_cls=4, n_graph_cls=4,
                node_classes=["epithelial", "lymphocyte", "macrophage", "neutrophil"], graph_classes=ORG)
    return out, meta
