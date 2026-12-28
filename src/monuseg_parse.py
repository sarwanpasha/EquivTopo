"""MoNuSeg (40x, 0.25 um/px, 1000x1000): no nucleus classes. Graph label = organ (Unknown images dropped -> 7 organs).
Group = patient. Each image split into 4 tiles of 500 px (125 um)."""
import glob, numpy as np
from hf_parse import _rows, _img, _centroids, _tiles
MPP = 0.25
ALL = ["Unknown", "Breast", "Kidney", "Liver", "Prostate", "Bladder", "Colon", "Stomach"]


def items(D, tile=None):
    out = []
    for f in sorted(glob.glob(f"{D}/monuseg/**/*.parquet", recursive=True)):
        split = "test" if "test" in f else "train"
        for k, r in enumerate(_rows(f)):
            lab = int(r["tissue"])
            if lab == 0:
                continue
            im = _img(r["image"]); Wd, H = im.size
            pos = _centroids(r["instances"]); pos = pos[np.isfinite(pos).all(1)]
            z = np.zeros(len(pos), int)
            for p, c, xy in _tiles(pos, z, H, Wd, 500):
                out.append((p * MPP, np.zeros(len(p), int), -np.ones(len(p), int), lab - 1, str(r["patient"]), dict(src_split=split, img=k, tile=xy)))
    meta = dict(name="monuseg", mpp=MPP, n_ct=0, n_node_cls=0, n_graph_cls=7, node_classes=[], graph_classes=ALL[1:])
    return out, meta
