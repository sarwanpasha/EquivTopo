"""Rescale BACH (0.42 um/px) and BRACS RoIs (0.25 um/px) to 0.5 um/px PNGs for HoVer-NeXt (Lizard model, native 0.5 um/px).
Output names encode dataset, split, class and original name; lists are written for inference sharding."""
import os, glob, sys, numpy as np
from multiprocessing import Pool
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
W = "/path/to/EquivTopo_work"; D = W + "/datasets"


def jobs():
    out = []
    for p in sorted(glob.glob(f"{D}/bach/**/Photos/*/*.tif", recursive=True)):
        cls = os.path.basename(os.path.dirname(p)); name = os.path.splitext(os.path.basename(p))[0]
        out.append((p, f"{D}/bach/png05/{cls}__{name}.png", 0.42 / 0.5))
    for p in sorted(glob.glob(f"{D}/bracs/BRACS_RoI/latest_version/*/*/*.png")):
        cls = os.path.basename(os.path.dirname(p)); split = os.path.basename(os.path.dirname(os.path.dirname(p)))
        name = os.path.splitext(os.path.basename(p))[0]
        out.append((p, f"{D}/bracs/png05/{split}__{cls}__{name}.png", 0.25 / 0.5))
    return out


def run(j):
    src, dst, f = j
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im = Image.open(src).convert("RGB")
    w, h = im.size
    im = im.resize((max(256, round(w * f)), max(256, round(h * f))), Image.LANCZOS)
    im.save(dst)
    return dst


if __name__ == "__main__":
    J = jobs(); print("images", len(J), flush=True)
    with Pool(128) as p:
        outs = list(p.imap(run, J, chunksize=4))
    for ds in ("bach", "bracs"):
        L = sorted(o for o in outs if f"/{ds}/png05/" in o)
        open(f"{D}/{ds}/png05_list.txt", "w").write("\n".join(L) + "\n")
        print(ds, len(L), flush=True)
