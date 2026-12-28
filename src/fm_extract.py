"""Extract Phikon (ViT-B/16, iBOT on TCGA) patch embeddings for every RoI/tile.
Images are the 0.5 um/px PNGs (same frame as the HoVer-NeXt centroids); 224 px patches = 112 um.
usage: fm_extract.py <images: bach|bracs|tcga> <shard> <nshard>
output: W/fm/<images>_s<shard>.pt  = {name: {"emb": (n,768) f16, "xy": (n,2) int32 patch origin px}}"""
import os, sys, glob, time
import numpy as np, torch
from PIL import Image
W = "/path/to/EquivTopo_work"
os.environ.setdefault("HF_HOME", W + "/hf")
from transformers import AutoModel
Image.MAX_IMAGE_PIXELS = None
src, shard, nsh = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
MODEL = os.environ.get("FM_MODEL", "owkin/phikon"); TAGM = os.environ.get("FM_TAG", "")
torch.set_num_threads(int(os.environ.get("THR", "72")))
names = set()
if src == "stad":
    names = {os.path.basename(l.strip())[:-4] for l in open(f"{W}/datasets/stad/png05_list.txt") if l.strip()}
else:
    for d in {"bach": ["bach"], "bracs": ["bracs"], "tcga": ["tcga_msi", "tcga_imm"]}[src]:
        for g in torch.load(f"{W}/cache/{d}.pt", weights_only=False)["graphs"]:
            names.add(g["name"])
names = sorted(names)[shard::nsh]
root = f"{W}/datasets/{src}/png05"
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModel.from_pretrained(MODEL).eval().to(dev)
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
P, BS = 224, 64
os.makedirs(f"{W}/fm", exist_ok=True)
outp = f"{W}/fm{TAGM}/{src}_s{shard}.pt"; os.makedirs(f"{W}/fm{TAGM}", exist_ok=True)
out = torch.load(outp, weights_only=False) if os.path.exists(outp) else {}
t0 = time.time()
for k, nm in enumerate(names):
    if nm in out:
        continue
    im = np.asarray(Image.open(f"{root}/{nm}.png").convert("RGB"))
    H, Wd = im.shape[:2]
    Hp, Wp = max(P, -(-H // P) * P), max(P, -(-Wd // P) * P)
    pad = np.full((Hp, Wp, 3), 255, np.uint8); pad[:H, :Wd] = im
    xy, tiles = [], []
    for y in range(0, Hp, P):
        for x in range(0, Wp, P):
            valid = (min(H, y + P) - y) * (min(Wd, x + P) - x) / (P * P)
            if valid < 0.25 and not (x == 0 and y == 0):
                continue
            xy.append((x, y)); tiles.append(pad[y:y + P, x:x + P])
    T = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float().div(255)
    T = (T - mean) / std
    E = []
    with torch.inference_mode():
        for i in range(0, len(T), BS):
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                E.append(m(pixel_values=T[i:i + BS].to(dev)).last_hidden_state[:, 0].float().cpu())
    out[nm] = {"emb": torch.cat(E).half(), "xy": torch.tensor(xy, dtype=torch.int32)}
    if k % 50 == 0:
        print(src, shard, k, len(names), len(tiles), f"{time.time() - t0:.0f}s", flush=True)
        torch.save(out, outp)
torch.save(out, outp); print("DONE", src, shard, len(out), flush=True)
