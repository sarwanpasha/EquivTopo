"""Faithful HACT-Net (Pati et al., MedIA 2022) on the same patches/splits as the main study.

Stage 1 (--extract): for every graph in cache/<ds>.pt, re-open the source image and build
  * cell graph: ResNet-34 (ImageNet) features of 72x72 px patches centred on each nucleus (resized to 224),
    plus normalised centroid; kNN (k=5, 50 px threshold) edges  [histocartography defaults]
  * tissue graph: SLIC superpixels (~1 per 2000 px^2, compactness 20), ResNet-34 features of 144x144 px
    patches at superpixel centroids; region-adjacency edges
  * cell->tissue assignment: superpixel containing the nucleus centroid
Stage 2 (--train): HACT-Net = GIN(cell, 3 layers) -> sum-pool into tissue nodes -> concat tissue feats
  -> GIN(tissue, 3 layers) -> concat-of-layer readouts -> MLP. Same splits, same checkpoint rule as train.py.
"""
import os, io, json, glob, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
W = "/path/to/EquivTopo_work"; D = W + "/datasets"


def load_images(ds):
    """Return function key->RGB uint8 array for the graph's source image tile region."""
    if ds == "pannuke":
        imgs = {}
        for fold in (1, 2, 3):
            p = glob.glob(f"{D}/pannuke/**/fold{fold}/images.npy", recursive=True)[0]
            imgs[fold] = np.load(p, mmap_mode="r")
        return lambda g: np.asarray(imgs[g["fold"]][g["idx"]]).astype(np.uint8), 0.25, None
    if ds.startswith("bach") or ds.startswith("bracs"):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        root = f"{D}/{ds.rstrip('2')}/png05"  # rescaled to 0.5 um/px, same frame as the HoVer-NeXt centroids
        return lambda g: np.asarray(Image.open(f"{root}/{g['name']}.png").convert("RGB")), 0.5, None
    import hf_parse
    files = {}
    for f in sorted(glob.glob(f"{D}/{ds}/**/*.parquet", recursive=True)):
        files["test" if "test" in f else "train"] = [r["image"] for r in hf_parse._rows(f)]
    t = 512 if ds == "monusac" else 500
    def get(g):
        im = np.asarray(hf_parse._img(files[g["src_split"]][g["img"]]).convert("RGB"))
        x0, y0 = g["tile"]; H, Wd = im.shape[:2]
        if H < t or Wd < t:  # parser used the whole image (see monusac_parse)
            return im
        return im[y0:y0 + t, x0:x0 + t]
    return get, 0.25, None


def extract(ds):
    import torchvision
    from skimage.segmentation import slic
    from skimage.measure import regionprops
    from sklearn.neighbors import NearestNeighbors
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity(); net = net.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]; std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    @torch.no_grad()
    def feats(img, centers, size):
        H, Wd = img.shape[:2]; r = size // 2
        pad = np.pad(img, ((r, r), (r, r), (0, 0)), mode="reflect")
        out = []
        for i in range(0, len(centers), 256):
            P = []
            for (x, y) in centers[i:i + 256]:
                x = int(np.clip(round(x), 0, Wd - 1)) + r; y = int(np.clip(round(y), 0, H - 1)) + r
                P.append(pad[y - r:y + r, x - r:x + r])
            t = torch.as_tensor(np.stack(P), device=dev).permute(0, 3, 1, 2).float() / 255
            t = F.interpolate(t, size=224, mode="bilinear", align_corners=False)
            out.append(net((t - mean) / std).cpu())
        return torch.cat(out) if out else torch.zeros(0, 512)

    cache = torch.load(f"{W}/cache/{ds}.pt", weights_only=False)
    get, mpp, _ = load_images(ds); res = []
    for gi, g in enumerate(cache["graphs"]):
        img = get(g); H, Wd = img.shape[:2]
        cpx = g["pos"] / mpp
        cf = feats(img, cpx, 72)
        cf = torch.cat([cf, torch.as_tensor(cpx / np.array([Wd, H]), dtype=torch.float32)], 1)
        nnb = NearestNeighbors(n_neighbors=min(6, len(cpx))).fit(cpx); dist, ind = nnb.kneighbors(cpx)
        src, dst = np.repeat(np.arange(len(cpx)), ind.shape[1] - 1), ind[:, 1:].reshape(-1)
        keep = dist[:, 1:].reshape(-1) <= 50; ce = np.stack([src[keep], dst[keep]])
        ce = np.unique(np.concatenate([ce, ce[::-1]], 1), axis=1)
        nseg = max(8, int(H * Wd / 2000))
        sp = slic(img, n_segments=nseg, compactness=20, start_label=0)
        props = regionprops(sp + 1); tc = np.array([[p.centroid[1], p.centroid[0]] for p in props])
        tf = feats(img, tc, 144)
        a = np.stack([sp[:, :-1].ravel(), sp[:, 1:].ravel()]); b = np.stack([sp[:-1, :].ravel(), sp[1:, :].ravel()])
        te = np.concatenate([a, b], 1); te = te[:, te[0] != te[1]]; te = np.unique(np.concatenate([te, te[::-1]], 1), axis=1)
        xi = np.clip(np.round(cpx[:, 0]).astype(int), 0, Wd - 1); yi = np.clip(np.round(cpx[:, 1]).astype(int), 0, H - 1)
        assign = sp[yi, xi]
        res.append(dict(cf=cf.half(), ce=torch.as_tensor(ce).long(), tf=tf.half(), te=torch.as_tensor(te).long(),
                        assign=torch.as_tensor(assign).long(), y=g["y"]))
        if gi % 500 == 0:
            print(ds, gi, len(cache["graphs"]), flush=True)
    torch.save(res, f"{W}/cache/hact_{ds}.pt"); print("saved", len(res))


class GIN(nn.Module):
    def __init__(self, i, h, L=3):
        super().__init__()
        from torch_geometric.nn import GINConv
        self.convs = nn.ModuleList([GINConv(nn.Sequential(nn.Linear(i if l == 0 else h, h), nn.ReLU(), nn.Linear(h, h)), train_eps=True) for l in range(L)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(h) for _ in range(L)])

    def forward(self, x, e):
        hs = []
        for c, b in zip(self.convs, self.bns):
            x = F.relu(b(c(x, e))); hs.append(x)
        return torch.cat(hs, -1)


class HACTNet(nn.Module):
    def __init__(self, cin, tin, n_out, h=64):
        super().__init__()
        self.cg = GIN(cin, h); self.tg = GIN(tin + 3 * h, h)
        self.head = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, n_out))

    def forward(self, b):
        from torch_geometric.utils import scatter
        hc = self.cg(b.x, b.edge_index)
        pooled = scatter(hc, b.assign_global, dim=0, dim_size=b.tf.size(0), reduce="sum")
        ht = self.tg(torch.cat([b.tf, pooled], -1), b.te)
        return self.head(scatter(ht, b.tf_batch, dim=0, reduce="mean"))


def train(ds, seed, lr, epochs, out):
    import random
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
    tag = f"{ds}_graph_hact_s{seed}_lr{lr:g}"; outp = f"{out}/{tag}.json"
    if os.path.exists(outp): return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    H = torch.load(f"{W}/cache/hact_{ds}.pt", weights_only=False)
    meta = torch.load(f"{W}/cache/{ds}.pt", weights_only=False)["meta"]
    split = json.load(open(f"{W}/splits/{ds}.json"))[str(seed)]

    class HD(Data):
        def __inc__(self, key, value, *args, **kw):
            if key == "te": return self.tf.size(0)
            if key == "assign_global": return self.tf.size(0)
            return super().__inc__(key, value, *args, **kw)

        def __cat_dim__(self, key, value, *args, **kw):
            if key in ("te", "edge_index"): return -1
            return super().__cat_dim__(key, value, *args, **kw)

    def mk(r):
        return HD(x=r["cf"].float(), edge_index=r["ce"], tf=r["tf"].float(), te=r["te"], assign_global=r["assign"], y=torch.tensor([r["y"]]), num_nodes=r["cf"].size(0))
    sets = {k: [mk(H[i]) for i in split[k] if H[i]["y"] >= 0] for k in ("train", "val", "test")}
    g = torch.Generator(); g.manual_seed(seed)
    L = {k: DataLoader(v, batch_size=64 if k == "train" else 256, shuffle=k == "train", follow_batch=["tf"], generator=g if k == "train" else None) for k, v in sets.items()}
    dev = "cuda" if torch.cuda.is_available() else "cpu"; n_out = meta["n_graph_cls"]
    m = HACTNet(sets["train"][0].x.size(1), sets["train"][0].tf.size(1), n_out).to(dev)
    ys = torch.cat([d.y for d in sets["train"]]); cnt = torch.bincount(ys, minlength=n_out).float()
    wts = (cnt.sum() / (n_out * cnt.clamp(min=1))).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    @torch.no_grad()
    def ev(loader):
        m.eval(); P, Y = [], []
        for b in loader:
            b = b.to(dev); P.append(m(b).argmax(-1).cpu()); Y.append(b.y.cpu())
        P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
        return {"macro_f1": float(f1_score(Y, P, average="macro")), "bal_acc": float(balanced_accuracy_score(Y, P)), "acc": float(accuracy_score(Y, P)), "n": int(len(Y))}
    best, curve = -1, []
    for ep in range(epochs):
        m.train()
        for b in L["train"]:
            b = b.to(dev); loss = F.cross_entropy(m(b), b.y, weight=wts)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step(); v = ev(L["val"]); curve.append({"epoch": ep, "val_f1": v["macro_f1"]})
        if v["macro_f1"] > best:
            best, best_ep = v["macro_f1"], ep; st = {k: t.clone() for k, t in m.state_dict().items()}
    fin = ev(L["test"]); m.load_state_dict(st)
    res = dict(dataset=ds, task="graph", variant="hact", seed=seed, lr=lr, epochs=epochs, best_epoch=best_ep, val=ev(L["val"]), test=ev(L["test"]),
               test_final_epoch=fin, invariance={"rotation": float("nan"), "reflection": float("nan")},
               n_params=sum(p.numel() for p in m.parameters()), curve=curve)
    os.makedirs(out, exist_ok=True); json.dump(res, open(outp, "w")); print(tag, best, res["test"]["macro_f1"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--extract"); ap.add_argument("--train")
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--out", default=W + "/results")
    a = ap.parse_args()
    if a.extract: extract(a.extract)
    if a.train:
        for s in range(7):
            for lr in (1e-3, 3e-4):
                train(a.train, s, lr, a.epochs, a.out)
