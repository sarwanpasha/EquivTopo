"""Build graph caches + group-aware split manifests.

python build.py --dataset {pannuke,lizard,monusac,monuseg,nucls} [--workers 64]

Every patch becomes a dict with positions in micrometres (dataset-specific mpp),
a symmetric 6-NN graph, Vietoris-Rips H0/H1 diagrams (max edge = DMAX um; infinite
deaths set to DMAX; diagrams are NOT truncated), and control features
(distance histogram, per-node kNN geometry, count/density stats).
Labels: y = patch label (-1 if none); node_y = per-nucleus class (-1 = ignore).
Splits: 7 seeds; groups (patient/slide/image) never cross train/val/test.
"""
import os, re, sys, json, glob, argparse, numpy as np, torch
from multiprocessing import Pool
def _pin():
    import multiprocessing as _mp
    i = (_mp.current_process()._identity or (1,))[0] - 1
    os.sched_setaffinity(0, {i % os.cpu_count()})  # one core per worker: stops gudhi/TBB from spawning 144 threads in each

W = "/path/to/EquivTopo_work"
D = W + "/datasets"
DMAX = 40.0          # um: VR max edge length and Gaussian-basis range
TILE_UM = 128.0      # um: physical tile size for large images
K = 6
MIN_CELLS = 8
NSEEDS = 7


def featurize(pos):
    """pos: [n,2] float64 in um -> dict of graph features."""
    import gudhi
    from sklearn.neighbors import NearestNeighbors
    from scipy.spatial import ConvexHull, distance
    n = len(pos)
    k = min(K, n - 1)
    nn_ = NearestNeighbors(n_neighbors=min(17, n)).fit(pos)
    dist, ind = nn_.kneighbors(pos)
    src = np.repeat(np.arange(n), k); dst = ind[:, 1:k + 1].reshape(-1)
    e = np.unique(np.concatenate([np.stack([src, dst], 1), np.stack([dst, src], 1)]), axis=0).T
    if n <= 4000:
        rc = gudhi.RipsComplex(points=pos, max_edge_length=DMAX)
        st = rc.create_simplex_tree(max_dimension=1)
        st.collapse_edges(nb_iterations=3)
        st.expansion(2)
    else:  # large RoIs: alpha (Cech) filtration, r = sqrt(alpha^2), restricted to diameter <= DMAX
        st = gudhi.AlphaComplex(points=pos).create_simplex_tree(max_alpha_square=(DMAX / 2) ** 2)
        for s, fv in list(st.get_filtration()):
            st.assign_filtration(s, 2 * np.sqrt(max(fv, 0.0)))
        st.make_filtration_non_decreasing()
    st.compute_persistence()
    def dg(dim):
        a = np.array(st.persistence_intervals_in_dimension(dim), dtype=np.float64).reshape(-1, 2)
        a[~np.isfinite(a[:, 1]), 1] = DMAX
        a = a[(a[:, 1] - a[:, 0]) > 1e-6]
        return a.astype(np.float32)
    pd0, pd1 = dg(0), dg(1)
    sub = pos if n <= 3000 else pos[np.random.RandomState(0).choice(n, 3000, replace=False)]
    pdist = distance.pdist(sub)  # exact for n <= 3000, unbiased 3000-point sample otherwise
    dh = np.histogram(pdist, bins=32, range=(0, DMAX))[0].astype(np.float32) / max(1, len(sub)) * (n / max(1, len(sub)))
    kd = np.full((n, 16), 2 * DMAX, np.float32); m = min(16, dist.shape[1] - 1)
    kd[:, :m] = dist[:, 1:m + 1]
    from scipy.spatial import cKDTree
    tree = cKDTree(pos)
    cnt = np.stack([np.array([len(x) for x in tree.query_ball_point(pos, r - 1e-9)]) - 1 for r in (10, 20, 30, 40)], 1)
    geo = np.concatenate([kd, np.log1p(cnt).astype(np.float32) * 10], 1).astype(np.float32)
    try:
        area = ConvexHull(pos).volume
    except Exception:
        area = np.nan
    dens = n / area * 1000 if area and area > 0 else 0.0
    stats = np.array([np.log(n), dens, dist[:, 1].mean()], np.float32)
    return dict(edge_index=e.astype(np.int64), pd0=pd0, pd1=pd1, dh=dh, geo=geo, stats=stats)


def finish(item):
    pos, ct, node_y, y, group, extra = item
    pos = np.asarray(pos, np.float64)
    if len(pos) < MIN_CELLS:
        return None
    # de-duplicate coincident centroids (breaks kNN/VR)
    _, u = np.unique(np.round(pos, 3), axis=0, return_index=True); u = np.sort(u)
    pos, ct, node_y = pos[u], np.asarray(ct)[u], np.asarray(node_y)[u]
    if len(pos) < MIN_CELLS:
        return None
    f = featurize(pos)
    g = dict(pos=pos.astype(np.float32), ct=np.asarray(ct, np.int64), node_y=np.asarray(node_y, np.int64),
             y=int(y), group=str(group), **extra, **f)
    return g


def tile(pos_px, ct, node_y, mpp, H, Wd, y, group, extra):
    """Split a large image into non-overlapping TILE_UM tiles."""
    t = int(round(TILE_UM / mpp)); out = []
    pos_px = np.asarray(pos_px, np.float64)
    for y0 in range(0, int(H) - t + 1, t):
        for x0 in range(0, int(Wd) - t + 1, t):
            m = (pos_px[:, 0] >= x0) & (pos_px[:, 0] < x0 + t) & (pos_px[:, 1] >= y0) & (pos_px[:, 1] < y0 + t)
            if m.sum() >= MIN_CELLS:
                out.append(((pos_px[m] - [x0, y0]) * mpp, np.asarray(ct)[m], np.asarray(node_y)[m], y, group,
                            dict(extra, tile=[x0, y0])))
    return out


# ---------------------------------------------------------------- datasets
def items_pannuke():
    """PanNuke: 256x256 @ 0.25 um/px. Nodes from GT masks (5 classes). y = tissue (19). Groups = official folds."""
    from scipy import ndimage as ndi
    mpp = 0.25
    TISS = None; items = []
    for fold in (1, 2, 3):
        base = glob.glob(f"{D}/pannuke/**/fold{fold}/masks.npy", recursive=True) or glob.glob(f"{D}/pannuke/Fold {fold}/**/masks.npy", recursive=True)
        mp = base[0]; tp = glob.glob(os.path.join(os.path.dirname(mp).replace("masks", "images"), "types.npy"))
        tp = tp[0] if tp else glob.glob(f"{D}/pannuke/**/fold{fold}/types.npy", recursive=True)[0]
        masks = np.load(mp, mmap_mode="r"); types = np.load(tp)
        print(f"fold {fold}: {masks.shape} {mp}", flush=True)
        for i in range(masks.shape[0]):
            xs, ys, cs = [], [], []
            for ch in range(5):
                inst = np.asarray(masks[i, ..., ch]).astype(np.int32)
                ids = np.unique(inst); ids = ids[ids > 0]
                if len(ids) == 0:
                    continue
                for cy, cx in ndi.center_of_mass(inst > 0, inst, ids):
                    xs.append(cx); ys.append(cy); cs.append(ch)
            pos = np.stack([xs, ys], 1) * mpp if xs else np.zeros((0, 2))
            items.append((pos, cs, cs, str(types[i]), f"fold{fold}", dict(fold=fold, idx=i)))
    tissues = sorted(set(it[3] for it in items)); t2i = {t: j for j, t in enumerate(tissues)}
    items = [(p, c, ny, t2i[y], g, e) for (p, c, ny, y, g, e) in items]
    meta = dict(name="pannuke", mpp=mpp, n_ct=5, n_node_cls=5, n_graph_cls=len(tissues),
                node_classes=["neoplastic", "inflammatory", "connective", "dead", "epithelial"], graph_classes=tissues)
    return items, meta


def _lizard_tile(args):
    """One Lizard tile -> (centroids xy, class index 0..6, tile index). Majority class per nucleus is
    computed in one pass with a (instance, class) count table."""
    from scipy import ndimage as ndi
    p, i = args
    lab = np.load(p, mmap_mode="r")
    inst = np.asarray(lab[i, ..., 0]).astype(np.int64); cl = np.asarray(lab[i, ..., 1]).astype(np.int64)
    ids = np.unique(inst); ids = ids[ids > 0]
    if len(ids) == 0:
        return None
    com = np.array(ndi.center_of_mass(inst > 0, inst, ids))[:, ::-1]
    m = inst > 0
    tab = np.zeros((inst.max() + 1, max(8, cl.max() + 1)), np.int64)
    np.add.at(tab, (inst[m], cl[m]), 1)
    cls = tab[ids].argmax(1) - 1
    return com, cls, i


def items_lizard():
    """Lizard (HoVer-NeXt release, Zenodo 10636591): 256x256 tiles, labels[...,0]=instance id,
    labels[...,1]=class (1 neutrophil, 2 epithelial, 3 lymphocyte, 4 plasma, 5 eosinophil, 6 connective, 7 mitosis).
    No patient/image ids are distributed, so the provided train/valid/test split is used (group = split).
    Resolution: chosen from the median nearest-neighbour distance (0.5 um/px native Lizard, 0.25 if upsampled)."""
    from scipy import ndimage as ndi
    from sklearn.neighbors import NearestNeighbors
    base = glob.glob(f"{D}/lizard/**/lizard_mitosis/fold_0", recursive=True)[0]
    root = os.path.dirname(base)
    parts = [("train", f"{base}/train_lab.npy"), ("valid", f"{base}/valid_lab.npy"), ("test", f"{root}/test_labels.npy")]
    raw = []
    for split, p in parts:
        n_tiles = np.load(p, mmap_mode="r").shape[0]
        with Pool(min(128, os.cpu_count())) as pool:
            for res in pool.imap(_lizard_tile, [(p, i) for i in range(n_tiles)], chunksize=16):
                if res is not None:
                    raw.append((res[0], res[1], split, res[2]))
        print("lizard", split, n_tiles, "tiles", flush=True)
    nn_px = np.median(np.concatenate([NearestNeighbors(n_neighbors=2).fit(c).kneighbors(c)[0][:, 1] for c, _, _, _ in raw[:500] if len(c) > 2]))
    mpp = 0.25 if nn_px > 24 else 0.5
    print("lizard median NN distance (px)", round(float(nn_px), 1), "-> mpp", mpp, flush=True)
    items = [(c * mpp, np.clip(k, 0, 6), np.where(k >= 0, k, -1), -1, split, dict(src_split=split, idx=i)) for c, k, split, i in raw]
    meta = dict(name="lizard", mpp=mpp, n_ct=7, n_node_cls=7, n_graph_cls=0,
                node_classes=["neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective", "mitosis"], graph_classes=[])
    return items, meta


def items_nucls():
    """NuCLS (breast, TCGA-BRCA): FOV CSVs, ~0.2 um/px. Node classes = super-classes; AMBIGUOUS ignored. Groups = TCGA patient."""
    import pandas as pd
    mpp = 0.2; items = []
    C = {"tumor_any": 0, "nonTIL_stromal": 1, "sTIL": 2, "other_nucleus": 3}
    files = sorted(glob.glob(f"{D}/nucls/**/csv/*.csv", recursive=True))
    seen = set()
    for fp in files:
        b = os.path.basename(fp)
        if b in seen:
            continue
        seen.add(b)
        df = pd.read_csv(fp).dropna(subset=["xmin", "xmax", "ymin", "ymax", "super_classification"])
        pos = np.stack([(df.xmin + df.xmax) / 2, (df.ymin + df.ymax) / 2], 1) * mpp
        ny = df.super_classification.map(C).fillna(-1).astype(int).values
        pat = re.match(r"(TCGA-\w\w-\w\w\w\w)", b); pat = pat.group(1) if pat else b
        items.append((pos, ny, ny, -1, pat, dict(fov=b)))
    meta = dict(name="nucls", mpp=mpp, n_ct=4, n_node_cls=4, n_graph_cls=0,
                node_classes=list(C), graph_classes=[])
    return items, meta


def _bach_items(binary):
    """BACH microscopy (Zenodo 3632035): 2048x1536 @ 0.42 um/px, 4 classes (Normal, Benign, InSitu, Invasive).
    Nuclei (centroid px, HoVer-NeXt Lizard class) come from datasets/bach/nuclei/<name>.npz (see bach_nuclei.py).
    One graph per image. No patient ids are distributed -> image-level stratified splits (stated limitation).
    binary=True keeps InSitu vs Invasive only (the ring-integrity contrast)."""
    mpp = 0.5; items = []  # nuclei detected on PNGs rescaled 0.42 -> 0.5 um/px
    CL = ["Normal", "Benign", "InSitu", "Invasive"]
    for f in sorted(glob.glob(f"{D}/bach/nuclei/*.npz")):
        z = np.load(f, allow_pickle=True)
        lab = str(z["label"])
        if binary and lab not in ("InSitu", "Invasive"):
            continue
        y = (["InSitu", "Invasive"] if binary else CL).index(lab)
        cls = np.asarray(z["cls"], np.int64)
        items.append((np.asarray(z["pos"], np.float64) * mpp, np.clip(cls, 0, 6), np.full(len(cls), -1), y, str(z["name"]), dict(name=str(z["name"]))))
    meta = dict(name="bach2" if binary else "bach", mpp=mpp, n_ct=7, n_node_cls=0, n_graph_cls=2 if binary else 4,
                node_classes=[], graph_classes=["InSitu", "Invasive"] if binary else CL)
    return items, meta


def _bracs_items(binary):
    """BRACS RoIs (0.25 um/px, rescaled to 0.5 for HoVer-NeXt). 7 classes N, PB, UDH, FEA, ADH, DCIS, IC.
    Group = patient (BRACS.xlsx); binary=True keeps DCIS vs IC (in-situ vs invasive)."""
    mpp = 0.5; items = []
    CL = ["N", "PB", "UDH", "FEA", "ADH", "DCIS", "IC"]
    for f in sorted(glob.glob(f"{D}/bracs/nuclei/*.npz")):
        z = np.load(f, allow_pickle=True); lab = str(z["label"])
        if binary and lab not in ("DCIS", "IC"):
            continue
        y = (["DCIS", "IC"] if binary else CL).index(lab)
        cls = np.asarray(z["cls"], np.int64)
        items.append((np.asarray(z["pos"], np.float64) * mpp, np.clip(cls, 0, 6), np.full(len(cls), -1), y, str(z["group"]),
                      dict(name=str(z["name"]), official_split=str(z["split"]))))
    meta = dict(name="bracs2" if binary else "bracs", mpp=mpp, n_ct=7, n_node_cls=0, n_graph_cls=2 if binary else 7,
                node_classes=[], graph_classes=["DCIS", "IC"] if binary else CL)
    return items, meta


def items_bracs():
    return _bracs_items(False)


def items_bracs2():
    return _bracs_items(True)


def items_bach():
    return _bach_items(False)


def items_bach2():
    return _bach_items(True)


def _tcga_items(task):
    import csv
    lab = {r["patient"]: r for r in csv.DictReader(open(f"{D}/tcga/labels.tsv"), delimiter="\t")}
    mpp = 0.5; items = []
    for f in sorted(glob.glob(f"{D}/tcga/nuclei/*.npz")):
        z = np.load(f); p = str(z["group"]); r = lab.get(p)
        if r is None:
            continue
        if task == "msi":
            y = int(r["msi"])
        else:
            y = {"C1": 0, "C2": 1}.get(r["immune"], -1)
        if y < 0:
            continue
        cls = np.asarray(z["cls"], np.int64)
        if len(cls) < 20:
            continue
        items.append((np.asarray(z["pos"], np.float64) * mpp, np.clip(cls, 0, 6), np.full(len(cls), -1), y, p,
                      dict(name=str(z["name"]))))
    names = ["MSS", "MSI-H"] if task == "msi" else ["C1", "C2"]
    meta = dict(name="tcga_" + task, mpp=mpp, n_ct=7, n_node_cls=0, n_graph_cls=2, node_classes=[], graph_classes=names)
    return items, meta


def items_tcga_msi():
    return _tcga_items("msi")


def items_tcga_imm():
    return _tcga_items("imm")


def items_monusac():
    import monusac_parse; return monusac_parse.items(D, tile)


def items_monuseg():
    import monuseg_parse; return monuseg_parse.items(D, tile)


# ---------------------------------------------------------------- splits
def make_splits(graphs, name):
    groups = np.array([g["group"] for g in graphs])
    out = {}
    if name == "lizard":  # official split only (no patient ids distributed)
        sp = {k: [int(i) for i in np.where(groups == g)[0]] for k, g in (("train", "train"), ("val", "valid"), ("test", "test"))}
        return {str(s): sp for s in range(NSEEDS)}
    if name == "pannuke":
        import itertools
        perms = list(itertools.permutations(["fold1", "fold2", "fold3"]))
        for s in range(NSEEDS):
            tr, va, te = perms[s % 6]
            out[str(s)] = {k: [int(i) for i in np.where(groups == f)[0]] for k, f in (("train", tr), ("val", va), ("test", te))}
        return out
    ug = np.unique(groups)
    for s in range(NSEEDS):
        rng = np.random.RandomState(s)
        order = rng.permutation(ug); sizes = {u: (groups == u).sum() for u in ug}
        tot = len(groups); acc = 0; assign = {}
        for u in order:
            f = acc / tot
            assign[u] = "test" if f < 0.2 else ("val" if f < 0.3 else "train"); acc += sizes[u]
        out[str(s)] = {k: [int(i) for i in range(len(groups)) if assign[groups[i]] == k] for k in ("train", "val", "test")}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset"); ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    items, meta = globals()["items_" + a.dataset]()
    print(a.dataset, "items", len(items), flush=True)
    graphs = []
    with Pool(a.workers, initializer=_pin) as p:
        for k, g in enumerate(p.imap(finish, items, chunksize=8)):
            if g is not None:
                graphs.append(g)
            if k % 500 == 0:
                print("featurized", k, "/", len(items), flush=True)
    meta["dmax"] = DMAX
    os.makedirs(W + "/cache", exist_ok=True); os.makedirs(W + "/splits", exist_ok=True)
    torch.save({"meta": meta, "graphs": graphs}, f"{W}/cache/{a.dataset}.pt")
    sp = make_splits(graphs, a.dataset)
    json.dump(sp, open(f"{W}/splits/{a.dataset}.json", "w"))
    n = np.array([len(g["pos"]) for g in graphs]); y = np.array([g["y"] for g in graphs])
    print(json.dumps(dict(dataset=a.dataset, graphs=len(graphs), groups=len(set(g["group"] for g in graphs)),
                          cells_median=float(np.median(n)), cells_max=int(n.max()),
                          h0_max=int(max(len(g["pd0"]) for g in graphs)), h1_max=int(max(len(g["pd1"]) for g in graphs)),
                          graph_label_counts=np.bincount(y[y >= 0]).tolist() if (y >= 0).any() else [],
                          split0={k: len(v) for k, v in sp["0"].items()})), flush=True)


if __name__ == "__main__":
    main()
