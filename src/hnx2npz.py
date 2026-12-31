"""HoVer-NeXt outputs -> per-image nuclei npz for graph building.
class_inst.json: {id: [class (1..7 Lizard), [0, row, col]]} in 0.5 um/px pixels of the rescaled PNG.
BACH names: <Class>__<image>; BRACS names: <split>__<k_CLASS>__BRACS_<wsi>_<sub>_<n>.
BRACS patient ids come from BRACS.xlsx (WSI -> patient); fallback group = WSI id."""
import os, re, glob, json, numpy as np, sys
W = "/path/to/EquivTopo_work"; D = W + "/datasets"


def bracs_patients():
    try:
        import pandas as pd
        xl = pd.read_excel(f"{D}/bracs/BRACS.xlsx", sheet_name=None)
        for name, df in xl.items():
            cols = {c.lower().replace(" ", "_"): c for c in df.columns}
            wc = next((cols[c] for c in cols if "wsi" in c or "filename" in c or "slide" in c), None)
            pc = next((cols[c] for c in cols if "patient" in c), None)
            if wc is not None and pc is not None:
                m = {}
                for w, p in zip(df[wc].astype(str), df[pc].astype(str)):
                    mm = re.search(r"BRACS_(\d+)", w) or re.search(r"(\d+)", w)
                    if mm: m[mm.group(1)] = p
                print("BRACS.xlsx sheet", name, "->", len(m), "WSI->patient entries", flush=True)
                return m
    except Exception as e:
        print("BRACS.xlsx read failed:", e, flush=True)
    return {}


def run(ds):
    os.makedirs(f"{D}/{ds}/nuclei", exist_ok=True)
    pat = bracs_patients() if ds == "bracs" else {}
    n = 0
    for f in sorted(glob.glob(f"{D}/{ds}/hnx_out/*/class_inst.json")):
        name = os.path.basename(os.path.dirname(f))
        out = f"{D}/{ds}/nuclei/{name}.npz"
        if os.path.exists(out) and os.path.getmtime(out) > os.path.getmtime(f):
            continue
        try: J = json.load(open(f))
        except Exception: print("bad json", f, flush=True); continue
        if not J:
            continue
        cls = np.array([int(v[0]) for v in J.values()]) - 1
        pos = np.array([[float(v[1][2]), float(v[1][1])] for v in J.values()])
        parts = name.split("__")
        if ds in ("tcga", "stad", "esca", "paad", "ucec", "orion", "surgen", "cscc", "cptac", "orionfull", "impress", "hancock"):
            label, split, group = "", "", parts[0]
        elif ds == "bach":
            label, split, group = parts[0], "", parts[1]
        else:
            split, k, roi = parts[0], parts[1], parts[2]
            label = k.split("_", 1)[1]
            wsi = re.search(r"BRACS_(\d+)", roi).group(1)
            group = pat.get(wsi, "wsi" + wsi)
        np.savez_compressed(out, pos=pos, cls=cls, label=label, name=name, split=split, group=group)
        n += 1
    print(ds, "converted", n, "total", len(glob.glob(f"{D}/{ds}/nuclei/*.npz")), flush=True)


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["bach", "bracs"]:
        run(ds)
