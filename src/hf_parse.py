"""Parsers for the RationAI Hugging Face parquet versions of MoNuSAC and MoNuSeg."""
import io, glob, numpy as np


def _rows(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    for r in t.to_pylist():
        yield r


def _img(x):
    from PIL import Image
    b = x["bytes"] if isinstance(x, dict) else x
    return Image.open(io.BytesIO(b))


def _centroids(instances):
    c = []
    for m in instances:
        a = np.asarray(_img(m).convert("1"), dtype=bool)
        ys, xs = np.nonzero(a)
        c.append((xs.mean(), ys.mean()) if len(xs) else (np.nan, np.nan))
    return np.asarray(c, np.float64).reshape(-1, 2)


def _tiles(pos, cls, H, Wd, t):
    out = []
    for y0 in range(0, H - t + 1, t):
        for x0 in range(0, Wd - t + 1, t):
            m = (pos[:, 0] >= x0) & (pos[:, 0] < x0 + t) & (pos[:, 1] >= y0) & (pos[:, 1] < y0 + t)
            out.append((pos[m] - [x0, y0], cls[m], [x0, y0]))
    return out
