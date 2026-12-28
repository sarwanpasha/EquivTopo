"""Aggregate results -> per-seed table, paired tests, CIs, meta-analysis. All numbers from one table.

For each (dataset, task, variant, seed) the learning rate is chosen by validation macro-F1
(nested selection; test never used). Paired differences are variant - reference on the same seed/split.
"""
import os, json, glob, itertools, numpy as np, pandas as pd
from scipy import stats as st
W = "/path/to/EquivTopo_work"
rows = []
for p in glob.glob(W + "/results/*.json"):
    r = json.load(open(p))
    rows.append(dict(dataset=r["dataset"], task=r["task"], variant=r["variant"], seed=r["seed"], lr=r["lr"],
                     val=r["val"]["macro_f1"], test=r["test"]["macro_f1"], test_bal=r["test"]["bal_acc"],
                     test_final=r["test_final_epoch"]["macro_f1"], best_epoch=r["best_epoch"],
                     rot=r["invariance"]["rotation"], refl=r["invariance"]["reflection"], params=r["n_params"]))
df = pd.DataFrame(rows)
# deterministic tie-break on equal validation score: prefer the larger learning rate
sel = df.sort_values(["val", "lr"], ascending=[False, False], kind="mergesort").groupby(["dataset", "task", "variant", "seed"]).head(1)
sel.to_csv(W + "/analysis/per_seed_selected.csv", index=False)


def paired(a, b):
    d = a - b; n = len(d); m = d.mean(); sd = d.std(ddof=1) if n > 1 else np.nan; se = sd / np.sqrt(n)
    tcrit = st.t.ppf(0.975, n - 1); t = m / se if se > 0 else np.nan
    p = 2 * st.t.sf(abs(t), n - 1) if se > 0 else np.nan
    try: pw = st.wilcoxon(d).pvalue
    except Exception: pw = np.nan
    return dict(n=n, delta=m, sd=sd, se=se, ci_lo=m - tcrit * se, ci_hi=m + tcrit * se, t=t, p=p, p_wilcoxon=pw,
                dz=m / sd if sd > 0 else np.nan, n_pos=int((d > 0).sum()), deltas=";".join(f"{x:+.4f}" for x in d))


def dersimonian_laird(y, v):
    w = 1 / v; ybar = (w * y).sum() / w.sum(); Q = (w * (y - ybar) ** 2).sum(); k = len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + tau2); mu = (ws * y).sum() / ws.sum(); se = np.sqrt(1 / ws.sum())
    # Hartung-Knapp adjustment (more appropriate for few studies)
    q = (ws * (y - mu) ** 2).sum() / (k - 1); se_hk = np.sqrt(q / ws.sum()); tk = st.t.ppf(0.975, k - 1)
    return dict(k=k, mu=mu, se=se, ci_lo=mu - 1.96 * se, ci_hi=mu + 1.96 * se, z=mu / se, p=2 * st.norm.sf(abs(mu / se)),
                tau2=tau2, Q=Q, I2=max(0, (Q - (k - 1)) / Q) if Q > 0 else 0, hk_ci_lo=mu - tk * se_hk, hk_ci_hi=mu + tk * se_hk,
                hk_p=2 * st.t.sf(abs(mu / se_hk), k - 1) if se_hk > 0 else np.nan)


comps = []
for (ds, task), g in sel.groupby(["dataset", "task"]):
    piv = g.pivot(index="seed", columns="variant", values="test")
    for ref, var in [("equiv", v) for v in piv.columns if v != "equiv"] + [("topo", v) for v in ("topo_shuf", "cap", "geo", "dh", "topo_h0", "topo_h1")] + [("equiv+stats", "topo+stats")] + [(c, "ltopo") for c in ("cap", "geo", "dh", "topo", "ltopo_geo", "ltopo_type", "gat")]:
        if ref in piv and var in piv:
            ok = piv[[ref, var]].dropna()
            if len(ok) >= 3:
                comps.append(dict(dataset=ds, task=task, ref=ref, variant=var, **paired(ok[var].values, ok[ref].values)))
C = pd.DataFrame(comps)
# Holm correction within each comparison family (same ref/variant across tasks)
C["p_holm"] = np.nan
for _, idx in C.groupby(["ref", "variant"]).groups.items():
    ps = C.loc[idx, "p"].values; o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, j in enumerate(o):
        run = max(run, min(1, (m - r) * ps[j])); adj[j] = run
    C.loc[idx, "p_holm"] = adj
C.to_csv(W + "/analysis/paired_comparisons.csv", index=False)
meta = []
for (ref, var), g in C.groupby(["ref", "variant"]):
    for level in ("all", "graph", "node"):
        h = g if level == "all" else g[g.task == level]
        if len(h) >= 2:
            raw = dersimonian_laird(h.delta.values, h.se.values ** 2)
            # standardized (dz) pooling: variance of dz ~ 1/n + dz^2/(2n)
            dz = h.dz.values; vdz = 1 / h.n.values + dz ** 2 / (2 * h.n.values)
            std_ = dersimonian_laird(dz, vdz)
            meta.append(dict(ref=ref, variant=var, level=level, **{f"raw_{k}": v for k, v in raw.items()}, **{f"dz_{k}": v for k, v in std_.items()}))
pd.DataFrame(meta).to_csv(W + "/analysis/meta_analysis.csv", index=False)
inv = sel.groupby("variant")[["rot", "refl"]].max(); inv.to_csv(W + "/analysis/invariance.csv")
summ = sel.groupby(["dataset", "task", "variant"]).test.agg(["mean", "std", "count"]).round(4)
summ.to_csv(W + "/analysis/summary.csv")
print(summ.to_string()); print(C[["dataset", "task", "ref", "variant", "delta", "ci_lo", "ci_hi", "p", "p_holm", "n_pos"]].round(4).to_string())
print(pd.DataFrame(meta)[["ref", "variant", "level", "raw_mu", "raw_ci_lo", "raw_ci_hi", "raw_p", "raw_hk_p", "raw_I2", "dz_mu", "dz_p"]].round(4).to_string())
print(inv)
