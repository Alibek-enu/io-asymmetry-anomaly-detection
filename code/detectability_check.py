# -*- coding: utf-8 -*-
"""Numerical check of the detectability theorem (draft, article 03).
Theorem: under an S1 shock of size delta, theta_s = artanh(AI_s) shifts by phi = artanh(delta) (Prop. 4).
If within-country centred theta values are iid, symmetric and unimodal, the ROC AUC of T = |theta - median|
equals A(phi) = P(|Y + phi| > |X|), is non-decreasing in delta (Anderson's inequality), and for a normal
law with IQR q equals P(|Z1 + 1.349 phi / q| > |Z2|).
Checks: (a) exact empirical AUC of T on the real panel (sector known), (b) normal-law prediction,
(c) monotonicity, (d) symmetry/unimodality diagnostics, (e) comparison with the kNN benchmark (F1, S1)
and with a sector-blind score max_s |theta_s - m| / IQR.
"""
import os, json
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
D = os.path.join(ROOT, "data")
SECT = ["AGR", "MNG", "MNF", "SRV", "CST", "TRD", "TRN"]
DELTAS = [0.1, 0.2, 0.3, 0.5]

p = pd.read_csv(os.path.join(D, "panel_with_anomaly_flags.csv"))
th = np.arctanh(p[[f"AI_{s}" for s in SECT]].clip(-0.999999, 0.999999))
th.columns = SECT; th["country"] = p.country.values; th["year"] = p.year.values


def auc_pair(pos, neg):
    """exact P(pos > neg) + 0.5 P(tie)"""
    pos = np.asarray(pos)[:, None]; neg = np.asarray(neg)[None, :]
    return ((pos > neg).mean() + 0.5 * (pos == neg).mean())


def a_normal(rho, n=400_000, seed=1):
    r = np.random.default_rng(seed); z1, z2 = r.standard_normal(n), r.standard_normal(n)
    return float((np.abs(z1 + rho) > np.abs(z2)).mean())


out = {"emp": {}, "normal": {}, "blind": {}}
rows = []
for d in DELTAS:
    phi = np.arctanh(d); emp, nor = [], []
    for c, g in th.groupby("country"):
        for s in SECT:
            v = g[s].values; m = np.median(v); q = np.subtract(*np.percentile(v, [75, 25]))
            T0 = np.abs(v - m)
            # shocked versions of every year, compared with all other (unshocked) years
            T1 = np.abs(v + phi - m)
            a = np.mean([auc_pair([T1[i]], np.delete(T0, i)) for i in range(len(v))])
            emp.append(a); nor.append(a_normal(1.349 * phi / q if q > 0 else 50))
            rows.append({"delta": d, "country": c, "sector": s, "iqr": q, "auc_emp": a, "auc_normal": nor[-1]})
    out["emp"][str(d)] = float(np.mean(emp)); out["normal"][str(d)] = float(np.mean(nor))

# sector-blind score: max_s |theta_s - m_s| / IQR_s, shock in a random sector, 30 replicates, 5% injected
rng = np.random.default_rng(7)
for d in DELTAS:
    phi = np.arctanh(d); aucs = []
    for rep in range(30):
        X = th[SECT].values.copy(); n = len(X); inj = rng.choice(n, int(round(0.05 * n)), replace=False)
        X[inj, rng.integers(0, 7, len(inj))] += phi
        Z = np.empty_like(X)
        for c in th.country.unique():
            mk = (th.country == c).values; A = X[mk]
            Z[mk] = np.abs(A - np.median(A, 0)) / np.subtract(*np.percentile(A, [75, 25], axis=0))
        sc = Z.max(1); y = np.zeros(n, bool); y[inj] = True
        aucs.append(auc_pair(sc[y], sc[~y]))
    out["blind"][str(d)] = float(np.mean(aucs))

b = pd.read_csv(os.path.join(D, "table_benchmark_runs.csv"))
k = b[(b.detector == "kNN distance") & (b.features.str.startswith("F1")) & (b.shock == "S1")].groupby("delta").roc_auc.mean()
out["knn_benchmark"] = {str(d): float(k[d]) for d in DELTAS}

# assumptions: symmetry (skewness, D'Agostino test) and unimodality proxy (Hartigan dip not in scipy -> bimodality coefficient)
sk, pv, bc = [], [], []
for c, g in th.groupby("country"):
    for s in SECT:
        v = g[s].values - np.median(g[s].values)
        sk.append(stats.skew(v)); pv.append(stats.skewtest(v).pvalue)
        n = len(v); kurt = stats.kurtosis(v)
        bc.append((stats.skew(v) ** 2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))
pv = np.array(pv)
out["assumptions"] = {"n_series": len(sk), "median_abs_skew": float(np.median(np.abs(sk))),
                      "share_skew_p_lt_0.05": float((pv < 0.05).mean()),
                      "share_skew_q_lt_0.05_BH": float((stats.false_discovery_control(pv) < 0.05).mean()),
                      "share_bimodality_coef_gt_0.555": float((np.array(bc) > 0.555).mean())}
r = pd.DataFrame(rows)
out["monotone_all_series"] = bool(all((g.sort_values("delta").auc_emp.diff().dropna() >= -1e-12).all() for _, g in r.groupby(["country", "sector"])))
out["corr_emp_vs_normal_per_series"] = float(np.corrcoef(r.auc_emp, r.auc_normal)[0, 1])
out["mean_abs_diff_emp_normal"] = float((r.auc_emp - r.auc_normal).abs().mean())
r.to_csv(os.path.join(D, "table_detectability_check.csv"), index=False)
json.dump(out, open(os.path.join(D, "detectability_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
