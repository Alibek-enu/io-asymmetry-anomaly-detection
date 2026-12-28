# -*- coding: utf-8 -*-
"""Theorem 2 (sector-blind detector) and Theorem 3 (finite-sample bias), numerical checks (article 03, draft).

Theorem 2. U_r = (theta_r - m_r)/q_r, r = 1..7, independent, U_r ~ G_r symmetric unimodal; an S1 shock of size delta in a
uniformly drawn sector s adds phi_s = artanh(delta)/q_s to U_s. For the score M = max_r |U_r|:
   AUC_blind(delta) = 1 - (1/7) sum_s  int H_s(t; phi_s) prod_{r!=s} F_r(t) d[prod_r F_r(t)],
   F_r(t) = P(|U_r| <= t),  H_s(t; phi) = P(|U_s + phi| <= t).
   AUC_blind(0) = 1/2 and AUC_blind is non-decreasing in delta (each H_s is non-increasing in phi).
Theorem 3. If the median estimate m^ is common to the compared years, independent of them and symmetric about m
(e.g. the sample median of the other years), the AUC of |theta - m^| has bias E[AUC^] - A(phi) = (1/2) A''(0) Var(m^) + o(Var(m^)):
   no first-order term, so the bias is O(1/n).
"""
import os, json
import numpy as np, pandas as pd
from scipy import stats, integrate

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
D = os.path.join(ROOT, "data"); SECT = ["AGR", "MNG", "MNF", "SRV", "CST", "TRD", "TRN"]; DELTAS = [0.1, 0.2, 0.3, 0.5]
p = pd.read_csv(os.path.join(D, "panel_with_anomaly_flags.csv"))
TH = np.arctanh(p[[f"AI_{s}" for s in SECT]].clip(-0.999999, 0.999999).values); CC = p.country.values
out = {}
S_N = 1 / 1.349                      # sd of a normal variable divided by its IQR

# ---------------- Theorem 2, normal laws: exact integral
def auc_blind_normal(phis, sd=S_N):
    t = np.linspace(0, 12 * sd + max(phis) * 2 + 1, 20001)
    F = 2 * stats.norm.cdf(t / sd) - 1; Fm = F ** len(phis); dFm = np.gradient(Fm, t)
    vals = []
    for k, ph in enumerate(phis):
        H = stats.norm.cdf((t - ph) / sd) - stats.norm.cdf((-t - ph) / sd)
        vals.append(1 - integrate.trapezoid(H * F ** (len(phis) - 1) * dFm, t))
    return float(np.mean(vals))

def auc_oracle_normal(phis, sd=S_N):
    t = np.linspace(0, 12 * sd + max(phis) * 2 + 1, 20001)
    F = 2 * stats.norm.cdf(t / sd) - 1; dF = np.gradient(F, t)
    return float(np.mean([1 - integrate.trapezoid((stats.norm.cdf((t - ph) / sd) - stats.norm.cdf((-t - ph) / sd)) * dF, t) for ph in phis]))

def auc_pair(pos, neg):
    pos = np.asarray(pos)[:, None]; neg = np.asarray(neg)[None, :]
    return (pos > neg).mean() + 0.5 * (pos == neg).mean()

T2 = {"theory_blind": {}, "theory_oracle": {}, "emp_blind": {}, "emp_oracle": {}}
countries = np.unique(CC)
for d in DELTAS:
    phi = np.arctanh(d); tb, to, eb, eo = [], [], [], []
    for c in countries:
        X = TH[CC == c]; m = np.median(X, 0); q = np.subtract(*np.percentile(X, [75, 25], axis=0))
        phis = phi / q
        tb.append(auc_blind_normal(phis)); to.append(auc_oracle_normal(phis))
        U = (X - m) / q; M0 = np.abs(U).max(1); n = len(U); ab, ao = [], []
        for s in range(7):
            Us = U.copy(); Us[:, s] += phis[s]; M1 = np.abs(Us).max(1)
            ab.append(np.mean([auc_pair([M1[i]], np.delete(M0, i)) for i in range(n)]))
            ao.append(np.mean([auc_pair([abs(Us[i, s])], np.delete(np.abs(U[:, s]), i)) for i in range(n)]))
        eb.append(np.mean(ab)); eo.append(np.mean(ao))
    for k, v in zip(T2, (tb, to, eb, eo)): T2[k][str(d)] = float(np.mean(v))
# independence across sectors (assumption of Theorem 2)
cors = []
for c in countries:
    X = TH[CC == c]; R = np.corrcoef((X - np.median(X, 0)).T); cors.append(np.abs(R[np.triu_indices(7, 1)]))
cors = np.concatenate(cors)
T2["median_abs_corr_between_sectors"] = float(np.median(cors)); T2["share_abs_corr_gt_0.5"] = float((cors > 0.5).mean())
# is blind <= oracle in general? random search over normal settings (unequal shifts, 2..7 coordinates)
rng = np.random.default_rng(3); viol = 0; trials = 400
for _ in range(trials):
    k = int(rng.integers(2, 8)); phis = rng.uniform(0, 3, k)
    viol += auc_blind_normal(phis, 1.0) > auc_oracle_normal(phis, 1.0) + 1e-6
T2["blind_le_oracle_random_trials"] = trials; T2["blind_gt_oracle_violations"] = int(viol)
out["theorem2"] = T2

# ---------------- Theorem 3: finite-sample bias of the median (exact integration on a fine grid)
XG = np.linspace(-12, 12, 24001); PDF = stats.norm.pdf(XG)
def A_e(phi, e):
    """P(|Y+phi-e| > |X-e|) for X, Y ~ N(0,1); e scalar or array (vectorised, trapezoid on a 24001-point grid)"""
    e = np.atleast_1d(np.asarray(e, float)); outv = np.empty(e.size)
    for k in range(0, e.size, 200):
        ee = e[k:k + 200, None]; a = np.abs(XG[None, :] - ee)
        pin = stats.norm.cdf(a - phi + ee) - stats.norm.cdf(-a - phi + ee)
        outv[k:k + 200] = integrate.trapezoid((1 - pin) * PDF[None, :], XG, axis=1)
    return float(outv[0]) if outv.size == 1 else outv
T3 = {}
GRID = [(f"delta={d}", np.arctanh(d) / (0.084 / 1.349)) for d in (0.1, 0.2)] + [(f"phi/sd={v}", v) for v in (0.5, 1.0, 2.0)]
for lab, phi in GRID:   # delta: shift in sd units for the median within-country IQR of theta (0.084)
    A0 = A_e(phi, 0.0); h = 0.05; A2 = (A_e(phi, h) - 2 * A0 + A_e(phi, -h)) / h ** 2
    row = {"phi_over_sd": float(phi), "A": A0, "A_second_0": A2}
    for n in (14, 28, 56, 112):
        r = np.random.default_rng(11 + n); meds = np.median(r.standard_normal((4000, n - 2)), 1)
        vals = A_e(phi, meds)
        row[f"bias_mc_n{n}"] = float(vals.mean() - A0); row[f"se_mc_n{n}"] = float(vals.std() / np.sqrt(len(vals)))
        row[f"bias_pred_n{n}"] = float(0.5 * A2 * meds.var()); row[f"var_median_n{n}"] = float(meds.var())
    T3[lab] = row
out["theorem3"] = T3
json.dump(out, open(os.path.join(D, "detectability_check2.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
