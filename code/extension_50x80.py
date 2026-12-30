# -*- coding: utf-8 -*-
"""
Extension to 50 industries and 80 economies (OECD IOTs 2025, TTL, 1995-2022):
  (1) four platform-intensive digital industries: platform features from Z (sales breadth, intermediate-sales share,
      growth), restricted to the 'High' digital-intensity sectors of Calvino et al. (2018, Table 3);
  (2) symmetric industries with ||Q_s.||_1 < 1, Q = X^-1/2 Z X^-1/2 (similar to A = Z X^-1), per economy;
  (3) five-sector digital matrix: the four platform-intensive digital industries and the rest of the economy;
      etalon = median of the 10 large economies with the highest platform-intensive digital output share;
  (4) regulation of K towards the etalon for Kazakhstan, Z' = S + mu K on the off-diagonal flows of the
      five-sector matrix (Proposition 7), with the price effect P' = v (I - A')^-1 at fixed v; the same rule on
      the whole 50-industry matrix is computed as a counterexample.
Writes data/ext_*.csv, data/ext_summary.json and figures/extension/Figure_ext_*.png.
Usage: python extension_50x80.py [project_root]
"""
import os, sys, io, json, zipfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import make_figures as mf                       # same typeface, sizes and number format as Figures 1-8
plt.rcParams.update(mf.STYLE)
W, DPI, num, letter, GREY = mf.W, mf.DPI, mf.num, mf.letter, mf.GREY
KAZC, REFC, DIGC = "#C0392B", "#0072B2", "#E69F00"

# ------------------------------------------------------------------ data
zf = zipfile.ZipFile(os.path.join(ROOT, "data", "ICIO2025", "IOTs_TTL.zip"))
names = sorted(n for n in zf.namelist() if n.endswith("ttl.csv"))
C = sorted({n[:3] for n in names}); Y = list(range(1995, 2023))
d0 = pd.read_csv(io.BytesIO(zf.read(names[0])), index_col=0); IND = list(d0.columns[:50]); RIX = ["TTL_" + s for s in IND]
nC, nY = len(C), len(Y)
Z = np.zeros((nC, nY, 50, 50)); X = np.zeros((nC, nY, 50))
for n in names:
    d = pd.read_csv(io.BytesIO(zf.read(n)), index_col=0); i, j = C.index(n[:3]), Y.index(int(n[3:7]))
    Z[i, j] = d.loc[RIX, IND].values; X[i, j] = d.loc["OUTPUT", IND].values
late = [Y.index(y) for y in (2020, 2021, 2022)]; early = [Y.index(y) for y in (1995, 1996, 1997)]; y22 = Y.index(2022)
kz = C.index("KAZ")

# ------------------------------------------------------------------ (1) platform-intensive digital sectors
def entropy_rows(M):
    M = M.copy(); np.fill_diagonal(M, 0); s = M.sum(1, keepdims=True)
    P = np.divide(M, s, out=np.zeros_like(M), where=s > 0)
    H = -np.sum(np.where(P > 0, P * np.log(np.where(P > 0, P, 1)), 0), 1)
    return H / np.log(M.shape[0] - 1)
F = {k: np.full((nC, 50), np.nan) for k in ("sell_breadth", "int_share", "growth")}
for c in range(nC):
    Zl = Z[c, late].mean(0); Xl = X[c, late].mean(0); Xe = X[c, early].mean(0); ok = Xl > 0
    F["sell_breadth"][c] = entropy_rows(Zl)
    F["int_share"][c] = np.divide(Zl.sum(1), Xl, out=np.full(50, np.nan), where=ok)
    sl, se = Xl / Xl.sum(), Xe / Xe.sum()
    okg = (sl > 0) & (se > 0); g = np.full(50, np.nan); g[okg] = np.log(sl[okg] / se[okg]); F["growth"][c] = g
    for k in F: F[k][c, ~ok] = np.nan
med = pd.DataFrame({k: np.nanmedian(v, 0) for k, v in F.items()}, index=IND).drop(index=["T"])
Xs = StandardScaler().fit_transform(med)
km = KMeans(5, n_init=50, random_state=42).fit(Xs); med["cluster"] = km.labels_
med["platform_score"] = Xs.sum(1)
HIGH = ["C29", "C301", "C302T309", "J61", "J62_63", "K", "M", "N", "S"]   # Calvino et al. (2018), Table 3, High (2013-15)
RANK = med.loc[HIGH, "platform_score"].sort_values(ascending=False)
D4 = RANK.index[:4].tolist()                     # four platform-intensive digital industries; the fifth sector is the rest
plat_cl = med.groupby("cluster")["platform_score"].mean().idxmax()
med["platform_cluster"] = med.cluster == plat_cl; med["digital_high"] = med.index.isin(HIGH)
med.to_csv(os.path.join(ROOT, "data", "ext_platform_features.csv"))

# ------------------------------------------------------------------ (2) symmetric industries with ||Q_s.||_1 < 1
SYM = np.full((nC, 50), np.nan); RN = np.full((nC, 50), np.nan); SHR = np.full((nC, 50), np.nan); RHO = np.zeros(nC)
for c in range(nC):
    Zl = Z[c, late].mean(0); Xl = X[c, late].mean(0); ok = Xl > 0
    Kc = (Zl - Zl.T) / 2; Sc = (Zl + Zl.T) / 2
    nk = np.sqrt((Kc ** 2).sum(1)); nz = np.sqrt((Sc ** 2).sum(1) + (Kc ** 2).sum(1))
    SYM[c] = np.divide(1 - np.sqrt(2) * nk / np.where(nz > 0, nz, 1), 1, out=np.full(50, np.nan), where=nz > 0)
    sq = np.sqrt(np.where(ok, Xl, np.nan)); B = Zl / np.outer(sq, sq)
    RN[c] = np.nansum(B, 1); RN[c, ~ok] = np.nan; SHR[c] = Xl / Xl.sum()
    A = Zl[np.ix_(ok, ok)] / Xl[ok]; RHO[c] = np.max(np.abs(np.linalg.eigvals(A)))
elig = (RN < 1) & (SHR >= 0.005)
TOP = {}
for c in range(nC):
    v = np.where(elig[c], SYM[c], -np.inf); TOP[C[c]] = [IND[i] for i in np.argsort(-v)[:5]]
freq = pd.Series([s for t in TOP.values() for s in t]).value_counts()
pd.DataFrame(TOP, index=[f"rank{i}" for i in range(1, 6)]).T.to_csv(os.path.join(ROOT, "data", "ext_symmetric_sectors_by_country.csv"))
smap = pd.DataFrame({"symmetry_median": np.nanmedian(SYM, 0), "Brow_norm_median": np.nanmedian(RN, 0),
                     "share_lt1": np.nanmean(RN < 1, 0), "top5_count": [int(freq.get(s, 0)) for s in IND]}, index=IND)
smap.to_csv(os.path.join(ROOT, "data", "ext_sector_symmetry_norm.csv"))

# ------------------------------------------------------------------ (3) five-sector digital matrix and etalon
di = [IND.index(s) for s in D4]; ri = [i for i in range(50) if i not in di]
SEC = D4 + ["REST"]; nS = 5
Pm = np.zeros((nS, 50)); Pm[range(4), di] = 1; Pm[4, ri] = 1
def agg(M): return Pm @ M @ Pm.T
OFF = ~np.eye(nS, dtype=bool)
def eta(M):                                        # asymmetry of the off-diagonal flows (Section 2.2)
    o = ~np.eye(M.shape[0], dtype=bool); return np.linalg.norm(((M - M.T) / 2)[o]) / np.linalg.norm(M[o])
Z5 = np.einsum("ab,ctbd,ed->ctae", Pm, Z, Pm); X5 = np.einsum("ab,ctb->cta", Pm, X)
dshare = X5[:, y22, :4].sum(1) / X5[:, y22].sum(1)
tot = X[:, y22].sum(1); big = tot >= np.median(tot)
ref_idx = [i for i in np.argsort(-dshare) if big[i]][:10]; REFL = [C[i] for i in ref_idx]
ETA5 = np.array([eta(Z5[c, y22]) for c in range(nC)]); ETA50 = np.array([eta(Z[c, y22]) for c in range(nC)])
eta_s, eta50_s = float(np.median(ETA5[ref_idx])), float(np.median(ETA50[ref_idx]))
pd.DataFrame({"country": C, "eta5_2022": ETA5, "eta50_2022": ETA50, "digital_share_2022": dshare,
              "large": big, "etalon": [c in REFL for c in C], "rho_A": RHO}).to_csv(os.path.join(ROOT, "data", "ext_countries_2022.csv"), index=False)

# ------------------------------------------------------------------ (4) regulation for Kazakhstan, 2022
def scale(M, target):
    S_, K_ = (M + M.T) / 2, (M - M.T) / 2; o = ~np.eye(M.shape[0], dtype=bool)
    return target * np.linalg.norm(S_[o]) / (np.linalg.norm(K_[o]) * np.sqrt(1 - target ** 2)), S_, K_
def regulate(M, m):
    S_, K_ = (M + M.T) / 2, (M - M.T) / 2; return S_ + m * K_          # diagonal of K is zero: diagonal unchanged
def prices(M, M0, x):
    v = 1 - (M0 / x).sum(0); return v @ np.linalg.inv(np.eye(len(x)) - M / x)
def colmax(M, x): return float((M / x).sum(0).max())
ZK, XK = Z5[kz, y22], X5[kz, y22]
mu, S5, K5 = scale(ZK, eta_s); Zr = regulate(ZK, mu)
Pr = (prices(Zr, ZK, XK) - 1) * 100
dZ = Zr - ZK
pairs = sorted([(SEC[i], SEC[j], dZ[i, j]) for i in range(nS) for j in range(nS) if i != j], key=lambda t: -t[2])
Z50, X50 = Z[kz, y22], X[kz, y22]
lam50, _, _ = scale(Z50, eta50_s); Zg = regulate(Z50, lam50); cs50 = (Zg / X50).sum(0)
pd.DataFrame({"sector": SEC, "price_change_pct": Pr, "colsum_A_before": (ZK / XK).sum(0), "colsum_A_after": (Zr / XK).sum(0),
              "output_usd_mn": XK}).to_csv(os.path.join(ROOT, "data", "ext_kaz_regulation_prices.csv"), index=False)
pd.DataFrame(pairs, columns=["seller", "buyer", "change_usd_mn"]).to_csv(os.path.join(ROOT, "data", "ext_kaz_regulation_flows.csv"), index=False)
pd.DataFrame(ZK, index=SEC, columns=SEC).to_csv(os.path.join(ROOT, "data", "ext_kaz_Z5_2022.csv"))
pd.DataFrame(Zr, index=SEC, columns=SEC).to_csv(os.path.join(ROOT, "data", "ext_kaz_Z5_2022_regulated.csv"))
SUM = {"n_countries": nC, "years": [Y[0], Y[-1]], "digital_platform_sectors": D4, "platform_rank_high": RANK.round(3).to_dict(),
       "platform_cluster": med.index[med.platform_cluster].tolist(),
       "symmetric_top_frequency": freq.head(10).to_dict(), "kaz_symmetric_top5": TOP["KAZ"], "rho_A_range": [float(RHO.min()), float(RHO.max())],
       "share_cells_Qrow_lt1": float(np.nanmean(RN < 1)), "etalon": REFL, "eta_star": eta_s, "eta50_star": eta50_s,
       "kaz_eta": float(ETA5[kz]), "kaz_eta50": float(ETA50[kz]), "kaz_eta_rank": int((ETA5 > ETA5[kz]).sum()) + 1,
       "kaz_eta50_rank": int((ETA50 > ETA50[kz]).sum()) + 1, "mu": float(mu), "lambda50": float(lam50),
       "moved": float(np.abs(dZ).sum() / 2), "intermediate_total": float(ZK.sum()), "offdiag_total": float(ZK[OFF].sum()),
       "colsum_max": {"base": colmax(ZK, XK), "regulated": colmax(Zr, XK), "whole50": float(cs50.max())},
       "whole50_worst": IND[int(np.argmax(cs50))], "price_change": dict(zip(SEC, map(float, Pr))),
       "kaz_Z5_2022": ZK.round(1).tolist(), "kaz_X5_2022": XK.round(1).tolist()}
Fz = {k: (F[k] - np.nanmean(F[k], 1, keepdims=True)) / np.nanstd(F[k], 1, keepdims=True) for k in F}
pc = pd.DataFrame(Fz["sell_breadth"] + Fz["int_share"] + Fz["growth"], columns=IND, index=C)[HIGH]
SUM["digital_country_frequency"] = pd.Series([x for r in pc.apply(lambda r: r.nlargest(4).index.tolist(), axis=1) for x in r]).value_counts().to_dict()
SUM["digital_symmetry_kaz"] = {s: float(SYM[kz, IND.index(s)]) for s in D4}
SUM["digital_symmetry_etalon"] = {s: float(np.median(SYM[ref_idx, IND.index(s)])) for s in D4}
SUM["digital_symmetry_all_median"] = {s: float(np.nanmedian(SYM[:, IND.index(s)])) for s in D4}
SUM["n_countries_some_row_gt1"] = int(np.sum(np.nanmax(RN, 1) > 1))
SUM["kaz_digital_share"] = float(dshare[kz]); SUM["etalon_digital_share_range"] = [float(dshare[ref_idx].min()), float(dshare[ref_idx].max())]
SUM["platform_kmeans_k"] = 5
SUM["top_flow_pairs"] = [[p[0], p[1], float(p[2])] for p in pairs[:6]]

# ------------------------------------------------------------------ robustness: platform-score weights and etalon definition
rng = np.random.default_rng(42); hi = [list(med.index).index(h) for h in HIGH]
W_ = rng.dirichlet(np.ones(3), 2000) * 3
same = [set(np.array(HIGH)[np.argsort(-(Xs[hi] @ w))[:4]]) == set(D4) for w in W_]
drop = {}
for j, nm in enumerate(["sell_breadth", "int_share", "growth"]):
    w = np.ones(3); w[j] = 0
    drop[nm] = np.array(HIGH)[np.argsort(-(Xs[hi] @ w))[:4]].tolist()
dabs = X5[:, y22, :4].sum(1)
def etalon_case(idx):
    tgt = float(np.median(ETA5[idx])); m_, _, _ = scale(ZK, tgt)
    return {"members": [C[i] for i in idx], "eta_star": tgt, "mu": float(m_), "colsum_max": colmax(regulate(ZK, m_), XK)}
order_big = [i for i in np.argsort(-dshare) if big[i]]
cases = {f"top{n}_share": etalon_case(order_big[:n]) for n in (5, 10, 15, 20)}
cases["top10_absolute"] = etalon_case(list(np.argsort(-dabs)[:10]))
cases["top10_share_plus_CHN"] = etalon_case(order_big[:10] + [C.index("CHN")])
SUM["robust"] = {"weights_draws": len(W_), "weights_same_share": float(np.mean(same)), "drop_one_feature": drop, "etalon": cases}
pd.DataFrame([{"case": k, "n": len(v["members"]), "members": " ".join(v["members"]), "eta_star": v["eta_star"], "mu": v["mu"],
               "colsum_max": v["colsum_max"]} for k, v in cases.items()]).to_csv(os.path.join(ROOT, "data", "ext_robustness_etalon.csv"), index=False)

# ------------------------------------------------------------------ dynamics 1995-2022
ETA5t = np.array([[eta(Z5[c, t]) for t in range(nY)] for c in range(nC)])
MU = np.zeros(nY); MOV = np.zeros(nY); CS = np.zeros(nY)
for t in range(nY):
    Zt, Xt = Z5[kz, t], X5[kz, t]; tgt = np.median(ETA5t[ref_idx, t])
    MU[t], _, Kt = scale(Zt, tgt); MOV[t] = abs(MU[t] - 1) * np.abs(Kt).sum() / 2 / Zt.sum() * 100
    CS[t] = colmax(regulate(Zt, MU[t]), Xt)
dyn = pd.DataFrame({"year": Y, "kaz_eta5": ETA5t[kz], "etalon_eta5_median": np.median(ETA5t[ref_idx], 0),
                    "etalon_eta5_q25": np.percentile(ETA5t[ref_idx], 25, 0), "etalon_eta5_q75": np.percentile(ETA5t[ref_idx], 75, 0),
                    "mu": MU, "moved_pct_of_intermediate": MOV, "colsum_max_regulated": CS})
dyn.to_csv(os.path.join(ROOT, "data", "ext_kaz_dynamics.csv"), index=False)
SUM["dynamics"] = {"mu_1995": float(MU[0]), "mu_2022": float(MU[-1]), "mu_min": [Y[int(np.argmin(MU))], float(MU.min())],
                   "mu_max": [Y[int(np.argmax(MU))], float(MU.max())], "years_mu_gt1": [Y[i] for i in range(nY) if MU[i] > 1],
                   "kaz_eta5_1995": float(ETA5t[kz, 0]), "kaz_eta5_2022": float(ETA5t[kz, -1]),
                   "kaz_eta5_max": [Y[int(np.argmax(ETA5t[kz]))], float(ETA5t[kz].max())],
                   "etalon_eta5_1995": float(np.median(ETA5t[ref_idx, 0])), "etalon_eta5_2022": float(np.median(ETA5t[ref_idx, -1])),
                   "colsum_max_all_years": float(CS.max())}
json.dump(SUM, open(os.path.join(ROOT, "data", "ext_summary.json"), "w"), indent=2)

# ------------------------------------------------------------------ figures
OUT = os.path.join(ROOT, "figures", "extension"); os.makedirs(OUT, exist_ok=True)
def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# Figure 9: eta of the five-sector digital matrix vs platform-intensive digital share, 80 economies
fig, ax = plt.subplots(figsize=(W, 3.0))
ax.scatter(dshare * 100, ETA5, s=14, color="0.65", lw=0, label="80 economies")
ax.scatter(dshare[ref_idx] * 100, ETA5[ref_idx], s=22, color=REFC, marker="s", lw=0, label="Etalon group")
ax.scatter([dshare[kz] * 100], [ETA5[kz]], s=40, color=KAZC, marker="D", lw=0, label="Kazakhstan", zorder=3)
ax.axhline(eta_s, color=REFC, ls="--", lw=0.9); ax.text(0.99, eta_s + 0.008, f"η* = {num(eta_s)}", color=REFC, fontsize=8, ha="right", transform=ax.get_yaxis_transform())
ax.annotate("KAZ", (dshare[kz] * 100, ETA5[kz]), xytext=(5, 3), textcoords="offset points", fontsize=8, color=KAZC)
ax.set_xlabel("Output share of the four platform-intensive digital industries, 2022 (%)"); ax.set_ylabel("Asymmetry η, five-sector matrix, 2022")
XMAX = 35
for i in np.where(dshare * 100 > XMAX)[0]:                 # outliers drawn at the edge with their value
    ax.scatter([XMAX], [ETA5[i]], s=14, color="0.65", marker=">", lw=0)
    ax.annotate(f"{C[i]}, {num(dshare[i] * 100, 0)}%", (XMAX, ETA5[i]), xytext=(-6, -3), textcoords="offset points", fontsize=8, ha="right", va="top")
ax.set_xlim(0, XMAX + 0.8)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, handletextpad=0.3); ax.margins(y=0.04)
save(fig, "Figure_ext_eta_80.png")

# Figure 10: industry map (symmetry vs ||Q_s.||_1) and top-5 frequency
fig, axs = plt.subplots(1, 2, figsize=(W, 3.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
a = axs[0]; sm = smap.drop(index=["T"])
col = [DIGC if s in D4 else "0.55" for s in sm.index]
a.scatter(sm.symmetry_median, sm.Brow_norm_median, s=16, c=col, lw=0)
a.axhline(1, color="black", lw=0.8, ls=":")
for s in D4:                                      # panel (b) names the most symmetric industries
    off, ha = ((-5, -11), "right") if s == "J62_63" else ((3, 2), "left")
    a.annotate(s, (sm.symmetry_median[s], sm.Brow_norm_median[s]), xytext=off, textcoords="offset points", fontsize=8, color=DIGC, ha=ha)
a.set_xlabel(r"Symmetry $\psi_s$, median of 80"); a.set_ylabel(r"$\|q_{s\cdot}\|_1$, median of 80")
a.legend(handles=[Line2D([], [], marker="o", ls="", color=DIGC, label="Platform-intensive digital"), Line2D([], [], marker="o", ls="", color="0.55", label="Other")],
         loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8, handletextpad=0.2, columnspacing=1.0); letter(a, "a", dx=-0.2)
b = axs[1]; fr = freq.head(10)[::-1]
b.barh(range(len(fr)), fr.values, color=[DIGC if s in D4 else "0.55" for s in fr.index], height=0.7)
b.set_yticks(range(len(fr))); b.set_yticklabels(fr.index); b.set_xlabel("Economies, top-5 count")
letter(b, "b", dx=-0.3)
fig.subplots_adjust(wspace=0.45); save(fig, "Figure_ext_symmetric_sectors.png")

# Figure 11: symmetry of the platform-intensive digital industries across 80 economies
fig, ax = plt.subplots(figsize=(W, 2.8))
data = [SYM[:, IND.index(s)][np.isfinite(SYM[:, IND.index(s)])] for s in D4]
bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops=dict(color="black", lw=1), flierprops=dict(markersize=2, markerfacecolor="0.6", markeredgecolor="0.6"))
for p in bp["boxes"]: p.set_facecolor("#F3DDB1"); p.set_edgecolor("0.3"); p.set_linewidth(0.7)
xs = np.arange(1, 5)
ax.scatter(xs, [SYM[kz, IND.index(s)] for s in D4], color=KAZC, marker="D", s=30, zorder=3, label="Kazakhstan")
ax.scatter(xs, [np.median(SYM[ref_idx, IND.index(s)]) for s in D4], color=REFC, marker="s", s=26, zorder=3, label="Etalon median")
ax.set_xticks(xs); ax.set_xticklabels(D4); ax.set_ylabel(r"Symmetry $\psi_s$, 2020–2022")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=2, handletextpad=0.2); ax.margins(y=0.05)
save(fig, "Figure_ext_digital_symmetry.png")

# Figure 12: regulation for Kazakhstan, 2022
fig, axs = plt.subplots(1, 3, figsize=(W, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15, 1.0]))
a = axs[0]; t = np.linspace(0, 1, 101); nS_, nK_ = np.linalg.norm(S5[OFF]), np.linalg.norm(K5[OFF])
a.plot(t, t * nK_ / np.sqrt(nS_ ** 2 + t ** 2 * nK_ ** 2), color="black", lw=1.1); a.axhline(eta_s, color=REFC, ls="--", lw=0.9)
a.plot([1], [ETA5[kz]], marker="D", color=KAZC, ms=5); a.plot([mu], [eta_s], marker="o", color=REFC, ms=5)
a.annotate(f"μ = {num(mu)}", (mu, eta_s), xytext=(-34, 8), textcoords="offset points", fontsize=8, color=REFC)
a.set_xlabel("Scale of K, μ"); a.set_ylabel("Asymmetry η, five-sector matrix"); letter(a, "a", dx=-0.32)
b = axs[1]; tp = [p for p in pairs if p[2] > 0][:8][::-1]
b.barh(range(len(tp)), [p[2] for p in tp], color=DIGC, height=0.7)
b.set_yticks(range(len(tp))); b.set_yticklabels([f"{p[0]}→{p[1]}" for p in tp]); b.set_xlabel("Flow increase, USD mn")
letter(b, "b", dx=-0.55)
c_ = axs[2]; ps = pd.Series(Pr, index=SEC)
c_.barh(range(nS), ps.values[::-1], color=[DIGC if s in D4 else "0.55" for s in SEC[::-1]], height=0.7)
c_.set_yticks(range(nS)); c_.set_yticklabels(SEC[::-1]); c_.axvline(0, color="black", lw=0.6); c_.set_xlabel("Price change, %")
letter(c_, "c", dx=-0.45)
fig.subplots_adjust(wspace=0.75); save(fig, "Figure_ext_regulation_KAZ.png")

# Figure 13: Kazakhstan 1995-2022 against the etalon group
fig, axs = plt.subplots(1, 2, figsize=(W, 2.7))
a = axs[0]
a.fill_between(Y, dyn.etalon_eta5_q25, dyn.etalon_eta5_q75, color=REFC, alpha=0.18, lw=0, label="Etalon, interquartile range")
a.plot(Y, dyn.etalon_eta5_median, color=REFC, lw=1.2, label="Etalon, median")
a.plot(Y, dyn.kaz_eta5, color=KAZC, lw=1.4, marker="o", ms=2.5, label="Kazakhstan")
a.set_ylabel("Asymmetry η, five-sector matrix"); a.set_xticks([1995, 2005, 2015, 2022])
a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=1, handlelength=1.5); letter(a, "a", dx=-0.25)
b = axs[1]
b.plot(Y, MU, color="black", lw=1.2, marker="o", ms=2.5); b.axhline(1, color=GREY, ls=":", lw=0.8)
b.set_ylabel("Required scale of K, μ"); b.set_xticks([1995, 2005, 2015, 2022]); letter(b, "b", dx=-0.25)
fig.subplots_adjust(wspace=0.45); save(fig, "Figure_ext_KAZ_dynamics.png")
print(json.dumps({k: v for k, v in SUM.items() if k not in ("kaz_Z5_2022",)}, indent=1))
