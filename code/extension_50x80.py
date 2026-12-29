# -*- coding: utf-8 -*-
"""
Extension to 50 industries and 80 economies (OECD IOTs 2025, TTL, 1995-2022):
  (1) digital-platform sectors: platform features from Z (sales breadth, intermediate-sales share, growth),
      restricted to the 'High' digital-intensity sectors of Calvino et al. (2018, Table 3);
  (2) symmetric sectors with ||B_s.||_1 < 1, B = X^-1/2 Z X^-1/2 (similar to A = Z X^-1), per economy;
  (3) etalon = median of the 10 large economies with the highest digital-platform output share;
  (4) regulation of K towards the etalon for Kazakhstan, Z' = S + lambda K (whole matrix) and on the
      rows/columns of the digital sectors only, with the price effect P' = v (E - A')^-1 at fixed v.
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

# ------------------------------------------------------------------ (1) digital-platform sectors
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
D5 = med.loc[HIGH, "platform_score"].nlargest(5).index.tolist()
plat_cl = med.groupby("cluster")["platform_score"].mean().idxmax()
med["platform_cluster"] = med.cluster == plat_cl; med["digital_high"] = med.index.isin(HIGH)
med.to_csv(os.path.join(ROOT, "data", "ext_platform_features.csv"))

# ------------------------------------------------------------------ (2) symmetric sectors with ||B_s.||_1 < 1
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

# ------------------------------------------------------------------ (3) etalon
di = [IND.index(s) for s in D5]
Em = np.zeros((50, 50), bool); Em[di, :] = True; Em[:, di] = True; np.fill_diagonal(Em, False)
def eta(M): return np.linalg.norm((M - M.T) / 2) / np.linalg.norm(M)
def eta_E(M): return np.linalg.norm(((M - M.T) / 2)[Em]) / np.linalg.norm(M[Em])
dshare = np.array([X[c, y22, di].sum() / X[c, y22].sum() for c in range(nC)])
tot = X[:, y22].sum(1); big = tot >= np.median(tot)
ref_idx = [i for i in np.argsort(-dshare) if big[i]][:10]; REFL = [C[i] for i in ref_idx]
ETA = np.array([eta(Z[c, y22]) for c in range(nC)]); ETAD = np.array([eta_E(Z[c, y22]) for c in range(nC)])
eta_s, etaD_s = float(np.median(ETA[ref_idx])), float(np.median(ETAD[ref_idx]))
pd.DataFrame({"country": C, "eta_2022": ETA, "eta_digital_2022": ETAD, "digital_share_2022": dshare,
              "large": big, "etalon": [c in REFL for c in C], "rho_A": RHO}).to_csv(os.path.join(ROOT, "data", "ext_countries_2022.csv"), index=False)

# ------------------------------------------------------------------ (4) regulation for Kazakhstan, 2022
ZK, XK = Z[kz, y22], X[kz, y22]; S_, K_ = (ZK + ZK.T) / 2, (ZK - ZK.T) / 2
lam = eta_s * np.linalg.norm(S_) / (np.linalg.norm(K_) * np.sqrt(1 - eta_s ** 2))
mu = etaD_s * np.linalg.norm(S_[Em]) / (np.linalg.norm(K_[Em]) * np.sqrt(1 - etaD_s ** 2))
Zg = S_ + lam * K_; Zd = ZK.copy(); Zd[Em] = S_[Em] + mu * K_[Em]
v = 1 - (ZK / XK).sum(0)
def prices(M): return v @ np.linalg.inv(np.eye(50) - M / XK)
def colmax(M): return float((M / XK).sum(0).max())
Pg, Pd = (prices(Zg) - 1) * 100, (prices(Zd) - 1) * 100
dZ = Zd - ZK
pairs = sorted([(IND[i], IND[j], dZ[i, j]) for i in range(50) for j in range(50) if dZ[i, j] > 0], key=lambda t: -t[2])
pd.DataFrame({"sector": IND, "price_change_whole_pct": Pg, "price_change_digital_pct": Pd}).to_csv(
    os.path.join(ROOT, "data", "ext_kaz_regulation_prices.csv"), index=False)
pd.DataFrame(pairs, columns=["seller", "buyer", "increase_usd_mn"]).to_csv(os.path.join(ROOT, "data", "ext_kaz_regulation_flows.csv"), index=False)
SUM = {"n_countries": nC, "years": [Y[0], Y[-1]], "digital_platform_sectors": D5, "platform_cluster": med.index[med.platform_cluster].tolist(),
       "symmetric_top_frequency": freq.head(10).to_dict(), "kaz_symmetric_top5": TOP["KAZ"], "rho_A_range": [float(RHO.min()), float(RHO.max())],
       "share_cells_Brow_lt1": float(np.nanmean(RN < 1)), "etalon": REFL, "eta_star": eta_s, "etaD_star": etaD_s,
       "kaz_eta": float(ETA[kz]), "kaz_etaD": float(ETAD[kz]), "kaz_eta_rank": int((ETA > ETA[kz]).sum()) + 1,
       "lambda_whole": float(lam), "mu_digital": float(mu),
       "moved_whole": float(np.abs(Zg - ZK).sum() / 2), "moved_digital": float(np.abs(dZ).sum() / 2), "intermediate_total": float(ZK.sum()),
       "colsum_max": {"base": colmax(ZK), "whole": colmax(Zg), "digital": colmax(Zd)},
       "price_whole_max": [IND[int(np.argmax(Pg))], float(Pg.max())], "price_digital_range": [float(Pd.min()), float(Pd.max())]}
Fz = {k: (F[k] - np.nanmean(F[k], 1, keepdims=True)) / np.nanstd(F[k], 1, keepdims=True) for k in F}
pc = pd.DataFrame(Fz["sell_breadth"] + Fz["int_share"] + Fz["growth"], columns=IND, index=C)[HIGH]
SUM["digital_country_frequency"] = pd.Series([x for r in pc.apply(lambda r: r.nlargest(5).index.tolist(), axis=1) for x in r]).value_counts().to_dict()
SUM["digital_symmetry_kaz"] = {s: float(SYM[kz, IND.index(s)]) for s in D5}
SUM["digital_symmetry_etalon"] = {s: float(np.median(SYM[ref_idx, IND.index(s)])) for s in D5}
SUM["digital_symmetry_all_median"] = {s: float(np.nanmedian(SYM[:, IND.index(s)])) for s in D5}
SUM["n_countries_some_row_gt1"] = int(np.sum(np.nanmax(RN, 1) > 1))
SUM["kaz_digital_share"] = float(dshare[kz]); SUM["etalon_digital_share_range"] = [float(dshare[ref_idx].min()), float(dshare[ref_idx].max())]
SUM["platform_kmeans_k"] = 5
SUM["top_flow_pairs"] = [[p[0], p[1], float(p[2])] for p in pairs[:6]]
json.dump(SUM, open(os.path.join(ROOT, "data", "ext_summary.json"), "w"), indent=2)

# ------------------------------------------------------------------ figures
OUT = os.path.join(ROOT, "figures", "extension"); os.makedirs(OUT, exist_ok=True)
def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# A: eta vs digital-platform share, 80 economies
fig, ax = plt.subplots(figsize=(W, 3.0))
ax.scatter(dshare * 100, ETA, s=14, color="0.65", lw=0, label="80 economies")
ax.scatter(dshare[ref_idx] * 100, ETA[ref_idx], s=22, color=REFC, marker="s", lw=0, label="Etalon group")
ax.scatter([dshare[kz] * 100], [ETA[kz]], s=40, color=KAZC, marker="D", lw=0, label="Kazakhstan", zorder=3)
ax.axhline(eta_s, color=REFC, ls="--", lw=0.9); ax.text(0.99, eta_s + 0.008, f"η* = {num(eta_s)}", color=REFC, fontsize=8, ha="right", transform=ax.get_yaxis_transform())
ax.annotate("KAZ", (dshare[kz] * 100, ETA[kz]), xytext=(5, 3), textcoords="offset points", fontsize=8, color=KAZC)
ax.set_xlabel("Output share of the five digital-platform sectors, 2022 (%)"); ax.set_ylabel("Asymmetry η, 2022")
ax.legend(loc="upper right", fontsize=8, handletextpad=0.3); ax.margins(0.04)
save(fig, "Figure_ext_eta_80.png")

# B: sector map (symmetry vs ||B_s.||_1) and top-5 frequency
fig, axs = plt.subplots(1, 2, figsize=(W, 3.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
a = axs[0]; sm = smap.drop(index=["T"])
col = [DIGC if s in D5 else "0.55" for s in sm.index]
a.scatter(sm.symmetry_median, sm.Brow_norm_median, s=16, c=col, lw=0)
a.axhline(1, color="black", lw=0.8, ls=":")
OFF = {"J61": (-16, -12), "C13T15": (4, 5), "C17_18": (4, 4)}
for s in list(D5) + ["C13T15", "C17_18"]:
    a.annotate(s, (sm.symmetry_median[s], sm.Brow_norm_median[s]), xytext=OFF.get(s, (3, 2)), textcoords="offset points", fontsize=8,
               color=DIGC if s in D5 else "black")
a.set_xlabel("Sector symmetry, median of 80"); a.set_ylabel(r"$\|B_{s\cdot}\|_1$, median of 80")
a.legend(handles=[Line2D([], [], marker="o", ls="", color=DIGC, label="Digital-platform"), Line2D([], [], marker="o", ls="", color="0.55", label="Other")],
         loc="lower right", fontsize=8, handletextpad=0.2); letter(a, "a", dx=-0.2)
b = axs[1]; fr = freq.head(10)[::-1]
b.barh(range(len(fr)), fr.values, color=[DIGC if s in D5 else "0.55" for s in fr.index], height=0.7)
b.set_yticks(range(len(fr))); b.set_yticklabels(fr.index); b.set_xlabel("Economies, top-5 count")
letter(b, "b", dx=-0.3)
fig.subplots_adjust(wspace=0.45); save(fig, "Figure_ext_symmetric_sectors.png")

# C: symmetry of the digital-platform sectors across 80 economies
fig, ax = plt.subplots(figsize=(W, 2.8))
data = [SYM[:, IND.index(s)][np.isfinite(SYM[:, IND.index(s)])] for s in D5]
bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops=dict(color="black", lw=1), flierprops=dict(markersize=2, markerfacecolor="0.6", markeredgecolor="0.6"))
for p in bp["boxes"]: p.set_facecolor("#F3DDB1"); p.set_edgecolor("0.3"); p.set_linewidth(0.7)
xs = np.arange(1, 6)
ax.scatter(xs + 0.0, [SYM[kz, IND.index(s)] for s in D5], color=KAZC, marker="D", s=30, zorder=3, label="Kazakhstan")
ax.scatter(xs + 0.0, [np.median(SYM[ref_idx, IND.index(s)]) for s in D5], color=REFC, marker="s", s=26, zorder=3, label="Etalon median")
ax.set_xticks(xs); ax.set_xticklabels(D5); ax.set_ylabel("Sector symmetry, 2020–2022")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=2, handletextpad=0.2); ax.margins(y=0.05)
save(fig, "Figure_ext_digital_symmetry.png")

# D: regulation for Kazakhstan
fig, axs = plt.subplots(1, 3, figsize=(W, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
a = axs[0]; t = np.linspace(0, 1, 101)
etap = t * np.linalg.norm(K_[Em]) / np.sqrt(np.linalg.norm(S_[Em]) ** 2 + t ** 2 * np.linalg.norm(K_[Em]) ** 2)
a.plot(t, etap, color="black", lw=1.1); a.axhline(etaD_s, color=REFC, ls="--", lw=0.9)
a.plot([1], [ETAD[kz]], marker="D", color=KAZC, ms=5); a.plot([mu], [etaD_s], marker="o", color=REFC, ms=5)
a.annotate(f"μ = {num(mu)}", (mu, etaD_s), xytext=(-34, 8), textcoords="offset points", fontsize=8, color=REFC)
a.set_xlabel("Scale of K, μ"); a.set_ylabel(r"$\eta_D$ (digital rows, columns)"); letter(a, "a", dx=-0.32)
b = axs[1]; tp = pairs[:8][::-1]
b.barh(range(len(tp)), [p[2] for p in tp], color=DIGC, height=0.7)
b.set_yticks(range(len(tp))); b.set_yticklabels([f"{p[0]}→{p[1]}" for p in tp]); b.set_xlabel("Flow increase, USD mn")
letter(b, "b", dx=-0.55)
c_ = axs[2]; ps = pd.Series(Pd, index=IND).sort_values(); sel = pd.concat([ps.head(3), ps.tail(5)])
c_.barh(range(len(sel)), sel.values, color=[DIGC if s in D5 else "0.55" for s in sel.index], height=0.7)
c_.set_yticks(range(len(sel))); c_.set_yticklabels(sel.index); c_.axvline(0, color="black", lw=0.6); c_.set_xlabel("Price change, %")
letter(c_, "c", dx=-0.4)
fig.subplots_adjust(wspace=0.75); save(fig, "Figure_ext_regulation_KAZ.png")
# E: Kazakhstan 1995-2022 against the etalon group
ETAt = np.array([[eta(Z[c, t]) for t in range(nY)] for c in range(nC)])
ETADt = np.array([[eta_E(Z[c, t]) for t in range(nY)] for c in range(nC)])
MU = np.zeros(nY); MOV = np.zeros(nY)
for t in range(nY):
    Zt = Z[kz, t]; St, Kt = (Zt + Zt.T) / 2, (Zt - Zt.T) / 2; tgt = np.median(ETADt[ref_idx, t])
    MU[t] = tgt * np.linalg.norm(St[Em]) / (np.linalg.norm(Kt[Em]) * np.sqrt(1 - tgt ** 2))
    MOV[t] = abs(MU[t] - 1) * np.abs(Kt[Em]).sum() / 2 / Zt.sum() * 100
dyn = pd.DataFrame({"year": Y, "kaz_eta": ETAt[kz], "kaz_etaD": ETADt[kz], "etalon_eta_median": np.median(ETAt[ref_idx], 0),
                    "etalon_etaD_median": np.median(ETADt[ref_idx], 0), "etalon_etaD_q25": np.percentile(ETADt[ref_idx], 25, 0),
                    "etalon_etaD_q75": np.percentile(ETADt[ref_idx], 75, 0), "mu": MU, "moved_pct_of_intermediate": MOV})
dyn.to_csv(os.path.join(ROOT, "data", "ext_kaz_dynamics.csv"), index=False)
SUM["dynamics"] = {"mu_1995": float(MU[0]), "mu_2022": float(MU[-1]), "mu_min": [Y[int(np.argmin(MU))], float(MU.min())],
                   "mu_max": [Y[int(np.argmax(MU))], float(MU.max())], "years_mu_gt1": [Y[i] for i in range(nY) if MU[i] > 1],
                   "kaz_etaD_1995": float(ETADt[kz, 0]), "kaz_etaD_2022": float(ETADt[kz, -1]),
                   "etalon_etaD_1995": float(np.median(ETADt[ref_idx, 0])), "etalon_etaD_2022": float(np.median(ETADt[ref_idx, -1]))}
json.dump(SUM, open(os.path.join(ROOT, "data", "ext_summary.json"), "w"), indent=2)
fig, axs = plt.subplots(1, 2, figsize=(W, 2.7))
a = axs[0]
a.fill_between(Y, dyn.etalon_etaD_q25, dyn.etalon_etaD_q75, color=REFC, alpha=0.18, lw=0, label="Etalon, interquartile range")
a.plot(Y, dyn.etalon_etaD_median, color=REFC, lw=1.2, label="Etalon, median")
a.plot(Y, dyn.kaz_etaD, color=KAZC, lw=1.4, marker="o", ms=2.5, label="Kazakhstan")
a.set_ylabel(r"$\eta_D$ (digital rows, columns)"); a.set_xticks([1995, 2005, 2015, 2022])
a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=1, handlelength=1.5); letter(a, "a", dx=-0.25)
b = axs[1]
b.plot(Y, MU, color="black", lw=1.2, marker="o", ms=2.5); b.axhline(1, color=GREY, ls=":", lw=0.8)
b.set_ylabel("Required scale of K, μ"); b.set_xticks([1995, 2005, 2015, 2022]); letter(b, "b", dx=-0.25)
fig.subplots_adjust(wspace=0.45); save(fig, "Figure_ext_KAZ_dynamics.png")
print(json.dumps(SUM, indent=1))
