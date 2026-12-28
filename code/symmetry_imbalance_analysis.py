# -*- coding: utf-8 -*-
# cspell:words MDPI NIND MINSEG linalg allclose Leontief Ghosh binseg kendalltau kruskal Iglewicz Hoaglin
# cspell:words madz anom figsize zorder facecolors edgecolors xlabel ylabel ncol fontsize frameon imshow cmap
# cspell:words vmin vmax yticks yticklabels xticks xticklabels colorbar KMAX summ pvalue ttl mannwhitneyu
"""
Detection of Inter-Industry Imbalances and Anomalies

Symmetric–antisymmetric decomposition of inter-industry flow matrices and
machine-learning detection of anomalous asymmetry years, with a robustness module
(synthetic anomaly injection, parameter stability, feature attribution,
pre-specified disruption periods). The detector benchmark with injected
perturbations is in symmetry_ml_benchmark.py.

Data: OECD national Input–Output Tables, 2025 edition (ICIO 2025 release),
      total (TTL = domestic + imported) intermediate flows, 50 industries,
      1995–2022, current prices, USD million.
      Focus: KAZ. Reference group: DEU, FRA, ITA, KOR, NLD, USA.
      Resource-based group: RUS, NOR, CAN, AUS, CHL.

Usage:
    python symmetry_imbalance_analysis.py [IOTs_TTL.zip] [output_dir]
"""
import sys, os, io, json, hashlib, platform, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy
from scipy import stats
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler

SEED = 42
YEARS = list(range(1995, 2023))
FOCUS = ["KAZ"]
REFERENCE = ["DEU", "FRA", "ITA", "KOR", "NLD", "USA"]
RESOURCE = ["RUS", "NOR", "CAN", "AUS", "CHL"]
COUNTRIES = FOCUS + REFERENCE + RESOURCE
GROUP = {**{c: "Focus" for c in FOCUS}, **{c: "Reference" for c in REFERENCE},
         **{c: "Resource" for c in RESOURCE}}
SECTOR_ORDER = ["AGR", "MNG", "MNF", "SRV", "CST", "TRD", "TRN"]
SECTOR_NAME = {"AGR": "Agriculture", "MNG": "Mining", "MNF": "Manufacturing", "SRV": "Services",
               "CST": "Construction", "TRD": "Trade", "TRN": "Transportation"}

# 50 industries of the OECD IOTs 2025 (ISIC Rev.4) -> 7 aggregated sectors
IND50 = ["A01", "A02", "A03", "B05", "B06", "B07", "B08", "B09", "C10T12", "C13T15", "C16", "C17_18",
         "C19", "C20", "C21", "C22", "C23", "C24A", "C24B", "C25", "C26", "C27", "C28", "C29", "C301",
         "C302T309", "C31T33", "D", "E", "F", "G", "H49", "H50", "H51", "H52", "H53", "I", "J58T60",
         "J61", "J62_63", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T"]


def sector_of(code):
    if code.startswith("A"): return "AGR"
    if code.startswith("B"): return "MNG"
    if code.startswith("C"): return "MNF"
    if code == "F": return "CST"
    if code == "G": return "TRD"
    if code.startswith("H"): return "TRN"
    return "SRV"      # D, E, I, J, K, L, M, N, O, P, Q, R, S, T


MAP = {c: sector_of(c) for c in IND50}
NIND = len(IND50)
MINSEG = 3                                   # minimum regime length (years)
SHOCKS = {"2009": [2009], "2014-2015": [2014, 2015], "2020": [2020]}   # pre-specified periods
FEATURES = ["eta"] + [f"AI_{s}" for s in SECTOR_ORDER] + [f"LA_{s}" for s in SECTOR_ORDER]


# ---------------------------------------------------------------- data
def read_zip(zip_path):
    zf = zipfile.ZipFile(zip_path)
    P = np.zeros((7, NIND))
    for j, c in enumerate(IND50):
        P[SECTOR_ORDER.index(MAP[c]), j] = 1.0
    rows = ["TTL_" + i for i in IND50]
    data, checks = {}, []
    for c in COUNTRIES:
        for y in YEARS:
            d = pd.read_csv(io.BytesIO(zf.read(f"{c}{y}ttl.csv")), index_col=0)
            assert list(d.columns[:NIND]) == IND50, (c, y)
            Z = d.loc[rows, IND50].values.astype(float)
            x = d.loc["OUTPUT", IND50].values.astype(float)
            # accounting checks: row totals = output; intermediate use + value added = output
            e_row = np.abs(d.loc[rows, "TOTAL"].values - x).max() / x.sum()
            e_col = np.abs(d.loc[["TTL_INT_FNL", "VALU"], IND50].sum().values - x).max() / x.sum()
            checks.append({"country": c, "year": y, "row_rel_err": e_row, "col_rel_err": e_col,
                           "neg_flows": int((Z < 0).sum())})
            data[(c, y)] = (P @ Z @ P.T, P @ x)
    return data, pd.DataFrame(checks)


# ---------------------------------------------------------------- indicators
def decompose(Z7):
    """Off-diagonal flows Zt = S + K, S symmetric, K antisymmetric."""
    Zt = Z7 - np.diag(np.diag(Z7))
    S = 0.5 * (Zt + Zt.T)
    K = 0.5 * (Zt - Zt.T)
    nZ = np.linalg.norm(Zt, "fro")
    eta = np.linalg.norm(K, "fro") / nZ          # global asymmetry index, 0..1
    sig = np.linalg.norm(S, "fro") / nZ          # symmetry share; eta^2 + sig^2 = 1
    sell = Zt.sum(axis=1); buy = Zt.sum(axis=0)
    ai = (sell - buy) / (sell + buy)             # sector Buy–Sell asymmetry index
    assert np.allclose(sell - buy, 2 * K.sum(axis=1))
    assert abs(eta ** 2 + sig ** 2 - 1) < 1e-10
    return Zt, K, eta, sig, sell, buy, ai


def linkages(Z7, x7):
    A = Z7 / x7[None, :]                          # input (technical) coefficients
    B = Z7 / x7[:, None]                          # output (allocation) coefficients
    L = np.linalg.inv(np.eye(7) - A)              # Leontief inverse
    G = np.linalg.inv(np.eye(7) - B)              # Ghosh inverse
    bl = L.sum(axis=0); fl = G.sum(axis=1)
    BL = bl / bl.mean(); FL = fl / fl.mean()      # normalized backward / forward linkages
    return BL, FL, BL - FL


def indicators(Z7, x7):
    Zt, K, eta, sig, sell, buy, ai = decompose(Z7)
    BL, FL, LA = linkages(Z7, x7)
    r = {"eta": eta, "sigma": sig, "inter_flow_total": Zt.sum()}
    for k, s in enumerate(SECTOR_ORDER):
        r[f"AI_{s}"] = ai[k]; r[f"BL_{s}"] = BL[k]; r[f"FL_{s}"] = FL[k]; r[f"LA_{s}"] = LA[k]
        r[f"Sell_{s}"] = sell[k]; r[f"Buy_{s}"] = buy[k]
    return r, K / np.linalg.norm(Zt, "fro")


# ---------------------------------------------------------------- detectors
def within_country_scale(df, cols):
    """Robust within-country standardization: (v - median) / IQR."""
    return df.groupby("country")[cols].transform(
        lambda s: (s - s.median()) / ((s.quantile(.75) - s.quantile(.25)) or 1.0))


def madz(s):
    m = s.median(); mad = (s - m).abs().median()
    return 0.6745 * (s - m) / mad if mad > 0 else s * 0


K_LOF, K_KNN, CONTAMINATION = 20, 10, 0.05     # detector settings (kNN, LOF, IF selected by the benchmark)


def scores(df, seed=SEED, k_lof=K_LOF, k_knn=K_KNN, n_trees=500):
    """Continuous anomaly scores (higher = more anomalous) on within-country scaled features F1."""
    Xw = within_country_scale(df, FEATURES).values
    iso = IsolationForest(n_estimators=n_trees, random_state=seed).fit(Xw)
    lof = LocalOutlierFactor(n_neighbors=k_lof).fit(Xw)
    d, _ = NearestNeighbors(n_neighbors=k_knn + 1).fit(Xw).kneighbors(Xw)
    d_eta = df.groupby("country")["eta"].diff()
    mz = d_eta.groupby(df["country"]).transform(madz)
    return {"knn": d[:, 1:].mean(axis=1), "lof": -lof.negative_outlier_factor_,
            "iso": -iso.score_samples(Xw), "mad_z": mz.values, "iso_model": iso, "X": Xw}


def top_share(score, contamination=CONTAMINATION):
    return (score > np.quantile(score, 1 - contamination)).astype(int)


def sector_occlusion(iso, x):
    """Drop of the Isolation Forest anomaly score when sector s's features (AI_s, LA_s) are reset to
    the country median (0 after robust scaling); the largest drop marks the sector driving the anomaly."""
    base_s = -iso.score_samples(x[None])[0]; drops = []
    for k in range(7):
        xm = x.copy(); xm[1 + k] = 0.0; xm[8 + k] = 0.0
        drops.append(base_s + iso.score_samples(xm[None])[0])
    return np.array(drops)


# ---------------------------------------------------------------- change points
def optimal_partitioning(y, pen):
    """Exact optimal partitioning (L2 cost, mean shift) with penalty pen."""
    n = len(y); cs = np.concatenate([[0], np.cumsum(y)]); cs2 = np.concatenate([[0], np.cumsum(y ** 2)])
    cost = lambda a, b: (cs2[b] - cs2[a]) - (cs[b] - cs[a]) ** 2 / (b - a)
    F = np.full(n + 1, np.inf); F[0] = -pen; last = np.zeros(n + 1, int)
    for t in range(MINSEG, n + 1):
        for s in range(0, t - MINSEG + 1):
            if not np.isfinite(F[s]) or (0 < s < MINSEG): continue
            v = F[s] + cost(s, t) + pen
            if v < F[t]: F[t], last[t] = v, s
    cps, t = [], n
    while t > 0:
        s = last[t]
        if s > 0: cps.append(s)
        t = s
    return sorted(cps)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


# ---------------------------------------------------------------- main
def main(zip_path, outdir, keep_figs=False, n_perm=10000):
    os.makedirs(outdir, exist_ok=True)
    fig_dir = os.path.join(outdir, "figures"); os.makedirs(fig_dir, exist_ok=True)
    h = hashlib.sha256(open(zip_path, "rb").read()).hexdigest()
    meta = {"seed": SEED, "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "data": {"file": os.path.basename(zip_path), "sha256": h,
                     "source": "OECD Input-Output Tables 2025 edition, TTL (total) flows"},
            "countries": {"focus": FOCUS, "reference": REFERENCE, "resource": RESOURCE},
            "years": [YEARS[0], YEARS[-1]], "mapping_50_to_7": MAP, "shock_periods": SHOCKS}

    raw, checks = read_zip(zip_path)
    checks.to_csv(os.path.join(outdir, "table_data_checks.csv"), index=False)
    meta["data_checks"] = {"max_row_rel_err": float(checks.row_rel_err.max()),
                           "max_col_rel_err": float(checks.col_rel_err.max()),
                           "negative_flows": int(checks.neg_flows.sum())}
    pd.DataFrame({"industry": IND50, "sector": [MAP[c] for c in IND50]}).to_csv(
        os.path.join(outdir, "table_mapping_50_to_7.csv"), index=False)

    rec, Kstore = [], {}
    for c in COUNTRIES:
        for y in YEARS:
            r, Kn = indicators(*raw[(c, y)])
            rec.append({"country": c, "group": GROUP[c], "year": y, **r}); Kstore[(c, y)] = Kn
    df = pd.DataFrame(rec).sort_values(["country", "year"]).reset_index(drop=True)
    df.to_csv(os.path.join(outdir, "panel_asymmetry_indicators.csv"), index=False)

    # ---------- 1. eta by country and group ----------
    desc = df.groupby("country")["eta"].agg(["mean", "std", "min", "max"]).reindex(COUNTRIES)
    desc.insert(0, "group", [GROUP[c] for c in COUNTRIES])
    tau = {c: stats.kendalltau(df[df.country == c].year, df[df.country == c].eta) for c in COUNTRIES}
    desc["kendall_tau"] = [tau[c][0] for c in COUNTRIES]; desc["tau_p"] = [tau[c][1] for c in COUNTRIES]
    desc["year_max"] = [int(df[df.country == c].set_index("year").eta.idxmax()) for c in COUNTRIES]
    desc["sd_d_eta"] = [df[df.country == c].eta.diff().std() for c in COUNTRIES]
    desc.to_csv(os.path.join(outdir, "table_eta_by_country.csv"))
    kw = stats.kruskal(*[df[df.country == c].eta.values for c in COUNTRIES])
    mw = stats.mannwhitneyu(desc.loc[RESOURCE, "mean"], desc.loc[REFERENCE, "mean"], alternative="two-sided")
    grp = desc.groupby("group")[["mean", "sd_d_eta"]].agg(["median", "min", "max"])
    grp.to_csv(os.path.join(outdir, "table_eta_by_group.csv"))
    kaz_rank = int(desc["mean"].rank(ascending=False)["KAZ"])
    kaz_vol_rank = int(desc["sd_d_eta"].rank(ascending=False)["KAZ"])

    # ---------- 2. Sector AI and linkage asymmetry, Kazakhstan ----------
    kaz = df[df.country == "KAZ"].sort_values("year")
    ai_cols = [f"AI_{s}" for s in SECTOR_ORDER]; la_cols = [f"LA_{s}" for s in SECTOR_ORDER]
    kaz_sector = pd.DataFrame({
        "AI_mean": kaz[ai_cols].mean().values, "AI_1995": kaz[ai_cols].iloc[0].values,
        "AI_2022": kaz[ai_cols].iloc[-1].values, "years_net_seller": (kaz[ai_cols] > 0).sum().values,
        "LA_mean": kaz[la_cols].mean().values,
        "BL_mean": kaz[[f"BL_{s}" for s in SECTOR_ORDER]].mean().values,
        "FL_mean": kaz[[f"FL_{s}" for s in SECTOR_ORDER]].mean().values}, index=SECTOR_ORDER)
    kaz_sector.index.name = "sector"
    kaz_sector.to_csv(os.path.join(outdir, "table_kaz_sector_asymmetry.csv"))

    # ---------- 3. ML anomaly detection (main specification) ----------
    sc = scores(df)
    df["knn_score"], df["lof_score"], df["iso_score"], df["mad_z"] = sc["knn"], sc["lof"], sc["iso"], sc["mad_z"]
    df["d_eta"] = df.groupby("country")["eta"].diff()
    df["knn_flag"], df["lof_flag"], df["iso_flag"] = top_share(sc["knn"]), top_share(sc["lof"]), top_share(sc["iso"])
    df["mad_flag"] = (df["mad_z"].abs() > 3.5).astype(int)          # univariate eta-jump baseline, not in consensus
    df["votes"] = df[["knn_flag", "lof_flag", "iso_flag"]].sum(axis=1)
    df["consensus_anomaly"] = (df["votes"] >= 2).astype(int)
    # sensitivity: within-country centring, pooled robust scaling (cross-country volatility retained)
    Xp = RobustScaler().fit_transform(df.groupby("country")[FEATURES].transform(lambda s: s - s.median()).values)
    dp, _ = NearestNeighbors(n_neighbors=K_KNN + 1).fit(Xp).kneighbors(Xp)
    pv_ = (top_share(dp[:, 1:].mean(axis=1))
           + top_share(-LocalOutlierFactor(n_neighbors=K_LOF).fit(Xp).negative_outlier_factor_)
           + top_share(-IsolationForest(n_estimators=500, random_state=SEED).fit(Xp).score_samples(Xp)))
    df["pooled_votes"] = pv_; df["pooled_consensus"] = (pv_ >= 2).astype(int)
    main_cons = [tuple(v) for v in df[df.consensus_anomaly == 1][["country", "year"]].values]
    # sensitivity: robust linear (Theil-Sen) detrending inside each country before scaling
    Xd = np.empty((len(df), len(FEATURES)))
    for c in COUNTRIES:
        m = (df.country == c).values; t = df.year.values[m].astype(float)
        for j, f in enumerate(FEATURES):
            yv = df[f].values[m]; sl, ic, _, _ = stats.theilslopes(yv, t); r = yv - (ic + sl * t)
            iqr = np.subtract(*np.percentile(r, [75, 25])) or 1.0
            Xd[m, j] = (r - np.median(r)) / iqr
    dd, _ = NearestNeighbors(n_neighbors=K_KNN + 1).fit(Xd).kneighbors(Xd)
    dv_ = (top_share(dd[:, 1:].mean(axis=1))
           + top_share(-LocalOutlierFactor(n_neighbors=K_LOF).fit(Xd).negative_outlier_factor_)
           + top_share(-IsolationForest(n_estimators=500, random_state=SEED).fit(Xd).score_samples(Xd)))
    df["detrended_consensus"] = (dv_ >= 2).astype(int)
    det_cons = [tuple(v) for v in df[df.detrended_consensus == 1][["country", "year"]].values]

    # ---------- 4. Attribution: sector occlusion (Isolation Forest) and largest feature deviations ----------
    Zw = within_country_scale(df, FEATURES)
    attr = []
    for i in df.index[df.votes >= 1]:
        z = Zw.loc[i].abs().sort_values(ascending=False)
        dr = sector_occlusion(sc["iso_model"], sc["X"][i])
        attr.append({"country": df.at[i, "country"], "year": int(df.at[i, "year"]),
                     "top_sector": SECTOR_ORDER[int(np.argmax(dr))], "occlusion_drop": float(dr.max()),
                     "top1": z.index[0], "z1": float(Zw.at[i, z.index[0]]),
                     "top2": z.index[1], "z2": float(Zw.at[i, z.index[1]])})
    attr = pd.DataFrame(attr)
    anom = df[df.votes >= 1][["country", "group", "year", "eta", "d_eta", "mad_z", "knn_score", "lof_score", "iso_score",
                              "knn_flag", "lof_flag", "iso_flag", "mad_flag", "votes", "consensus_anomaly"]]
    anom = anom.merge(attr, on=["country", "year"])
    anom.to_csv(os.path.join(outdir, "table_anomalies.csv"), index=False)
    imp = pd.DataFrame({"mean_abs_z_flagged": Zw[df.consensus_anomaly == 1].abs().mean(),
                        "mean_abs_z_other": Zw[df.votes == 0].abs().mean()})
    imp["ratio"] = imp.mean_abs_z_flagged / imp.mean_abs_z_other
    imp.sort_values("ratio", ascending=False).to_csv(os.path.join(outdir, "table_feature_attribution.csv"))

    # ---------- 5. Stability of the consensus to seed, contamination and neighbourhood sizes ----------
    stab, freq = [], np.zeros(len(df))
    seeds = list(range(10)); contams = [0.03, 0.05, 0.08, 0.10]; k_lofs = [10, 15, 20, 30]; k_knns = [5, 10, 15, 20]
    Xw = sc["X"]
    lof_by_k = {k: -LocalOutlierFactor(n_neighbors=k).fit(Xw).negative_outlier_factor_ for k in k_lofs}
    dk, _ = NearestNeighbors(n_neighbors=max(k_knns) + 1).fit(Xw).kneighbors(Xw)
    knn_by_k = {k: dk[:, 1:k + 1].mean(axis=1) for k in k_knns}
    n_runs = 0
    for sd in seeds:
        si = -IsolationForest(n_estimators=500, random_state=sd).fit(Xw).score_samples(Xw)
        for ct in contams:
            for kl in k_lofs:
                for kk in k_knns:
                    cons = (top_share(si, ct) + top_share(lof_by_k[kl], ct) + top_share(knn_by_k[kk], ct)) >= 2
                    freq += cons; n_runs += 1
                    stab.append({"seed": sd, "contamination": ct, "k_lof": kl, "k_knn": kk,
                                 "n_consensus": int(cons.sum()),
                                 "jaccard_vs_main": jaccard(main_cons, [tuple(v) for v in df[cons][["country", "year"]].values])})
    stab = pd.DataFrame(stab)
    stab.to_csv(os.path.join(outdir, "table_stability_grid.csv"), index=False)
    df["consensus_frequency"] = freq / n_runs
    stab_summary = {
        "n_configurations": n_runs,
        "jaccard_median": float(stab.jaccard_vs_main.median()),
        "jaccard_seed_only": float(stab[(stab.contamination == CONTAMINATION) & (stab.k_lof == K_LOF) & (stab.k_knn == K_KNN)].jaccard_vs_main.median()),
        "jaccard_by_contamination": stab.groupby("contamination").jaccard_vs_main.median().round(3).to_dict(),
        "jaccard_by_k_lof": stab.groupby("k_lof").jaccard_vs_main.median().round(3).to_dict(),
        "jaccard_by_k_knn": stab.groupby("k_knn").jaccard_vs_main.median().round(3).to_dict(),
        "robust_anomalies_freq_ge_0.5": df[df.consensus_frequency >= 0.5][["country", "year", "consensus_frequency"]].round(3).values.tolist(),
    }

    # ---------- 7. Pre-specified disruption periods ----------
    shock_rows = []
    S_knn = df.pivot(index="country", columns="year", values="knn_score").reindex(COUNTRIES)
    S_vot = df.pivot(index="country", columns="year", values="votes").reindex(COUNTRIES)
    S_abs = df.pivot(index="country", columns="year", values="mad_z").reindex(COUNTRIES).abs()
    prng = np.random.default_rng(SEED)
    for label, yrs in list(SHOCKS.items()) + [("all", sum(SHOCKS.values(), []))]:
        for gname, members in [("All", COUNTRIES), ("Reference", REFERENCE), ("Resource", RESOURCE), ("KAZ", ["KAZ"])]:
            for metric, M in [("knn_score", S_knn), ("votes", S_vot), ("abs_mad_z", S_abs)]:
                # the year-on-year MAD z-score is undefined in the first year: drop that column
                yrs_m = YEARS[1:] if metric == "abs_mad_z" else YEARS
                A = M.loc[members, yrs_m].values.astype(float)
                cols = np.array([yrs_m.index(y) for y in yrs])
                mask = np.zeros(A.shape[1], bool); mask[cols] = True
                def stat(Arr):
                    s_in = np.nanmean(Arr[:, mask]); s_out = np.nanmean(Arr[:, ~mask]); return s_in - s_out
                obs = stat(A)
                cnt = 0
                for _ in range(n_perm):
                    Ap = np.take_along_axis(A, prng.random(A.shape).argsort(axis=1), axis=1)
                    cnt += stat(Ap) >= obs
                shock_rows.append({"period": label, "group": gname, "metric": metric,
                                   "mean_in_period": float(np.nanmean(A[:, mask])),
                                   "mean_other_years": float(np.nanmean(A[:, ~mask])),
                                   "difference": float(obs), "perm_p_one_sided": (cnt + 1) / (n_perm + 1)})
    shocks = pd.DataFrame(shock_rows)
    shocks.to_csv(os.path.join(outdir, "table_disruption_periods.csv"), index=False)
    flag_rate = {lab: df[df.year.isin(yrs)].votes.ge(1).mean() for lab, yrs in SHOCKS.items()}
    flag_rate["other"] = df[~df.year.isin(sum(SHOCKS.values(), []))].votes.ge(1).mean()

    # ---------- 8. Change points in eta ----------
    cp, cp_sens = {}, {}
    for c in COUNTRIES:
        s = df[df.country == c].sort_values("year").eta.values
        sd = np.median(np.abs(np.diff(s))) / 0.6745 / np.sqrt(2)      # robust noise scale
        base = 2 * np.log(len(s)) * sd ** 2                            # BIC-type penalty
        for mult in (1, 2, 4):
            cp_sens[(c, mult)] = [YEARS[i] for i in optimal_partitioning(s, mult * base)]
        cp[c] = cp_sens[(c, 2)]
    cpt = pd.DataFrame({f"penalty_x{m}": [", ".join(map(str, cp_sens[(c, m)])) or "none" for c in COUNTRIES]
                        for m in (1, 2, 4)}, index=COUNTRIES)
    cpt.index.name = "country"; cpt.to_csv(os.path.join(outdir, "table_change_points.csv"))
    seg = {}
    s_k = kaz.set_index("year").eta
    bounds = [YEARS[0]] + cp["KAZ"] + [YEARS[-1] + 1]
    seg["KAZ"] = [{"from": bounds[i], "to": bounds[i + 1] - 1,
                   "mean_eta": float(s_k.loc[bounds[i]:bounds[i + 1] - 1].mean())} for i in range(len(bounds) - 1)]

    # ---------- Figures (English labels) ----------
    figs = {}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    # eta trajectories against group envelopes are drawn by make_figures.py
    # Figure 2: AI heatmap, Kazakhstan
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    M = kaz[ai_cols].values.T; vm = np.abs(M).max()
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm)
    ax.set_yticks(range(7)); ax.set_yticklabels([SECTOR_NAME[s] for s in SECTOR_ORDER])
    ax.set_xticks(range(0, len(YEARS), 3)); ax.set_xticklabels(YEARS[::3])
    ax.set_xlabel("Year")
    cb = fig.colorbar(im, ax=ax); cb.set_label("AI = (Sell − Buy)/(Sell + Buy)")
    fig.tight_layout(); figs["ai"] = fig  # final Figure 5 is drawn by make_figures.py

    # Figure 3: normalized antisymmetric component, Kazakhstan 1995 and 2022
    KMAX = max(np.abs(Kstore[("KAZ", y)]).max() for y in (YEARS[0], YEARS[-1]))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, y in zip(axs, [YEARS[0], YEARS[-1]]):
        K = Kstore[("KAZ", y)]
        im = ax.imshow(K, cmap="RdBu_r", vmin=-KMAX, vmax=KMAX)
        ax.set_xticks(range(7)); ax.set_xticklabels(SECTOR_ORDER, rotation=90)
        ax.set_yticks(range(7)); ax.set_yticklabels(SECTOR_ORDER); ax.set_title(f"Kazakhstan, {y}", loc="left")
        ax.set_xlabel("Buying sector j")
        for i in range(7):
            for j in range(7):
                if i != j:
                    ax.text(j, i, f"{K[i, j]:.2f}".replace("-0.", "−.").replace("0.", "."), ha="center",
                            va="center", fontsize=7, color="white" if abs(K[i, j]) > 0.55 * KMAX else "black")
        for sp in ax.spines.values(): sp.set_visible(True)
    axs[0].set_ylabel("Selling sector i")
    fig.colorbar(im, ax=axs, shrink=0.8, label=r"$k_{ij}/\|\tilde Z\|_F$")
    figs["k"] = fig  # final Figure 6 is drawn by make_figures.py

    if not keep_figs:
        for f in figs.values(): plt.close(f)

    # ---------- summary ----------
    summ = {
        "n_country_years": len(df),
        "eta_by_country": desc.round(4).reset_index().to_dict(orient="records"),
        "kaz_rank_mean_eta": kaz_rank, "kaz_rank_volatility": kaz_vol_rank,
        "kruskal_wallis_eta": {"H": kw.statistic, "p": kw.pvalue},
        "mannwhitney_resource_vs_reference_country_means": {"U": mw.statistic, "p": mw.pvalue},
        "change_points": cp, "kaz_regimes": seg["KAZ"],
        "change_points_sensitivity": {f"{c}_x{m}": v for (c, m), v in cp_sens.items()},
        "consensus_anomalies": [[c, int(y)] for c, y in main_cons],
        "n_knn": int(df.knn_flag.sum()), "n_lof": int(df.lof_flag.sum()), "n_iso": int(df.iso_flag.sum()),
        "n_mad": int(df.mad_flag.sum()),
        "mad_flags": df[df.mad_flag == 1][["country", "year"]].values.tolist(),
        "pooled_consensus": df[df.pooled_consensus == 1][["country", "year"]].values.tolist(),
        "edge_years_in_consensus": int(sum(y in (YEARS[0], YEARS[-1]) for _, y in main_cons)),
        "detrended_consensus": [[c, int(y)] for c, y in det_cons],
        "edge_years_in_detrended_consensus": int(sum(y in (YEARS[0], YEARS[-1]) for _, y in det_cons)),
        "jaccard_detrended_vs_main": jaccard(main_cons, det_cons),
        "pooled_consensus_by_country": df[df.pooled_consensus == 1].country.value_counts().to_dict(),
        "stability": stab_summary,
        "flag_rate_any_detector": {k: round(v, 3) for k, v in flag_rate.items()},
        "kaz_sector": kaz_sector.round(4).reset_index().to_dict(orient="records"),
    }
    json.dump(summ, open(os.path.join(outdir, "summary_results.json"), "w"), indent=2, default=float)
    json.dump(meta, open(os.path.join(outdir, "run_metadata.json"), "w"), indent=2, default=str)
    df.to_csv(os.path.join(outdir, "panel_with_anomaly_flags.csv"), index=False)
    return df, summ, figs, {"stab": stab, "shocks": shocks, "anom": anom, "imp": imp,
                            "desc": desc, "grp": grp, "kaz_sector": kaz_sector, "cpt": cpt}


HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
DEFAULT_ZIP = os.path.join(HERE, "..", "data", "ICIO2025", "IOTs_TTL.zip")
DEFAULT_OUTDIR = os.path.join(HERE, "..", "data")

if __name__ == "__main__":
    zp = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ZIP
    od = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTDIR
    _, s, _, _ = main(os.path.normpath(zp), os.path.normpath(od))
    print(json.dumps({k: s[k] for k in ("kruskal_wallis_eta", "change_points", "consensus_anomalies")}, indent=1, default=float))
