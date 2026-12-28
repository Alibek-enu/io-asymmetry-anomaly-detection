# -*- coding: utf-8 -*-
"""Robustness extensions requested in review preparation (article 03).
  (1) Benchmark with two shocks that do NOT favour the asymmetry features:
      S5 sector symmetric shock (row and column of one sector both x(1+delta)),
      S6 multiplicative noise on all off-diagonal flows (log-normal, sigma = delta/2).
      Same detectors, feature sets, 30 replicates and seeds scheme as the main benchmark.
  (2) Edge years: within-country median/IQR estimated WITHOUT 1995 and 2022, consensus recomputed.
  (3) Multiple-comparison correction (Holm and Benjamini-Hochberg) of the disruption-period tests.
  (4) External check: overlap with the year-on-year structural-change flags of the published
      seven-sector panel (Zenodo 10.5281/zenodo.24622755, validation_report.csv).
  (7) Alternative scaling of F1 (within-country z-score, min-max) for kNN under S1-S4.
Writes data/robustness_extension.json and data/table_benchmark_extension_*.csv.
"""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
import symmetry_ml_benchmark as bm
import symmetry_imbalance_analysis as base
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.metrics import roc_auc_score

DATA = os.path.join(ROOT, "data"); OUT = {}
EXT = ["S5", "S6"]


def perturb_ext(Z7, x7, kind, delta, rng):
    Z = Z7.copy(); x = x7.copy()
    if kind == "S5":
        s = int(rng.integers(0, 7)); d0 = Z[s, s]
        Z[s, :] *= (1 + delta); Z[:, s] *= (1 + delta); Z[s, s] = d0; truth = {s}
    else:
        off = ~np.eye(7, dtype=bool)
        Z[off] = Z[off] * np.exp(rng.normal(0.0, delta / 2, off.sum())); truth = set()
    return Z, x, truth


def scale(F, countries, how):
    if how == "robust": return bm.robust_within(F, countries)
    out = np.empty_like(F)
    for c in np.unique(countries):
        m = countries == c; A = F[m]
        if how == "zscore":
            sd = A.std(axis=0); sd[sd == 0] = 1; out[m] = (A - A.mean(axis=0)) / sd
        else:
            rg = A.max(axis=0) - A.min(axis=0); rg[rg == 0] = 1; out[m] = (A - A.min(axis=0)) / rg
    return out


def rep_ext(raw, keys, countries, kind, delta, rep):
    """(1) S5/S6, all detectors x feature sets; (7) S1-S4 with alternative scalings, kNN on F1."""
    rng = np.random.default_rng(50_000 + 1_000 * (["S1", "S2", "S3", "S4", "S5", "S6"].index(kind)) + 100 * int(delta * 100) + rep)
    n = len(keys); n_inj = int(round(bm.INJ_SHARE * n)); pick = rng.choice(n, n_inj, replace=False); picked = set(pick.tolist())
    F = {fs: [] for fs in bm.FEATURE_SETS}; eta = np.empty(n)
    for i, key in enumerate(keys):
        Z7, x7 = raw[key]
        if i in picked:
            Z7, x7, _ = (perturb_ext if kind in EXT else bm.perturb)(Z7, x7, kind, delta, rng)
        f1, f2, f3, e = bm.features(Z7, x7, base)
        F[bm.FEATURE_SETS[0]].append(f1); F[bm.FEATURE_SETS[1]].append(f2); F[bm.FEATURE_SETS[2]].append(f3); eta[i] = e
    y = np.zeros(n, int); y[pick] = 1; rows = []
    if kind in EXT:
        for fs in bm.FEATURE_SETS:
            s, _, _ = bm.det_scores(bm.robust_within(np.asarray(F[fs]), countries), seed=rep)
            if fs == bm.FEATURE_SETS[0]:
                s = dict(s); s["MAD z-score (eta only)"] = bm.mad_eta_score(eta, countries)
            for det, sc in s.items():
                rows.append({"shock": kind, "delta": delta, "rep": rep, "features": fs, "scaling": "robust",
                             "detector": det, "roc_auc": roc_auc_score(y, sc)})
    else:
        X0 = np.asarray(F[bm.FEATURE_SETS[0]])
        for how in ("robust", "zscore", "minmax"):
            X = scale(X0, countries, how)
            d, _ = NearestNeighbors(n_neighbors=11).fit(X).kneighbors(X)
            rows.append({"shock": kind, "delta": delta, "rep": rep, "features": bm.FEATURE_SETS[0], "scaling": how,
                         "detector": "kNN distance", "roc_auc": roc_auc_score(y, d[:, 1:].mean(axis=1))})
    return rows


def main(n_reps=30):
    t0 = time.time()
    raw, _ = base.read_zip(base.DEFAULT_ZIP)
    keys = [(c, y) for c in base.COUNTRIES for y in base.YEARS]; countries = np.array([c for c, _ in keys])
    jobs = [(k, d, r) for k in EXT + ["S1", "S2", "S3", "S4"] for d in bm.DELTAS for r in range(n_reps)]
    res = Parallel(n_jobs=-1)(delayed(rep_ext)(raw, keys, countries, k, d, r) for k, d, r in jobs)
    runs = pd.DataFrame([r for a in res for r in a])
    runs.to_csv(os.path.join(DATA, "table_benchmark_extension_runs.csv"), index=False)
    summ = runs.groupby(["shock", "features", "scaling", "detector", "delta"]).roc_auc.agg(["mean", "std"]).reset_index()
    summ.to_csv(os.path.join(DATA, "table_benchmark_extension_summary.csv"), index=False)
    knn = summ[summ.detector == "kNN distance"]
    OUT["ext_shocks_knn"] = {f"{r.shock}|{r.features.split()[0]}|{r.delta}": round(r["mean"], 3)
                             for _, r in knn[knn.shock.isin(EXT)].iterrows()}
    OUT["ext_shocks_best_detector_F1"] = {sh: summ[(summ.shock == sh) & (summ.features == bm.FEATURE_SETS[0]) & (summ.delta == 0.3)]
                                          .sort_values("mean", ascending=False).iloc[0][["detector", "mean"]].to_dict() for sh in EXT}
    OUT["scaling_knn_F1"] = {f"{r.shock}|{r.scaling}|{r.delta}": round(r["mean"], 3)
                             for _, r in knn[knn.shock.isin(["S1", "S2", "S3", "S4"])].iterrows()}

    # (2) edge years excluded from the scaling reference
    panel = pd.read_csv(os.path.join(DATA, "panel_with_anomaly_flags.csv"))
    feats = base.FEATURES
    Xe = np.empty((len(panel), len(feats)))
    for c, g in panel.groupby("country"):
        ref = g[~g.year.isin([1995, 2022])][feats]
        med = ref.median().values; iqr = (ref.quantile(.75) - ref.quantile(.25)).replace(0, 1).values
        Xe[g.index] = (g[feats].values - med) / iqr
    iso = IsolationForest(n_estimators=500, random_state=base.SEED).fit(Xe)
    lof = LocalOutlierFactor(n_neighbors=base.K_LOF).fit(Xe)
    dd, _ = NearestNeighbors(n_neighbors=base.K_KNN + 1).fit(Xe).kneighbors(Xe)
    votes = (base.top_share(dd[:, 1:].mean(axis=1)) + base.top_share(-lof.negative_outlier_factor_)
             + base.top_share(-iso.score_samples(Xe)))
    cons = panel.loc[votes >= 2, ["country", "year"]]
    main_set = set(map(tuple, panel.loc[panel.consensus_anomaly == 1, ["country", "year"]].values))
    new_set = set(map(tuple, cons.values))
    OUT["edge_excluded_scaling"] = {"n_consensus": len(new_set), "edge_years": int(cons.year.isin([1995, 2022]).sum()),
                                    "jaccard_vs_main": len(main_set & new_set) / len(main_set | new_set),
                                    "kaz_flags": sorted(int(y) for c, y in new_set if c == "KAZ"),
                                    "members": sorted(f"{c} {y}" for c, y in new_set)}
    # share of edge years expected by chance
    OUT["edge_years_expected_share"] = 2 / 28

    # (3) multiple-comparison correction of the disruption tests
    dp = pd.read_csv(os.path.join(DATA, "table_disruption_periods.csv"))
    p = dp.perm_p_one_sided.values
    dp["p_holm"] = bm.holm(p)
    dp["q_bh"] = stats.false_discovery_control(p, method="bh")
    dp.to_csv(os.path.join(DATA, "table_disruption_periods_adjusted.csv"), index=False)
    OUT["disruption_adjusted"] = dp[dp.perm_p_one_sided < 0.05][["period", "group", "metric", "perm_p_one_sided", "p_holm", "q_bh"]].round(4).to_dict("records")
    OUT["disruption_n_tests"] = len(dp)

    # (4) external flags from the published panel
    v = pd.read_csv(os.path.join(DATA, "zenodo_validation_report.csv"))
    v = v[v.Country.isin(base.COUNTRIES) & v.Year.between(1995, 2022)].copy()
    v["ext"] = ((v.flag_within_share_jump == 1) | (v.flag_sector_share_jump == 1)).astype(int)
    m = panel.merge(v[["Country", "Year", "ext", "max_sector_share_change_pp"]], left_on=["country", "year"], right_on=["Country", "Year"])
    m["any_det"] = ((m.knn_flag + m.lof_flag + m.iso_flag) >= 1).astype(int)
    tab = pd.crosstab(m.ext, m.consensus_anomaly)
    odds, pf = stats.fisher_exact(pd.crosstab(m.ext, m.any_det).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values, alternative="greater")
    rho = stats.spearmanr(m.max_sector_share_change_pp, m.consensus_frequency, nan_policy="omit")
    OUT["external_flags"] = {"n_flagged_external": int(m.ext.sum()), "flagged": sorted(f"{c} {y}" for c, y in m.loc[m.ext == 1, ["country", "year"]].values),
                             "consensus_among_external": int(m.loc[m.ext == 1, "consensus_anomaly"].sum()),
                             "any_detector_among_external": int(m.loc[m.ext == 1, "any_det"].sum()),
                             "any_detector_rate_external": float(m.loc[m.ext == 1, "any_det"].mean()) if m.ext.sum() else None,
                             "any_detector_rate_other": float(m.loc[m.ext == 0, "any_det"].mean()),
                             "fisher_any_detector_odds": float(odds), "fisher_any_detector_p": float(pf),
                             "spearman_shift_vs_consensus_freq": [float(rho.statistic), float(rho.pvalue)]}

    # (6) sigma >= eta in every table
    p_ind = pd.read_csv(os.path.join(DATA, "panel_asymmetry_indicators.csv")) if os.path.exists(os.path.join(DATA, "panel_asymmetry_indicators.csv")) else panel
    sig = np.sqrt(1 - p_ind.eta ** 2)
    OUT["sigma_over_eta"] = {"min_ratio": float((sig / p_ind.eta).min()), "median_ratio": float((sig / p_ind.eta).median()),
                             "share_two_way": [float((p_ind.eta ** 2).min()), float((p_ind.eta ** 2).max())]}
    OUT["seconds"] = round(time.time() - t0, 1)
    json.dump(OUT, open(os.path.join(DATA, "robustness_extension.json"), "w"), indent=1, default=float)
    print(json.dumps(OUT, indent=1, default=float))


if __name__ == "__main__":
    main()
