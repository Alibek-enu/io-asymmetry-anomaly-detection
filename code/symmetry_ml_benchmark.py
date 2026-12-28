# -*- coding: utf-8 -*-
# cspell:words MDPI kneighbors argsort mcd rankdata friedmanchisquare wilcoxon biserial
"""
ML benchmark of unsupervised anomaly detectors on symmetry-based features.

Ground-truth experiment: known perturbations are injected into the 7x7 inter-industry
flow matrices of the real panel (12 countries, 1995–2022), features are recomputed and
every detector is re-run. Four perturbation types:
  S1  sector antisymmetric : sector s sells (1+d) times more and buys (1-d) times less
  S2  pair antisymmetric   : z_big -= a, z_small += a  for one sector pair (net flow shifted)
  S3  pair symmetric       : z_ij += a, z_ji += a      (same Frobenius size as S2; K unchanged)
  S4  uniform scaling      : Z and x multiplied by (1+d) (pure size change; asymmetry unchanged)
S3 and S4 are negative controls: an imbalance detector should not react to them.

Parts: (A) detector benchmark, (B) perturbation types incl. negative controls,
(C) localisation of the shocked sector by group-occlusion attribution,
(D) comparison of feature representations (summary asymmetry indicators,
    antisymmetric component, raw flows).

Usage:
    python symmetry_ml_benchmark.py [IOTs_TTL.zip] [output_dir]
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

SEED = 42
DELTAS = [0.10, 0.20, 0.30, 0.50]
SHOCKS = ["S1", "S2", "S3", "S4"]
SHOCK_LABEL = {"S1": "Sector antisymmetric", "S2": "Pair antisymmetric",
               "S3": "Pair symmetric (control)", "S4": "Uniform scaling (control)"}
DETECTORS = ["Isolation Forest", "LOF", "kNN distance", "Robust Mahalanobis (MCD)", "PCA reconstruction",
             "Rank ensemble"]
FEATURE_SETS = ["F1 asymmetry indicators", "F2 antisymmetric component", "F3 raw flows"]
N_REPS = 30
INJ_SHARE = 0.05


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order]); out = np.empty(m)
    out[order] = np.minimum(adj, 1.0); return out


def load_base():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    os.environ["PYTHONPATH"] = here + os.pathsep + os.environ.get("PYTHONPATH", "")   # for worker processes
    import symmetry_imbalance_analysis as base
    return base


# ---------------------------------------------------------------- features
def features(Z7, x7, base):
    """Three representations of one country-year."""
    r, Kn = base.indicators(Z7, x7)
    f1 = [r[c] for c in base.FEATURES]                                  # 15: eta, AI_s, LA_s
    iu = np.triu_indices(7, 1)
    f2 = list(Kn[iu])                                                   # 21 independent k_ij/||Z||_F
    off = ~np.eye(7, dtype=bool)
    f3 = list(np.log1p(np.maximum(Z7[off], 0)))                         # 42 log off-diagonal flows
    return f1, f2, f3, r["eta"]


def robust_within(F, countries):
    """(v - median)/IQR inside each country."""
    out = np.empty_like(F)
    for c in np.unique(countries):
        m = countries == c
        med = np.median(F[m], axis=0)
        iqr = np.subtract(*np.percentile(F[m], [75, 25], axis=0))
        iqr[iqr == 0] = 1.0
        out[m] = (F[m] - med) / iqr
    return out


# ---------------------------------------------------------------- detectors (higher = more anomalous)
def det_scores(X, seed, k_lof=20, k_knn=10, n_trees=300):
    s = {}
    iso = IsolationForest(n_estimators=n_trees, random_state=seed).fit(X)
    s["Isolation Forest"] = -iso.score_samples(X)
    s["LOF"] = -LocalOutlierFactor(n_neighbors=k_lof).fit(X).negative_outlier_factor_
    d, _ = NearestNeighbors(n_neighbors=k_knn + 1).fit(X).kneighbors(X)
    s["kNN distance"] = d[:, 1:].mean(axis=1)
    mcd = MinCovDet(random_state=seed).fit(X)
    s["Robust Mahalanobis (MCD)"] = mcd.mahalanobis(X)
    pca = PCA(n_components=0.90, svd_solver="full").fit(X)
    s["PCA reconstruction"] = ((X - pca.inverse_transform(pca.transform(X))) ** 2).sum(axis=1)
    ranks = np.column_stack([stats.rankdata(s[k]) for k in DETECTORS[:-1]])
    s["Rank ensemble"] = ranks.mean(axis=1)
    return s, iso, mcd


def mad_eta_score(eta, countries):
    """|robust z| of the year-on-year change of eta (eta-only univariate baseline)."""
    out = np.zeros(len(eta))
    for c in np.unique(countries):
        idx = np.where(countries == c)[0]
        d = np.diff(eta[idx], prepend=np.nan)
        med = np.nanmedian(d); mad = np.nanmedian(np.abs(d - med))
        z = 0.6745 * (d - med) / mad if mad > 0 else d * 0
        out[idx] = np.nan_to_num(np.abs(z))
    return out


# ---------------------------------------------------------------- perturbations
def perturb(Z7, x7, kind, delta, rng):
    Z = Z7.copy(); x = x7.copy(); truth = set()
    if kind == "S1":
        s = int(rng.integers(0, 7)); d0 = Z[s, s]
        Z[s, :] *= (1 + delta); Z[:, s] *= (1 - delta); Z[s, s] = d0; truth = {s}
    elif kind in ("S2", "S3"):
        iu = np.triu_indices(7, 1)
        m = 0.5 * (Z[iu] + Z.T[iu]); p = m / m.sum()
        k = int(rng.choice(len(m), p=p)); i, j = iu[0][k], iu[1][k]
        a = delta * m[k]
        if kind == "S2":
            big, small = ((i, j), (j, i)) if Z[i, j] >= Z[j, i] else ((j, i), (i, j))
            Z[big] -= a; Z[small] += a
        else:
            Z[i, j] += a; Z[j, i] += a
        truth = {i, j}
    elif kind == "S4":
        Z *= (1 + delta); x *= (1 + delta)
    return Z, x, truth


def one_replicate(raw, keys, countries, kind, delta, rep, base):
    rng = np.random.default_rng(10_000 + 1_000 * SHOCKS.index(kind) + 100 * int(delta * 100) + rep)
    n = len(keys); n_inj = int(round(INJ_SHARE * n))
    pick = rng.choice(n, n_inj, replace=False); truth_sec = {}
    F = {fs: [] for fs in FEATURE_SETS}; eta = np.empty(n); picked = set(pick.tolist())
    for i, key in enumerate(keys):
        Z7, x7 = raw[key]
        if i in picked:
            Z7, x7, t = perturb(Z7, x7, kind, delta, rng); truth_sec[i] = t
        f1, f2, f3, e = features(Z7, x7, base)
        F[FEATURE_SETS[0]].append(f1); F[FEATURE_SETS[1]].append(f2); F[FEATURE_SETS[2]].append(f3); eta[i] = e
    y = np.zeros(n, int); y[pick] = 1
    rows, loc = [], []
    for fs in FEATURE_SETS:
        X = robust_within(np.asarray(F[fs]), countries)
        s, iso, mcd = det_scores(X, seed=rep)
        if fs == FEATURE_SETS[0]:
            s = dict(s); s["MAD z-score (eta only)"] = mad_eta_score(eta, countries)
        for det, sc in s.items():
            rows.append({"shock": kind, "delta": delta, "rep": rep, "features": fs, "detector": det,
                         "roc_auc": roc_auc_score(y, sc), "pr_auc": average_precision_score(y, sc)})
        # (C) localisation by group occlusion on F1: reset sector s's features (AI_s, LA_s) to the
        # country median (0 after robust scaling) and measure the drop of the anomaly score.
        if fs == FEATURE_SETS[0] and kind in ("S1", "S2", "S3"):
            Xf = X
            for i in pick:
                drops = {"Isolation Forest": [], "Robust Mahalanobis (MCD)": []}
                for sct in range(7):
                    xm = Xf[i].copy(); xm[1 + sct] = 0.0; xm[8 + sct] = 0.0
                    drops["Isolation Forest"].append(-iso.score_samples(Xf[i:i + 1])[0] + iso.score_samples(xm[None])[0])
                    drops["Robust Mahalanobis (MCD)"].append(mcd.mahalanobis(Xf[i:i + 1])[0] - mcd.mahalanobis(xm[None])[0])
                for det, dr in drops.items():
                    loc.append({"shock": kind, "delta": delta, "rep": rep, "detector": det,
                                "hit_top1": int(int(np.argmax(dr)) in truth_sec[i]),
                                "chance": len(truth_sec[i]) / 7})
    return rows, loc


# ---------------------------------------------------------------- figures (English labels)
def make_figures(runs, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    figs = {}
    # detector comparison figure (CD diagram) is drawn by make_figures.py
    # Figure 5: feature representations under the four perturbation types (kNN distance)
    kn = runs[runs.detector == "kNN distance"]
    fcol = dict(zip(FEATURE_SETS, ["black", "#0072B2", "#E69F00"])); fmk = dict(zip(FEATURE_SETS, ["o", "s", "^"]))
    flab = {FEATURE_SETS[0]: "F1 asymmetry indicators (η, AI, LA)", FEATURE_SETS[1]: "F2 antisymmetric component K",
            FEATURE_SETS[2]: "F3 raw flows (log)"}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
    for ax, sh, l in zip(axs.ravel(), SHOCKS, "abcd"):
        for fs in FEATURE_SETS:
            g = kn[(kn.shock == sh) & (kn.features == fs)].groupby("delta").roc_auc
            ax.errorbar(g.mean().index * 100, g.mean().values, yerr=g.std().values, color=fcol[fs], marker=fmk[fs],
                        ms=4, lw=1.2, capsize=2, label=flab[fs])
        ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
        ax.set_title(SHOCK_LABEL[sh], loc="left")
        ax.text(-0.14, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
        ax.set_xticks([d * 100 for d in DELTAS])
    for ax in axs[1]: ax.set_xlabel("Perturbation size δ (%)")
    for ax in axs[:, 0]: ax.set_ylabel("ROC AUC, kNN distance")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.005), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    figs["feat"] = fig  # final Figure 3 is drawn by make_figures.py
    return figs


def main(zip_path, outdir, base=None, n_reps=N_REPS, n_jobs=-1, figdir=None, keep_figs=False):
    base = base or load_base()
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    raw, _ = base.read_zip(zip_path)
    keys = [(c, y) for c in base.COUNTRIES for y in base.YEARS]
    countries = np.array([c for c, _ in keys])
    jobs = [(k, d, r) for k in SHOCKS for d in DELTAS for r in range(n_reps)]
    res = Parallel(n_jobs=n_jobs)(delayed(one_replicate)(raw, keys, countries, k, d, r, base) for k, d, r in jobs)
    runs = pd.DataFrame([row for a, _ in res for row in a])
    loc = pd.DataFrame([row for _, b in res for row in b])
    runs.to_csv(os.path.join(outdir, "table_benchmark_runs.csv"), index=False)
    loc.to_csv(os.path.join(outdir, "table_localisation_runs.csv"), index=False)

    summ = runs.groupby(["features", "shock", "delta", "detector"])[["roc_auc", "pr_auc"]].mean().reset_index()
    summ.to_csv(os.path.join(outdir, "table_benchmark_summary.csv"), index=False)

    # (A) Friedman test over detectors on F1, antisymmetric shocks; blocks = shock x delta x replicate
    f1 = runs[(runs.features == FEATURE_SETS[0]) & runs.shock.isin(["S1", "S2"])]
    piv = f1.pivot_table(index=["shock", "delta", "rep"], columns="detector", values="roc_auc")
    fr = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    n_b, k_d = piv.shape
    W = fr.statistic / (n_b * (k_d - 1))
    mean_rank = piv.rank(axis=1, ascending=False).mean().sort_values()
    best = mean_rank.index[0]
    rng = np.random.default_rng(SEED)
    pw = []
    for c in piv.columns:
        if c == best: continue
        d = piv[best].values - piv[c].values
        w = stats.wilcoxon(piv[best].values, piv[c].values, zero_method="wilcox")
        nz = d[d != 0]; r_ = stats.rankdata(np.abs(nz))
        rbc = (r_[nz > 0].sum() - r_[nz < 0].sum()) / r_.sum()
        boot = []
        for _ in range(1000):
            b = rng.choice(nz, len(nz), replace=True); rb = stats.rankdata(np.abs(b))
            boot.append((rb[b > 0].sum() - rb[b < 0].sum()) / rb.sum())
        pw.append({"best": best, "other": c, "median_diff_auc": float(np.median(d)), "wilcoxon_p": w.pvalue,
                   "rank_biserial": rbc, "rbc_ci_low": np.percentile(boot, 2.5), "rbc_ci_high": np.percentile(boot, 97.5)})
    pw = pd.DataFrame(pw)
    pw["p_holm"] = holm(pw.wilcoxon_p.values)
    pw.to_csv(os.path.join(outdir, "table_benchmark_pairwise.csv"), index=False)
    mean_rank.rename("mean_rank").to_csv(os.path.join(outdir, "table_benchmark_ranks.csv"))

    # (C) localisation summary
    loc_s = loc.groupby(["shock", "delta", "detector"])[["hit_top1", "chance"]].mean().reset_index()
    loc_s.to_csv(os.path.join(outdir, "table_localisation_summary.csv"), index=False)

    out = {"n_replicates": n_reps, "injected_per_replicate": int(round(INJ_SHARE * len(keys))),
           "friedman": {"chi2": fr.statistic, "p": fr.pvalue, "kendall_W": W, "n_blocks": n_b, "k": k_d},
           "mean_rank_F1_antisymmetric": mean_rank.round(3).to_dict(), "best_detector": best,
           "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(outdir, "benchmark_results.json"), "w"), indent=2, default=float)
    figs = make_figures(runs, figdir or os.path.join(outdir, "..", "figures"))
    if not keep_figs:
        import matplotlib.pyplot as plt
        for f in figs.values(): plt.close(f)
    return runs, loc, summ, pw, out, figs


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    zp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "data", "ICIO2025", "IOTs_TTL.zip")
    od = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "data")
    _, _, _, _, o, _ = main(os.path.normpath(zp), os.path.normpath(od))
    print(json.dumps(o, indent=1, default=float))
