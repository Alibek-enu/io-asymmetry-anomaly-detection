# -*- coding: utf-8 -*-
# cspell:words Nemenyi Demšar xlim ylim zorder imshow cmap Pagella
"""
Article 03 — all manuscript figures, drawn from saved results (no re-estimation).
MDPI print rules: width 5.47 in (text width), smallest text 8 pt, body typeface (Palatino; drawn with
its metric clone TeX Gyre Pagella, or P052, when Palatino Linotype is not installed), 600 dpi PNG,
decimals with a leading zero (0.17, −0.17).
  Figure_workflow.png               study design                         (Figure 1)
  Figure_detector_benchmark.png     critical-difference diagram + AUC    (Figure 2)
  Figure_feature_representations.png  F1/F2/F3 under S1–S4               (Figure 3)
  Figure_eta_groups.png             eta of Kazakhstan vs group envelopes (Figure 4)
  Figure_KAZ_AI_heatmap.png         sector AI, Kazakhstan                (Figure 5)
  Figure_KAZ_K_matrix.png           normalised K, Kazakhstan 1995/2022   (Figure 6)
  Figure_anomaly_map.png            detection frequency map              (Figure 7)
  Figure_detectability.png          Theorems 1-3 vs observation          (Figure 8)
Usage:  python make_figures.py [project_root]
"""
import os, sys, io, json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Patch

DPI = 600
W = 5.47                                   # MDPI text width, inches
SECTORS = ["AGR", "MNG", "MNF", "SRV", "CST", "TRD", "TRN"]
SECTOR_NAME = {"AGR": "Agriculture", "MNG": "Mining", "MNF": "Manufacturing", "SRV": "Services",
               "CST": "Construction", "TRD": "Trade", "TRN": "Transport"}
REF = ["DEU", "FRA", "ITA", "KOR", "NLD", "USA"]; RES = ["RUS", "NOR", "CAN", "AUS", "CHL"]
COUNTRY_ORDER = ["KAZ"] + REF + RES
GREY = "#6B6B6B"
DELTAS = [0.1, 0.2, 0.3, 0.5]
MINUS = "\u2212"


def pick_font():
    """Palatino Linotype if installed, otherwise a Palatino clone (TeX Gyre Pagella, P052)."""
    for f in font_manager.findSystemFonts():
        low = os.path.basename(f).lower()
        if any(k in low for k in ("texgyrepagella", "p052", "pala")) and low.endswith((".otf", ".ttf")):
            try: font_manager.fontManager.addfont(f)
            except Exception: pass
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in ("Palatino Linotype", "TeX Gyre Pagella", "P052", "URW Palladio L"):
        if n in names: return n
    return "DejaVu Serif"


FONT = pick_font()
STYLE = {"font.family": FONT, "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
         "axes.unicode_minus": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
         "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7}


def num(v, d=2):
    """Leading zero and a true minus sign: 0.17, −0.17 (no −0.00)."""
    if abs(v) < 0.5 * 10 ** (-d): v = 0.0
    return f"{v:.{d}f}".replace("-", MINUS)


def letter(ax, l, dx=-0.10, dy=1.03):
    ax.text(dx, dy, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


# ---------------------------------------------------------------- data helpers
def kaz_K(root, year):
    zf = zipfile.ZipFile(os.path.join(root, "data", "ICIO2025", "IOTs_TTL.zip"))
    d = pd.read_csv(io.BytesIO(zf.read(f"KAZ{year}ttl.csv")), index_col=0)
    mp = pd.read_csv(os.path.join(root, "data", "table_mapping_50_to_7.csv"))
    ind = list(mp.industry); P = np.zeros((7, len(ind)))
    for j, s in enumerate(mp.sector): P[SECTORS.index(s), j] = 1
    Z = P @ d.loc[["TTL_" + i for i in ind], ind].values @ P.T
    Zt = Z - np.diag(np.diag(Z)); n = np.linalg.norm(Zt)
    return Zt / n, 0.5 * (Zt + Zt.T) / n, 0.5 * (Zt - Zt.T) / n


# ---------------------------------------------------------------- Figure 1: workflow
def fig_workflow(root):
    Zt, S, K = kaz_K(root, 2022)
    Hh, YL = 6.3, 116
    fig = plt.figure(figsize=(W, Hh))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, YL); ax.axis("off")
    ux, uy = 100 / W, YL / Hh

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="#4D4D4D", lw=0.7))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=9, fontweight="bold")
        if body:
            ax.text(x + w / 2, y + h - 7.0, body, ha="center", va="top", fontsize=8, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#4D4D4D", lw=0.9, shrinkA=0, shrinkB=0))

    blue, green, orange, violet = "#E8F1FA", "#EAF5EA", "#FDF1E2", "#F1ECF7"
    top, th = 82, 33
    box(1, top, 29, th, "1. Data", "OECD IOTs 2025,\ntotal flows\n12 economies, 1995–2022\n50 industries → 7 sectors\n336 matrices Z (7 × 7)", blue)
    box(35, top, 30, th, r"2. Split $\tilde{Z} = S + K$", "", blue)
    ax.text(50, top + th - 6.6, "Kazakhstan, 2022", ha="center", va="top", fontsize=8, color=GREY)
    box(70, top, 29, th, "3. Feature sets", "F1: η, AI, LA (15)\nF2: entries of K (21)\nF3: log raw flows (42)\nF1, F2: scale-invariant", blue)
    vm = np.abs(Zt).max(); side = 0.40
    for i, (M, lab) in enumerate([(Zt, r"$\tilde{Z}$"), (S, r"$S$"), (K, r"$K$")]):
        x0 = 36.6 + i * 9.6
        sub = fig.add_axes([x0 / 100, (top + 9.5) / YL, side / W, side / Hh])
        sub.imshow(M, cmap="RdBu_r", vmin=-vm, vmax=vm); sub.set_xticks([]); sub.set_yticks([])
        for sp in sub.spines.values(): sp.set_color("#4D4D4D"); sp.set_linewidth(0.5)
        ax.text(x0 + side * ux / 2, top + 8.6, lab, ha="center", va="top", fontsize=9)
        if i < 2:
            ax.text(x0 + side * ux + (9.6 - side * ux) / 2, top + 9.5 + side * uy / 2, "=" if i == 0 else "+",
                    ha="center", va="center", fontsize=10)
    arrow(30.6, top + th / 2, 34.4, top + th / 2); arrow(65.6, top + th / 2, 69.4, top + th / 2)
    mid, mh = 40, 36
    box(1, mid, 29, mh, "4. Validation",
        "Shocks in 5% of country-years\nS1 sector antisymmetric\nS2 pair antisymmetric\nS3 pair symmetric (control)\nS4 scaling (control)\n6 detectors × 3 feature sets\n30 replicates; ROC/PR AUC", green)
    box(35, mid, 30, mh, "5. Selection",
        "Features: F1\nDetectors: kNN, LOF,\nIsolation Forest\nConsensus: ≥ 2 of 3\n(top 5%)\nLocalisation: occlusion", green)
    box(70, mid, 29, mh, "6. Application",
        "Kazakhstan vs\n11 economies:\nlevel and trend of η,\nsector roles, regimes,\nanomalous years,\nstability checks", orange)
    ax.plot([84.5, 84.5, 15.5, 15.5], [top - 0.6, top - 2.6, top - 2.6, top - 3.2], color="#4D4D4D", lw=0.9)
    arrow(15.5, top - 3.4, 15.5, mid + mh + 0.6)
    arrow(30.6, mid + mh / 2, 34.4, mid + mh / 2); arrow(65.6, mid + mh / 2, 69.4, mid + mh / 2)
    bot, bh = 2, 31
    box(1, bot, 29, bh, "7. Extension data", "80 economies, 1995–2022\n50 industries\n2240 matrices Z (50 × 50)", violet)
    box(35, bot, 30, bh, "8. Industries and etalon",
        "4 platform-intensive digital\nindustries; symmetric\nindustries with row norm < 1;\netalon: 10 digital economies", violet)
    box(70, bot, 29, bh, "9. Regulation of K",
        "Five-sector matrix\nZ′ = S + μK (Prop. 7)\nproductivity check,\nprice effect, Kazakhstan", violet)
    ax.plot([84.5, 84.5, 15.5, 15.5], [mid - 0.6, mid - 2.6, mid - 2.6, mid - 3.2], color="#4D4D4D", lw=0.9)
    arrow(15.5, mid - 3.4, 15.5, bot + bh + 0.6)
    arrow(30.6, bot + bh / 2, 34.4, bot + bh / 2); arrow(65.6, bot + bh / 2, 69.4, bot + bh / 2)
    return fig


# ---------------------------------------------------------------- Figure 2: detector benchmark
def cd_diagram(ax, ranks, cd):
    names = list(ranks.index); k = len(names); lo, hi = 1, k
    ax.set_xlim(lo - 3.1, hi + 3.1); ax.set_ylim(0, 1); ax.axis("off")
    yl = 0.74
    ax.plot([lo, hi], [yl, yl], color="black", lw=0.7)
    for r in range(lo, hi + 1):
        ax.plot([r, r], [yl, yl + 0.04], color="black", lw=0.7)
        ax.text(r, yl + 0.06, str(r), ha="center", va="bottom", fontsize=8)
    ax.plot([lo, lo + cd], [0.97, 0.97], color="black", lw=1.2)
    for xx in (lo, lo + cd): ax.plot([xx, xx], [0.95, 0.99], color="black", lw=0.9)
    ax.text(lo + cd + 0.12, 0.97, f"CD = {num(cd)}", ha="left", va="center", fontsize=8)
    order = ranks.sort_values()
    left = order.index[: (k + 1) // 2]; right = order.index[(k + 1) // 2:][::-1]
    for i, n in enumerate(left):
        y = yl - 0.17 - i * 0.16; r = order[n]
        ax.plot([r, r, lo - 0.1], [yl, y, y], color="black", lw=0.6)
        ax.text(lo - 0.15, y, f"{n} ({num(r)})", ha="right", va="center", fontsize=8)
    for i, n in enumerate(right):
        y = yl - 0.17 - i * 0.16; r = order[n]
        ax.plot([r, r, hi + 0.1], [yl, y, y], color="black", lw=0.6)
        ax.text(hi + 0.15, y, f"{n} ({num(r)})", ha="left", va="center", fontsize=8)
    vals = order.values; cl = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd: j += 1
        if j > i and not any(a <= i and j <= b for a, b in cl): cl.append((i, j))
    for m, (a, b) in enumerate(cl):
        yy = yl - 0.07 - m * 0.04
        ax.plot([vals[a] - 0.04, vals[b] + 0.04], [yy, yy], color="black", lw=2.2, solid_capstyle="round")


def fig_benchmark(root):
    runs = pd.read_csv(os.path.join(root, "data", "table_benchmark_runs.csv"))
    f1 = runs[(runs.features == "F1 asymmetry indicators") & runs.shock.isin(["S1", "S2"])]
    piv = f1.pivot_table(index=["shock", "delta", "rep"], columns="detector", values="roc_auc")
    ranks = piv.rank(axis=1, ascending=False).mean()
    ranks.index = [c.replace("MAD z-score (eta only)", "MAD (η only)").replace("Robust Mahalanobis (MCD)", "MCD")
                   .replace("PCA reconstruction", "PCA").replace("Rank ensemble", "Ensemble") for c in ranks.index]
    k, N = piv.shape[1], piv.shape[0]
    q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}[k]   # Demšar (2006), Table 5
    cd = q05 * np.sqrt(k * (k + 1) / (6 * N))
    fig = plt.figure(figsize=(W, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.3], hspace=0.38, wspace=0.10)
    ax0 = fig.add_subplot(gs[0, :]); cd_diagram(ax0, ranks, cd)
    ax0.text(0.0, 1.06, f"Mean rank of ROC AUC, {N} blocks (S1, S2; F1); lower is better",
             transform=ax0.transAxes, ha="left", va="bottom", fontsize=9)
    letter(ax0, "a", dx=-0.035, dy=1.06)
    dets = ["kNN distance", "LOF", "Isolation Forest", "MAD z-score (eta only)"]
    col = dict(zip(dets, ["black", "#E69F00", "#009E73", "#8C8C8C"])); mk = dict(zip(dets, ["o", "s", "^", "x"]))
    lab = {"MAD z-score (eta only)": "MAD (η only)"}
    f1all = runs[runs.features == "F1 asymmetry indicators"]
    axs = [fig.add_subplot(gs[1, 0])]; axs.append(fig.add_subplot(gs[1, 1], sharey=axs[0]))
    for ax, sh, ttl, l in zip(axs, ["S1", "S2"], ["Sector antisymmetric (S1)", "Pair antisymmetric (S2)"], "bc"):
        for d in dets:
            g = f1all[(f1all.shock == sh) & (f1all.detector == d)].groupby("delta").roc_auc
            ax.errorbar(g.mean().index * 100, g.mean().values, yerr=g.std().values, color=col[d], marker=mk[d], ms=3.5,
                        lw=1.4 if d == "kNN distance" else 0.9, capsize=2, label=lab.get(d, d))
        ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
        ax.set_title(ttl, loc="left"); ax.set_xlabel("Perturbation size δ (%)"); ax.set_xticks([10, 20, 30, 50])
        ax.margins(x=0.06)
        letter(ax, l, dx=-0.22 if l == "b" else -0.06)
    axs[0].set_ylabel("ROC AUC (mean ± SD)")
    axs[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 1)))
    plt.setp(axs[1].get_yticklabels(), visible=False)
    axs[1].text(52, 0.51, "chance", fontsize=8, color=GREY, ha="right", va="bottom")
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.2)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.95, bottom=0.17)
    return fig, cd, ranks


# ---------------------------------------------------------------- Figure 3: feature representations
def fig_features(root):
    runs = pd.read_csv(os.path.join(root, "data", "table_benchmark_runs.csv"))
    kn = runs[runs.detector == "kNN distance"]
    FS = ["F1 asymmetry indicators", "F2 antisymmetric component", "F3 raw flows"]
    fcol = dict(zip(FS, ["black", "#0072B2", "#E69F00"])); fmk = dict(zip(FS, ["o", "s", "^"]))
    flab = dict(zip(FS, ["F1: η, AI, LA", "F2: entries of K", "F3: log raw flows"]))
    ttl = {"S1": "Sector antisymmetric (S1)", "S2": "Pair antisymmetric (S2)",
           "S3": "Pair symmetric, control (S3)", "S4": "Uniform scaling, control (S4)"}
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.6), sharex=True, sharey=True)
    for ax, sh, l in zip(axs.ravel(), ["S1", "S2", "S3", "S4"], "abcd"):
        for fs in FS:
            g = kn[(kn.shock == sh) & (kn.features == fs)].groupby("delta").roc_auc
            ax.errorbar(g.mean().index * 100, g.mean().values, yerr=g.std().values, color=fcol[fs], marker=fmk[fs],
                        ms=3.5, lw=1.1, capsize=2, label=flab[fs])
        ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
        ax.set_title(ttl[sh], loc="left"); ax.set_xticks([10, 20, 30, 50]); ax.margins(x=0.06)
        letter(ax, l, dx=-0.20 if l in "ac" else -0.08)
    for ax in axs[1]: ax.set_xlabel("Perturbation size δ (%)")
    for ax in axs[:, 0]:
        ax.set_ylabel("ROC AUC, kNN")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 1)))
    h, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.94, bottom=0.17, hspace=0.32, wspace=0.10)
    return fig


# ---------------------------------------------------------------- Figure 4: eta vs group envelopes
def fig_eta(root):
    p = pd.read_csv(os.path.join(root, "data", "panel_with_anomaly_flags.csv"))
    S = json.load(open(os.path.join(root, "data", "summary_results.json"), encoding="utf-8"))
    kaz = p[p.country == "KAZ"].set_index("year").eta
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.5), sharey=True)
    for ax, members, name, colr, l in [(axs[0], REF, "reference", "#0072B2", "a"),
                                       (axs[1], RES, "resource-based", "#E69F00", "b")]:
        pv = p[p.country.isin(members)].pivot(index="year", columns="country", values="eta")
        for yr0, yr1 in [(2009, 2009), (2014, 2015), (2020, 2020)]:
            ax.axvspan(yr0 - 0.5, yr1 + 0.5, color="0.92", lw=0, zorder=0)
        ax.fill_between(pv.index, pv.min(axis=1), pv.max(axis=1), color=colr, alpha=0.22, lw=0)
        ax.plot(pv.index, pv.median(axis=1), color=colr, lw=1.3, ls="--")
        ax.plot(kaz.index, kaz.values, color="black", lw=1.6, marker="o", ms=2.2, zorder=4)
        for seg in S["kaz_regimes"]:
            ax.plot([seg["from"] - 0.4, seg["to"] + 0.4], [seg["mean_eta"]] * 2, color="#CC0000", lw=1.2, zorder=3)
        ax.set_title(f"vs {name} economies", loc="left"); ax.set_xlabel("Year"); ax.margins(x=0.02)
        ax.set_xticks([1995, 2005, 2015, 2022])
        letter(ax, l, dx=-0.20 if l == "a" else -0.07)
    axs[0].set_ylabel(r"Global asymmetry index $\eta$")
    axs[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 2)))
    L = matplotlib.lines.Line2D
    hh = [L([], [], color="black", lw=1.6, marker="o", ms=2.2), L([], [], color="#CC0000", lw=1.2),
          Patch(color="0.92", lw=0),
          Patch(color="#0072B2", alpha=0.22, lw=0), L([], [], color="#0072B2", lw=1.3, ls="--"),
          Patch(color="#E69F00", alpha=0.22, lw=0), L([], [], color="#E69F00", lw=1.3, ls="--")]
    ll = ["Kazakhstan", "Kazakhstan regime mean", "Disruption periods",
          "Reference range (6)", "Reference median", "Resource-based range (5)", "Resource-based median"]
    fig.legend(hh, ll, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.93, bottom=0.31, wspace=0.08)
    return fig


# ---------------------------------------------------------------- Figure 5: AI heatmap
def fig_ai(root):
    p = pd.read_csv(os.path.join(root, "data", "panel_with_anomaly_flags.csv"))
    kaz = p[p.country == "KAZ"].sort_values("year")
    years = list(kaz.year)
    M = kaz[[f"AI_{s}" for s in SECTORS]].values.T; vm = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(W, 2.6))
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest")
    ax.set_yticks(range(7)); ax.set_yticklabels([SECTOR_NAME[s] for s in SECTORS])
    ax.set_xticks(range(0, len(years), 3)); ax.set_xticklabels(years[::3]); ax.set_xlabel("Year")
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("AI = (Sell − Buy)/(Sell + Buy)")
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 1)))
    fig.subplots_adjust(left=0.19, right=0.93, top=0.97, bottom=0.18)
    return fig


# ---------------------------------------------------------------- Figure 6: K matrices
def fig_k(root):
    Ks = {y: kaz_K(root, y)[2] for y in (1995, 2022)}
    KMAX = max(np.abs(K).max() for K in Ks.values())
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.55))
    for ax, (y, K), l in zip(axs, Ks.items(), "ab"):
        im = ax.imshow(K, cmap="RdBu_r", vmin=-KMAX, vmax=KMAX)
        ax.set_xticks(range(7)); ax.set_xticklabels(SECTORS, rotation=90)
        ax.set_yticks(range(7)); ax.set_yticklabels(SECTORS if l == "a" else []); ax.set_title(f"Kazakhstan, {y}", loc="left")
        ax.set_xlabel("Buying sector j"); ax.tick_params(length=2)
        for i in range(7):
            for j in range(7):
                if i != j:
                    ax.text(j, i, num(K[i, j]), ha="center", va="center", fontsize=8,
                            color="white" if abs(K[i, j]) > 0.55 * KMAX else "black")
        for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.6)
        letter(ax, l, dx=-0.30 if l == "a" else -0.07, dy=1.04)
    axs[0].set_ylabel("Selling sector i")
    cax = fig.add_axes([0.40, 0.07, 0.45, 0.025])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    fig.text(0.38, 0.082, r"$k_{ij}\,/\,\|\tilde Z\|_F$", ha="right", va="center", fontsize=9)
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 1)))
    fig.subplots_adjust(left=0.15, right=0.995, top=0.93, bottom=0.29, wspace=0.05)
    return fig


# ---------------------------------------------------------------- Figure 7: anomaly map
def fig_anomaly_map(root):
    p = pd.read_csv(os.path.join(root, "data", "panel_with_anomaly_flags.csv"))
    years = sorted(p.year.unique())
    F = p.pivot(index="country", columns="year", values="consensus_frequency").reindex(COUNTRY_ORDER)
    C = p.pivot(index="country", columns="year", values="consensus_anomaly").reindex(COUNTRY_ORDER)
    Pq = p.pivot(index="country", columns="year", values="pooled_consensus").reindex(COUNTRY_ORDER)
    fig, ax = plt.subplots(figsize=(W, 3.5))
    im = ax.imshow(F.values, aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    yi, xi = np.where(C.values == 1)
    ax.scatter(xi, yi, s=16, marker="o", facecolors="none", edgecolors="#D62728", lw=1.0, label="Consensus anomaly (main)")
    yi, xi = np.where(Pq.values == 1)
    ax.scatter(xi, yi, s=12, marker="^", facecolors="#0072B2", edgecolors="white", lw=0.4, label="Consensus, pooled scaling")
    ax.set_yticks(range(len(COUNTRY_ORDER))); ax.set_yticklabels(COUNTRY_ORDER)
    ax.set_xticks(range(0, len(years), 3)); ax.set_xticklabels(years[::3]); ax.set_xlabel("Year")
    for yline in (0.5, 6.5): ax.axhline(yline, color="white", lw=2.0)
    ax.text(len(years) - 0.2, 3.5, "reference", rotation=-90, va="center", ha="left", fontsize=8, color=GREY)
    ax.text(len(years) - 0.2, 9, "resource", rotation=-90, va="center", ha="left", fontsize=8, color=GREY)
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.07, fraction=0.04)
    cb.set_label("Share of 640 configurations")
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 1)))
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2)
    fig.subplots_adjust(left=0.09, right=0.86, top=0.97, bottom=0.25)
    return fig


# ---------------------------------------------------------------- Figure 8: detectability theory vs observation
def fig_detectability(root):
    D1 = json.load(open(os.path.join(root, "data", "detectability_check.json"), encoding="utf-8"))
    D2 = json.load(open(os.path.join(root, "data", "detectability_check2.json"), encoding="utf-8"))
    x = [100 * d for d in DELTAS]; g = lambda dct: [dct[str(d)] for d in DELTAS]
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw=dict(width_ratios=[1.2, 1]))
    a = axs[0]
    a.plot(x, g(D1["normal"]), color="black", ls="--", lw=1.1, label="Theorem 1")
    a.plot(x, g(D1["emp"]), color="black", marker="o", ms=3.5, lw=0, label="Sector known, observed")
    a.plot(x, g(D2["theorem2"]["theory_blind"]), color="#E69F00", ls="--", lw=1.1, label="Theorem 2")
    a.plot(x, g(D2["theorem2"]["emp_blind"]), color="#E69F00", marker="^", ms=3.5, lw=0, label="Sector unknown, observed")
    a.plot(x, g(D1["knn_benchmark"]), color="#0072B2", marker="s", ms=3.5, lw=1.3, label="kNN on F1")
    a.axhline(0.5, color="0.6", lw=0.7, ls=":")
    a.set_xticks(x); a.set_xlabel("Shock size δ (%)"); a.set_ylabel("ROC AUC"); a.margins(x=0.06)
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 1)))
    a.legend(loc="lower right", fontsize=8, handlelength=1.8); letter(a, "a", dx=-0.22)
    b = axs[1]; ns = [14, 28, 56, 112]
    cols = ["black", "#0072B2", "#E69F00", "#009E73", "#CC79A7"]; mks = ["o", "s", "^", "D", "v"]
    labs = {"delta=0.1": "δ = 0.1", "delta=0.2": "δ = 0.2", "phi/sd=0.5": "φ/σ = 0.5", "phi/sd=1.0": "φ/σ = 1", "phi/sd=2.0": "φ/σ = 2"}
    for (k, v), c, m in zip(D2["theorem3"].items(), cols, mks):
        b.plot(ns, [-v[f"bias_pred_n{n}"] for n in ns], color=c, lw=1.0)
        b.plot(ns, [-v[f"bias_mc_n{n}"] for n in ns], color=c, marker=m, ms=3.5, lw=0, label=labs.get(k, k))
    ref = np.array(ns, float); b.plot(ref, 0.02 * 14 / ref, color="0.5", ls=":", lw=0.9)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xticks(ns); b.set_xticklabels([str(n) for n in ns])
    b.minorticks_off(); b.set_xlabel("Number of years n"); b.set_ylabel("−bias of the AUC")
    b.legend(loc="lower left", fontsize=8, handletextpad=0.2, borderaxespad=0.2, ncol=1); letter(b, "b", dx=-0.28)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.16, top=0.94, wspace=0.36)
    return fig


NAMES = {"workflow": "Figure_workflow.png", "benchmark": "Figure_detector_benchmark.png",
         "features": "Figure_feature_representations.png", "eta": "Figure_eta_groups.png",
         "ai": "Figure_KAZ_AI_heatmap.png", "k": "Figure_KAZ_K_matrix.png", "anomaly": "Figure_anomaly_map.png",
         "detect": "Figure_detectability.png"}


def main(root, keep=False):
    plt.rcParams.update(STYLE)
    fdir = os.path.join(root, "figures"); os.makedirs(fdir, exist_ok=True)
    fb, cd, ranks = fig_benchmark(root)
    figs = {"workflow": fig_workflow(root), "benchmark": fb, "features": fig_features(root), "eta": fig_eta(root),
            "ai": fig_ai(root), "k": fig_k(root), "anomaly": fig_anomaly_map(root),
            "detect": fig_detectability(root)}
    for k, f in figs.items():
        f.savefig(os.path.join(fdir, NAMES[k]), dpi=DPI)          # fixed canvas: printed width is exactly 5.47 in
    json.dump({"critical_difference": cd, "mean_ranks": ranks.round(3).to_dict(), "font": FONT},
              open(os.path.join(root, "data", "benchmark_cd.json"), "w"), indent=2)
    if not keep:
        for f in figs.values(): plt.close(f)
    return figs, cd, ranks


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(os.path.join(here, "..")))
