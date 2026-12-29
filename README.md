# Detectability of Inter-Industry Imbalances: Symmetry-Based Features and Unsupervised Anomaly Detection

Code, results and figures for the article

> Adalbek, A.; Kerimkhulle, S.; et al. *Symmetry-Based Features and Unsupervised Machine Learning for Detecting Inter-Industry Imbalances: A Perturbation-Validated Approach with Evidence from Kazakhstan.* Submitted to *Mathematics* (MDPI), 2027.

The flow matrix Z of each economy (7 sectors, OECD Input–Output Tables 2025, 1995–2022, 12 economies) is split into a symmetric part S and an antisymmetric part K. Bounded, scale-invariant asymmetry features (η, AI, LA) are computed, six unsupervised detectors (kNN, LOF, Isolation Forest, MCD, PCA, rank ensemble) are compared on injected perturbations with known answers, and three theorems on the detection probability (ROC AUC) are checked numerically on the panel.

An extension repeats the analysis on the full 50-industry tables of all 80 economies: it identifies four platform-intensive digital industries (J62_63, N, M, K) from the flow matrices and the OECD taxonomy of digital-intensive sectors, finds the most symmetric industries with row norm ‖q_s·‖₁ < 1 in each economy, aggregates each economy into a five-sector matrix (the four platform-intensive digital industries and the rest of the economy), and regulates its antisymmetric part K for Kazakhstan toward an etalon of ten advanced digital economies (minimum-norm rescaling, Proposition 7), with the resulting price effects.

## Repository contents

| Folder | Contents |
|---|---|
| `code/` | Python scripts (see the run order below) |
| `data/` | Result tables (`table_*.csv`), panels of indicators, JSON summaries and `run_metadata.json` (package versions, seed, SHA-256 of the input file) |
| `figures/` | Figures 1–8 of the article (600 dpi PNG); `figures/extension/` holds Figures 9–13 |

## Input data

The scripts read the OECD Input–Output Tables, 2025 edition, total (TTL) flows: the file `IOTs_TTL.zip` from the [OECD Input–Output Tables](https://www.oecd.org/en/data/datasets/input-output-tables.html) page. Put it at `data/ICIO2025/IOTs_TTL.zip`. The file used for the article has

```
SHA-256 2ab6a8db08f7e532e8468fed44cf8b9c7a73894ed75e10dad36ed1e1fa0096c4
```

The seven-sector panel derived from these tables is published separately: Kerimkhulle, S.; Adalbek, A. OECD seven-sector input–output panel, Zenodo, https://doi.org/10.5281/zenodo.24622755 (version 2.0.1).

## Run order

```bash
pip install -r requirements.txt
python code/symmetry_imbalance_analysis.py   # features, detectors, anomalies, change points, stability, data checks
python code/symmetry_ml_benchmark.py         # detector benchmark with injected perturbations (S1–S4), localisation
python code/robustness_extension.py          # S5–S6, alternative scaling, edge years, BH correction, external flags
python code/math_checks.py                   # numerical checks of Propositions 1–5
python code/detectability_check.py           # Theorem 1 (sector known) against the panel
python code/detectability_check2.py          # Theorem 2 (sector unknown) and Theorem 3 (estimated median)
python code/make_figures.py                  # Figures 1–8
python code/extension_50x80.py               # 50 industries × 80 economies: platform-intensive digital industries, symmetric industries, etalon, regulation of K for Kazakhstan, Figures 9–13 (data/ext_*)
```

All random draws use seed 42. `robustness_extension.py` reads `data/zenodo_validation_report.csv`, the validation report of the Zenodo dataset. The versions used for the article are listed in `data/run_metadata.json`.

## Funding

This research was funded by the Science Committee of the Ministry of Science and Higher Education of the Republic of Kazakhstan, grant number AP26196337.

## Licence

Code: MIT licence (see `LICENSE`). Result tables and figures: CC BY 4.0. The OECD tables themselves are not included and remain under the OECD's terms.
