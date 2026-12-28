"""Numerical checks of Propositions 1-5 (Section 2.4) on all 336 OECD country-year tables.

Each proposition is verified to machine precision on the real data; the script also reports the
within-country dispersion of the AI 'rapidity' theta = artanh(AI), which sets the detectability of the
sector antisymmetric shock S1 (Proposition 4).
Run:  python math_checks.py   (from the code/ folder)
Writes ../data/math_checks.json
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import symmetry_imbalance_analysis as base   # noqa: E402

DELTAS = (0.1, 0.2, 0.3, 0.5)


def parts(Z):
    Zt = Z - np.diag(np.diag(Z))
    S = 0.5 * (Zt + Zt.T); K = 0.5 * (Zt - Zt.T)
    return Zt, S, K


def eta_of(Z):
    Zt, S, K = parts(Z)
    return np.linalg.norm(K) / np.linalg.norm(Zt)


def ai_of(Z):
    Zt = Z - np.diag(np.diag(Z))
    sell, buy = Zt.sum(1), Zt.sum(0)
    return (sell - buy) / (sell + buy)


def f1_f2(Z, x):
    r, Kn = base.indicators(Z, x)
    iu = np.triu_indices(7, 1)
    return np.array([r[c] for c in base.FEATURES]), Kn[iu], r["eta"]


def s1(Z, s, d):
    Z = Z.copy(); d0 = Z[s, s]
    Z[s, :] *= (1 + d); Z[:, s] *= (1 - d); Z[s, s] = d0
    return Z


def main():
    raw, _ = base.read_zip(base.DEFAULT_ZIP)
    keys = sorted(raw)
    err = {k: 0.0 for k in ["P1_orth", "P1_pyth", "P1_f2norm", "P2_scale_F1", "P2_scale_F2",
                            "P2_perm_eta", "P2_perm_AI", "P3_sellbuy", "P3_AI_ratio", "P4_K", "P4_S", "P4_prod",
                            "P4_AI", "P5_S3_K", "P5_S3_radial", "P5_S2_S"]}
    ai_max = 0.0; eta_max = 0.0; bound_viol = 0; bound_ratio = []
    rng = np.random.default_rng(1)
    theta = []
    for key in keys:
        Z, x = raw[key]
        Zt, S, K = parts(Z)
        nZ = np.linalg.norm(Zt); eta = np.linalg.norm(K) / nZ; sig = np.linalg.norm(S) / nZ
        f1, f2, _ = f1_f2(Z, x)
        err["P1_orth"] = max(err["P1_orth"], abs((S * K).sum()) / nZ ** 2)
        err["P1_pyth"] = max(err["P1_pyth"], abs(eta ** 2 + sig ** 2 - 1))
        err["P1_f2norm"] = max(err["P1_f2norm"], abs(np.linalg.norm(f2) - eta / np.sqrt(2)))
        # P2: scale invariance and permutation equivariance
        c = 3.7
        g1, g2, _ = f1_f2(c * Z, c * x)
        err["P2_scale_F1"] = max(err["P2_scale_F1"], np.abs(g1 - f1).max())
        err["P2_scale_F2"] = max(err["P2_scale_F2"], np.abs(g2 - f2).max())
        p = rng.permutation(7); Zp = Z[np.ix_(p, p)]
        err["P2_perm_eta"] = max(err["P2_perm_eta"], abs(eta_of(Zp) - eta))
        err["P2_perm_AI"] = max(err["P2_perm_AI"], np.abs(ai_of(Zp) - ai_of(Z)[p]).max())
        # P3
        sell, buy = Zt.sum(1), Zt.sum(0)
        err["P3_sellbuy"] = max(err["P3_sellbuy"], np.abs(sell - buy - 2 * K.sum(1)).max() / nZ)
        err["P3_AI_ratio"] = max(err["P3_AI_ratio"], np.abs(ai_of(Z) - K.sum(1) / S.sum(1)).max())
        eta_max = max(eta_max, eta)
        ai = ai_of(Z); ai_max = max(ai_max, np.abs(ai).max()); theta.append(np.arctanh(ai))
        # P4: sector antisymmetric shock = scaled hyperbolic rotation of each (s_sj, k_sj)
        for d in DELTAS:
            for s in range(7):
                Z1 = s1(Z, s, d); _, S1_, K1_ = parts(Z1)
                off = [j for j in range(7) if j != s]
                err["P4_K"] = max(err["P4_K"], np.abs(K1_[s, off] - (K[s, off] + d * S[s, off])).max() / nZ)
                err["P4_S"] = max(err["P4_S"], np.abs(S1_[s, off] - (S[s, off] + d * K[s, off])).max() / nZ)
                prod0 = S[s, off] ** 2 - K[s, off] ** 2; prod1 = S1_[s, off] ** 2 - K1_[s, off] ** 2
                err["P4_prod"] = max(err["P4_prod"], np.abs(prod1 - (1 - d ** 2) * prod0).max() / nZ ** 2)
                err["P4_AI"] = max(err["P4_AI"], abs(ai_of(Z1)[s] - (ai[s] + d) / (1 + d * ai[s])))
                # P5 bound on eta for this perturbation
                E = Z1 - Z; E = E - np.diag(np.diag(E))
                lhs = abs(eta_of(Z1) - eta)
                rhs = (1 + eta) * np.linalg.norm(E) / np.linalg.norm(Zt + E)
                bound_viol += lhs > rhs + 1e-12; bound_ratio.append(lhs / rhs)
        # S3 symmetric pair and S2 antisymmetric pair
        i, j = 0, 3; a = 0.3 * 0.5 * (Zt[i, j] + Zt[j, i])
        Z3 = Z.copy(); Z3[i, j] += a; Z3[j, i] += a
        Zt3, S3_, K3_ = parts(Z3)
        err["P5_S3_K"] = max(err["P5_S3_K"], np.abs(K3_ - K).max() / nZ)
        _, h2, _ = f1_f2(Z3, x)
        err["P5_S3_radial"] = max(err["P5_S3_radial"], np.abs(h2 - f2 * nZ / np.linalg.norm(Zt3)).max())
        Z2 = Z.copy(); Z2[i, j] -= a; Z2[j, i] += a
        _, S2_, _ = parts(Z2)
        err["P5_S2_S"] = max(err["P5_S2_S"], np.abs(S2_ - S).max() / nZ)
    th = pd.DataFrame(np.vstack(theta), columns=base.SECTOR_ORDER)
    th["country"] = [k[0] for k in keys]
    iqr = th.groupby("country")[base.SECTOR_ORDER].agg(lambda v: v.quantile(.75) - v.quantile(.25))
    out = {"max_abs_errors": {k: float(v) for k, v in err.items()},
           "max_abs_AI": float(ai_max), "max_eta": float(eta_max), "eta_upper_bound": float(1 / np.sqrt(2)),
           "P5_bound_violations": int(bound_viol),
           "P5_ratio_median": float(np.median(bound_ratio)), "P5_ratio_max": float(np.max(bound_ratio)),
           "theta_within_country_IQR_median": float(np.median(iqr.values)),
           "theta_within_country_IQR_q90": float(np.quantile(iqr.values, 0.9)),
           "rapidity_shift": {str(d): float(np.arctanh(d)) for d in DELTAS},
           "shift_over_IQR": {str(d): float(np.arctanh(d) / np.median(iqr.values)) for d in DELTAS},
           "n_tables": len(keys)}
    with open(os.path.join(HERE, "..", "data", "math_checks.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
