#!/usr/bin/env python3
"""Cross-simulation statistical synthesis & Bayesian/MCMC identifiability for PC-10924.

Homogenizes isolated z=0 dwarf catalogs across major cosmological zoom-in suites
to M_200c, keeps non-z=0 runs (SIRIUS t=1.2 Gyr, EDGE z=0.9/0.6) strictly separated,
runs censored Tobit likelihood for LYRA dark halos, DerSimonian-Laird random-effects
meta-analysis across suites, RIGEL reionization-mass regression, EDGE1 vs EDGE2 RHD
paired comparison, and seeded MCMC demonstration of the (alpha, b9, sigma) degeneracy.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, special, stats

from analytic_theorems import mvir_bn98_to_m200c, nfw_mass_convert

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fit_ols_line(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """OLS fit y = a*x + b (x centered at 9.0 for M200c=1e9)."""
    xc = x - 9.0
    n = len(x)
    xbar = float(np.mean(xc))
    ybar = float(np.mean(y))
    sxx = float(np.sum((xc - xbar) ** 2))
    sxy = float(np.sum((xc - xbar) * (y - ybar)))
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept_9 = ybar - slope * xbar
    resid = y - (intercept_9 + slope * xc)
    sigma_mle = float(np.sqrt(np.sum(resid ** 2) / n))
    sigma_unbiased = float(np.sqrt(np.sum(resid ** 2) / max(1, n - 2)))
    se_b9 = sigma_unbiased * math.sqrt(1.0 / n + xbar ** 2 / sxx) if sxx > 0 else sigma_unbiased / math.sqrt(n)
    se_slope = sigma_unbiased / math.sqrt(sxx) if sxx > 0 else float("nan")
    ss_tot = float(np.sum((y - ybar) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    return {
        "n": int(n),
        "b9_log10Mstar_at_1e9": round(intercept_9, 4),
        "se_b9_dex": round(se_b9, 4),
        "slope_alpha": round(slope, 4),
        "se_slope": round(se_slope, 4) if math.isfinite(se_slope) else None,
        "sigma_resid_unbiased_dex": round(sigma_unbiased, 4),
        "sigma_resid_mle_dex": round(sigma_mle, 4),
        "r_squared": round(r2, 4),
        "log10M200c_min": round(float(np.min(x)), 4),
        "log10M200c_max": round(float(np.max(x)), 4),
    }


def fit_tobit_left_censored(x: np.ndarray, y: np.ndarray, is_dark: np.ndarray,
                            y_cens: float = 2.0) -> dict[str, float]:
    """Left-censored Gaussian (Tobit) MLE for y = b9 + alpha*(x-9) + N(0, sigma^2)."""
    xc = x - 9.0
    lum = ~is_dark

    def nll(theta: np.ndarray) -> float:
        alpha, b9, log_sig = theta
        sig = math.exp(log_sig)
        if sig < 0.01 or sig > 5.0:
            return 1e12
        mu_l = b9 + alpha * xc[lum]
        ll_l = np.sum(-0.5 * math.log(2.0 * math.pi) - log_sig - 0.5 * ((y[lum] - mu_l) / sig) ** 2)
        if np.any(is_dark):
            mu_d = b9 + alpha * xc[is_dark]
            z = (y_cens - mu_d) / sig
            # log Phi(z) stably
            ll_d = np.sum(stats.norm.logcdf(z))
        else:
            ll_d = 0.0
        return -(float(ll_l) + float(ll_d))

    res = optimize.minimize(nll, x0=np.array([1.8, 5.0, math.log(0.6)]), method="Nelder-Mead",
                            options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 5000})
    alpha, b9, log_sig = res.x
    return {
        "n_total": int(len(x)),
        "n_luminous": int(np.sum(lum)),
        "n_dark": int(np.sum(is_dark)),
        "y_cens_log10Msun": y_cens,
        "alpha_tobit": round(float(alpha), 4),
        "b9_tobit": round(float(b9), 4),
        "sigma_tobit_dex": round(math.exp(float(log_sig)), 4),
        "nll": round(float(res.fun), 4),
    }


def fit_logistic_occupation(logM: np.ndarray, occupied: np.ndarray) -> dict[str, float]:
    """MLE fit f_occ(m) = 0.5 * [1 + erf((m - m50)/(sqrt(2)*sigma_occ))]."""
    def nll(theta: np.ndarray) -> float:
        m50, log_sig = theta
        sig = math.exp(log_sig)
        if sig < 0.01 or sig > 3.0 or m50 < 5.0 or m50 > 11.0:
            return 1e12
        p = 0.5 * (1.0 + special.erf((logM - m50) / (math.sqrt(2.0) * sig)))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return -float(np.sum(occupied * np.log(p) + (1.0 - occupied) * np.log(1.0 - p)))

    res = optimize.minimize(nll, x0=np.array([8.0, math.log(0.3)]), method="Nelder-Mead",
                            options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 5000})
    m50, log_sig = res.x
    return {
        "log10_M50_Msun": round(float(m50), 4),
        "sigma_occ_dex": round(math.exp(float(log_sig)), 4),
        "n_halos": int(len(logM)),
        "n_occ": int(np.sum(occupied)),
        "nll": round(float(res.fun), 4),
    }


def dersimonian_laird(vals: np.ndarray, ses: np.ndarray) -> dict[str, Any]:
    """Random-effects DerSimonian-Laird meta-analysis across simulation suites."""
    w_fe = 1.0 / (ses ** 2)
    mu_fe = float(np.sum(w_fe * vals) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (vals - mu_fe) ** 2))
    k = len(vals)
    df = k - 1
    p_Q = float(1.0 - stats.chi2.cdf(Q, df)) if df > 0 else 1.0
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1.0 / (ses ** 2 + tau2)
    mu_re = float(np.sum(w_re * vals) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    I2 = max(0.0, (Q - df) / Q) if Q > 0 else 0.0
    return {
        "k_suites": int(k),
        "mu_fixed_dex": round(mu_fe, 4),
        "se_fixed_dex": round(math.sqrt(1.0 / float(np.sum(w_fe))), 4),
        "mu_random_dex": round(mu_re, 4),
        "se_random_dex": round(se_re, 4),
        "tau_between_suite_dex": round(math.sqrt(tau2), 4),
        "Q_stat": round(Q, 3),
        "df": int(df),
        "p_heterogeneity": float(f"{p_Q:.3e}"),
        "I2_percent": round(100.0 * I2, 2),
    }


def run_mcmc_degeneracy_demo() -> dict[str, Any]:
    """Deterministic RW-Metropolis MCMC showing SMF-only vs SMF+direct (alpha, b9, sigma) degeneracy."""
    rng = np.random.default_rng(10924)
    # Synthetic truth mimicking isolated UFDs at M200c in [10^8.2, 10^9.8]
    alpha_t, b9_t, sig_t, eta = 2.0, 4.5, 0.55, 0.90
    ln10 = math.log(10.0)
    # 12 SMF bins on y in [2.5, 5.5]
    y_mid = np.linspace(2.625, 5.375, 12)
    raw = np.exp(-(eta * ln10 / alpha_t) * (y_mid - b9_t))
    lam_true = 200.0 * raw / np.sum(raw)
    counts = rng.poisson(lam_true)
    # Also draw N=40 isolated UFDs with halo-mass measurement error sigma_m = 0.20 dex
    m_true = rng.uniform(8.2, 9.8, size=40)
    y_obs = b9_t + alpha_t * (m_true - 9.0) + rng.normal(0.0, sig_t, size=40)
    m_obs = m_true + rng.normal(0.0, 0.20, size=40)
    # Fixed normalization constant for SMF at y_ref=4.0:
    log_norm_true = math.log(np.sum(lam_true)) - math.log(
        np.sum(np.exp(-(eta * ln10 / alpha_t) * (y_mid - b9_t) + 0.5 * (eta * ln10 / alpha_t) ** 2 * sig_t ** 2))
    )

    def log_post(th: np.ndarray, use_direct: bool) -> float:
        a, b9, s = th
        if not (0.5 < a < 5.0 and 1.0 < b9 < 8.0 and 0.05 < s < 2.0):
            return -np.inf
        # SMF Poisson log-likelihood (fixed A = exp(log_norm_true))
        lp_smf = 0.0
        for yv, kv in zip(y_mid, counts):
            log_lam = log_norm_true - (eta * ln10 / a) * (yv - b9) + 0.5 * (eta * ln10 / a) ** 2 * s ** 2
            lam = math.exp(min(30.0, log_lam))
            lp_smf += kv * log_lam - lam
        if not use_direct:
            return lp_smf
        V = s ** 2 + (a ** 2) * (0.20 ** 2)
        resid = y_obs - (b9 + a * (m_obs - 9.0))
        lp_dir = -0.5 * float(np.sum(math.log(2.0 * math.pi * V) + (resid ** 2) / V))
        return lp_smf + lp_dir

    def sample_chain(use_direct: bool, n_steps: int = 12000, burn: int = 2000) -> dict[str, Any]:
        # 4 independent chains for split-Rhat convergence check
        step_scale = np.array([0.08, 0.14, 0.12]) if not use_direct else np.array([0.07, 0.08, 0.07])
        chains = []
        acc_tot = 0
        for c in range(4):
            cur = np.array([alpha_t, b9_t, sig_t]) + rng.normal(0.0, [0.1, 0.15, 0.1])
            cur[2] = max(0.15, cur[2])
            lp_c = log_post(cur, use_direct)
            arr = np.empty((n_steps, 3))
            acc = 0
            for t in range(n_steps):
                prop = cur + rng.normal(0.0, step_scale)
                lp_p = log_post(prop, use_direct)
                if math.isfinite(lp_p) and math.log(rng.random()) < (lp_p - lp_c):
                    cur, lp_c = prop, lp_p
                    acc += 1
                arr[t] = cur
            chains.append(arr[burn:])
            acc_tot += acc
        stacked = np.vstack(chains)
        # Compute Gelman-Rubin Rhat across 4 chains
        rhats = []
        for j in range(3):
            m_list = [ch[:, j].mean() for ch in chains]
            v_list = [ch[:, j].var(ddof=1) for ch in chains]
            W = float(np.mean(v_list))
            n_c = len(chains[0])
            B = float(n_c * np.var(m_list, ddof=1))
            var_hat = ((n_c - 1) / n_c) * W + (1 / n_c) * B
            rhats.append(round(math.sqrt(var_hat / W), 4) if W > 0 else 1.0)
        corr = np.corrcoef(stacked.T)
        return {
            "accept_rate": round(acc_tot / (4 * n_steps), 4),
            "rhat_alpha_b9_sigma": rhats,
            "mean": [round(float(x), 4) for x in stacked.mean(axis=0)],
            "std": [round(float(x), 4) for x in stacked.std(axis=0)],
            "p16_p50_p84_sigma": [round(float(x), 4) for x in np.percentile(stacked[:, 2], [16, 50, 84])],
            "corr_b9_sigma": round(float(corr[1, 2]), 4),
            "corr_alpha_sigma": round(float(corr[0, 2]), 4),
        }

    smf_only = sample_chain(use_direct=False)
    smf_plus_40 = sample_chain(use_direct=True)
    return {
        "truth": {"alpha": alpha_t, "b9": b9_t, "sigma": sig_t, "eta": eta},
        "smf_total_counts": int(np.sum(counts)),
        "smf_only": smf_only,
        "smf_plus_40_direct_ufds": smf_plus_40,
    }


def run_all() -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. LYRA 2025 (2511.21824): deduplicated 63 unique halos, explicit M200c at z=0
    lyra_raw = load_csv("lyra_2025_halos.csv")
    lyra_u = [r for r in lyra_raw if r["is_duplicate_row"] == "0"]
    m_lyra = np.array([math.log10(float(r["M200c_Msun"])) for r in lyra_u])
    ms_s = np.array([float(r["Mstar_strongLWB_Msun"]) for r in lyra_u])
    ms_w = np.array([float(r["Mstar_weakLWB_Msun"]) for r in lyra_u])

    lum_s = ms_s > 0
    lum_w = ms_w > 0
    y_s = np.where(lum_s, np.log10(np.maximum(ms_s, 1.0)), 0.0)
    y_w = np.where(lum_w, np.log10(np.maximum(ms_w, 1.0)), 0.0)
    # Focus also on M200c >= 10^8.5 Msun for direct comparison to RIGEL/EDGE/FIRE-2
    hi_s = lum_s & (m_lyra >= 8.5)
    hi_w = lum_w & (m_lyra >= 8.5)

    results["lyra_2025"] = {
        "n_printed_rows": len(lyra_raw),
        "n_unique_halos": len(lyra_u),
        "strong_LWB_luminous_all": fit_ols_line(m_lyra[lum_s], y_s[lum_s]),
        "strong_LWB_luminous_Mge8p5": fit_ols_line(m_lyra[hi_s], y_s[hi_s]),
        "strong_LWB_tobit_all": fit_tobit_left_censored(m_lyra, y_s, ~lum_s, y_cens=2.5),
        "strong_LWB_occupation": fit_logistic_occupation(m_lyra, lum_s.astype(float)),
        "weak_LWB_luminous_all": fit_ols_line(m_lyra[lum_w], y_w[lum_w]),
        "weak_LWB_luminous_Mge8p5": fit_ols_line(m_lyra[hi_w], y_w[hi_w]),
        "weak_LWB_tobit_all": fit_tobit_left_censored(m_lyra, y_w, ~lum_w, y_cens=2.5),
        "weak_LWB_occupation": fit_logistic_occupation(m_lyra, lum_w.astype(float)),
        # Paired ratio where both luminous
        "paired_both_lum_n": int(np.sum(lum_s & lum_w)),
        "paired_median_dlogMstar_weak_minus_strong": round(float(np.median(y_w[lum_s & lum_w] - y_s[lum_s & lum_w])), 4),
    }

    # 2. EDGE1 & EDGE2 (2503.03813): strictly z=0 and ONE unmodified parent run per parent halo!
    # Rey et al. (2025) Sec. 2.1 & Appendix A Table A1: 18 z=0 rows come from only 8 independent
    # parent haloes (6 paired E1+E2: 1445, 1459, 600, 605, 624, 383; 2 E2-only: 339, 261) plus
    # 10 genetically modified (GM) / stochastic re-runs of those same parents.
    edge_raw = load_csv("edge_2025_halos.csv")
    edge_z0 = [r for r in edge_raw if float(r["z_end"]) == 0.0]
    edge_z0_parents = [r for r in edge_z0 if r["is_parent_run"] == "1"]
    edge_z0_variants = [r for r in edge_z0 if r["is_parent_run"] == "0"]
    assert len(edge_z0_parents) == 8 and len(edge_z0_variants) == 10

    m_e2_par = np.array([math.log10(float(r["M200c_Msun"])) for r in edge_z0_parents])
    y_e2_par = np.array([math.log10(float(r["Mstar_E2_Msun"])) for r in edge_z0_parents])
    paired_par = [r for r in edge_z0_parents if r["Mstar_E1_Msun"] != ""]
    m_p_par = np.array([math.log10(float(r["M200c_Msun"])) for r in paired_par])
    y_e1_par = np.array([math.log10(float(r["Mstar_E1_Msun"])) for r in paired_par])
    y_e2p_par = np.array([math.log10(float(r["Mstar_E2_Msun"])) for r in paired_par])
    diff_par = y_e2p_par - y_e1_par
    q_par = m_p_par < math.log10(2.0e9)

    # Report GM / stochastic re-runs strictly separately as within-parent sensitivity shifts
    parent_map = {r["parent_halo"]: r for r in edge_z0_parents}
    variant_rows = []
    d_e2_vs_parent = []
    var_paired_diffs = []
    var_paired_masses = []
    for r in edge_z0_variants:
        pr = parent_map[r["parent_halo"]]
        dlog_m = math.log10(float(r["M200c_Msun"]) / float(pr["M200c_Msun"]))
        dlog_e2 = math.log10(float(r["Mstar_E2_Msun"]) / float(pr["Mstar_E2_Msun"]))
        dlog_e1 = (
            round(math.log10(float(r["Mstar_E1_Msun"]) / float(pr["Mstar_E1_Msun"])), 4)
            if r["Mstar_E1_Msun"] != "" and pr["Mstar_E1_Msun"] != ""
            else None
        )
        e2_minus_e1 = (
            round(math.log10(float(r["Mstar_E2_Msun"]) / float(r["Mstar_E1_Msun"])), 4)
            if r["Mstar_E1_Msun"] != ""
            else None
        )
        if e2_minus_e1 is not None:
            var_paired_diffs.append(e2_minus_e1)
            var_paired_masses.append(float(r["M200c_Msun"]))
        d_e2_vs_parent.append(dlog_e2)
        variant_rows.append({
            "object": r["object"],
            "parent_halo": r["parent_halo"],
            "dlog10_M200c_vs_parent": round(dlog_m, 4),
            "dlog10_Mstar_E1_vs_parent": dlog_e1,
            "dlog10_Mstar_E2_vs_parent": round(dlog_e2, 4),
            "dlog10_Mstar_E2_minus_E1": e2_minus_e1,
        })
    var_paired_diffs_arr = np.array(var_paired_diffs)
    var_paired_masses_arr = np.array(var_paired_masses)

    # Keep legacy all-18-row fit strictly for transparent revision-1 comparison (NOT used in meta-analysis!)
    m_e2_all = np.array([math.log10(float(r["M200c_Msun"])) for r in edge_z0])
    y_e2_all = np.array([math.log10(float(r["Mstar_E2_Msun"])) for r in edge_z0])
    paired_all = [r for r in edge_z0 if r["Mstar_E1_Msun"] != ""]
    m_p_all = np.array([math.log10(float(r["M200c_Msun"])) for r in paired_all])
    y_e1_all = np.array([math.log10(float(r["Mstar_E1_Msun"])) for r in paired_all])

    results["edge_2025"] = {
        "n_z0_rows": len(edge_z0),
        "n_z0_parent_halos": len(edge_z0_parents),
        "n_z0_variants_excluded_from_fit": len(edge_z0_variants),
        "n_excluded_non_z0": len(edge_raw) - len(edge_z0),
        "edge1_z0_parents": fit_ols_line(m_p_par, y_e1_par),
        "edge2_z0_parents": fit_ols_line(m_e2_par, y_e2_par),
        "paired_parents_n": len(paired_par),
        "paired_parents_n_quenched_lt2e9": int(np.sum(q_par)),
        "paired_median_dlogMstar_E2_minus_E1_parents_all": round(float(np.median(diff_par)), 4),
        "paired_median_dlogMstar_E2_minus_E1_parents_quenched_lt2e9": round(float(np.median(diff_par[q_par])), 4),
        "paired_median_dlogMstar_E2_minus_E1_parents_gt2e9": round(float(np.median(diff_par[~q_par])), 4),
        "paired_parents_detail": [
            {
                "object": r["object"],
                "M200c_Msun": float(r["M200c_Msun"]),
                "dlog10_Mstar_E2_minus_E1": round(math.log10(float(r["Mstar_E2_Msun"]) / float(r["Mstar_E1_Msun"])), 4),
            }
            for r in paired_par
        ],
        "within_parent_gm_stochastic_shifts": {
            "note": "Reported separately from the independent parent-halo OLS fits and meta-analysis (Rey et al. 2025, Sec. 2.1 & Table A1).",
            "n_variants": len(edge_z0_variants),
            "n_paired_variants_E1_E2": len(var_paired_diffs),
            "dlog10_Mstar_E2_vs_parent_median": round(float(np.median(d_e2_vs_parent)), 4),
            "dlog10_Mstar_E2_vs_parent_range": [round(float(np.min(d_e2_vs_parent)), 4), round(float(np.max(d_e2_vs_parent)), 4)],
            "paired_variants_E2_minus_E1_median_all": round(float(np.median(var_paired_diffs_arr)), 4),
            "paired_variants_E2_minus_E1_median_lt2e9": round(float(np.median(var_paired_diffs_arr[var_paired_masses_arr < 2.0e9])), 4),
            "paired_variants_E2_minus_E1_median_gt2e9": round(float(np.median(var_paired_diffs_arr[var_paired_masses_arr >= 2.0e9])), 4),
            "variants": variant_rows,
        },
        "legacy_all_18_z0_rows_not_independent": {
            "note": "Pooled all-row fit retained solely for comparison with initial submission; NOT independent and NOT used in meta-analysis.",
            "edge1_z0_all14": fit_ols_line(m_p_all, y_e1_all),
            "edge2_z0_all18": fit_ols_line(m_e2_all, y_e2_all),
        },
    }

    # 3. RIGEL 2026 (2609.09267): 8 isolated UFDs at z=0, explicit M200c
    rigel_raw = load_csv("rigel_2026_halos.csv")
    m_rig = np.array([math.log10(float(r["M200c_Msun"])) for r in rigel_raw])
    y_rig = np.array([math.log10(float(r["Mstar_Msun"])) for r in rigel_raw])
    m_re = np.array([math.log10(float(r["M200c_reion_Msun"])) for r in rigel_raw])
    z_re = np.array([float(r["z_reion"]) for r in rigel_raw])
    rig_ols_z0 = fit_ols_line(m_rig, y_rig)
    t95_df6 = float(stats.t.ppf(0.975, df=len(rigel_raw) - 2))
    rig_ols_z0["slope_ci95_t6"] = [
        round(rig_ols_z0["slope_alpha"] - t95_df6 * rig_ols_z0["se_slope"], 4),
        round(rig_ols_z0["slope_alpha"] + t95_df6 * rig_ols_z0["se_slope"], 4),
    ]
    # External slope prior to shift RIGEL mean from log10(M200c)=8.8994 to anchor 9.0:
    # Read DarkLight fiducial slope (Kim et al. 2024/2026, arXiv:2408.15214, Table 1: alpha=1.76)
    # directly from data/published_smhm_models.csv (independent of the other 4 core suites), with
    # conservative cross-model prior uncertainty sigma_alpha = 0.80 spanning DarkLight variants
    # (1.57-1.91), Behroozi+19 (1.96), FIRE-2 W19hr (2.00), Moster+13 (2.38), Jeon+17 (2.71),
    # Munshi+21 (2.81), and EDGE2 parents (2.86).
    models_map = {r["model"]: r for r in load_csv("published_smhm_models.csv")}
    alpha_dl = float(models_map["DarkLight_fiducial"]["a_smhm"])
    sigma_alpha_prior = 0.80
    dx_rig = 9.0 - float(np.mean(m_rig))
    ybar_rig = float(np.mean(y_rig))
    se_mean_rig = float(np.std(y_rig, ddof=1) / math.sqrt(len(y_rig)))
    se_slope_contrib_rig = abs(dx_rig) * sigma_alpha_prior
    b9_rig_prior = ybar_rig + alpha_dl * dx_rig
    se_b9_rig_prior = math.sqrt(se_mean_rig ** 2 + se_slope_contrib_rig ** 2)

    # Linear regression log10 M* vs log10 M200_reion and bivariate (+ z_reion)
    X1 = np.column_stack([np.ones_like(m_re), m_re - 8.0])
    beta1 = np.linalg.lstsq(X1, y_rig, rcond=None)[0]
    res1 = y_rig - X1 @ beta1
    r2_mre = 1.0 - float(np.sum(res1 ** 2) / np.sum((y_rig - y_rig.mean()) ** 2))
    X2 = np.column_stack([np.ones_like(m_re), m_re - 8.0, z_re - 6.0])
    beta2 = np.linalg.lstsq(X2, y_rig, rcond=None)[0]
    res2 = y_rig - X2 @ beta2
    r2_biv = 1.0 - float(np.sum(res2 ** 2) / np.sum((y_rig - y_rig.mean()) ** 2))
    results["rigel_2026"] = {
        "n_halos": len(rigel_raw),
        "log10_M200c_mean": round(float(np.mean(m_rig)), 4),
        "log10_M200c_range": [round(float(np.min(m_rig)), 4), round(float(np.max(m_rig)), 4)],
        "log10_M200c_span_dex": round(float(np.max(m_rig) - np.min(m_rig)), 4),
        "log10_Mstar_median": round(float(np.median(y_rig)), 4),
        "log10_Mstar_mean": round(ybar_rig, 4),
        "log10_Mstar_std_unbiased": round(float(np.std(y_rig, ddof=1)), 4),
        "log10_Mstar_IQR_half_sig_equiv": round(float((np.percentile(y_rig, 75) - np.percentile(y_rig, 25)) / 1.3489795), 4),
        "log10_Mstar_range_dex": round(float(np.max(y_rig) - np.min(y_rig)), 4),
        "ols_vs_M200c_z0": rig_ols_z0,
        "slope_shift_to_1e9": {
            "anchor_log10M200c": 9.0,
            "delta_log10M200c": round(dx_rig, 4),
            "prior_source": "DarkLight_fiducial (Kim et al. 2024/2026, arXiv:2408.15214, Table 1); conservative cross-model sigma_alpha=0.80",
            "alpha_prior": alpha_dl,
            "sigma_alpha_prior": sigma_alpha_prior,
            "unshifted_mean_log10Mstar": round(ybar_rig, 4),
            "se_mean_only_dex": round(se_mean_rig, 4),
            "slope_shift_dex": round(alpha_dl * dx_rig, 4),
            "se_slope_contribution_dex": round(se_slope_contrib_rig, 4),
            "shifted_log10Mstar_at_1e9": round(b9_rig_prior, 4),
            "se_total_at_1e9_dex": round(se_b9_rig_prior, 4),
        },
        "ols_vs_M200c_reion": {
            "intercept_at_1e8": round(float(beta1[0]), 4),
            "slope_dlogMstar_dlogMreion": round(float(beta1[1]), 4),
            "r_squared": round(r2_mre, 4),
            "resid_std_unbiased_dex": round(float(np.sqrt(np.sum(res1 ** 2) / (len(y_rig) - 2))), 4),
        },
        "ols_vs_M200c_reion_and_zreion": {
            "intercept": round(float(beta2[0]), 4),
            "slope_logMreion": round(float(beta2[1]), 4),
            "slope_zreion": round(float(beta2[2]), 4),
            "r_squared": round(r2_biv, 4),
            "resid_std_unbiased_dex": round(float(np.sqrt(np.sum(res2 ** 2) / (len(y_rig) - 3))), 4),
        },
    }

    # 4. FIRE-2 (Wheeler+19 + Fitts+17): isolated only, convert BN98 M_vir -> M_200c!
    f2_raw = load_csv("fire2_halos.csv")
    w19_hr_iso = [r for r in f2_raw if r["suite"] == "Wheeler19_30Msun" and r["is_satellite"] == "0"]
    w19_sr_iso = [r for r in f2_raw if r["suite"] == "Wheeler19_250Msun" and r["is_satellite"] == "0"]
    f17_lum = [r for r in f2_raw if r["suite"] == "Fitts17_FIRE2" and float(r["Mstar_Msun"]) > 0]
    m_w19_raw = np.array([math.log10(float(r["Mvir_BN98_Msun"])) for r in w19_hr_iso])
    m_w19_c = np.array([math.log10(mvir_bn98_to_m200c(float(r["Mvir_BN98_Msun"]), H0=70.2, Om=0.272)[0]) for r in w19_hr_iso])
    y_w19 = np.array([math.log10(float(r["Mstar_Msun"])) for r in w19_hr_iso])
    m_f17_c = np.array([math.log10(mvir_bn98_to_m200c(float(r["Mvir_BN98_Msun"]), H0=70.2, Om=0.272)[0]) for r in f17_lum])
    y_f17 = np.array([math.log10(float(r["Mstar_Msun"])) for r in f17_lum])
    m_f2_comb = np.concatenate([m_w19_c, m_f17_c])
    y_f2_comb = np.concatenate([y_w19, y_f17])
    results["fire2"] = {
        "wheeler19_hr_iso_Mvir_raw": fit_ols_line(m_w19_raw, y_w19),
        "wheeler19_hr_iso_M200c": fit_ols_line(m_w19_c, y_w19),
        "wheeler19_hr_iso_M200c_Mle9p5": fit_ols_line(m_w19_c[m_w19_c <= 9.5], y_w19[m_w19_c <= 9.5]),
        "fitts17_lum_M200c": fit_ols_line(m_f17_c, y_f17),
        "fitts17_n_dark": sum(1 for r in f2_raw if r["suite"] == "Fitts17_FIRE2" and float(r["Mstar_Msun"]) == 0),
        "combined_W19hr_F17_M200c": fit_ols_line(m_f2_comb, y_f2_comb),
        "n_w19_sat_excluded": sum(1 for r in f2_raw if r["suite"] == "Wheeler19_30Msun" and r["is_satellite"] == "1"),
    }

    # 5. Jeon+17 (z=0, M200c) and GEAR 2018 (z=0, raw Delta_c=138.7 vs converted M200c!)
    js_raw = load_csv("jeon_sirius_halos.csv")
    jeon = [r for r in js_raw if r["suite"] == "Jeon17"]
    m_j = np.array([math.log10(float(r["M200c_Msun"])) for r in jeon])
    y_j = np.array([math.log10(float(r["Mstar_Msun"])) for r in jeon])
    sirius = [r for r in js_raw if r["suite"] == "SIRIUS26"]
    m_sir_dmo = np.array([math.log10(float(r["M200c_Msun"])) for r in sirius])
    y_sir_end = np.array([math.log10(float(r["Mstar_Msun"])) for r in sirius])
    results["jeon_2017"] = fit_ols_line(m_j, y_j)
    results["sirius_2026_non_z0_excluded_from_meta"] = {
        "note": "Simulation stopped at t=1.2 Gyr; M_200c is DMO z=0 mass. Excluded from z=0 meta-analysis.",
        "n_halos": len(sirius),
        "log10_Mstar_end_median": round(float(np.median(y_sir_end)), 4),
        "log10_Mstar_end_std_unbiased": round(float(np.std(y_sir_end, ddof=1)), 4),
        "log10_Mstar_end_range_dex": round(float(np.max(y_sir_end) - np.min(y_sir_end)), 4),
        "log10_M200c_DMO_z0_range": [round(float(np.min(m_sir_dmo)), 4), round(float(np.max(m_sir_dmo)), 4)],
    }

    gear_raw = load_csv("gear_2018_halos.csv")
    m_g_raw = np.array([math.log10(float(r["M200_tab_Msun"])) for r in gear_raw])
    y_g = np.array([math.log10(float(r["Mstar_Msun"])) for r in gear_raw])
    # Convert implied Delta_c=138.7 -> 200.0 using DM14 c200c
    m_g_conv = np.array([
        math.log10(nfw_mass_convert(float(r["M200_tab_Msun"]), 138.7, 200.0, 14.0, H0=67.3, Om=0.315)[0])
        for r in gear_raw
    ])
    results["gear_2018"] = {
        "raw_tab_M200_Delta139": fit_ols_line(m_g_raw, y_g),
        "converted_M200c_Delta200": fit_ols_line(m_g_conv, y_g),
        "ufd_subset_Mle9p3_converted": fit_ols_line(m_g_conv[m_g_conv <= 9.3], y_g[m_g_conv <= 9.3]),
        "note": "GEAR forms higher M_* (median ~5e5 Msun at 1e9 Msun) because it lacks RT/H2 suppression at the same scale as EDGE/FIRE-2/LYRA.",
    }

    # 6. DerSimonian-Laird cross-suite meta-analysis at M_200c = 10^9 Msun (strictly z=0 isolated independent parents!)
    # Use: LYRA-strong (M>=8.5), LYRA-weak (M>=8.5), EDGE1 (6 parents), EDGE2 (8 parents),
    # RIGEL (DarkLight alpha=1.76 +/- 0.80), FIRE-2 (W19hr), Jeon+17, GEAR (converted)
    suite_defs = [
        ("LYRA25_strongLWB_Mge8p5", results["lyra_2025"]["strong_LWB_luminous_Mge8p5"]["b9_log10Mstar_at_1e9"],
         results["lyra_2025"]["strong_LWB_luminous_Mge8p5"]["se_b9_dex"]),
        ("LYRA25_weakLWB_Mge8p5", results["lyra_2025"]["weak_LWB_luminous_Mge8p5"]["b9_log10Mstar_at_1e9"],
         results["lyra_2025"]["weak_LWB_luminous_Mge8p5"]["se_b9_dex"]),
        ("EDGE1_z0_parents", results["edge_2025"]["edge1_z0_parents"]["b9_log10Mstar_at_1e9"],
         results["edge_2025"]["edge1_z0_parents"]["se_b9_dex"]),
        ("EDGE2_RHD_z0_parents", results["edge_2025"]["edge2_z0_parents"]["b9_log10Mstar_at_1e9"],
         results["edge_2025"]["edge2_z0_parents"]["se_b9_dex"]),
        ("RIGEL26_z0", results["rigel_2026"]["slope_shift_to_1e9"]["shifted_log10Mstar_at_1e9"],
         results["rigel_2026"]["slope_shift_to_1e9"]["se_total_at_1e9_dex"]),
        ("FIRE2_W19hr_M200c", results["fire2"]["wheeler19_hr_iso_M200c"]["b9_log10Mstar_at_1e9"],
         results["fire2"]["wheeler19_hr_iso_M200c"]["se_b9_dex"]),
        ("Jeon17_M200c", results["jeon_2017"]["b9_log10Mstar_at_1e9"],
         results["jeon_2017"]["se_b9_dex"]),
        ("GEAR18_M200c_conv", results["gear_2018"]["converted_M200c_Delta200"]["b9_log10Mstar_at_1e9"],
         results["gear_2018"]["converted_M200c_Delta200"]["se_b9_dex"]),
    ]
    # Also compute core modern RHD/high-res subset (excluding GEAR18 which targets classical dSphs & lacks RT)
    # and excluding duplicate LYRA physics choice (using LYRA-strong + EDGE2 parents + RIGEL + FIRE2-W19 + Jeon17)
    vals_all = np.array([s[1] for s in suite_defs])
    ses_all = np.array([s[2] for s in suite_defs])
    core_names = {"LYRA25_strongLWB_Mge8p5", "EDGE2_RHD_z0_parents", "RIGEL26_z0", "FIRE2_W19hr_M200c", "Jeon17_M200c"}
    vals_core = np.array([s[1] for s in suite_defs if s[0] in core_names])
    ses_core = np.array([s[2] for s in suite_defs if s[0] in core_names])

    # Pooled slope across the other 4 independent core suites (for RIGEL sensitivity comparison)
    other4_slopes = np.array([
        results["lyra_2025"]["strong_LWB_luminous_Mge8p5"]["slope_alpha"],
        results["edge_2025"]["edge2_z0_parents"]["slope_alpha"],
        results["fire2"]["wheeler19_hr_iso_M200c"]["slope_alpha"],
        results["jeon_2017"]["slope_alpha"],
    ])
    other4_slope_ses = np.array([
        results["lyra_2025"]["strong_LWB_luminous_Mge8p5"]["se_slope"],
        results["edge_2025"]["edge2_z0_parents"]["se_slope"],
        results["fire2"]["wheeler19_hr_iso_M200c"]["se_slope"],
        results["jeon_2017"]["se_slope"],
    ])
    four_core_slopes_dl = dersimonian_laird(other4_slopes, other4_slope_ses)

    # Full RIGEL slope sensitivity sweep on the 5-suite DerSimonian-Laird headline result
    sens_cases = [
        ("unshifted_alpha_0.00", 0.0, 0.0, None, None),
        ("DarkLight_alpha_1.76_sig0.17", alpha_dl, 0.17, None, None),
        ("DarkLight_alpha_1.76_sig0.80_primary", alpha_dl, sigma_alpha_prior, None, None),
        ("legacy_alpha_1.80_no_slope_err", 1.80, 0.0, None, None),
        ("alpha_2.00_sig0.80", 2.00, 0.80, None, None),
        ("pooled_4core_alpha_DL", four_core_slopes_dl["mu_random_dex"], four_core_slopes_dl["se_random_dex"], None, None),
        ("alpha_3.00_sig0.80", 3.00, 0.80, None, None),
        ("direct_8halo_OLS", rig_ols_z0["slope_alpha"], rig_ols_z0["se_slope"],
         rig_ols_z0["b9_log10Mstar_at_1e9"], rig_ols_z0["se_b9_dex"]),
    ]
    base_4_vals = [
        results["lyra_2025"]["strong_LWB_luminous_Mge8p5"]["b9_log10Mstar_at_1e9"],
        results["edge_2025"]["edge2_z0_parents"]["b9_log10Mstar_at_1e9"],
        results["fire2"]["wheeler19_hr_iso_M200c"]["b9_log10Mstar_at_1e9"],
        results["jeon_2017"]["b9_log10Mstar_at_1e9"],
    ]
    base_4_ses = [
        results["lyra_2025"]["strong_LWB_luminous_Mge8p5"]["se_b9_dex"],
        results["edge_2025"]["edge2_z0_parents"]["se_b9_dex"],
        results["fire2"]["wheeler19_hr_iso_M200c"]["se_b9_dex"],
        results["jeon_2017"]["se_b9_dex"],
    ]
    rig_sens = []
    for cname, a_val, sa_val, b9_ov, se_ov in sens_cases:
        rb9 = round(float(ybar_rig + a_val * dx_rig), 4) if b9_ov is None else b9_ov
        rse = round(float(math.sqrt(se_mean_rig ** 2 + (dx_rig * sa_val) ** 2)), 4) if se_ov is None else se_ov
        v5 = np.array(base_4_vals[:2] + [rb9] + base_4_vals[2:])
        s5 = np.array(base_4_ses[:2] + [rse] + base_4_ses[2:])
        dl5 = dersimonian_laird(v5, s5)
        rig_sens.append({
            "case": cname,
            "alpha": round(float(a_val), 4),
            "sigma_alpha": round(float(sa_val), 4),
            "rigel_b9_log10Mstar": round(float(rb9), 4),
            "rigel_se_dex": round(float(rse), 4),
            "dl5_mu_random_dex": dl5["mu_random_dex"],
            "dl5_se_random_dex": dl5["se_random_dex"],
            "dl5_tau_between_suite_dex": dl5["tau_between_suite_dex"],
            "dl5_Q_stat": dl5["Q_stat"],
            "dl5_I2_percent": dl5["I2_percent"],
        })
    sens_mus = [x["dl5_mu_random_dex"] for x in rig_sens]

    # Within-suite intrinsic scatter summary (unbiased residual std / sample std)
    within_scatters = {
        "LYRA25_strongLWB_Mge8p5": results["lyra_2025"]["strong_LWB_luminous_Mge8p5"]["sigma_resid_unbiased_dex"],
        "LYRA25_weakLWB_Mge8p5": results["lyra_2025"]["weak_LWB_luminous_Mge8p5"]["sigma_resid_unbiased_dex"],
        "EDGE1_z0_parents": results["edge_2025"]["edge1_z0_parents"]["sigma_resid_unbiased_dex"],
        "EDGE2_RHD_z0_parents": results["edge_2025"]["edge2_z0_parents"]["sigma_resid_unbiased_dex"],
        "RIGEL26_z0": results["rigel_2026"]["log10_Mstar_std_unbiased"],
        "FIRE2_W19hr_M200c": results["fire2"]["wheeler19_hr_iso_M200c"]["sigma_resid_unbiased_dex"],
        "Jeon17_M200c": results["jeon_2017"]["sigma_resid_unbiased_dex"],
        "GEAR18_M200c_conv": results["gear_2018"]["converted_M200c_Delta200"]["sigma_resid_unbiased_dex"],
    }
    ws_core = np.array([within_scatters[nm] for nm in sorted(core_names)])

    # Evaluate published extrapolations at M_200c = 10^9 Msun
    def b13_log10_mstar(m_log10: float) -> float:
        eps, M1, a, d, g = 10.0 ** (-1.777), 10.0 ** 11.514, -1.412, 3.508, 0.316
        def f(x: float) -> float:
            return -math.log10(10.0 ** (a * x) + 1.0) + d * (math.log10(1.0 + math.exp(x))) ** g / (1.0 + math.exp(10.0 ** (-x)))
        x = m_log10 - math.log10(M1)
        return math.log10(eps * M1) + f(x) - f(0.0)

    def m13_log10_mstar(m_log10: float) -> float:
        M = 10.0 ** m_log10
        M1 = 10.0 ** 11.590
        N, beta, gamma = 0.0351, 1.376, 0.608
        return math.log10(2.0 * N * M / ((M / M1) ** (-beta) + (M / M1) ** gamma))

    def b19_log10_mstar(m_log10: float) -> float:
        # Behroozi+19 Eq.(J3) Obs All Cen Excl z=0 (a=1)
        eps, M0, a, b, d, g = -1.435, 12.081, 1.957, 0.474, 0.386, -1.065
        x = m_log10 - M0
        return eps + M0 - math.log10(10.0 ** (-a * x) + 10.0 ** (-b * x)) + 10.0 ** g * math.exp(-0.5 * (x / d) ** 2)

    results["cross_suite_meta_at_1e9_Msun"] = {
        "suite_inputs": [{"suite": s[0], "log10Mstar_at_1e9": round(s[1], 4), "se_dex": round(s[2], 4)} for s in suite_defs],
        "DL_all_8_runs": dersimonian_laird(vals_all, ses_all),
        "DL_5_independent_highres_core": dersimonian_laird(vals_core, ses_core),
        "four_other_core_slopes_DL": four_core_slopes_dl,
        "rigel_slope_sensitivity_DL5": {
            "summary_mu_range_dex": [round(min(sens_mus), 4), round(max(sens_mus), 4)],
            "summary_mu_spread_dex": round(max(sens_mus) - min(sens_mus), 4),
            "cases": rig_sens,
        },
        "within_suite_sigma_dex": within_scatters,
        "core_within_suite_sigma_median_dex": round(float(np.median(ws_core)), 4),
        "core_within_suite_sigma_range_dex": [round(float(np.min(ws_core)), 4), round(float(np.max(ws_core)), 4)],
        "published_relations_at_1e9_Msun": {
            "DarkLight_fiducial_log10Mstar": round(1.76 * 9.0 - 10.7, 4),
            "DarkLight_fiducial_sigma_eq2": round(-0.227 * 9.0 + 2.59, 4),
            "Moster13_extrap_log10Mstar": round(m13_log10_mstar(9.0), 4),
            "Behroozi13_extrap_log10Mstar": round(b13_log10_mstar(9.0), 4),
            "Behroozi19_UM_Cen_log10Mstar": round(b19_log10_mstar(9.0), 4),
        },
        # Exact M_200c where median M_* ~ 10^5 Msun across core suites
        "halo_mass_for_1e5_Msun": {
            "DarkLight_fiducial_log10M200c": round((5.0 + 10.7) / 1.76, 4),
            "LYRA25_strongLWB_Mge8p5": round(9.0 + (5.0 - results["lyra_2025"]["strong_LWB_luminous_Mge8p5"]["b9_log10Mstar_at_1e9"]) / results["lyra_2025"]["strong_LWB_luminous_Mge8p5"]["slope_alpha"], 4),
            "EDGE2_RHD_z0_parents": round(9.0 + (5.0 - results["edge_2025"]["edge2_z0_parents"]["b9_log10Mstar_at_1e9"]) / results["edge_2025"]["edge2_z0_parents"]["slope_alpha"], 4),
            "FIRE2_W19hr_M200c": round(9.0 + (5.0 - results["fire2"]["wheeler19_hr_iso_M200c"]["b9_log10Mstar_at_1e9"]) / results["fire2"]["wheeler19_hr_iso_M200c"]["slope_alpha"], 4),
            "Jeon17_M200c": round(9.0 + (5.0 - results["jeon_2017"]["b9_log10Mstar_at_1e9"]) / results["jeon_2017"]["slope_alpha"], 4),
        },
    }

    # 7. Seeded MCMC degeneracy demo
    results["mcmc_degeneracy_demo"] = run_mcmc_degeneracy_demo()

    return results


if __name__ == "__main__":
    import json
    print(json.dumps(run_all(), indent=2, sort_keys=True))
