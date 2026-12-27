#!/usr/bin/env python3
"""Master verification driver for PC-10924.

Runs exact SymPy + 80-dps Arb theorems, cross-simulation statistical synthesis,
and primary-source errata audit (E1-E11, plus 2 non-errata notes N1-N2), writes deterministic outputs:
  results/summary.json
  results/check_output.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import analytic_theorems
import cross_sim_synthesis
import errata_audit


def build_summary() -> dict:
    theorems = analytic_theorems.run_all()
    synthesis = cross_sim_synthesis.run_all()
    errata = errata_audit.run_all()
    assert errata["all_verified"], "One or more errata verification checks failed!"
    assert errata["count"] == 11, f"Expected 11 errata, got {errata['count']}"
    assert errata["non_errata_count"] == 2 and errata["non_errata_all_verified"]
    assert synthesis["edge_2025"]["n_z0_parent_halos"] == 8
    assert synthesis["edge_2025"]["n_z0_variants_excluded_from_fit"] == 10
    assert synthesis["rigel_2026"]["slope_shift_to_1e9"]["se_total_at_1e9_dex"] > synthesis["rigel_2026"]["slope_shift_to_1e9"]["se_mean_only_dex"]
    assert theorems["theorem1_jeans_virial_tidal"]["wolf_const_beta_pinch_residual"] == "0"
    assert theorems["theorem2_abundance_matching_and_bias"]["am_convolution_residual"] == "0"
    assert theorems["theorem2_abundance_matching_and_bias"]["bayes_inverse_log_residual"] == "0"
    assert theorems["theorem3_fisher_identifiability"]["smf_null_vector_symbolic_residual"] == "0"
    assert theorems["theorem3_fisher_identifiability"]["smf_fisher_min_over_max_eig"] < 1e-12
    assert all(r < 1.05 for r in synthesis["mcmc_degeneracy_demo"]["smf_plus_40_direct_ufds"]["rhat_alpha_b9_sigma"])
    return {
        "problem": "PC-10924",
        "title": "Stellar mass and halo mass in isolated ultra-faint dwarf galaxies",
        "claim": "partial result",
        "theorems": theorems,
        "cross_simulation_synthesis": synthesis,
        "errata_audit": errata,
    }


def format_check_output(s: dict) -> str:
    t1 = s["theorems"]["theorem1_jeans_virial_tidal"]
    t2 = s["theorems"]["theorem2_abundance_matching_and_bias"]
    t3 = s["theorems"]["theorem3_fisher_identifiability"]
    syn = s["cross_simulation_synthesis"]
    meta = syn["cross_suite_meta_at_1e9_Msun"]
    dl_all = meta["DL_all_8_runs"]
    dl_core = meta["DL_5_independent_highres_core"]
    rig = syn["rigel_2026"]
    edg = syn["edge_2025"]
    lyr = syn["lyra_2025"]
    f2 = syn["fire2"]
    j17 = syn["jeon_2017"]
    gr = syn["gear_2018"]
    sir = syn["sirius_2026_non_z0_excluded_from_meta"]
    mc = syn["mcmc_degeneracy_demo"]
    err = s["errata_audit"]

    rs = rig["slope_shift_to_1e9"]
    sens = meta["rigel_slope_sensitivity_DL5"]
    f4s = meta["four_other_core_slopes_DL"]
    lines = [
        "PC-10924 VERIFICATION REPORT (partial result)",
        "==============================================",
        "[THEOREM 1: JEANS / VIRIAL / TIDAL / NFW / LYRA BINDING]",
        f"  Plummer r_3/R_e (Arb 80-dps)      : {t1['plummer_r3_over_Re']['mid']:.10f} (rad={t1['plummer_r3_over_Re']['rad']:.2e})",
        f"  Plummer r_1/2/R_e (Arb 80-dps)    : {t1['plummer_r12_over_Re']['mid']:.10f} (4/3 err={t1['plummer_4_3_rel_err']:+.5f})",
        f"  Plummer r_3/r_1/2                 : {t1['plummer_r3_over_r12']['mid']:.10f}",
        f"  Wolf+10 3*r_1/2/R_e coeff         : {t1['wolf_exact_Re_coeff']:.6f} (4.0 err={t1['wolf_4_Re_rel_err']:+.5f})",
        f"  Wolf+10 const-beta pinch residual : {t1['wolf_const_beta_pinch_residual']}",
        f"  Errani+18 mu_gamma(1.8) gamma=1   : {t1['errani18_asymptotic_mu']['gamma_1_1']['mu_at_lam1p8']:.8f} (Sym-Arb diff={t1['errani18_asymptotic_mu']['gamma_1_1']['sym_vs_arb_diff']:.2e})",
        f"  Errani+18 mu_gamma(1.8) gamma=2   : {t1['errani18_asymptotic_mu']['gamma_2_1']['mu_at_lam1p8']:.8f} (Sym-Arb diff={t1['errani18_asymptotic_mu']['gamma_2_1']['sym_vs_arb_diff']:.2e})",
        f"  Errani+18 tidal bias x=0.1 cusp   : {t1['errani18_tidal_bias_table']['cusp_1_10'][2]['naive_SMHM_bias_dex_alpha2']:+.4f} dex",
        f"  Errani+18 tidal bias x=0.01 cusp  : {t1['errani18_tidal_bias_table']['cusp_1_10'][4]['naive_SMHM_bias_dex_alpha2']:+.4f} dex",
        f"  NFW M200c/Mvir (1e9, WMAP7)       : {t1['nfw_mvir_to_m200c']['logMvir_9.0']['WMAP7_M200c_over_Mvir']:.5f} ({t1['nfw_mvir_to_m200c']['logMvir_9.0']['WMAP7_shift_dex']:+.5f} dex)",
        f"  LYRA z=20 M=10^5.5 c=5 f_rat      : {t1['lyra_binding_energy_z20_M5p5_c5']['f_ratio_exact_over_printed']:.4f}x (N_SN_true={t1['lyra_binding_energy_z20_M5p5_c5']['N_SN_true_central']:.4f} vs 0.04)",
        "",
        "[THEOREM 2: ABUNDANCE MATCHING / EDDINGTON / MALMQUIST / SCATTER GROWTH]",
        f"  AM convolution residual           : {t2['am_convolution_residual']}",
        f"  Bayes inverse log residual        : {t2['bayes_inverse_log_residual']}",
        f"  Eddington shift (sig=0.5,1.0,2.0) : {t2['eddington_bias_eta0p9_alpha2p0']['sigma_0.5']['eddington_shift_log10Mh_dex']:+.4f}, {t2['eddington_bias_eta0p9_alpha2p0']['sigma_1.0']['eddington_shift_log10Mh_dex']:+.4f}, {t2['eddington_bias_eta0p9_alpha2p0']['sigma_2.0']['eddington_shift_log10Mh_dex']:+.4f} dex",
        f"  SMF boost (sig=0.5,1.0,2.0)       : {t2['eddington_bias_eta0p9_alpha2p0']['sigma_0.5']['smf_boost_factor']:.3f}x, {t2['eddington_bias_eta0p9_alpha2p0']['sigma_1.0']['smf_boost_factor']:.3f}x, {t2['eddington_bias_eta0p9_alpha2p0']['sigma_2.0']['smf_boost_factor']:.3f}x",
        f"  Malmquist bias u=0.0 (50% det)    : mean=+{t2['malmquist_truncation_table']['u_+0.0']['bias_mean_in_sigma']:.4f}*sig, med=+{t2['malmquist_truncation_table']['u_+0.0']['bias_median_in_sigma']:.4f}*sig, sig_obs/sig={t2['malmquist_truncation_table']['u_+0.0']['obs_scatter_over_true']:.4f}",
        f"  Malmquist bias u=+1.0 (15.9% det) : mean=+{t2['malmquist_truncation_table']['u_+1.0']['bias_mean_in_sigma']:.4f}*sig, med=+{t2['malmquist_truncation_table']['u_+1.0']['bias_median_in_sigma']:.4f}*sig, sig_obs/sig={t2['malmquist_truncation_table']['u_+1.0']['obs_scatter_over_true']:.4f}",
        f"  Growth sig_dm for DL 0.23->0.547  : {t2['post_reion_scatter_growth']['required_sigma_growth_for_0p547dex']:.4f} dex",
        "",
        "[THEOREM 3: FISHER IDENTIFIABILITY & MCMC DEGENERACY]",
        f"  SMF null-vector symbolic residual : {t3['smf_null_vector_symbolic_residual']}",
        f"  SMF Fisher min/max eigenvalue     : {t3['smf_fisher_min_over_max_eig']:.3e}",
        f"  N_UFD for CRLB(sig)<=0.10 (sm=0)  : {t3['smf_plus_direct_crlb']['sigma_Mh_0.00']['N_for_0p10dex_sigma']}",
        f"  N_UFD for CRLB(sig)<=0.10 (sm=.2) : {t3['smf_plus_direct_crlb']['sigma_Mh_0.20']['N_for_0p10dex_sigma']}",
        f"  N_UFD for CRLB(sig)<=0.10 (sm=.3) : {t3['smf_plus_direct_crlb']['sigma_Mh_0.30']['N_for_0p10dex_sigma']}",
        f"  MCMC SMF-only corr(b9, sigma)     : {mc['smf_only']['corr_b9_sigma']:+.4f} (std_sig={mc['smf_only']['std'][2]:.4f})",
        f"  MCMC SMF+40   corr(b9, sigma)     : {mc['smf_plus_40_direct_ufds']['corr_b9_sigma']:+.4f} (std_sig={mc['smf_plus_40_direct_ufds']['std'][2]:.4f}, maxRhat={max(mc['smf_plus_40_direct_ufds']['rhat_alpha_b9_sigma']):.4f})",
        "",
        "[CROSS-SIMULATION SYNTHESIS AT M_200c = 10^9 M_sun (z=0 ISOLATED)]",
        f"  LYRA25 strong (M>=8.5, n={lyr['strong_LWB_luminous_Mge8p5']['n']:2d})     : b9={lyr['strong_LWB_luminous_Mge8p5']['b9_log10Mstar_at_1e9']:.4f} +/- {lyr['strong_LWB_luminous_Mge8p5']['se_b9_dex']:.4f}, a={lyr['strong_LWB_luminous_Mge8p5']['slope_alpha']:.3f}, sig={lyr['strong_LWB_luminous_Mge8p5']['sigma_resid_unbiased_dex']:.4f}, logM50={lyr['strong_LWB_occupation']['log10_M50_Msun']:.3f}",
        f"  LYRA25 weak   (M>=8.5, n={lyr['weak_LWB_luminous_Mge8p5']['n']:2d})     : b9={lyr['weak_LWB_luminous_Mge8p5']['b9_log10Mstar_at_1e9']:.4f} +/- {lyr['weak_LWB_luminous_Mge8p5']['se_b9_dex']:.4f}, a={lyr['weak_LWB_luminous_Mge8p5']['slope_alpha']:.3f}, sig={lyr['weak_LWB_luminous_Mge8p5']['sigma_resid_unbiased_dex']:.4f}, logM50={lyr['weak_LWB_occupation']['log10_M50_Msun']:.3f}",
        f"  LYRA25 Tobit strong/weak alpha,s  : ({lyr['strong_LWB_tobit_all']['alpha_tobit']:.3f}, {lyr['strong_LWB_tobit_all']['sigma_tobit_dex']:.3f}) / ({lyr['weak_LWB_tobit_all']['alpha_tobit']:.3f}, {lyr['weak_LWB_tobit_all']['sigma_tobit_dex']:.3f})",
        f"  EDGE1 z=0 parents (n={edg['edge1_z0_parents']['n']:2d})          : b9={edg['edge1_z0_parents']['b9_log10Mstar_at_1e9']:.4f} +/- {edg['edge1_z0_parents']['se_b9_dex']:.4f}, a={edg['edge1_z0_parents']['slope_alpha']:.3f}, sig={edg['edge1_z0_parents']['sigma_resid_unbiased_dex']:.4f}",
        f"  EDGE2 RHD z=0 parents (n={edg['edge2_z0_parents']['n']:2d})      : b9={edg['edge2_z0_parents']['b9_log10Mstar_at_1e9']:.4f} +/- {edg['edge2_z0_parents']['se_b9_dex']:.4f}, a={edg['edge2_z0_parents']['slope_alpha']:.3f}, sig={edg['edge2_z0_parents']['sigma_resid_unbiased_dex']:.4f} (10 GM/stoch excl.)",
        f"  EDGE2-EDGE1 parents (<2e9/>=2e9)  : {edg['paired_median_dlogMstar_E2_minus_E1_parents_quenched_lt2e9']:+.4f} / {edg['paired_median_dlogMstar_E2_minus_E1_parents_gt2e9']:+.4f} dex (all 6: {edg['paired_median_dlogMstar_E2_minus_E1_parents_all']:+.4f})",
        f"  EDGE2 within-parent GM/stoch (10) : med={edg['within_parent_gm_stochastic_shifts']['dlog10_Mstar_E2_vs_parent_median']:+.4f} dex [{edg['within_parent_gm_stochastic_shifts']['dlog10_Mstar_E2_vs_parent_range'][0]:+.4f}, {edg['within_parent_gm_stochastic_shifts']['dlog10_Mstar_E2_vs_parent_range'][1]:+.4f}]",
        f"  EDGE2 legacy 18-row (not indep.)  : b9={edg['legacy_all_18_z0_rows_not_independent']['edge2_z0_all18']['b9_log10Mstar_at_1e9']:.4f}, sig={edg['legacy_all_18_z0_rows_not_independent']['edge2_z0_all18']['sigma_resid_unbiased_dex']:.4f} (NOT in meta)",
        f"  RIGEL26 z=0 (n={rig['n_halos']:2d})                 : raw_mean={rs['unshifted_mean_log10Mstar']:.4f} +/- {rs['se_mean_only_dex']:.4f}, med={rig['log10_Mstar_median']:.4f}, std={rig['log10_Mstar_std_unbiased']:.4f}, R2(M_re)={rig['ols_vs_M200c_reion']['r_squared']:.4f}",
        f"  RIGEL26 shifted @1e9 (DL a={rs['alpha_prior']:.2f})  : {rs['shifted_log10Mstar_at_1e9']:.4f} +/- {rs['se_total_at_1e9_dex']:.4f} (sa={rs['sigma_alpha_prior']:.2f}; direct OLS a={rig['ols_vs_M200c_z0']['slope_alpha']:.3f} +/- {rig['ols_vs_M200c_z0']['se_slope']:.3f})",
        f"  FIRE-2 W19hr M200c (n={f2['wheeler19_hr_iso_M200c']['n']:2d})         : b9={f2['wheeler19_hr_iso_M200c']['b9_log10Mstar_at_1e9']:.4f} +/- {f2['wheeler19_hr_iso_M200c']['se_b9_dex']:.4f}, a={f2['wheeler19_hr_iso_M200c']['slope_alpha']:.3f}, sig={f2['wheeler19_hr_iso_M200c']['sigma_resid_unbiased_dex']:.4f}",
        f"  Jeon+17 M200c (n={j17['n']:2d})               : b9={j17['b9_log10Mstar_at_1e9']:.4f} +/- {j17['se_b9_dex']:.4f}, a={j17['slope_alpha']:.3f}, sig={j17['sigma_resid_unbiased_dex']:.4f}",
        f"  GEAR18 M200c conv (n={gr['converted_M200c_Delta200']['n']:2d})          : b9={gr['converted_M200c_Delta200']['b9_log10Mstar_at_1e9']:.4f} +/- {gr['converted_M200c_Delta200']['se_b9_dex']:.4f}, a={gr['converted_M200c_Delta200']['slope_alpha']:.3f}, sig={gr['converted_M200c_Delta200']['sigma_resid_unbiased_dex']:.4f}",
        f"  SIRIUS26 (t=1.2 Gyr, EXCLUDED)    : n={sir['n_halos']}, med={sir['log10_Mstar_end_median']:.4f}, std={sir['log10_Mstar_end_std_unbiased']:.4f}, range={sir['log10_Mstar_end_range_dex']:.4f} dex",
        f"  DL meta (all 8 runs, par. EDGE)   : mu={dl_all['mu_random_dex']:.4f} +/- {dl_all['se_random_dex']:.4f}, tau_sys={dl_all['tau_between_suite_dex']:.4f} dex, I2={dl_all['I2_percent']:.2f}%, Q={dl_all['Q_stat']:.2f} (p={dl_all['p_heterogeneity']:.3e})",
        f"  DL meta (5 indep high-res core)   : mu={dl_core['mu_random_dex']:.4f} +/- {dl_core['se_random_dex']:.4f}, tau_sys={dl_core['tau_between_suite_dex']:.4f} dex, I2={dl_core['I2_percent']:.2f}%, Q={dl_core['Q_stat']:.2f} (p={dl_core['p_heterogeneity']:.3e})",
        f"  DL5 RIGEL-slope sweep envelope    : [{sens['summary_mu_range_dex'][0]:.4f}, {sens['summary_mu_range_dex'][1]:.4f}] (spread={sens['summary_mu_spread_dex']:.4f} dex; 4-core pooled a={f4s['mu_random_dex']:.3f} +/- {f4s['se_random_dex']:.3f})",
        f"  Core within-suite sigma med/range : {meta['core_within_suite_sigma_median_dex']:.4f} dex [{meta['core_within_suite_sigma_range_dex'][0]:.4f}, {meta['core_within_suite_sigma_range_dex'][1]:.4f}]",
        f"  DarkLight fid at 1e9 (Eq.1/Eq.2)  : log10M*={meta['published_relations_at_1e9_Msun']['DarkLight_fiducial_log10Mstar']:.4f}, sig={meta['published_relations_at_1e9_Msun']['DarkLight_fiducial_sigma_eq2']:.4f} dex",
        f"  Moster13 / Behroozi13 / UM19 @1e9 : {meta['published_relations_at_1e9_Msun']['Moster13_extrap_log10Mstar']:.4f} / {meta['published_relations_at_1e9_Msun']['Behroozi13_extrap_log10Mstar']:.4f} / {meta['published_relations_at_1e9_Msun']['Behroozi19_UM_Cen_log10Mstar']:.4f}",
        "",
        f"[PRIMARY-SOURCE ERRATA AUDIT: {err['count']}/{err['count']} VERIFIED={err['all_verified']}]",
    ]
    for e in err["errata"]:
        lines.append(f"  {e['id']:3s} [{e['severity']:8s}] verified={e['verified']} | {e['source']}")
    lines.append(f"[NON-ERRATA HARMONIZATION NOTES: {err['non_errata_count']}/{err['non_errata_count']} VERIFIED={err['non_errata_all_verified']}]")
    for n in err["non_errata_harmonization_notes"]:
        lines.append(f"  {n['id']:3s} [note    ] verified={n['verified']} | {n['source']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary()
    (res_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    txt = format_check_output(summary)
    (res_dir / "check_output.txt").write_text(txt, encoding="utf-8")
    print(txt, end="")


if __name__ == "__main__":
    main()
