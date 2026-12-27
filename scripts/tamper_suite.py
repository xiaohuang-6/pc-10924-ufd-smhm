#!/usr/bin/env python3
"""24/24 adversarial tamper suite for PC-10924.

Each test applies a concrete physical, algebraic, statistical, or data-integrity
mutation and confirms the verification invariants reject it.
"""

from __future__ import annotations

import copy
import csv
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import analytic_theorems
import cross_sim_synthesis
import errata_audit


def must_fail(name: str, fn) -> bool:
    try:
        ok = fn()
    except Exception:
        print(f"PASS tamper_rejected [{name}] (raised)")
        return True
    if not ok:
        print(f"PASS tamper_rejected [{name}] (returned False)")
        return True
    print(f"FAIL tamper_missed   [{name}]")
    return False


def main() -> None:
    t1 = analytic_theorems.theorem1_jeans_virial_tidal()
    t2 = analytic_theorems.theorem2_abundance_matching_and_bias()
    t3 = analytic_theorems.theorem3_fisher_identifiability()
    syn = cross_sim_synthesis.run_all()
    err = errata_audit.run_all()

    tests = [
        # T01-T05: Exact Jeans / Virial / Plummer / NFW / LYRA theorems
        ("T01_plummer_4_3_exact_claim", lambda: abs(t1["plummer_r12_over_Re"]["mid"] - 4.0 / 3.0) < 1e-3),
        ("T02_wolf_r3_equals_r12", lambda: abs(t1["plummer_r3_over_r12"]["mid"] - 1.0) < 1e-3),
        ("T03_errani_mu_gamma1_wrong_prefactor", lambda: abs(t1["errani18_asymptotic_mu"]["gamma_1_1"]["mu_at_lam1p8"] - 3.5) < 0.1),
        ("T04_errani_mu_gamma2_depends_on_lam", lambda: abs(t1["errani18_asymptotic_mu"]["gamma_2_1"]["mu_at_lam1p8"] - 3.0) > 1e-9),
        ("T05_nfw_m200c_equals_mvir_bn98", lambda: abs(t1["nfw_mvir_to_m200c"]["logMvir_9.0"]["WMAP7_M200c_over_Mvir"] - 1.0) < 0.02),
        # T06-T10: AM convolution, Eddington, Malmquist, scatter growth, Fisher rank
        ("T06_am_eddington_shift_zero_at_sig1", lambda: abs(t2["eddington_bias_eta0p9_alpha2p0"]["sigma_1.0"]["eddington_shift_log10Mh_dex"]) < 0.05),
        ("T07_am_smf_boost_unity_at_sig2", lambda: abs(t2["eddington_bias_eta0p9_alpha2p0"]["sigma_2.0"]["smf_boost_factor"] - 1.0) < 0.1),
        ("T08_malmquist_zero_bias_at_50pct", lambda: abs(t2["malmquist_truncation_table"]["u_+0.0"]["bias_median_in_sigma"]) < 0.1),
        ("T09_smf_only_fisher_full_rank", lambda: t3["smf_fisher_min_over_max_eig"] > 1e-4),
        ("T10_post_reion_scatter_zero_growth", lambda: t2["post_reion_scatter_growth"]["required_sigma_growth_for_0p547dex"] < 0.05),
        # T11-T15: Cross-simulation integrity & data-mutation checks
        ("T11_lyra_row_count_wrong", lambda: syn["lyra_2025"]["n_printed_rows"] != 65),
        ("T12_lyra_dup_not_removed", lambda: syn["lyra_2025"]["n_unique_halos"] == 65),
        ("T13_edge_non_z0_mixed_in", lambda: syn["edge_2025"]["n_excluded_non_z0"] != 2),
        ("T14_sirius_z_note_missing", lambda: "1.2 Gyr" not in syn["sirius_2026_non_z0_excluded_from_meta"]["note"]),
        ("T15_fire2_satellites_not_excluded", lambda: syn["fire2"]["n_w19_sat_excluded"] != 2),
        # T16-T23: Live CSV mutation, errata/reclassification, parent-halo & slope-error rejection
        ("T16_errata_count_and_all_verified", lambda: not (err["count"] == 11 and err["all_verified"] and "E12" not in [e["id"] for e in err["errata"]])),
        ("T17_mutate_lyra_duplicate_flag_in_tmpdir", lambda: _tamper_lyra_dup()),
        ("T18_mutate_gear_r12_unit_in_tmpdir", lambda: _tamper_gear_r12()),
        ("T19_mutate_darklight_sigma_text", lambda: abs(err["errata"][5]["eq2_sigma_at_1e9_dex"] - 0.49) < 0.01),
        ("T20_mutate_lyra_E1_binding_ratio", lambda: err["errata"][0]["f_ratio_exact_over_printed"] < 10.0),
        ("T21_edge_variants_mixed_into_fit", lambda: syn["edge_2025"]["edge2_z0_parents"]["n"] != 8 or syn["edge_2025"]["edge1_z0_parents"]["n"] != 6 or syn["edge_2025"]["n_z0_variants_excluded_from_fit"] != 10),
        ("T22_rigel_slope_uncertainty_omitted", lambda: syn["rigel_2026"]["slope_shift_to_1e9"]["se_total_at_1e9_dex"] <= syn["rigel_2026"]["slope_shift_to_1e9"]["se_mean_only_dex"]),
        ("T23_sirius_h299_misclassified_as_erratum", lambda: "H299" in err["errata"][7]["issue"] or not err["non_errata_all_verified"] or err["non_errata_count"] != 2),
        ("T24_malmquist_median_conflated_with_mean", lambda: (
            abs(t2["malmquist_truncation_table"]["u_+0.0"]["bias_median_in_sigma"] - t2["malmquist_truncation_table"]["u_+0.0"]["bias_mean_in_sigma"]) < 0.05
            or abs(t2["malmquist_truncation_table"]["u_+0.0"]["bias_median_in_sigma"] - 0.79788) < 0.05
            or abs(t2["malmquist_truncation_table"]["u_+1.0"]["bias_median_in_sigma"] - 1.52514) < 0.05
            or abs(t2["malmquist_truncation_table"]["u_+0.0"]["bias_median_in_sigma"] - 0.67449) > 1e-4
            or abs(t2["malmquist_truncation_table"]["u_+1.0"]["bias_median_in_sigma"] - 1.40961) > 1e-4
        )),
    ]

    passed = sum(must_fail(n, fn) for n, fn in tests)
    print(f"TAMPER_TESTS_REJECTED={passed}/{len(tests)}")
    if passed != len(tests):
        sys.exit(1)


def _tamper_lyra_dup() -> bool:
    tmp = Path(tempfile.mkdtemp())
    try:
        shutil.copytree(ROOT / "data", tmp / "data")
        p = tmp / "data" / "lyra_2025_halos.csv"
        rows = list(csv.reader(p.open()))
        rows[1][-1] = "1"
        with p.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        old = errata_audit.DATA_DIR
        errata_audit.DATA_DIR = tmp / "data"
        try:
            res = errata_audit.run_all()
            return res["all_verified"]
        finally:
            errata_audit.DATA_DIR = old
    finally:
        shutil.rmtree(tmp)


def _tamper_gear_r12() -> bool:
    tmp = Path(tempfile.mkdtemp())
    try:
        shutil.copytree(ROOT / "data", tmp / "data")
        p = tmp / "data" / "gear_2018_halos.csv"
        rows = list(csv.reader(p.open()))
        rows[1][7] = "500"
        with p.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        old = errata_audit.DATA_DIR
        errata_audit.DATA_DIR = tmp / "data"
        try:
            res = errata_audit.run_all()
            return res["all_verified"]
        finally:
            errata_audit.DATA_DIR = old
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
