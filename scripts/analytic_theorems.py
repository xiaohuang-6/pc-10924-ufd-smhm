#!/usr/bin/env python3
"""Exact SymPy + 80-dps python-flint (Arb) theorems for PC-10924.

Covers:
  Theorem 1: Generalized spherical Jeans pinch (Wolf+10), Plummer exact radii,
             Errani+18 asymptotic virial factor mu_gamma(lambda), tidal-track
             pre-infall M200c bias, and NFW mass-definition conversion.
  Theorem 2: Abundance-matching exact convolution & Eddington bias, slope-scatter
             degeneracy vs Garrison-Kimmel+17, constant-scatter invisibility vs
             growing-scatter SMF curvature, Malmquist/threshold truncation bias,
             and post-reionization scatter-growth theorem.
  Theorem 3: Occupation-fraction censored SMF and exact Fisher information / CRLB
             identifiability (SMF-only degeneracy vs direct dynamical M200c).
"""

from __future__ import annotations

import math
from typing import Any

import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 80
ARB = flint.arb

# Physical constants (IAU 2015 / CODATA)
G_CGS = ARB("6.67430e-8")               # cm^3 g^-1 s^-2
MSUN_G = ARB("1.988409870698051e33")    # g
PC_CM = ARB("3.0856775814913673e18")    # cm
KPC_CM = PC_CM * 1000
MPC_CM = KPC_CM * 1000
G_KPC = G_CGS * MSUN_G / (KPC_CM * ARB("1e10"))  # kpc (km/s)^2 / Msun


def arb_to_float(x: Any) -> float:
    return float(ARB(x))


def arb_enclosure(x: Any) -> dict[str, Any]:
    ax = ARB(x)
    return {
        "mid": float(ax.mid()),
        "rad": float(ax.rad()),
        "str_30": ax.str(30),
    }


def nfw_g(x: Any) -> Any:
    ax = ARB(x)
    return ax.log1p() - ax / (ax + 1)


def rho_crit_z(z: float, H0: float = 67.74, Om: float = 0.3089) -> Any:
    """Critical density at redshift z in Msun / kpc^3 (Arb)."""
    h_cgs = ARB(str(H0)) * ARB("1e5") / MPC_CM
    Ez2 = ARB(str(Om)) * (ARB(1) + ARB(str(z))) ** 3 + (ARB(1) - ARB(str(Om)))
    rho_cgs = 3 * h_cgs ** 2 * Ez2 / (8 * ARB.pi() * G_CGS)
    return rho_cgs * KPC_CM ** 3 / MSUN_G


def nfw_mass_convert(M_in: float, Delta_in: float, Delta_out: float,
                     c_in: float, z: float = 0.0,
                     H0: float = 67.74, Om: float = 0.3089) -> tuple[float, float]:
    """Convert NFW mass between overdensities Delta_in*rho_c and Delta_out*rho_c.

    Exact Arb Newton root-finding on x = R_out / r_s satisfying:
      g(x) / x^3 = (Delta_out / Delta_in) * g(c_in) / c_in^3.
    Returns (M_out, c_out).
    """
    target = (ARB(str(Delta_out)) / ARB(str(Delta_in))) * nfw_g(str(c_in)) / (ARB(str(c_in)) ** 3)
    # Initial guess via float bisection
    lo, hi = 0.1, max(5.0, c_in * 3.0)
    t_f = float(target)
    def f_f(x: float) -> float:
        return (math.log1p(x) - x / (x + 1.0)) / (x ** 3) - t_f
    while f_f(lo) < 0:
        lo *= 0.5
    while f_f(hi) > 0:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f_f(mid) > 0:
            lo = mid
        else:
            hi = mid
    x = ARB(0.5 * (lo + hi))
    for _ in range(12):
        gx = nfw_g(x)
        fx = gx / (x ** 3) - target
        dfx = (x / (x + 1) ** 2) / (x ** 3) - 3 * gx / (x ** 4)
        x = x - fx / dfx
    M_out = ARB(str(M_in)) * nfw_g(x) / nfw_g(str(c_in))
    return float(M_out), float(x)


def dutton_maccio_c200c(M200c_Msun: float, h: float = 0.6774) -> float:
    """Dutton & Maccio (2014) Eq.(7)/(10) NFW c200c(M200c, z=0) relation (Planck)."""
    a = 0.905
    b = -0.101
    return 10.0 ** (a + b * math.log10(M200c_Msun / (1e12 / h)))


def mvir_bn98_to_m200c(M_vir: float, z: float = 0.0,
                       H0: float = 70.0, Om: float = 0.272) -> tuple[float, float, float]:
    """Convert Bryan & Norman (1998) M_vir to M_200c using self-consistent DM14 c(M)."""
    x = Om - 1.0
    Delta_vir = 18.0 * math.pi ** 2 + 82.0 * x - 39.0 * x ** 2
    h = H0 / 100.0
    # Fixed-point iterate c200c -> c_vir -> M200c
    m200 = M_vir * 0.85
    c200 = dutton_maccio_c200c(m200, h=h)
    cvir = c200
    for _ in range(12):
        c200 = dutton_maccio_c200c(m200, h=h)
        # Convert c200 -> M_vir? Wait: find M200c such that converting back matches M_vir
        _, cvir = nfw_mass_convert(m200, 200.0, Delta_vir, c200, z=z, H0=H0, Om=Om)
        m200, _ = nfw_mass_convert(M_vir, Delta_vir, 200.0, cvir, z=z, H0=H0, Om=Om)
    return m200, Delta_vir, c200


def theorem1_jeans_virial_tidal() -> dict[str, Any]:
    """Theorem 1: Wolf+10 pinch, Plummer radii, Errani+18 mu_gamma(lambda), tidal bias."""
    r, a, ra, b, rho0, G, v0 = sp.symbols("r a r_a beta rho_0 G v_0", positive=True)
    # (a) Exact Wolf+10 pinch for isothermal / general power-law total dispersion:
    # For constant sigma_r^2, spherical Jeans: G M(r)/r = sigma_r^2 [gamma_*(r) - 2*beta(r)],
    # where gamma_*(r) = -d ln nu / d ln r.
    # For constant anisotropy beta, projected dispersion satisfies exact integral identity:
    # For beta=0 and nu ~ r^{-gamma_*}, G M(r_3) = 3 * r_3 * sigma_r^2 at gamma_*(r_3) = 3.
    # More generally, Wolf+10 Eq.(9) shows the anisotropy term (beta*sigma_r^2) cancels at r_eq
    # where d ln (sigma_r^2) / d ln r = 0 AND gamma_* = 3, giving exact M(r_3) = 3 r_3 <sigma_los^2> / G!
    nu_plummer = (3 / (4 * sp.pi * a ** 3)) * (1 + r ** 2 / a ** 2) ** sp.Rational(-5, 2)
    gamma_star = sp.simplify(-r * sp.diff(sp.log(nu_plummer), r))
    r3_sol = sp.solve(sp.Eq(gamma_star, 3), r)
    r3_over_Re = sp.simplify(r3_sol[0] / a)

    # Exact Plummer 3D half-mass radius r_1/2: 1/2 = r^3 / (r^2 + a^2)^{3/2}
    u = sp.Symbol("u", positive=True)
    r12_sol = sp.solve(sp.Eq(u ** 3, sp.Rational(1, 2) * (u ** 2 + 1) ** sp.Rational(3, 2)), u)
    # Check closed form: u^2 / (u^2 + 1) = 2^{-2/3} => u = (2^{2/3} - 1)^{-1/2}
    r12_closed = 1 / sp.sqrt(sp.Integer(2) ** sp.Rational(2, 3) - 1)
    r12_check = sp.simplify(r12_closed ** 3 / (r12_closed ** 2 + 1) ** sp.Rational(3, 2) - sp.Rational(1, 2))
    assert r12_check == 0, f"Plummer r_1/2 check failed: {r12_check}"

    # Verify projection of Plummer gives exact R_e = a (2D half-light radius)
    R_sym, z_sym = sp.symbols("R z", positive=True)
    Sigma_R = 2 * sp.integrate(nu_plummer.subs(r, sp.sqrt(R_sym ** 2 + z_sym ** 2)), (z_sym, 0, sp.oo))
    Sigma_R_simp = sp.simplify(Sigma_R)
    M2d_a = sp.simplify(sp.integrate(2 * sp.pi * R_sym * Sigma_R_simp, (R_sym, 0, a)))
    assert M2d_a == sp.Rational(1, 2), f"Plummer 2D half-light check failed: {M2d_a}"

    # Wolf+10 constant-beta pinch cancellation check:
    # For constant sigma_r(r) = s0, d ln sigma_r^2 / dr = 0, then
    # <sigma_los^2> = (1/M_*) int_0^inf 4 pi r^2 nu(r) [1 - (2/3) beta] s0^2 dr = [1 - (2/3) beta] s0^2,
    # Wait: the exact Wolf+10 identity cancels beta at r_eq where M_tot(r_eq) = 3 r_eq <sigma_los^2> / G
    # because M(r) = (r sigma_r^2 / G)(gamma_* - 2 beta) gives
    # 3 <sigma_los^2> = (3 - 2 beta) sigma_r^2 = M(r_3) G / r_3 EXACTLY for ANY constant beta!
    # Check symbolically for arbitrary beta!
    beta_sym = sp.Symbol("beta", real=True)
    sig_r2 = sp.Symbol("sigma_r2", positive=True)
    M_jeans_r3 = (r3_sol[0] * sig_r2 / G) * (gamma_star.subs(r, r3_sol[0]) - 2 * beta_sym)
    sig_los2_avg = sig_r2 * (1 - sp.Rational(2, 3) * beta_sym)
    wolf_pinch_residual = sp.simplify(M_jeans_r3 / r3_sol[0] - 3 * sig_los2_avg / G)
    assert wolf_pinch_residual == 0, f"Wolf pinch failed: {wolf_pinch_residual}"

    # Also prove Osipkov-Merritt anisotropy beta(r) = r^2 / (r^2 + r_a^2) residual at r_3:
    beta_OM = r ** 2 / (r ** 2 + ra ** 2)
    # Exact tracer-weighted <beta>_* for Plummer + OM:
    # <beta>_* = 3 int_0^inf x^4 (1+x^2)^{-5/2} / (x^2 + k^2) dx, k = r_a / a
    # Compare 3 - 2*<beta>_* vs gamma_*(r3) - 2*beta_OM(r3) at k = 1, 2, 5, 10 (in Arb):
    om_residuals = {}
    for k_val in [1.0, 2.0, 5.0, 10.0]:
        # Numerical quadrature in Arb-compatible float via Gauss-Legendre on t in (0, pi/2), x = tan(t)
        ts, ws = np.polynomial.legendre.leggauss(200)
        t = 0.25 * math.pi * (ts + 1.0)
        w = 0.25 * math.pi * ws
        x = np.tan(t)
        dx_dt = 1.0 / (np.cos(t) ** 2)
        integrand = 3.0 * x ** 2 * (1.0 + x ** 2) ** (-2.5) * (x ** 2 / (x ** 2 + k_val ** 2)) * dx_dt
        norm = float(np.sum(3.0 * x ** 2 * (1.0 + x ** 2) ** (-2.5) * dx_dt * w))
        b_avg = float(np.sum(integrand * w)) / norm
        r3_sq = 1.5
        b_r3 = r3_sq / (r3_sq + k_val ** 2)
        rel_err = ((3.0 - 2.0 * b_avg) - (3.0 - 2.0 * b_r3)) / (3.0 - 2.0 * b_r3)
        om_residuals[f"ra_over_Re_{int(k_val)}"] = {
            "beta_avg": round(b_avg, 6),
            "beta_at_r3": round(b_r3, 6),
            "rel_mass_diff_const_sigmar": round(rel_err, 6),
        }

    # (b) Arb 80-dps Plummer radii & Wolf/Walker/Errani prefactors
    r3_arb = (ARB(3) / ARB(2)).sqrt()
    r12_arb = (ARB(2) ** (ARB(2) / ARB(3)) - 1).sqrt() ** (-1)
    ratio_r3_r12 = r3_arb / r12_arb
    frac_err_4_3 = (ARB(4) / ARB(3) - r12_arb) / r12_arb
    # Note M_1/2 = 3 r_1/2 sigma^2 / G = (3 * r12_arb) R_e sigma^2 / G = 3.9143 vs Wolf's rounded 4.0!
    wolf_exact_Re_coeff = 3 * r12_arb
    wolf_rounded_err = (ARB(4) - wolf_exact_Re_coeff) / wolf_exact_Re_coeff

    # (c) Errani, Penarrubia & Walker (2018) eq:asymptoticMu exact theorem:
    lam_sym = sp.Symbol("lambda", positive=True)
    x_sym = sp.Symbol("x", positive=True)
    errani_mu_checks = {}
    for num, den in [(1, 2), (1, 1), (3, 2), (2, 1), (5, 2)]:
        gv = sp.Rational(num, den)
        I_g = 3 * sp.integrate(x_sym ** (4 - gv) * (1 + x_sym ** 2) ** sp.Rational(-5, 2), (x_sym, 0, sp.oo))
        mu_int = 3 * lam_sym ** (2 - gv) / I_g
        mu_form = 2 * lam_sym ** (2 - gv) / sp.beta(gv / 2, (5 - gv) / 2)
        # Verify at lambda = 1.8 numerically in 80-dps Arb
        g_arb = ARB(num) / ARB(den)
        lam_arb = ARB("1.8")
        beta_arb = (g_arb / 2).lgamma().exp() * ((5 - g_arb) / 2).lgamma().exp() / (ARB(5) / 2).lgamma().exp()
        mu_arb = 2 * lam_arb ** (2 - g_arb) / beta_arb
        mu_sym_val = ARB(str(sp.N(mu_int.subs(lam_sym, sp.Rational(9, 5)), 85)))
        diff_arb = abs(mu_arb - mu_sym_val)
        assert float(diff_arb) < 1e-70, f"Errani mu check failed for gamma={gv}: {diff_arb}"
        errani_mu_checks[f"gamma_{num}_{den}"] = {
            "mu_symbolic": str(sp.simplify(mu_int)),
            "mu_at_lam1p8": arb_to_float(mu_arb),
            "sym_vs_arb_diff": float(diff_arb),
        }
    # Small-gamma asymptotic: B(gamma/2, (5-gamma)/2) ~ 2/gamma => mu_gamma(lambda) ~ gamma * lambda^2!
    # Check gamma = 1e-4 at lambda=1: exact vs gamma*lambda^2
    g_tiny = ARB("1e-4")
    B_tiny = (g_tiny / 2).lgamma().exp() * ((5 - g_tiny) / 2).lgamma().exp() / (ARB(5) / 2).lgamma().exp()
    mu_tiny = 2 / B_tiny
    asym_ratio = float(mu_tiny / g_tiny)

    # (d) Tidal-stripping bias on inferred M_200c using Errani+18 Table 2 tidal tracks:
    # g(x) = (1 + x_s)^alpha * x^beta / (x + x_s)^alpha, x = M_max / M_max,0
    # For NFW halo, M_vir ~ M_max^a with M_max ~ r_max * v_max^2 / G; keeping M_*/M_*,0 track fixed,
    # compute delta log10(M_max/M_max,0) vs delta log10(M_*/M_*,0) for cusp & core (R_h,0/r_max,0 = 1/10).
    def tidal_g(x_val: float, alpha: float, beta: float, log10_xs: float) -> float:
        xs = 10.0 ** log10_xs
        return ((1.0 + xs) ** alpha) * (x_val ** beta) / ((x_val + xs) ** alpha)

    tidal_table = {}
    for prof, params in [
        ("cusp_1_10", {"rmax": (0.00, 0.48, 0.00), "Mstar": (1.80, 1.80, -2.08), "Rh": (0.50, 0.42, -2.08)}),
        ("core_1_10", {"rmax": (-0.85, 0.00, 0.00), "Mstar": (2.05, 2.05, -2.33), "Rh": (-0.23, -0.23, 0.00)}),
    ]:
        rows = []
        for x_rem in [1.0, 0.3, 0.1, 0.03, 0.01]:
            rm = tidal_g(x_rem, *params["rmax"])
            ms = tidal_g(x_rem, *params["Mstar"])
            rh = tidal_g(x_rem, *params["Rh"])
            rows.append({
                "x_Mmax_rem": x_rem,
                "log10_Mmax_shift_dex": round(math.log10(x_rem), 4),
                "log10_Mstar_shift_dex": round(math.log10(ms), 4),
                "rmax_over_rmax0": round(rm, 4),
                "Rh_over_Rh0": round(rh, 4),
                "naive_SMHM_bias_dex_alpha2": round(-math.log10(x_rem) + math.log10(ms) / 2.0, 4),
            })
        tidal_table[prof] = rows

    # (e) Exact NFW mass-definition conversion benchmarks (M_vir BN98 -> M_200c) at M_vir = 1e8, 1e9, 1e10
    nfw_conv = {}
    for logm in [8.0, 9.0, 10.0]:
        mv = 10.0 ** logm
        m200, dv, c200 = mvir_bn98_to_m200c(mv, z=0.0, H0=70.0, Om=0.272)
        m200_p, dv_p, c200_p = mvir_bn98_to_m200c(mv, z=0.0, H0=67.74, Om=0.3089)
        nfw_conv[f"logMvir_{logm:.1f}"] = {
            "WMAP7_Delta_vir": round(dv, 3),
            "WMAP7_c200c": round(c200, 3),
            "WMAP7_M200c_over_Mvir": round(m200 / mv, 5),
            "WMAP7_shift_dex": round(math.log10(m200 / mv), 5),
            "Planck16_Delta_vir": round(dv_p, 3),
            "Planck16_c200c": round(c200_p, 3),
            "Planck16_M200c_over_Mvir": round(m200_p / mv, 5),
            "Planck16_shift_dex": round(math.log10(m200_p / mv), 5),
        }

    # (f) Exact NFW central-potential binding energy (for LYRA 2511.21824 audit)
    z_lyra = 20.0
    rhoc_z20 = rho_crit_z(z_lyra, H0=67.3, Om=0.315)
    M_test = ARB(10) ** ARB("5.5") * MSUN_G
    rhoc_z20_cgs = rhoc_z20 * MSUN_G / (KPC_CM ** 3)
    R200_z20 = (3 * M_test / (4 * ARB.pi() * 200 * rhoc_z20_cgs)) ** (ARB(1) / ARB(3))
    c_val = ARB(5)
    f_nfw_true = c_val / nfw_g(c_val)              # |Phi(0)| / (GM200/R200)
    f_lyra_printed = nfw_g(c_val) / c_val          # 1 / f_nfw_true
    E_bind_true = ARB("0.15") * G_CGS * M_test ** 2 / R200_z20 * f_nfw_true
    E_bind_printed = ARB("0.15") * G_CGS * M_test ** 2 / R200_z20 * f_lyra_printed
    E_sn_eff = ARB("0.1") * ARB("1e51")
    # Uniform sphere self-binding energy (3/5) f_b G M^2 / R200
    E_bind_sphere = ARB(3) / ARB(5) * ARB("0.15") * G_CGS * M_test ** 2 / R200_z20
    # NFW exact total potential energy factor |W_NFW|/(GM^2/R200) = c [1 - 1/(1+c)^2 - 2 ln(1+c)/(1+c)] / (2 g(c)^2)
    W_nfw_fac = c_val * (1 - 1 / (1 + c_val) ** 2 - 2 * (1 + c_val).log() / (1 + c_val)) / (2 * nfw_g(c_val) ** 2)
    # Gas tracing NFW inside R200: W_gas = f_b * W_NFW (with factor 1/2 for self vs 1 for test gas in fixed DM pot)
    E_bind_vir_avg = ARB("0.15") * W_nfw_fac * G_CGS * M_test ** 2 / R200_z20

    return {
        "plummer_r3_over_Re": arb_enclosure(r3_arb),
        "plummer_r12_over_Re": arb_enclosure(r12_arb),
        "plummer_r3_over_r12": arb_enclosure(ratio_r3_r12),
        "plummer_4_3_rel_err": arb_to_float(frac_err_4_3),
        "wolf_exact_Re_coeff": arb_to_float(wolf_exact_Re_coeff),
        "wolf_4_Re_rel_err": arb_to_float(wolf_rounded_err),
        "wolf_const_beta_pinch_residual": str(wolf_pinch_residual),
        "wolf_osipkov_merritt_residuals": om_residuals,
        "errani18_asymptotic_mu": errani_mu_checks,
        "errani18_small_gamma_ratio_at_1e4": round(asym_ratio, 6),
        "errani18_tidal_bias_table": tidal_table,
        "nfw_mvir_to_m200c": nfw_conv,
        "lyra_binding_energy_z20_M5p5_c5": {
            "R200c_pc": arb_to_float(R200_z20 / PC_CM),
            "f_nfw_central_exact": arb_to_float(f_nfw_true),
            "f_lyra_printed": arb_to_float(f_lyra_printed),
            "f_ratio_exact_over_printed": arb_to_float(f_nfw_true / f_lyra_printed),
            "W_nfw_factor_c5": arb_to_float(W_nfw_fac),
            "E_bind_central_erg": arb_to_float(E_bind_true),
            "E_bind_vir_avg_erg": arb_to_float(E_bind_vir_avg),
            "E_bind_unif_sphere_erg": arb_to_float(E_bind_sphere),
            "N_SN_true_central": arb_to_float(E_bind_true / E_sn_eff),
            "N_SN_true_vir_avg": arb_to_float(E_bind_vir_avg / E_sn_eff),
            "N_SN_true_sphere": arb_to_float(E_bind_sphere / E_sn_eff),
            "N_SN_printed_formula": arb_to_float(E_sn_eff / E_bind_printed),
            "N_SN_true_central_at_M6p5": arb_to_float(E_bind_true / E_sn_eff * ARB(10) ** (ARB(5) / ARB(3))),
        },
    }


def theorem2_abundance_matching_and_bias() -> dict[str, Any]:
    """Theorem 2: Exact AM convolution, Eddington shift, GK+17 comparison, Malmquist bias, post-reion scatter growth."""
    m, s, eta, alpha, b, sig = sp.symbols("m s eta alpha b sigma", positive=True)
    # Using natural log internally: x = ln M_h, y = ln M_*, n(x) = A * exp(-eta * x),
    # y | x ~ N(alpha * x + b_ln, sig_ln^2).
    # Exact symbolic convolution: p_*(y) = int_{-inf}^{inf} A exp(-eta x) * N(y; alpha x + b_ln, sig_ln^2) dx
    x_s, y_s, b_ln, sig_ln = sp.symbols("x y b_ln sig_ln", real=True)
    sig_p = sp.symbols("sig_p", positive=True)
    A_s = sp.Symbol("A", positive=True)
    integrand = (A_s * sp.exp(-eta * x_s)
                 * sp.exp(-(y_s - alpha * x_s - b_ln) ** 2 / (2 * sig_p ** 2))
                 / (sp.sqrt(2 * sp.pi) * sig_p))
    # Integrate explicitly using SymPy
    p_star = sp.simplify(sp.integrate(integrand, (x_s, -sp.oo, sp.oo)))
    expected_p = (A_s / alpha) * sp.exp(-eta * (y_s - b_ln) / alpha + eta ** 2 * sig_p ** 2 / (2 * alpha ** 2))
    conv_diff = sp.simplify(p_star - expected_p)
    assert conv_diff == 0, f"AM convolution failed: {conv_diff}"

    # Exact Bayes inverse P(x | y): Gaussian with mean and variance
    mean_x_given_y = (y_s - b_ln) / alpha - eta * sig_p ** 2 / alpha ** 2
    var_x_given_y = sig_p ** 2 / alpha ** 2
    # Check ratio integrand / p_star matches N(mean_x_given_y, var_x_given_y)
    post_ratio = sp.simplify(integrand / expected_p)
    gauss_check = sp.exp(-(x_s - mean_x_given_y) ** 2 / (2 * var_x_given_y)) / (sp.sqrt(2 * sp.pi) * sp.sqrt(var_x_given_y))
    bayes_diff = sp.simplify(sp.log(post_ratio) - sp.log(gauss_check))
    assert bayes_diff == 0, f"Bayes inverse failed: {bayes_diff}"

    # Verify in 80-dps Arb (base-10 dex units):
    # Delta <log10 M_h | M_*> = -(eta * ln 10 / alpha^2) * sigma_dex^2
    # Boost factor in SMF = exp(0.5 * (eta * ln 10 / alpha)^2 * sigma_dex^2)
    ln10 = ARB(10).log()
    eta_val = ARB("0.9")  # CDM SHMF / HMF slope d ln n(>M) / d ln M ~ -0.9 at 1e8-1e10 Msun
    alpha_val = ARB("2.0")
    eddington_table = {}
    for sig_dex in ["0.0", "0.2", "0.5", "0.7", "1.0", "1.5", "2.0"]:
        sd = ARB(sig_dex)
        shift_dex = -(eta_val * ln10 / (alpha_val ** 2)) * sd ** 2
        boost = (ARB("0.5") * (eta_val * ln10 / alpha_val) ** 2 * sd ** 2).exp()
        inv_sig = sd / alpha_val
        eddington_table[f"sigma_{sig_dex}"] = {
            "eddington_shift_log10Mh_dex": round(arb_to_float(shift_dex), 5),
            "smf_boost_factor": round(arb_to_float(boost), 4),
            "inverse_scatter_log10Mh_dex": round(arb_to_float(inv_sig), 5),
        }

    # Exact amplitude-matching curve alpha(sigma) anchored at M_pivot = 10^11.5 Msun, M_*_eval = 10^5.5 Msun
    # (dm = log10(M_eval/M_pivot) ~ -3.0 at alpha=2):
    # Match n(>M_*) at sigma to n(>M_*) at sigma=0 with alpha0 = 1.79 (GK17 sats!):
    # -eta/alpha * dy + (eta^2 ln10 / (2 alpha^2)) * sigma^2 = -eta/alpha0 * dy  (where dy = log10(M_*/M_*,piv) < 0)
    # Solve quadratic for 1/alpha! Let u = 1/alpha:
    # (eta ln10 sigma^2 / 2) u^2 + (-dy) u - (-dy)/alpha0 = 0
    alpha0_gk = ARB("1.79")
    dy_sats = ARB("-5.0")  # M_* ~ 10^5 vs pivot ~ 10^10
    gk_compare = []
    for sig_f in [0.0, 0.5, 1.0, 1.5, 2.0]:
        sd = ARB(str(sig_f))
        if sig_f == 0.0:
            a_exact = alpha0_gk
        else:
            A_q = eta_val * ln10 * sd ** 2 / 2
            B_q = -dy_sats  # > 0
            C_q = -(-dy_sats) / alpha0_gk
            # Since A_q > 0, take positive root u = (-B + sqrt(B^2 - 4AC))/(2A), alpha = 1/u
            # Wait check sign: n(>M_*) ~ (M_*/M_piv)^(-eta/alpha) exp(...) -> log10 n = -(eta/alpha) dy + 0.5 (eta^2 ln10 / alpha^2) sd^2
            # Wait: at dy < 0, -(eta/alpha) dy > 0! Both terms positive, so to hold fixed:
            # (-dy) u + (eta ln10 sd^2 / 2) u^2 = (-dy) / alpha0 => A_q u^2 + B_q u + C_q = 0!
            u_pos = (-B_q + (B_q ** 2 - 4 * A_q * C_q).sqrt()) / (2 * A_q)
            a_exact = 1 / u_pos
        a_gk17 = 0.14 * sig_f ** 2 + 0.14 * sig_f + 1.79
        gk_compare.append({
            "sigma_dex": sig_f,
            "alpha_exact_fixed_n_dy_m5": round(arb_to_float(a_exact), 4),
            "alpha_GK17_eq3": round(a_gk17, 4),
            "diff": round(arb_to_float(a_exact) - a_gk17, 4),
        })

    # Constant-scatter invisibility theorem check: d ln n(>M_*) / d ln M_* = -eta / alpha (independent of sigma!)
    dln_n_dln_M = sp.simplify(sp.diff(sp.log(expected_p), y_s))
    assert sp.diff(dln_n_dln_M, sig_p) == 0, "Constant scatter must not alter SMF slope!"

    # Malmquist / left-truncation selection bias (truncated normal, Z >= u):
    # Y = log10 M_* | M_h ~ N(mu, sigma^2), observe only Y >= y_cut. Let u = (y_cut - mu) / sigma.
    # Mean shift   = inverse Mills ratio lambda(u) = phi(u) / (1 - Phi(u)).
    # Median shift = Phi^{-1}((1 + Phi(u)) / 2), equivalently solving sf(m) = 0.5 * sf(u).
    # Variance ratio (around the truncated mean) = 1 + u * lambda(u) - lambda(u)^2.
    def trunc_norm_moments(u_val: float) -> tuple[float, float, float, float]:
        ua = ARB(str(u_val))
        sqrt2 = ARB(2).sqrt()
        phi = (-ua ** 2 / 2).exp() / (2 * ARB.pi()).sqrt()
        sf = ARB("0.5") * (1 - (ua / sqrt2).erf())
        lam = phi / sf
        var_ratio = 1 + ua * lam - lam ** 2
        # Bracket exact median m where sf(m) = 0.5 * sf(u) (strictly monotone decreasing sf)
        sf_target = sf / 2
        lo = ua if ua > 0 else ARB(0)
        hi = lo + 5
        assert ARB("0.5") * (1 - (hi / sqrt2).erf()) < sf_target
        for _ in range(120):
            mid = (lo + hi) / 2
            if ARB("0.5") * (1 - (mid / sqrt2).erf()) > sf_target:
                lo = mid
            else:
                hi = mid
        med_shift = (lo + hi) / 2
        sf_med = ARB("0.5") * (1 - (med_shift / sqrt2).erf())
        assert abs(arb_to_float(sf_med / sf) - 0.5) < 1e-15
        return arb_to_float(lam), arb_to_float(med_shift), arb_to_float(var_ratio), arb_to_float(sf)

    malmquist_table = {}
    for u_val in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]:
        mean_s, med_s, vr, sf_v = trunc_norm_moments(u_val)
        malmquist_table[f"u_{u_val:+.1f}"] = {
            "f_detected": round(sf_v, 5),
            "bias_mean_in_sigma": round(mean_s, 5),
            "bias_median_in_sigma": round(med_s, 5),
            "obs_scatter_over_true": round(math.sqrt(max(0.0, vr)), 5),
        }

    # Exact post-reionization scatter-growth theorem (DarkLight/EDGE/RIGEL mechanism):
    # Suppose log10 M_*(z=0) = log10 M_*(z_re) = alpha_re * m_re + b_re + eps_re, with m_0 = m_re + dm,
    # where Var(eps_re) = sig_re^2, Var(dm | m_0) = sig_g^2, Cov(eps_re, dm | m_0) = rho_rg * sig_re * sig_g.
    # Substituting m_re = m_0 - dm gives exact variance at fixed m_0:
    # Var(log10 M_* | m_0) = sig_re^2 + alpha_re^2 * sig_g^2 - 2 * alpha_re * rho_rg * sig_re * sig_g.
    # Verify required sig_g to match DarkLight sig(z=4)=0.23 -> sig(z=0)=0.547 dex (and 0.49 dex):
    sig_re = ARB("0.23")
    alpha_re = ARB("1.76")
    sig_g_req_547 = ((ARB("0.547") ** 2 - sig_re ** 2) / alpha_re ** 2).sqrt()
    sig_g_req_490 = ((ARB("0.49") ** 2 - sig_re ** 2) / alpha_re ** 2).sqrt()
    # Also check with Munshi+21 alpha=2.0 and sigma_z0=0.73:
    sig_g_req_730 = ((ARB("0.73") ** 2 - sig_re ** 2) / ARB("2.0") ** 2).sqrt()

    return {
        "am_convolution_residual": str(conv_diff),
        "bayes_inverse_log_residual": str(bayes_diff),
        "constant_scatter_slope_expr": str(dln_n_dln_M),
        "eddington_bias_eta0p9_alpha2p0": eddington_table,
        "gk17_vs_exact_amplitude_curve": gk_compare,
        "malmquist_truncation_table": malmquist_table,
        "post_reion_scatter_growth": {
            "sigma_reion_dex": 0.23,
            "alpha_reion_darklight": 1.76,
            "required_sigma_growth_for_0p547dex": round(arb_to_float(sig_g_req_547), 4),
            "required_sigma_growth_for_0p490dex": round(arb_to_float(sig_g_req_490), 4),
            "required_sigma_growth_for_0p730dex_alpha2": round(arb_to_float(sig_g_req_730), 4),
            "physical_note": "DarkLight sigma_z0=0.547 from 0.23 requires only 0.282 dex scatter in halo growth factor M200c(z=0)/M200c(z_reion) (factor ~1.9x) at fixed M200c(z=0).",
        },
    }


def theorem3_fisher_identifiability() -> dict[str, Any]:
    """Theorem 3: Exact Fisher Information & CRLB for SMF-only vs SMF + direct dynamical M200c."""
    # Model: log10 M_* | m ~ N(alpha * (m - 9) + b9, sigma^2), where m = log10(M200c/Msun),
    # with HMF n(>m) = A * 10^{-eta * (m - 9)}.
    # SMF log-density at y = log10 M_*:
    # ln phi(y) = C - (eta * ln10 / alpha) * (y - b9) + 0.5 * (eta * ln10 / alpha)^2 * sigma^2 - ln alpha
    # Notice: (b9, sigma) enter ln phi(y) ONLY through the single scalar combination:
    #   xi(b9, sigma) = b9 + 0.5 * (eta * ln10 / alpha) * sigma^2 !!
    # Therefore the SMF-only 3x3 Fisher matrix for theta = (alpha, b9, sigma) has EXACT RANK <= 2
    # (one zero eigenvalue -> strict structural non-identifiability of b9 vs sigma)!
    # Check Jacobian symbolically in SymPy!
    alpha_s, b9_s, sig_s, eta_s, y_s, ln10_s = sp.symbols("alpha b9 sigma eta y ln10", positive=True)
    b9_r = sp.Symbol("b9_r", real=True)
    ln_phi = (-(eta_s * ln10_s / alpha_s) * (y_s - b9_r)
              + sp.Rational(1, 2) * (eta_s * ln10_s / alpha_s) ** 2 * sig_s ** 2
              - sp.log(alpha_s))
    J_row = sp.Matrix([[sp.diff(ln_phi, alpha_s), sp.diff(ln_phi, b9_r), sp.diff(ln_phi, sig_s)]])
    # Exact null vector v = (0, -eta*ln10*sigma/alpha, 1)^T
    v_null = sp.Matrix([0, -eta_s * ln10_s * sig_s / alpha_s, 1])
    null_check = sp.simplify((J_row * v_null)[0])
    assert null_check == 0, f"Fisher null vector check failed: {null_check}"

    # Now compute exact numerical Fisher matrix for:
    #   (i) SMF-only Poisson counts over 6 bins y in [2.5, 5.5] (total ~ 200 dwarfs, ideal zero-systematics)
    #  (ii) Adding N direct isolated UFD measurements with halo mass error sigma_m = 0.25 dex
    #       (representing optimistic dynamical M200c uncertainties) spanning m ~ U(8.2, 9.8).
    # True fiducial: alpha = 2.0, b9 = 4.5, sigma = 0.55, eta = 0.90.
    alpha0, b90, sig0, eta0 = 2.0, 4.5, 0.55, 0.90
    ln10_f = math.log(10.0)
    # SMF-only Fisher matrix (normalized so total N_SMF = 200)
    y_bins = np.linspace(2.5, 5.5, 13)
    y_mid = 0.5 * (y_bins[:-1] + y_bins[1:])
    raw_lam = np.exp(-(eta0 * ln10_f / alpha0) * (y_mid - b90))
    lam_smf = 200.0 * raw_lam / np.sum(raw_lam)

    def d_ln_phi(yv: float, a: float, b_: float, s: float) -> np.ndarray:
        k = eta0 * ln10_f
        da = k * (yv - b_) / (a ** 2) - k ** 2 * s ** 2 / (a ** 3) - 1.0 / a
        db = k / a
        ds = k ** 2 * s / (a ** 2)
        return np.array([da, db, ds], dtype=float)

    I_smf = np.zeros((3, 3))
    for yv, lv in zip(y_mid, lam_smf):
        g = d_ln_phi(yv, alpha0, b90, sig0)
        I_smf += lv * np.outer(g, g)
    eig_smf = np.linalg.eigvalsh(I_smf)
    # Effective rank check: smallest eigenvalue ~ 0 relative to largest!
    smf_cond_inv = float(max(eig_smf[0], 0.0) / eig_smf[-1])

    # Direct isolated-UFD Fisher matrix per galaxy with halo-mass uncertainty sigma_m:
    # Marginalized likelihood: y_i | m_obs,i ~ N(b9 + alpha*(m_obs,i - 9), sigma^2 + alpha^2 * sigma_m^2)!
    # Let V = sigma^2 + alpha^2 * sigma_m^2, dx = m_obs - 9, E[dx] = 0, E[dx^2] = var_m.
    def fisher_direct_per_galaxy(sig_m: float, var_m: float = 0.25) -> np.ndarray:
        V = sig0 ** 2 + alpha0 ** 2 * sig_m ** 2
        # For Gaussian with mean mu(theta) and variance V(theta):
        # I_jk = E[ (d mu/d th_j)(d mu/d th_k) / V ] + 0.5 * (d V/d th_j)(d V/d th_k) / V^2
        I_mu = np.diag([var_m / V, 1.0 / V, 0.0])
        dV = np.array([2.0 * alpha0 * sig_m ** 2, 0.0, 2.0 * sig0])
        I_V = 0.5 * np.outer(dV, dV) / (V ** 2)
        return I_mu + I_V

    sample_budgets = {}
    for sig_m in [0.0, 0.20, 0.30]:
        I_1 = fisher_direct_per_galaxy(sig_m)
        rows = {}
        for N in [10, 25, 50, 100, 200, 500]:
            I_tot = I_smf + N * I_1
            cov = np.linalg.inv(I_tot)
            crlb = np.sqrt(np.diag(cov))
            rows[f"N_{N}"] = {
                "crlb_alpha": round(float(crlb[0]), 4),
                "crlb_b9_dex": round(float(crlb[1]), 4),
                "crlb_sigma_dex": round(float(crlb[2]), 4),
            }
        # Exact N required (with SMF-only prior) for CRLB(sigma) <= 0.10 dex and <= 0.05 dex:
        n_010 = None
        n_005 = None
        for N in range(1, 5001):
            cs = math.sqrt(float(np.linalg.inv(I_smf + N * I_1)[2, 2]))
            if n_010 is None and cs <= 0.10:
                n_010 = N
            if n_005 is None and cs <= 0.05:
                n_005 = N
                break
        sample_budgets[f"sigma_Mh_{sig_m:.2f}"] = {
            "N_for_0p10dex_sigma": n_010,
            "N_for_0p05dex_sigma": n_005,
            "grid": rows,
        }

    # Exact null-vector numerical verification on I_smf
    vn = np.array([0.0, -eta0 * ln10_f * sig0 / alpha0, 1.0])
    vn_quad = float(vn @ I_smf @ vn)

    return {
        "smf_null_vector_symbolic_residual": str(null_check),
        "smf_fisher_eigenvalues": [float(e) for e in eig_smf],
        "smf_fisher_min_over_max_eig": smf_cond_inv,
        "smf_null_vector_quadform": vn_quad,
        "smf_plus_direct_crlb": sample_budgets,
        "fiducial_params": {"alpha": alpha0, "b9": b90, "sigma_dex": sig0, "eta": eta0, "N_SMF": 200, "var_logM200c": 0.25},
    }


def run_all() -> dict[str, Any]:
    return {
        "theorem1_jeans_virial_tidal": theorem1_jeans_virial_tidal(),
        "theorem2_abundance_matching_and_bias": theorem2_abundance_matching_and_bias(),
        "theorem3_fisher_identifiability": theorem3_fisher_identifiability(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_all(), indent=2, sort_keys=True))
