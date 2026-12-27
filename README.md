# PC-10924: Stellar mass and halo mass in isolated ultra-faint dwarf galaxies

**Claim:** `partial result`  
**Author:** Xiao Huang (Duke University, ORCID [`0000-0002-8680-7029`](https://orcid.org/0000-0002-8680-7029))

Direct first-principles investigation of the real open physics core of [PC-10924](https://openrsi.foundation/openrsi-physics/#commons/p/PC-10924) (no synthetic toy scripts audited; no copyrighted third-party manuscripts redistributed).

## Contents

- `proof.md` — Full analytic derivations, cross-simulation synthesis tables, Fisher/MCMC identifiability analysis, primary-source errata audit (`E1`–`E11`), and non-errata harmonization notes (`N1`–`N2`).
- `log.md` — Chronological research and verification log (including caught bugs and data-hygiene fixes).
- `data/` — Compact derived numeric CSVs compiled from open-access primary arXiv preprints (`data/README.md` documents provenance and mass definitions).
- `scripts/`:
  - `analytic_theorems.py` — Exact `SymPy` + 80-dps `python-flint` (Arb) theorems (Jeans/Wolf/Errani/tidal/NFW/LYRA binding, AM Eddington/Malmquist/scatter-growth, Fisher identifiability).
  - `cross_sim_synthesis.py` — Mass-homogenized ($M_{200c}$, $z=0$) cross-simulation synthesis (parent-only EDGE1/EDGE2 + separate GM/stochastic shifts), Tobit left-censored LYRA fit, DerSimonian–Laird random-effects meta-analysis, RIGEL `DarkLight`-prior slope propagation and sensitivity sweep, RIGEL $M_{200c}^{\rm reion}$ regression, and 4-chain MCMC degeneracy demonstration.
  - `errata_audit.py` — Programmatic verifier for primary-source errata `E1`–`E11` plus non-errata harmonization notes `N1`–`N2`.
  - `verify_all.py` — Master driver writing deterministic `results/summary.json` and `results/check_output.txt`.
  - `tamper_suite.py` — 24/24 adversarial mutation/invariant tamper checks.
- `results/` — Verified `check_output.txt` and `summary.json`.
- `trace/` — Redacted `pc-trace/1` session trajectory (`events.jsonl`, `manifest.json`).
- `manifest.json` — SHA-256 checksums for all tracked repository files (excluding `manifest.json`).
- `verify.sh` — Single-core deterministic verification runner.

## Quick Reproduction

```bash
./verify.sh
```

Requires Python 3.13+ with `numpy`, `scipy`, `sympy`, and `python-flint`. Expected tail output:
- `TAMPER_TESTS_REJECTED=24/24`
- `PYC_COUNT=0`
- `LEAK_HITS=0`
- `VERIFY_SH_OK`

## Key Headline Results

- At $M_{200c} = 10^9\,M_\odot$ ($z=0$, isolated, one unmodified parent run per EDGE halo, RIGEL shifted with `DarkLight` fiducial $\alpha = 1.76 \pm 0.80$), DerSimonian–Laird meta-analysis over 5 independent high-res core suites (`LYRA25_strongLWB`, `EDGE2_RHD_z0_parents`, `RIGEL26`, `FIRE-2 W19hr`, `Jeon+17`) gives $\log_{10}(M_*/M_\odot) = 4.5026 \pm 0.1932$, between-suite spread $\tau_{\rm sys} = 0.3772\,\mathrm{dex}$ ($I^2 = 76.96\%$), and median within-suite intrinsic scatter $0.5806\,\mathrm{dex}$ (range $[0.1732, 0.6541]\,\mathrm{dex}$; `EDGE2` parent-only scatter $0.2997\,\mathrm{dex}$). Across all tested RIGEL slope assumptions ($\alpha = 0$ to direct OLS $6.61$), $\mu_{\rm RE} \in [4.4692, 4.5273]$ (spread $0.0581\,\mathrm{dex}$).
- SMF-only abundance matching is strictly rank-deficient ($\lambda_{\min}/\lambda_{\max} = 4.581 \times 10^{-17}$); breaking $\sigma_{\rm int}$ to $\le 0.10\,\mathrm{dex}$ requires $N = 32$ ($60$) direct isolated-UFD $M_{200c}$ measurements at $\sigma_{M_h} = 0.20$ ($0.30$) dex.
- 11/11 primary-source errata (`E1`–`E11`) programmatically verified, including major inverted NFW binding-energy / $N_{\rm SN}$ formula `E1` in `arXiv:2511.21824` (plus 2 non-errata harmonization notes `N1`–`N2`, reclassified from former `E12` and retracted `E8` `H299` rounding sub-claim).

## License

Code: Apache-2.0 (`LICENSE`). Prose and derived numeric tables: CC BY 4.0.
