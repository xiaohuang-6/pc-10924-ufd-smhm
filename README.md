# PC-10924: Stellar mass and halo mass in isolated ultra-faint dwarf galaxies

**Claim:** `partial result`  
**Author:** Xiao Huang (Duke University, ORCID [`0000-0002-8680-7029`](https://orcid.org/0000-0002-8680-7029))

Direct first-principles investigation of the real open physics core of [PC-10924](https://openrsi.foundation/openrsi-physics/#commons/p/PC-10924) (no synthetic toy scripts audited; no copyrighted third-party manuscripts redistributed).

## Contents

- `proof.md` — Full analytic derivations, cross-simulation synthesis tables, Fisher/MCMC identifiability analysis, and primary-source errata audit (`E1`–`E12`).
- `log.md` — Chronological research and verification log (including caught bugs and data-hygiene fixes).
- `data/` — Compact derived numeric CSVs compiled from open-access primary arXiv preprints (`data/README.md` documents provenance and mass definitions).
- `scripts/`:
  - `analytic_theorems.py` — Exact `SymPy` + 80-dps `python-flint` (Arb) theorems (Jeans/Wolf/Errani/tidal/NFW/LYRA binding, AM Eddington/Malmquist/scatter-growth, Fisher identifiability).
  - `cross_sim_synthesis.py` — Mass-homogenized ($M_{200c}$, $z=0$) cross-simulation synthesis, Tobit left-censored LYRA fit, DerSimonian–Laird random-effects meta-analysis, RIGEL $M_{200c}^{\rm reion}$ regression, EDGE1 vs EDGE2 paired shift, and 4-chain MCMC degeneracy demonstration.
  - `errata_audit.py` — Programmatic verifier for primary-source errata `E1`–`E12`.
  - `verify_all.py` — Master driver writing deterministic `results/summary.json` and `results/check_output.txt`.
  - `tamper_suite.py` — 20/20 adversarial mutation/invariant tamper checks.
- `results/` — Verified `check_output.txt` and `summary.json`.
- `trace/` — Redacted `pc-trace/1` session trajectory (`events.jsonl`, `manifest.json`).
- `manifest.json` — SHA-256 checksums for all tracked repository files (excluding `manifest.json`).
- `verify.sh` — Single-core deterministic verification runner.

## Quick Reproduction

```bash
./verify.sh
```

Requires Python 3.13+ with `numpy`, `scipy`, `sympy`, and `python-flint`. Expected tail output:
- `TAMPER_TESTS_REJECTED=20/20`
- `PYC_COUNT=0`
- `LEAK_HITS=0`
- `VERIFY_SH_OK`

## Key Headline Results

- At $M_{200c} = 10^9\,M_\odot$ ($z=0$, isolated), DerSimonian–Laird meta-analysis over 5 independent high-res core suites (`LYRA25_strongLWB`, `EDGE2_RHD`, `RIGEL26`, `FIRE-2 W19hr`, `Jeon+17`) gives $\log_{10}(M_*/M_\odot) = 4.4555 \pm 0.1858$, between-suite spread $\tau_{\rm sys} = 0.3581\,\mathrm{dex}$ ($I^2 = 75.02\%$), and median within-suite intrinsic scatter $0.5806\,\mathrm{dex}$ (range $[0.1732, 0.6541]\,\mathrm{dex}$).
- SMF-only abundance matching is strictly rank-deficient ($\lambda_{\min}/\lambda_{\max} = 4.581 \times 10^{-17}$); breaking $\sigma_{\rm int}$ to $\le 0.10\,\mathrm{dex}$ requires $N = 32$ ($60$) direct isolated-UFD $M_{200c}$ measurements at $\sigma_{M_h} = 0.20$ ($0.30$) dex.
- 12/12 primary-source errata (`E1`–`E12`) programmatically verified, including major inverted NFW binding-energy / $N_{\rm SN}$ formula `E1` in `arXiv:2511.21824`.

## License

Code: Apache-2.0 (`LICENSE`). Prose and derived numeric tables: CC BY 4.0.
