# Stellar Mass and Halo Mass in Isolated Ultra-Faint Dwarf Galaxies (`PC-10924`)

**Claim classification:** `partial result`  
**Author:** Xiao Huang (Duke University, ORCID `0000-0002-8680-7029`)  
**Reproducibility:** `./verify.sh` (deterministic single-core Python 3.13, `SymPy`, `python-flint` 80-dps Arb, `numpy`, `scipy`; `TAMPER_TESTS_REJECTED=20/20`, `PYC_COUNT=0`, `LEAK_HITS=0`, double-run byte-identical).

---

## 1. Executive Summary and Scope

For isolated cold-dark-matter (CDM) dwarf galaxies at $z=0$ with $M_* \lesssim 10^5\,M_\odot$ and present-day halo mass $M_{200c} \sim 10^8\text{--}10^{10}\,M_\odot$, determining the true median stellar mass $\langle\log_{10} M_* \mid M_{200c}\rangle$ and its intrinsic galaxy-to-galaxy scatter $\sigma_{\log M_* \mid M_{200c}}$ remains open. This work directly addresses the real physics core of PC-10924 along four axes:

1. **Certified analytic theorems (`SymPy` + 80-dps `flint.arb`):** (i) spherical Jeans pinch (`Wolf+10`), exact Plummer radii, `Errani+18` asymptotic virial factor $\mu_\gamma(\lambda)$, tidal-stripping bias on pre-infall $M_{200c}$, NFW mass-definition conversion ($M_{\rm vir} \leftrightarrow M_{200c}$), and exact NFW central binding energy; (ii) closed-form abundance-matching convolution, Bayes inverse Eddington shift, slope–scatter degeneracy vs `Garrison-Kimmel+17`, constant-scatter SMF slope invariance, Malmquist/threshold truncation bias, and post-reionization scatter growth; (iii) exact structural rank deficiency of SMF-only abundance matching and Cramér–Rao sample-size budgets for direct isolated-UFD dynamical $M_{200c}$ measurements.
2. **Homogenized cross-simulation synthesis ($z=0$, $M_{200c}$):** Synthesizes individual halo catalogs from **LYRA** (`2511.21824`, 63 unique halos $\times$ 2 LWBs), **EDGE1 & EDGE2** (`2503.03813`, 18 $z=0$ halos, 2 non-$z=0$ excluded), **RIGEL** (`2609.09267`, 8 halos), **FIRE-2** (`1812.02749` + `1611.02281`, BN98 $M_{\rm vir} \to M_{200c}$, satellites excluded), **Jeon+17** (`1702.07355`, 6 halos), and **GEAR** (`1801.06222`, 27 halos with $\Delta_c\approx 138.7$ converted to $\Delta_c=200$), while keeping **SIRIUS** (`2602.22206`, $t=1.2\,\mathrm{Gyr}$) strictly excluded from $z=0$ inference. Across the **5 independent high-resolution $z=0$ core suites** (`LYRA25_strongLWB`, `EDGE2_RHD`, `RIGEL26`, `FIRE2_W19hr`, `Jeon17`), DerSimonian–Laird random-effects meta-analysis at $M_{200c} = 10^9\,M_\odot$ gives:
   - **Median/mean $\log_{10}(M_*/M_\odot) = 4.4555 \pm 0.1858$** ($M_* \approx 2.85 \times 10^4\,M_\odot$),
   - **Between-suite subgrid/physics systematic spread $\tau_{\rm sys} = 0.3581\,\mathrm{dex}$** ($Q = 16.011$, $\mathrm{df}=4$, $p = 3.004 \times 10^{-3}$, $I^2 = 75.02\%$),
   - **Within-suite intrinsic scatter median $\sigma_{\rm int} = 0.5806\,\mathrm{dex}$** (range $[0.1732, 0.6541]\,\mathrm{dex}$ across the 5 core suites; Tobit-uncensored LYRA strong-LWB reaches $\sigma_{\rm Tobit} = 0.9932\,\mathrm{dex}$ when dark halos are treated as left-censored).
   - **Halo mass corresponding to $M_* = 10^5\,M_\odot$:** $\log_{10}(M_{200c}/M_\odot) = 8.92\text{--}9.52$ across `DarkLight` and the four sloped core suites (`LYRA25_strong`: $9.02$, `EDGE2`: $9.17$, `Jeon+17`: $9.31$, `FIRE-2`: $9.52$).
3. **Fisher identifiability & MCMC verification:** Proves SMF-only abundance matching has an exact zero-eigenvalue direction ($\lambda_{\min}/\lambda_{\max} = 4.581 \times 10^{-17}$, symbolic residual $0$), yielding $\mathrm{corr}(b_9, \sigma) = -0.8901$ and posterior $\mathrm{std}(\sigma) = 0.5648\,\mathrm{dex}$ in seeded MCMC; adding $N = 32$ ($60$) isolated UFDs with direct dynamical $M_{200c}$ errors $\sigma_{M_h} = 0.20$ ($0.30$) dex breaks the degeneracy to $\mathrm{CRLB}(\sigma) \le 0.10\,\mathrm{dex}$ (`SMF+40` MCMC: $\sigma = 0.5390 \pm 0.0984\,\mathrm{dex}$, truth $0.55$, $\max \hat{R} = 1.0015$).
4. **Primary-source errata audit (`E1`–`E12`):** Twelve programmatically verified discrepancies spanning `2511.21824` (including the major `E1` inverted NFW binding-energy / $N_{\rm SN}$ formula), `2408.15214`, `2509.20444`, `2602.22206`, `1801.06222`, `2101.05822`, `1912.03303`, and cross-suite mass definitions.

**Why this is strictly a `partial result`:** No new cosmological RHD zoom-in suite or deep spectroscopic census of isolated field UFDs is performed here. Because between-suite systematics ($\tau_{\rm sys} = 0.358\,\mathrm{dex}$ in the 5 core suites; $0.679\,\mathrm{dex}$ across all 8 runs including GEAR and weak-LWB LYRA) remain comparable to within-suite scatter, and because observational constraints on isolated field UFDs below $M_* \sim 10^5\,M_\odot$ do not yet exist in the required numbers ($N \gtrsim 32\text{--}60$ with dynamical $M_{200c}$), the exact true CDM median and scatter remain open.

---

## 2. Theorem 1: Jeans, Virial, Tidal, and NFW Foundations

Implemented and certified in `scripts/analytic_theorems.py`.

### 2.1 Wolf et al. (2010) pinch radius and exact Plummer geometry

For a spherical tracer of number density $\nu(r)$ with logarithmic slope $\gamma_*(r) \equiv -\mathrm{d}\ln\nu/\mathrm{d}\ln r$ and constant radial velocity dispersion $\sigma_r^2$ and constant anisotropy $\beta = 1 - \sigma_t^2/\sigma_r^2$, the spherical Jeans equation gives
$$
\frac{G M(r)}{r} = \sigma_r^2 \bigl[\gamma_*(r) - 2\beta\bigr],
$$
while the luminosity-averaged line-of-sight dispersion obeys
$$
\langle\sigma_{\rm los}^2\rangle = \left(1 - \frac{2}{3}\beta\right)\sigma_r^2.
$$
Evaluating at the pinch radius $r_3$ where $\gamma_*(r_3) = 3$ cancels $\beta$ **identically** (`SymPy` residual `0`):
$$
\frac{G M(r_3)}{r_3} = 3\langle\sigma_{\rm los}^2\rangle \quad \forall\,\beta.
$$
For a Plummer sphere $\nu(r) = \frac{3}{4\pi a^3}(1 + r^2/a^2)^{-5/2}$ (projected half-light radius $R_e = a$, verified symbolically by Abel projection):
- **Pinch radius:** $r_3/R_e = \sqrt{3/2} = 1.224744871391589\ldots$ (Arb 80-dps enclosure radius $2.11\times 10^{-81}$).
- **3D half-light radius:** $r_{1/2}/R_e = (2^{2/3}-1)^{-1/2} = 1.304766026504107\ldots$ (Arb radius $8.63\times 10^{-81}$). The common approximation $r_{1/2} \approx \frac{4}{3}R_e$ incurs a $+2.189\%$ overestimate, so $M_{1/2} = 3 r_{1/2}\langle\sigma_{\rm los}^2\rangle/G = 3.914298\,R_e\langle\sigma_{\rm los}^2\rangle/G$ (Wolf+10's rounded coefficient $4.0$ is $+2.189\%$ high relative to exact Plummer).
- **Pinch vs half-light ratio:** $r_3/r_{1/2} = 0.938670111355581\ldots$ ($-6.13\%$).
- **Osipkov–Merritt anisotropy residual:** For $\beta(r) = r^2/(r^2+r_a^2)$ at constant $\sigma_r$, the relative mass residual at $r_3$ is $0.000\%$ ($r_a/R_e=1$), $-7.186\%$ ($r_a/R_e=2$), $-5.277\%$ ($r_a/R_e=5$), and $-2.464\%$ ($r_a/R_e=10$).

### 2.2 Errani, Peñarrubia & Walker (2018) asymptotic virial factor

For a massless Plummer tracer embedded deeply ($R_h/r_{\max} \to 0$) in a power-law DM halo $\rho \propto r^{-\gamma}$ ($0 < \gamma < 5$), the scalar virial theorem gives $M(<\lambda R_h) = \mu_\gamma(\lambda)\,\lambda R_h\,\langle\sigma_{\rm los}^2\rangle/G$ with
$$
\mu_\gamma(\lambda) = \frac{2\lambda^{2-\gamma}}{\mathrm{B}\!\left(\frac{\gamma}{2},\frac{5-\gamma}{2}\right)}.
$$
Symbolic integration via `SymPy` agrees with 80-dps `flint.arb` at $\lambda = 1.8$ across $\gamma \in \{\frac{1}{2}, 1, \frac{3}{2}, 2, \frac{5}{2}\}$ to $\le 8.43\times 10^{-81}$:

| $\gamma$ | Closed-form $\mu_\gamma(\lambda)$ | $\mu_\gamma(1.8)$ | $\|\text{SymPy}-\text{Arb}\|$ |
|---|---|---|---|
| $1/2$ | $24\sqrt{\pi}\lambda^{3/2}/(5\Gamma(1/4)^2)$ | $1.56301369$ | $0$ |
| $1$ | $3\lambda/2$ | $2.70000000$ | $0$ |
| $3/2$ | $2\sqrt{\pi}\sqrt{\lambda}/\Gamma(3/4)^2$ | $3.16718618$ | $8.43\times 10^{-81}$ |
| $2$ | $3$ (scale-free!) | $3.00000000$ | $0$ |
| $5/2$ | $24\sqrt{\pi}/(\sqrt{\lambda}\Gamma(1/4)^2)$ | $2.41205816$ | $4.22\times 10^{-81}$ |

In the cored limit $\gamma \to 0^+$, $\mathrm{B}(\gamma/2,(5-\gamma)/2) \sim 2/\gamma$, so $\mu_\gamma(\lambda) \sim \gamma\lambda^2 \to 0$ (verified at $\gamma=10^{-4}$: ratio $\mu/(\gamma\lambda^2) = 1.000064$).

### 2.3 Tidal-stripping bias from `Errani+18` tidal tracks

Using `Errani+18` Table 2 fits $g(x) = (1+x_s)^\alpha x^\beta/(x+x_s)^\alpha$ ($x = M_{\max}/M_{\max,0}$, initial segregation $R_{h,0}/r_{\max,0} = 1/10$), the naive SMHM bias $\Delta_{\rm bias} = -\log_{10} x + \frac{1}{2}\log_{10}(M_*/M_{*,0})$ (for slope $\alpha_{\rm SMHM}=2$) demonstrates why satellite dynamics cannot be substituted unmodeled for isolated $M_{200c}$:

| $x = M_{\max}/M_{\max,0}$ | Cusp $\log_{10}(M_*/M_{*,0})$ | Cusp bias [dex] | Core $\log_{10}(M_*/M_{*,0})$ | Core bias [dex] |
|---|---|---|---|---|
| $0.30$ | $-0.0149$ | $+0.5154$ | $-0.0096$ | $+0.5181$ |
| $0.10$ | $-0.0560$ | $+0.9720$ | $-0.0365$ | $+0.9817$ |
| $0.03$ | $-0.1848$ | $+1.4305$ | $-0.1248$ | $+1.4605$ |
| $0.01$ | $-0.4667$ | $+1.7667$ | $-0.3375$ | $+1.8313$ |

### 2.4 Exact NFW mass-definition conversion ($M_{\rm vir} \leftrightarrow M_{200c}$)

Solving $g(c_{\rm out})/c_{\rm out}^3 = (\Delta_{\rm out}/\Delta_{\rm in})\,g(c_{\rm in})/c_{\rm in}^3$ with $g(x) = \ln(1+x) - x/(1+x)$ in 80-dps Arb and self-consistent Dutton & Macciò (2014) $c_{200c}(M_{200c})$ gives:

| $\log_{10}(M_{\rm vir}/M_\odot)$ | WMAP7 $M_{200c}/M_{\rm vir}$ ($\Delta_{\rm vir}=97.29$) | Shift [dex] | Planck16 $M_{200c}/M_{\rm vir}$ ($\Delta_{\rm vir}=102.36$) | Shift [dex] |
|---|---|---|---|---|
| $8.0$ | $0.89356$ | $-0.04888$ | $0.90042$ | $-0.04555$ |
| $9.0$ | $0.88423$ | $-0.05343$ | $0.89164$ | $-0.04981$ |
| $10.0$ | $0.87362$ | $-0.05868$ | $0.88164$ | $-0.05471$ |

### 2.5 Exact NFW binding energy and supernova evacuation criterion

For an NFW halo of mass $M_{200c}$ and concentration $c = R_{200c}/r_s$, the central potential depth is $|\Phi(0)| = \frac{G M_{200c}}{R_{200c}} \frac{c}{g(c)}$ and the total gravitational potential energy is $|W_{\rm NFW}| = \frac{G M_{200c}^2}{R_{200c}} \frac{c}{2g(c)^2}[1 - (1+c)^{-2} - 2\ln(1+c)/(1+c)]$. At $z=20$, $M_{200c}=10^{5.5}\,M_\odot$, $c=5$, $f_b=0.15$, $\epsilon=0.1$, $E_{\rm SN}=10^{51}\,\mathrm{erg}$ ($R_{200c}=100.96\,\mathrm{pc}$ for $H_0=67.3, \Omega_m=0.315$):
- Central potential factor $f_{\rm exact}(5) = c/g(c) = 5.2169$ vs `LYRA` printed $g(c)/c = 0.1917$ (**$27.2159\times$** reciprocal error; see `E1`).
- $E_{\rm bind,central} = 6.6285\times 10^{49}\,\mathrm{erg} \implies N_{\rm SN}^{\rm central} = E_{\rm bind}/(\epsilon E_{\rm SN}) = 0.6629$ (virial-average $0.1297$; uniform sphere $0.0762$), vs `LYRA` printed `0.04` (**$16.57\times$** low) and printed formula evaluation `41.0588`. At $M_{200c}=10^{6.5}\,M_\odot$, $N_{\rm SN}^{\rm central} = 30.77$.

---

## 3. Theorem 2: Abundance Matching, Eddington Bias, Malmquist Censoring, and Scatter Growth

For a power-law halo mass function $n(x) = A e^{-\eta x}$ ($x = \ln M_h$) and log-normal SMHM $y \mid x \sim \mathcal{N}(\alpha x + b_{\ln}, \sigma_{\ln}^2)$ ($y = \ln M_*$), exact `SymPy` integration (residual `0`) gives the stellar mass function:
$$
p_*(y) = \frac{A}{\alpha}\exp\!\left[-\frac{\eta}{\alpha}(y - b_{\ln}) + \frac{\eta^2 \sigma_{\ln}^2}{2\alpha^2}\right],
$$
and exact Bayes inverse (log-ratio residual `0`):
$$
x \mid y \sim \mathcal{N}\!\left(\frac{y-b_{\ln}}{\alpha} - \frac{\eta\sigma_{\ln}^2}{\alpha^2},\; \frac{\sigma_{\ln}^2}{\alpha^2}\right).
$$
In base-10 dex units, $\Delta\langle\log_{10} M_h \mid M_*\rangle = -(\eta\ln 10/\alpha^2)\sigma_{\rm dex}^2$, SMF boost $= \exp[\frac{1}{2}(\eta\ln 10/\alpha)^2\sigma_{\rm dex}^2]$, and inverse scatter $= \sigma_{\rm dex}/\alpha$.

- **Constant-scatter invisibility:** $\partial[\mathrm{d}\ln p_*/\mathrm{d}y]/\partial\sigma = 0$ identically; constant scatter uniformly rescales the SMF amplitude without altering the faint-end slope $-\eta/\alpha$.
- **Eddington shift & SMF boost ($\eta = 0.9, \alpha = 2.0$):**

| $\sigma_{\rm dex}$ | $\Delta\langle\log_{10} M_h \mid M_*\rangle$ [dex] | SMF boost | $\sigma_{\log M_h \mid M_*}$ [dex] |
|---|---|---|---|
| $0.2$ | $-0.02072$ | $1.0217\times$ | $0.10$ |
| $0.5$ | $-0.12952$ | $1.1436\times$ | $0.25$ |
| $0.7$ | $-0.25386$ | $1.3009\times$ | $0.35$ |
| $1.0$ | $-0.51808$ | $1.7106\times$ | $0.50$ |
| $1.5$ | $-1.16568$ | $3.3462\times$ | $0.75$ |
| $2.0$ | $-2.07233$ | $8.5614\times$ | $1.00$ |

- **Comparison to `Garrison-Kimmel+17` Eq. (3):** Holding fixed $n(>M_*)$ at $\Delta y = -5.0$ dex below the pivot ($\alpha_0 = 1.79$, $\eta = 0.9$) gives $\alpha(\sigma) = 1.79, 1.840, 1.978, 2.174, 2.407$ at $\sigma = 0, 0.5, 1.0, 1.5, 2.0$ dex, closely tracking `GK+17` Eq. (3) ($1.79, 1.895, 2.07, 2.315, 2.63$; residual $\le 0.22$ dex arising from curvature of the ELVIS subhalo mass function).
- **Malmquist / left-truncation bias:** Observing only $Y \ge y_c$ with $u = (y_c - \mu)/\sigma$ shifts the sample mean up by $\sigma\lambda(u)$ and compresses observed scatter by $\sqrt{1 + u\lambda(u) - \lambda(u)^2}$, where $\lambda(u) = \phi(u)/[1-\Phi(u)]$. At $50\%$ detection ($u = 0$), median $M_*$ is biased high by **$+0.7979\,\sigma$** and observed scatter shrinks to **$0.6028\,\sigma$**; at $15.9\%$ detection ($u = +1.0$), bias is **$+1.5251\,\sigma$** and scatter shrinks to **$0.4462\,\sigma$**.
- **Post-reionization scatter growth:** If $M_*$ freezes at reionization ($\sigma_{\rm reion} = 0.23\,\mathrm{dex}$, `DarkLight`) while $\log_{10} M_{200c}(z=0) = \log_{10} M_{200c}(z_{\rm reion}) + \Delta m$ with $\mathrm{Var}(\Delta m \mid M_{200c,0}) = \sigma_g^2$, then (for uncorrelated residual $\epsilon_{\rm reion}$) $\sigma_{z=0}^2 = \sigma_{\rm reion}^2 + \alpha_{\rm reion}^2 \sigma_g^2$. Reproducing `DarkLight`'s $\sigma(10^9) = 0.547\,\mathrm{dex}$ ($\alpha = 1.76$) requires only **$\sigma_g = 0.2820\,\mathrm{dex}$** ($\approx 1.9\times$ halo growth diversity; $0.2458\,\mathrm{dex}$ for `0.49`, $0.3464\,\mathrm{dex}$ for `0.73` at $\alpha=2$).

---

## 4. Theorem 3: Structural Non-Identifiability of SMF-Only Fits and Sample-Size Budgets

In the SMF log-density $\ln\phi(y) = C - (\eta\ln 10/\alpha)(y - b_9) + \frac{1}{2}(\eta\ln 10/\alpha)^2\sigma^2 - \ln\alpha$, the normalization $b_9$ and scatter $\sigma$ enter **exclusively** through $b_9 + \frac{1}{2}(\eta\ln 10/\alpha)\sigma^2$. Consequently, the exact null vector
$$
v = \left(0,\; -\frac{\eta\ln 10\,\sigma}{\alpha},\; 1\right)^{\mathsf{T}}
$$
annihilates the score row identically (`SymPy` residual `0`). Numerically (`N_SMF = 200`, $\alpha=2.0, b_9=4.5, \sigma=0.55, \eta=0.90$), the $3\times 3$ Fisher eigenvalues are $[2.84\times 10^{-14},\, 11.96,\, 620.37]$ ($\lambda_{\min}/\lambda_{\max} = 4.581\times 10^{-17}$).

Adding $N$ isolated UFDs with independent direct $M_{200c}$ measurements (error $\sigma_{M_h}$, $\mathrm{Var}(\log_{10} M_{200c}) = 0.25$) restores full rank:

| Halo mass error $\sigma_{M_h}$ [dex] | $N$ for $\mathrm{CRLB}(\sigma)\le 0.10$ dex | $N$ for $\mathrm{CRLB}(\sigma)\le 0.05$ dex | $\mathrm{CRLB}(\alpha, b_9, \sigma)$ at $N=50$ |
|---|---|---|---|
| $0.00$ | $15$ | $59$ | $(0.0715, 0.0705, 0.0542)$ |
| $0.20$ | $32$ | $129$ | $(0.0794, 0.0865, 0.0792)$ |
| $0.30$ | $60$ | $259$ | $(0.0867, 0.1031, 0.1084)$ |

Seeded 4-chain RW-Metropolis MCMC (`seed=10924`, $N_{\rm SMF}=197$, truth $\alpha=2.0, b_9=4.5, \sigma=0.55$) confirms this theorem directly:
- **SMF-only:** $\mathrm{corr}(b_9, \sigma) = -0.8901$, $\sigma = 1.0249 \pm 0.5648$ ($16\text{--}84\%$: $[0.3502, 1.6840]$; $\max\hat{R}=1.0250$).
- **SMF + 40 direct UFDs ($\sigma_{M_h}=0.20$):** $\mathrm{corr}(b_9, \sigma) = -0.3612$, $\sigma = 0.5390 \pm 0.0984$ ($16\text{--}84\%$: $[0.4421, 0.6334]$; $\max\hat{R}=1.0015$).

---

## 5. Cross-Simulation Synthesis at $z=0$ ($M_{200c} = 10^9\,M_\odot$)

All fits center at $x = \log_{10}(M_{200c}/M_\odot) - 9$. FIRE-2 BN98 $M_{\rm vir}$ is converted to $M_{200c}$ using exact NFW conversion (Sec. 2.4; satellites `m10qsat`, `m10vsat` excluded); GEAR is converted from implied $\Delta_c = 138.7$ to $200.0$; LYRA duplicate rows (`halo 115`, `halo 135`) are removed; EDGE non-$z=0$ halos (`Halo 383 z=0.9`, `Halo 153 z=0.6`) and SIRIUS (`t=1.2 Gyr`) are excluded from $z=0$ meta-analysis.

| Suite (source) | $n$ | $b_9 = \log_{10} M_*(10^9)$ | Slope $\alpha$ | Residual $\sigma$ [dex] | Notes |
|---|---|---|---|---|---|
| `LYRA25_strongLWB` ($M\ge 8.5$, `2511.21824`) | $13$ | $4.9327 \pm 0.2151$ | $3.373$ | $0.6423$ | Core; $\log_{10} M_{50}=8.430$ |
| `LYRA25_strongLWB` (Tobit, all 63) | $63$ ($45$ dark) | $4.6828$ | $3.509$ | $0.9932$ | Left-censored at $10^{2.5}\,M_\odot$ |
| `LYRA25_weakLWB` ($M\ge 8.5$, `2511.21824`) | $14$ | $5.3503 \pm 0.0793$ | $1.192$ | $0.2379$ | $\log_{10} M_{50}=7.016$; paired $\Delta=+1.061$ dex |
| `EDGE1` ($z=0$, `2503.03813`) | $14$ | $4.7951 \pm 0.1613$ | $2.357$ | $0.3021$ | No RT |
| `EDGE2_RHD` ($z=0$, `2503.03813`) | $18$ | $4.4711 \pm 0.2456$ | $3.141$ | $0.4791$ | Core; E2$-$E1 paired: $-0.134$ ($<2\times 10^9$), $+0.085$ ($\ge 2\times 10^9$) |
| `RIGEL26` ($z=0$, `2609.09267`) | $8$ | $4.8062 \pm 0.2313$ (adj. to $10^9$) | — | $0.6541$ | Core; raw med $4.437$, range $2.003$ dex; $R^2(M_{200c}^{\rm reion})=0.7978$ |
| `FIRE-2 W19hr` ($M_{200c}$, `1812.02749`) | $9$ | $3.9674 \pm 0.1988$ | $2.003$ | $0.5806$ | Core; raw BN98 $b_9=3.860$; w/ Fitts+17 ($n=23$): $b_9=4.044, \sigma=0.587$ |
| `Jeon+17` ($M_{200c}$, `1702.07355`) | $6$ | $4.1713 \pm 0.1626$ | $2.713$ | $0.1732$ | Core; Pop III + reionization |
| `GEAR18` ($\Delta_c=200$ conv., `1801.06222`) | $27$ | $6.0379 \pm 0.1292$ | $2.272$ | $0.6236$ | Raw $\Delta_c\approx 139$: $b_9=5.965$ |
| *`SIRIUS26` ($t=1.2\,\mathrm{Gyr}$, excluded)* | $8$ | *med $5.5570$* | — | *$0.7521$* | Range $1.757$ dex; NOT $z=0$ |

**DerSimonian–Laird random-effects meta-analysis at $M_{200c}=10^9\,M_\odot$:**
- **5 independent high-res core suites:** $\mu_{\rm RE} = 4.4555 \pm 0.1858$, $\tau_{\rm sys} = 0.3581\,\mathrm{dex}$, $Q=16.011$ ($\mathrm{df}=4, p=0.003004$), $I^2=75.02\%$.
- **All 8 runs (incl. GEAR, EDGE1, LYRA-weak):** $\mu_{\rm RE} = 4.8277 \pm 0.2487$, $\tau_{\rm sys} = 0.6791\,\mathrm{dex}$, $Q=140.087$ ($\mathrm{df}=7, p<10^{-15}$), $I^2=95.00\%$.
- **Comparison to published extrapolations at $10^9\,M_\odot$:** `DarkLight` fiducial Eq. (1)–(2): $\log_{10} M_* = 5.1400$, $\sigma = 0.5470$; `Behroozi+19` (UM Cen): $4.6165$; `Moster+13`: $4.2825$; `Behroozi+13`: $5.8425$.
- **RIGEL reionization driver:** Regressing $\log_{10} M_*(z=0)$ on $\log_{10}(M_{200c}^{\rm reion}/10^8)$ yields slope $1.2325$, intercept $4.9912$, $R^2 = 0.7978$, residual $\sigma = 0.3176\,\mathrm{dex}$ (adding $z_{\rm reion}$ raises $R^2$ only marginally to $0.8198$, residual $0.3285\,\mathrm{dex}$).

---

## 6. Primary-Source Errata Audit (`E1`–`E12`)

Every item below was verified verbatim against the opened arXiv `.tex` source and programmatically checked in `scripts/errata_audit.py` (`12/12` `verified=True`).

| ID | Source | Severity | Verified Finding |
|---|---|---|---|
| `E1` | `arXiv:2511.21824` (LYRA UFDs), Sec. 4.2.2 Eqs. (3)–(5) | **major** | Three compounded errors: $c=r_s/R_{200c}$ inverted; $f(c)=c^{-1}[\ln(1+c)-c/(1+c)]$ is the reciprocal of NFW central potential enhancement $c/g(c)$ ($27.2159\times$ off at $c=5$); and $N_{\rm SN}=\epsilon E_{\rm SN}/E_{\rm bind}$ is upside down (implying $M^{-5/3}f_b^{-1}$ scaling!). Exact $E_{\rm bind}(0)/(\epsilon E_{\rm SN}) = 0.6629$ at $z=20, M_{200c}=10^{5.5}\,M_\odot, c=5$ vs printed `0.04` ($16.57\times$) and printed formula evaluation `41.0588`. |
| `E2` | `arXiv:2511.21824`, Sec. 4.1 Eq. (1) | moderate | Cooling-time denominator has $(1-\gamma) = -2/3$ instead of $(\gamma-1) = +2/3$, yielding $t_{\rm cool} < 0$ for $\Lambda > 0$. |
| `E3` | `arXiv:2511.21824`, Sec. 4.1 & Fig. 6 caption | moderate | Adiabatic track written $\rho \propto T^{\gamma-1}$ ($n_{\rm H}\propto T^{\gamma-1}$); inverted exponent — ideal monatomic gas obeys $\rho \propto T^{1/(\gamma-1)} = T^{3/2}$, not $T^{2/3}$. |
| `E4` | `arXiv:2511.21824`, Sec. 4.1 | minor | Claims $v_{\rm circ}\propto M^{1/2}$ to convert $0.2\,\mathrm{dex}$ in $M_{200c}$ to $0.1\,\mathrm{dex}$ in $V_{\max}$; fixed-overdensity virial scaling is $v_{200c}\propto M_{200c}^{1/3}$ ($0.0667\,\mathrm{dex}$). |
| `E5` | `arXiv:2511.21824`, Appendix A Tables A1–A2 | moderate | Exact duplicate rows (`halo 114=115`, `halo 134=135` $\implies 65$ rows represent $63$ distinct tuples) and conflicting `z_form` definition (caption: first SF; prose: $90\%$ of $M_*$ formed). |
| `E6` | `arXiv:2408.15214` (DarkLight/EDGE), Sec. 4 & 6 | moderate | Eq. (2) / Table 1 `fiducial` give $\sigma(10^9)=0.547\,\mathrm{dex}$ (matching Sec. 4.2 `0.55` vs `poccN18` `0.482`), contradicting `0.49 dex` printed directly below Eq. (2); $v_{\max}^{\rm post}$ switches between $26.3$ and $23.5\,\mathrm{km/s}$; Fig. 5 caption repeats `$10^{8.5}$ instead of $10^{8.5}$`. |
| `E7` | `arXiv:2509.20444` (SAGAbg III), Eq. (4), Sec. 4, Table 2 | moderate | Eq. (4) equates $\sigma^2 = \sqrt{\sigma_{\rm weights}^2 + [\cdots]^2}$; $\phi_0$ prior printed in $\mathrm{Mpc}^{-1}$ instead of $\mathrm{Mpc}^{-3}$; HMF fit range omits $\log_{10}$; Table 2 swaps `M_star^min=10, M_star^max=7` for `SAGAbg-local: satellite` and shifts `&` alignment on 3 literature rows. |
| `E8` | `arXiv:2602.22206` (SIRIUS), Eq. (1), Tables 1, 3, 4 | moderate | Eq. (1) yields $\epsilon_{\rm DM}=38.144\,\mathrm{pc}$ at $m_{\rm DM}=102\,M_\odot, M_{\rm vir}=10^9\,M_\odot$, $3.0034\times$ larger than Table 3's `12.7 pc` (matches `10 pc` prefactor); Table 4 divides $M_*(t=1.2\,\mathrm{Gyr})$ by DMO $M_{\rm Halo}(z=0)$ (e.g. H299: $1.23\times 10^{-3}$ vs printed $1.3\times 10^{-3}$); Table 1 lists MW-mass FIRE-2 resolution ($7{,}070\,M_\odot$) next to UFD mass ratios. |
| `E9` | `arXiv:1801.06222` (GEAR), Table 1 | moderate | `r_{1/2}` header reads `[pc]` while entries are `{0, 1}` (rounded kpc); tabulated $(M_{200}, R_{200})$ give mean $\bar\rho/\rho_c = 138.702$ ($[137.015, 140.459]$) at stated $H_0=67.3$, not $200$ (`138.7/h = 206.1`). |
| `E10` | `arXiv:2101.05822` (Munshi+21), Eq. (4) & Sec. 2.2 | minor | Eq. (4) swaps integral bounds $\int_u^\ell \mathcal{N} = F(\ell)-F(u)$ (negative probabilities); Sec. 2.2 prints $\gamma=-0.38$ vs fitted $-0.39^{+0.05}_{-0.06}$. |
| `E11` | `arXiv:1912.03303` (Nadler+20), Eq. (4) & Table 2 | minor | Eq. (4) subtracts linear masses $(\mathcal{M}_{\rm peak}-\mathcal{M}_{50})/(\sqrt{2}\sigma_{\rm gal})$ while $\sigma_{\rm gal}$ is in dex (missing $\log_{10}$); Table 2 prior prints $\ln\mathcal{B}\sim\mathcal{N}(1,0.5)$ (95% $[1.02, 7.243]$, center $e=2.718$ outside posterior $[0.3, 2.1]$) rather than $\mu=0$ ($[0.375, 2.664]$). |
| `E12` | Cross-suite (`1812.02749`, `1702.07355`, `2602.22206`, `2609.09267`) | moderate | Raw tables mix BN98 $M_{\rm vir}$ (`Wheeler+19 m10q`: $\Delta_c=101.9$) with $M_{200c}$ (`Jeon+17 halo1`: $\Delta_c=201.8$; `SIRIUS`: $\Delta_c\approx 202\text{--}203$ despite $M_{\rm vir}$ label) and $\Delta_c\approx 139$ (`GEAR`); `RIGEL` hydro $M_{200c} = 6.34\text{--}9.02\times 10^8\,M_\odot$ sits $9.8\%\text{--}36.6\%$ below its $1.0\text{--}1.1\times 10^9\,M_\odot$ DMO selection. |

---

## 7. Primary Sources Opened

1. Sales, L. V., Wetzel, A., & Fattahi, A. (2022), *Baryonic solutions and challenges for cosmological models of dwarf galaxies*, Nature Astronomy, https://arxiv.org/abs/2206.05295
2. Kim, S. Y., et al. (2024/2026), *EDGE: Predictable Scatter in the Stellar Mass–Halo Mass Relation of Dwarf Galaxies*, MNRAS, https://arxiv.org/abs/2408.15214
3. Deng, Y., et al. (2026), *RIGEL: Ultra-faint dwarf galaxy diversity shaped by inhomogeneous cosmic reionization*, https://arxiv.org/abs/2609.09267
4. Lin, C.-H., Fujii, M. S., Saitoh, T. R., & Hirai, Y. (2026), *SIRIUS: The relation between the diversity of dwarf galaxies and their formation histories*, https://arxiv.org/abs/2602.22206
5. Kado-Fong, E., et al. (2025), *SAGAbg III: Environmental Stellar Mass Functions, Self-Quenching, and the Stellar-to-Halo Mass Relation in the Dwarf Galaxy Regime*, https://arxiv.org/abs/2509.20444
6. Rey, M. P., et al. (2025), *EDGE: The emergence of dwarf galaxy scaling relations from cosmological radiation-hydrodynamics simulations*, https://arxiv.org/abs/2503.03813
7. Brown, S. T., et al. (2025), *LYRA ultra-faints: The emergence of faint dwarf galaxies in the presence of an early Lyman-Werner background*, https://arxiv.org/abs/2511.21824
8. Wheeler, C., et al. (2019), *Be it therefore resolved: Cosmological Simulations of Dwarf Galaxies with Extreme Resolution*, https://arxiv.org/abs/1812.02749
9. Fitts, A., et al. (2017), *FIRE in the Field: Simulating the Threshold of Galaxy Formation*, MNRAS 471, 3547, https://arxiv.org/abs/1611.02281
10. Revaz, Y., & Jablonka, P. (2018), *Pushing back the limits: detailed properties of dwarf galaxies in a LCDM universe*, A&A 616, A96, https://arxiv.org/abs/1801.06222
11. Jeon, M., Besla, G., & Bromm, V. (2017), *Connecting the first galaxies with ultra faint dwarfs in the Local Group*, https://arxiv.org/abs/1702.07355
12. Munshi, F., et al. (2021), *Quantifying scatter in galaxy formation at the lowest masses*, https://arxiv.org/abs/2101.05822
13. Nadler, E. O., et al. (2020), *Milky Way Satellite Census. II.*, https://arxiv.org/abs/1912.03303
14. Garrison-Kimmel, S., et al. (2017), *Organized Chaos: Scatter in the relation between stellar mass and halo mass in small galaxies*, https://arxiv.org/abs/1603.04855
15. Jethwa, P., Erkal, D., & Belokurov, V. (2018), *The upper bound on the lowest mass halo*, https://arxiv.org/abs/1612.07834
16. Wolf, J., et al. (2010), *Accurate masses for dispersion-supported galaxies*, MNRAS 406, 1220, https://arxiv.org/abs/0908.2995
17. Errani, R., Peñarrubia, J., & Walker, M. G. (2018), *Systematics in virial mass estimators for pressure-supported systems*, https://arxiv.org/abs/1805.00484
18. Campbell, D. J. R., et al. (2017), *Knowing the unknowns: uncertainties in simple estimators of galactic dynamical masses*, https://arxiv.org/abs/1603.04443
19. Moster, B. P., Naab, T., & White, S. D. M. (2013), *Galactic star formation and accretion histories from matching galaxies to dark matter haloes*, https://arxiv.org/abs/1205.5807
20. Behroozi, P. S., Wechsler, R. H., & Conroy, C. (2013), *The Average Star Formation Histories of Galaxies in Dark Matter Halos from z=0-8*, ApJ 770, 57, https://arxiv.org/abs/1207.6105
21. Behroozi, P., Wechsler, R., Hearin, A., & Conroy, C. (2019), *UniverseMachine*, https://arxiv.org/abs/1806.07893
22. Additional context opened during survey: `1904.02723`, `1909.04664`, `2004.09530`, `2110.06233`, `2209.03366`, `2311.12152`, `2002.12043`, `1810.12417`, `1607.03127`, `1807.07093`, `1808.06634`, `1511.01098`, `1707.03898`, `1906.01642`, `2004.06124`, `2106.09724`, `2112.04511`, `1705.05373`, `1311.5492`, `1310.6746`, `1504.02466`, `1808.03654`, `1711.06267`, `0906.0341`, `2203.00040`.
