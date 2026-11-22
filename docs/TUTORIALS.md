# Tutorials: plan and task list

Goal: reproduce NumPyro's tutorial and example gallery for pyroxide, so that a
NumPyro user can find "the same model, in Rust" for anything pyroxide supports,
and see honestly what it does not.

Status legend: ✅ done · 🟡 in progress · ⬜ not started · ✖ out of scope.

---

## 1. Format decision

**Question:** can the tutorials be Jupyter-like notebooks that run Rust in the
browser?

**Answer: not really today, so the tutorials are rendered HTML pages with
real captured output, and every page offers two downloads.** The options:

| option | runs in browser | edit code | verdict |
|---|---|---|---|
| Rust Playground (play.rust-lang.org) | ✅ | ✅ | only the top-100 crates.io crates are available; pyroxide is not one of them, so the mdBook "run" button cannot work |
| JupyterLite (pure-WASM Jupyter) | ✅ | ✅ | no Rust kernel exists; `rustc` does not run in the browser |
| `evcxr-wasm` fork | ✅ | partly | unmaintained single-author fork, cells cannot share state with normal cells |
| Self-hosted playground / compile server | ✅ | ✅ | real server costs; not "free hosting" |
| Binder + `evcxr_jupyter` | ✅ (remote kernel) | ✅ | free but slow cold starts (image build + first `:dep` compile of pyroxide is minutes) and Binder capacity has been shrinking; possible later as a convenience |
| GitHub Codespaces + devcontainer | ✅ (remote VS Code) | ✅ | free tier (60 core-hours/month per user), reliable; a `.devcontainer` with Rust + evcxr is a cheap follow-up |
| Precompiled WASM demos | ✅ | ✖ (parameters only) | feasible (pyroxide's deps compile to `wasm32` with a sequential fallback for rayon); a nice-to-have for a few showcase pages, not a notebook |

So each tutorial is written **once** as a Rust source file in a literate
"percent" format (`tutorials/src/bin/<name>.rs`), and a generator produces:

1. **an mdBook page** (`book/src/tutorials/<name>.md`): prose, code and the
   output that code actually printed, captured when CI ran it;
2. **a Jupyter notebook** (`<name>.ipynb`) for the
   [evcxr](https://github.com/evcxr/evcxr) Rust kernel, so people who want the
   notebook experience get it locally (or in Codespaces/Binder);
3. **a zip project** (`<name>.zip`: `Cargo.toml`, `src/main.rs`, data, the
   notebook) that runs with `cargo run --release`.

Because CI runs every tutorial to produce the page, a tutorial that stops
compiling or whose output drifts fails the docs build, so it cannot silently rot.

---

## 2. Infrastructure tasks

- ✅ Docstrings on every public item; `#![warn(missing_docs)]`; rustdoc clean
  under `-D warnings`.
- ✅ Crate-level docs rewritten as a docs.rs landing page; `Cargo.toml`
  metadata (`homepage`, `documentation`, `readme`, `exclude`).
- ✅ CI (`ci.yml`, job `docs`): rustdoc with `-D warnings`, every tutorial run,
  and the book built on every PR. `fmt` and `clippy` cover the tutorials crate.
- ✅ Docs workflow (`docs.yml`) deploys book + tutorials + rustdoc to GitHub
  Pages on push to `main`. **Needs a one-time repo setting**: Settings → Pages
  → Source: GitHub Actions.
- ✅ API reference for releases on docs.rs (automatic on `cargo publish`).
- ✅ `tutorials/` workspace crate (not published), one binary per tutorial,
  shared nothing: each tutorial is self-contained so it can be downloaded alone.
- ✅ Generator `tutorials/build.py`: percent-format source → book page with
  captured output, `.ipynb`, `.zip`.
- ✅ Vendored datasets under `tutorials/data/` with provenance in
  `tutorials/data/SOURCES.md`.
- ✅ Notebooks verified: every generated notebook is executed cell by cell with
  the `evcxr` library (`build.py --check-notebooks`). Rule that keeps them
  valid: no top-level `let` in `main` may hold a borrow (evcxr cannot persist
  references between cells); build borrowing values inline instead.
- ⬜ Run the notebook check in CI (needs an `evcxr`-based checker binary built
  in CI, about 4 minutes, cacheable).
- ⬜ Plots. Pages currently show tables and numbers, not figures. Options: a
  tiny SVG writer in the tutorials crate (no dependency), or `plotters`
  (well-maintained, SVG backend). Recommend `plotters` behind the tutorials
  crate only.
- ⬜ `.devcontainer/` for one-click Codespaces with Rust + evcxr + Jupyter.
- ⬜ Binder `binder/` config (optional, after Codespaces).
- ⬜ Publish 0.1 to crates.io so notebooks can `:dep pyroxide = "0.1"`
  instead of a git dependency.

---

## 3. Library prerequisites

Features the gallery needs that pyroxide does not have yet, with the tutorials
each one unblocks. IDs are referenced in the inventory below.

| id | feature | unblocks |
|---|---|---|
| **F1** | differentiable `normal_cdf` / `normal_log_cdf` on `Real` | truncated_distributions, censoring (Normal), TruncatedNormal priors in ode / lotka_volterra, probit ordinal |
| **F2** | differentiable Cholesky + triangular solve on the tape (`linalg` over `Real`) | gp, sparse_regression, thompson_sampling, hsgp_nd baseline, gpjax-style marginal likelihood |
| **F3** | ODE solver generic over `Real` (fixed-step RK4 first, adaptive Dormand–Prince later) | ode (Lotka–Volterra), lotka_volterra_multiple |
| **F4** | new distributions: `TruncatedNormal`, `OrderedLogistic`, `ZeroInflatedPoisson`, `NegativeBinomial`/`GammaPoisson`, `GaussianRandomWalk`, `TruncatedCauchy` | ordinal_regression, zero_inflated_poisson, stochastic_volatility, time_series_forecasting (each is expressible today with `factor`; the distributions make the tutorials match NumPyro line for line) |
| **F5** | `log_likelihood` handler (pointwise observed log density per draw) + PSIS-LOO | bayesian_hierarchical_stacking, model comparison sections of bayesian_regression and baseball |
| **F6** | differentiable regularized incomplete gamma (Gamma / Poisson CDF) | censoring (Gamma, Poisson parts) |
| **F7** | `mask` handler / masked observations | bayesian_imputation, lotka_volterra_multiple (workaround today: observe only the finite entries) |
| **F8** | FFT on the tape (`rustfft` is already a dependency) | circulant_gp |
| **F9** | `AutoLaplaceApproximation`, `AutoLowRankMultivariateNormal` | variationally_inferred_parameterization (partly), larger SVI examples |
| **F10** | `TransformedDistribution` with user transforms (`Affine`, `Exp`, ...) and a `reparam` handler | bad_posterior_geometry §3, hierarchical_forecasting, VIP |
| ✖ | discrete enumeration (funsor) | gmm, annotation, hmm_enum, toy_mixture, capture_recapture, gaussian_shells, discrete_imputation: **port by marginalizing by hand** with `factor` + log-sum-exp, which is a good tutorial topic in itself |
| ✖ | neural-network integration (flax/haiku/nnx), normalizing flows, SteinVI, HMCECS | vae, cvae, prodlda, nnx_example, stein_bnn, stein_dmm, neutra, dais_demo, hmcecs: not ported |

---

## 4. Inventory

Every entry of NumPyro's gallery (`docs/source/index.rst` in NumPyro 0.21),
in gallery order. **Tier A**: portable with today's pyroxide. **Tier B**: needs
the listed prerequisite(s). **Tier C**: needs something out of scope; ported
only in an adapted form, or not at all.

### Introductory

| NumPyro entry | model | data | needs | tier | status |
|---|---|---|---|---|---|
| bayesian_regression | linear regressions of divorce rate on marriage rate / median age; prior & posterior predictive; measurement-error model with a latent true rate per state | WaffleDivorce (50 states) | — (F5 for the LPPD section) | A | ✅ `bayesian_regression` |
| bayesian_hierarchical_linear_regression | per-patient random intercepts and slopes for lung function (FVC) over weeks | OSIC Kaggle data (not redistributable) | simulated data of the same shape | A | ⬜ |
| baseball | fully / not / partially pooled Binomial models of batting averages, with and without logit link | Efron–Morris 1975 (18 players) | — | A | ✅ `baseball` |
| effect_handlers | trace, condition/substitute, block, scale, mask, do, reparam | synthetic | adapted to pyroxide's explicit handlers: `Tracer`, `with_values`, `push_scale`, writing a custom `Handler` | A (adapted) | ✅ `effect_handlers` |
| vae | variational autoencoder | MNIST | NN | C | ✖ |
| funnel | Neal's funnel, centered vs non-centered | none | — | A | ✅ `funnel` |
| stochastic_volatility | log-volatility random walk with Student-t returns | S&P 500 daily returns | F4 (`GaussianRandomWalk`; today: cumulative sum of increments) | A | ⬜ |
| prodlda | neural topic model | 20 Newsgroups | NN | C | ✖ |
| variationally_inferred_parameterization | learn per-site centeredness by SVI, then NUTS | German credit | F10 | B | ⬜ |
| model_rendering | graphviz of the model's plates and sites | synthetic | `render_model` from a `Trace` | B | ⬜ |
| bad_posterior_geometry | horseshoe reparameterization, dense mass matrices for correlated posteriors | synthetic | F10 for the `TransformReparam` variant | A (mostly) | ⬜ |
| truncated_distributions | truncated / folded likelihoods, unknown truncation point | synthetic | F1, F4 | B | ⬜ |
| censoring | censored Gamma and Poisson likelihoods | synthetic | F6 | B | ⬜ |
| hsgp_example | Hilbert-space GP approximation, 1-D | synthetic | — (basis functions are plain arithmetic) | A | ⬜ |
| other_samplers | same model through Pathfinder, MCLMC, FlowMC via the potential function | synthetic | adapted: the same model through every pyroxide kernel via `Potential` | A (adapted) | ✅ `samplers` |
| circulant_gp | GP with circulant covariance via FFT | synthetic | F8 | B | ⬜ |
| nnx_example | Flax NNX module inside a model | synthetic | NN | C | ✖ |
| gpjax_example | GPJax kernels inside a model | synthetic | F2 | B | ⬜ |
| consensus_mc | consensus / parametric Monte Carlo over data shards | synthetic | — (`push_scale` for the prior fraction) | A | ⬜ |

### Discrete latent variables

| NumPyro entry | model | data | needs | tier | status |
|---|---|---|---|---|---|
| gmm | 1-D Gaussian mixture, SVI + enumeration | synthetic | hand marginalization | A (adapted) | ✅ `mixture` |
| toy_mixture_model_discrete_enumeration | Bernoulli mixture with enumeration | synthetic | hand marginalization | A (adapted) | ⬜ |
| annotation | Dawid–Skene, MACE and friends for crowd labels | Dawid–Skene 1979 table | hand marginalization | A (adapted) | ⬜ |
| hmm_enum | HMMs over polyphonic music | JSB chorales | enumeration over long chains; hand forward algorithm is possible but slow | C | ⬜ |
| capture_recapture | Cormack–Jolly–Seber survival models | dipper, vole | hand forward algorithm | A (adapted) | ⬜ |
| gaussian_shells | nested-sampling comparison | synthetic | nested sampling (jaxns) | C | ✖ |
| discrete_imputation | missing binary covariate, marginalized | synthetic | hand marginalization | A (adapted) | ⬜ |

### Applications

| NumPyro entry | model | data | needs | tier | status |
|---|---|---|---|---|---|
| time_series_forecasting | seasonal, global-trend (SGT) model | lynx (114 years) | F4 (`TruncatedCauchy`; HalfCauchy is equivalent for these parameters) | A | ⬜ |
| ordinal_regression | ordered-logistic with four cut-point priors | synthetic | F4 (`OrderedLogistic`; today via `factor` + `Ordered`) | A | ⬜ |
| bayesian_imputation | Titanic: impute missing age from title | Titanic (891 rows) | F7 (workaround: split observed / missing) | A | ⬜ |
| gp | GP regression, kernel hyperparameters by NUTS | synthetic | F2 | B | ⬜ |
| bnn | 2-hidden-layer Bayesian neural network by NUTS | synthetic | — (`tanh` on `Var`) | A | ⬜ |
| dais_demo | AutoDAIS vs mean-field | synthetic | flows | C | ✖ |
| sparse_regression | SKIM: sparse kernel interaction model | synthetic | F2 | B | ⬜ |
| horseshoe_regression | horseshoe prior, Normal and Bernoulli likelihoods | synthetic | — | A | ✅ `horseshoe` |
| proportion_test | A/B test via logistic regression on 100k rows | synthetic | — | A | ⬜ |
| ucbadmit | GLMM with correlated random effects (LKJ) | UC Berkeley admissions (12 rows) | — | A | ✅ `ucbadmit` |
| hmm | semi-supervised HMM, forward algorithm inside NUTS | synthetic | — | A | ✅ `hmm` |
| hsgp | birthdays: trend + seasonal HSGPs + day effects | births_usa_1969 (7305 days) | — | A | ⬜ |
| hsgp_nd_example | multi-dimensional HSGP vs exact GP | synthetic | F2 for the exact baseline | B | ⬜ |
| ode | Lotka–Volterra predator-prey | Hudson Bay lynx / hare (91 years) | F3, F1 | B | ⬜ |
| lotka_volterra_multiple | several initial conditions, missing data | synthetic | F3, F7 | B | ⬜ |
| neutra | neural transport reparameterization | none | flows | C | ✖ |
| thompson_sampling | Bayesian optimization with GPs | synthetic | F2 | B | ⬜ |
| bayesian_hierarchical_stacking | stacking six well-switching models | arsenic wells (3020 rows) | F5 | B | ⬜ |
| ssbvm_mixture | sine-skewed bivariate von Mises mixture | protein dihedral angles | directional distributions, enumeration | C | ✖ |
| ar2 | AR(2) with `scan` vs a Python loop | synthetic | — (a Rust loop *is* fast) | A | ✅ `ar2` |
| holt_winters | additive Holt–Winters with forecasting | synthetic | — | A | ⬜ |
| mortality | space-time mortality with random walks | simulated mortality CSV | — | A | ⬜ |
| zero_inflated_poisson | ZIP regression, SVI and NUTS | synthetic | F4 (today via `factor`) | A | ⬜ |
| cvae | conditional VAE | MNIST | NN | C | ✖ |
| tbip | text-based ideal points, SVI on a large Poisson model | senate tweets | large sparse data; SVI subsampling is there | B | ⬜ |
| var2 | vector autoregression with LKJ noise | synthetic | — | A | ⬜ |
| hierarchical_forecasting | BART ridership, local level + seasonality | BART | F10, large data | B | ⬜ |
| bayesian_cuped | CUPED variance reduction for A/B tests | synthetic | — | A | ⬜ |

### Other inference algorithms

| NumPyro entry | model | data | needs | tier | status |
|---|---|---|---|---|---|
| covtype | logistic regression on 581k rows: NUTS, HMCECS, flows | covtype | data size (download, not vendor); HMCECS ✖ | B | ⬜ |
| hmcecs | energy-conserving subsampling HMC | synthetic | HMCECS | C | ✖ |
| stein_bnn | SteinVI BNN | Boston housing | SteinVI | C | ✖ |
| stein_dmm | SteinVI deep Markov model | JSB chorales | SteinVI, NN | C | ✖ |

**Totals:** 58 entries. Tier A: 30 (10 done in the first batch). Tier B: 16.
Tier C / out of scope: 12.

---

## 5. Findings from batch 1

Porting the first ten tutorials and checking every printed number against
NumPyro turned up the following.

**Library bugs, fixed:**

* `AutoDelta` panicked on any model with a simplex site (`Dirichlet`): `Delta`
  always reported scalar events, so the guide asked the stick-breaking
  transform for 1-element simplices. `Delta` now has `with_event_len`, and
  `AutoDelta` passes the site's event length. Regression test:
  `auto_delta_on_simplex_site`.
* The stick-breaking (simplex) transform returned an infinite potential for
  unconstrained coordinates beyond about 37 (where `sigmoid` rounds to 1) or
  below about -708 (where it underflows). A leapfrog step that strays there
  becomes a spurious divergence. On NumPyro's own HMM example data, pyroxide
  reported 30–74 divergences per run against NumPyro's 0–1, at the same step
  size and with an identical potential at ordinary points. The transform now
  follows numpyro's `StickBreakingTransform` (clipped stick fractions, leftover
  stick as a product, `log(1 - z) = log z - s`). Divergences dropped to 0–1.
  Regression test: `simplex_stays_finite_far_from_the_origin`.

**Behaviors that match NumPyro (documented in the tutorials, not bugs):**

* Horseshoe regression diverges in both libraries (NumPyro: 79–130 and 48–88
  per run on its two datasets). On NumPyro's exact data pyroxide reports
  13–68. `target_accept_prob = 0.99` brings it to single digits.
* The ensemble samplers (AIES, ESS) sometimes leave a *straggler* walker
  stuck far from the posterior. On the linear regression in the samplers
  tutorial, both NumPyro's and pyroxide's AIES do so in 10 of 20 seeds.
* NumPyro's ESS reports about 4× pyroxide's effective sample size by default.
  This is because `randomize_split=True` in NumPyro permutes walker
  *positions* between chain slots every iteration, so its per-chain
  diagnostics mix walkers. With `randomize_split=False` NumPyro matches
  pyroxide. Benchmark comparisons of ensemble ESS should keep this in mind.
* Centered funnels: divergence counts swing widely with the seed (0–97 for a
  single chain); a run can show none while still being badly biased.

**Possible follow-ups:**

* Ensemble initialization in a small ball around a point (`emcee`'s standard
  advice, and the fix for stragglers). Today walkers start uniformly in
  `(-2, 2)` of unconstrained space.

## 6. Order of work

1. **Batch 1 (done):** bayesian_regression, baseball, funnel, horseshoe,
   effect_handlers, samplers, ar2, ucbadmit, hmm, mixture. Covers every core
   API: `Model`/`Handler`, `Predictive`, every MCMC kernel, SVI, reparameterization
   by hand, LKJ, marginalizing discrete latents.
2. **Batch 2 (remaining tier A):** stochastic_volatility, holt_winters,
   time_series_forecasting, var2, ordinal_regression, zero_inflated_poisson,
   bnn, proportion_test, bayesian_cuped, consensus_mc, mortality,
   hsgp_example, hsgp, hierarchical linear regression (simulated),
   bad_posterior_geometry, bayesian_imputation, discrete_imputation,
   annotation, capture_recapture, toy mixture.
3. **Plots** (before announcing the docs widely; most NumPyro tutorials are
   figure-driven).
4. **Prerequisites F1, F2, F3, F4** (in that order: they unblock the most
   tutorials), then the tier B tutorials they unblock.
5. Codespaces devcontainer and crates.io release.
