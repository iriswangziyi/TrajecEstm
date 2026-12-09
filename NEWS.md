# TrajecEstm 0.0.0.9002

* Renamed arguments, so that each name has one meaning: the shape code is
  `sce` in `mu_hat()` and `mu_hat_fast()` (was `scenario`), and the rescaling
  constant of the shape function is `tau_norm` in `compute_r_vec()` and
  `compute_r_dr()` (was `tau`), as in `estimate_ensmallen_grad()`. Code that
  passes these arguments by name must use the new names. `scenario` now
  refers only to the paper's Scenario I or II in `simData2()`, and `tau` to
  the survivor threshold.
* The package is licensed under GPL (>= 3).
* Package authors: Ziyi Wang (maintainer) and Yifei Sun; Xue Yang wrote the
  first version of the code and is listed as a contributor.
* `estimate_ensmallen_grad()` passes its `tol` and `max_iter` arguments to the
  optimizer. Earlier versions always used the default values (1e-8 and 1000),
  so results computed with the defaults are unchanged. The function now
  returns its estimate visibly.
* `estimate_NP()` and `muNP_hat()`, for a nonparametric model that is not part
  of the paper, are no longer exported. Their code is kept; call them with
  `TrajecEstm:::`.
* Every exported function is documented, with a runnable example. The shape
  codes of the shape function r_j are documented in `compute_r_vec()`.
* New tests: the optimizer controls, `simData2()` against the paper's
  simulation design, the mean estimators against pure-R kernel estimators, and
  fixed-seed regression values.
* `src/Makevars` links LAPACK and BLAS; the obsolete C++14 requirement is
  dropped.
* A README with the models, the data format and a worked example.

# TrajecEstm 0.0.0.9001

* `estimate_survivor_grad()`: fixed the analytic gradient, which divided each
  kernel weight by the denominator of another row, so the optimizer could stop
  before the maximum. Estimates from earlier versions can differ.
* `estimate_ensmallen_grad()`, `mu_hat()` and `mu_hat_fast()` now exclude
  visits before the reference age (`S < 0`).
* First tests: the estimators' gradients and the Jacobian of `compute_r_dr()`.
