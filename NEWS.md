# TrajecEstm 0.0.0.9002

* The package is licensed under GPL (>= 3).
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

# TrajecEstm 0.0.0.9001

* `estimate_survivor_grad()`: the analytic gradient normalizes each kernel
  weight by the denominator of its own row.
* `estimate_ensmallen_grad()`, `mu_hat()` and `mu_hat_fast()` exclude visits
  before the reference age (`S < 0`).
* First tests: the estimators' gradients and the Jacobian of `compute_r_dr()`.
