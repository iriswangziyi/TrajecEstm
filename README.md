
<!-- README.md is generated from README.Rmd. Please edit that file. -->

# TrajecEstm

<!-- badges: start -->

[![R-CMD-check](https://github.com/iriswangziyi/TrajecEstm/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/iriswangziyi/TrajecEstm/actions/workflows/R-CMD-check.yaml)
<!-- badges: end -->

TrajecEstm is an R package that estimates how the mean of a longitudinal
biomarker changes in the years before a failure event, such as the onset
of a disease. It handles cohort data with competing risks, left
truncation and right censoring, and is intended for statisticians and
other researchers who analyze such data. The semiparametric estimators
of the [accompanying paper](#reference) are computed in C++ with
[Rcpp](https://CRAN.R-project.org/package=Rcpp),
[RcppArmadillo](https://CRAN.R-project.org/package=RcppArmadillo) and
[RcppEnsmallen](https://CRAN.R-project.org/package=RcppEnsmallen).

## Models

- **Cause-specific model.** For subjects who fail from cause *j* at time
  *t*, the mean marker value at measurement time *s* is r<sub>j</sub>(s,
  t; θ<sub>j</sub>) g<sub>j</sub>(t) exp{β<sub>j</sub>ᵀX(s)}, where
  r<sub>j</sub> is a parametric shape function and g<sub>j</sub> is an
  unspecified function of the failure time.
- **Long-term event-free survivor model.** For subjects who remain
  event-free beyond a time τ, the mean is μ<sub>0</sub>(s) exp{βᵀX(s)},
  where μ<sub>0</sub> is an unspecified function of the measurement
  time.

Times s and t are measured from a common reference age, for example
years since age 50. The cause-specific model covers failures at t ≤ τ. τ
is the survivor threshold (argument `tau`); the paper also uses it to
rescale s and t in the shape function (argument `tau_norm`).

Entry (left-truncation) times are not needed. The cause-specific model
is fitted to subjects with an observed failure from cause *j*, and the
survivor model to subjects observed to be event-free at τ; conditioning
on these events removes the selection due to delayed entry. This
requires that the entry time be independent of the marker, the failure
time and the cause, given the covariates and being event-free, and that
censoring and visit times carry no information on the marker or the
failure beyond the entry time and covariates (assumptions A1 and A2 of
the paper).

The regression and shape parameters are estimated by maximizing
kernel-weighted objective functions with the L-BFGS algorithm, using
analytic gradients, and the baseline means are estimated by kernel
smoothing.

## Data format

The functions take long-format data with one row per visit, for all
subjects, and each function selects the rows it uses. The columns are

- `Y`: marker value, positive (the mean model is multiplicative);
- `S`: measurement time from the reference age; the cause-specific
  functions drop visits with `S < 0`;
- `Z`: observed failure or censoring time on the same scale, repeated on
  every row of a subject;
- `delPi`: 0 if the subject was censored, otherwise the cause of the
  observed failure.

The covariates are passed separately as a p × n matrix with one column
per row of the data (the transpose of a usual design matrix), so they
may change between visits.

## Installation

``` r
# install.packages("remotes")
remotes::install_github("iriswangziyi/TrajecEstm")
```

Installing from GitHub builds the package from source. The package
contains C++ code and links to R’s LAPACK, BLAS and Fortran libraries,
so it needs Rtools on Windows, and on macOS both the Xcode command line
tools and the GNU Fortran compiler from
<https://mac.r-project.org/tools/>.

## Example

Simulate data under Scenario II of the simulation study in the
[accompanying paper](#reference), fit the cause-specific model for cause
2, and compare the estimated baseline mean trajectory with the true one.

``` r
library(TrajecEstm)

set.seed(1)
tau <- 18
df <- simData2(N = 2000, scenario = 2, tau = tau)  # one row per visit
X <- rbind(df$X1, df$X2)  # p x n covariate matrix, one column per visit

# Bandwidths of the paper's simulation study: h = sigma * n_eff^(-1/3) for
# the parameters and h2 = sigma * n_eff^(-1/5) for the mean, with
# sigma = 4.142 and n_eff = 0.298 N calibrated for this design. With other
# data, choose them from the data; always supply h1, whose default does not
# follow this rule.
n_eff <- round(0.298 * 2000)
h <- 4.142 * n_eff^(-1 / 3)
h2 <- 4.142 * n_eff^(-1 / 5)

# Cause 2 uses shape code 1.1. Only failures in [tau0, tau1], at least h from
# 0 and tau, carry weight; init holds starting values for (beta, theta).
fit <- estimate_ensmallen_grad(j = 2, df_l = df, X_l = X, h1 = h,
                               tau0 = ceiling(h), tau1 = floor(tau - h),
                               tau_norm = tau, sce = 1.1,
                               init = rep(0, 4), center = 0.5)
est <- as.numeric(fit)
out <- rbind(estimate = est, true = c(1, -1, 0.5, 0.5))
colnames(out) <- c("beta_21", "beta_22", "theta_21", "theta_22")
round(out, 3)
#>          beta_21 beta_22 theta_21 theta_22
#> estimate   0.993  -0.988    0.406    0.679
#> true       1.000  -1.000    0.500    0.500
```

These estimates come from a single simulated data set. Their differences
from the true values are of the size expected from the standard errors
reported for this design in the paper’s simulation study. The functions
return point estimates. Standard errors and confidence intervals can be
obtained with a bootstrap that resamples subjects (all rows of a subject
together) and refits, as in the paper; the package does not provide a
function for this.

``` r
# Baseline mean mu_2(s, t) = r_2(s, t) g_2(t), estimated and true, for
# failure at t = 8, 12, 16. In Scenario II, cause 2 has theta = (0.5, 0.5)
# and g_2(t) = 4 exp(-0.05 t); see ?simData2.
mu_est <- function(s, t) {
  vapply(s, function(si) {
    mu_hat_fast(j = 2, t = t, s = si, h = h2, par = est, X = X, Y = df$Y,
                deltaPi = df$delPi, S = df$S, Z = df$Z,
                scenario = 1.1, tau_norm = tau, center = 0.5)
  }, numeric(1))
}
mu_true <- function(s, t) {
  compute_r_vec(s, rep(t, length(s)), theta = c(0.5, 0.5), sce = 1.1,
                tau = tau, center = 0.5) * 4 * exp(-0.05 * t)
}

t_fail <- c(8, 12, 16)
s_grid <- lapply(t_fail, function(t) seq(0, t, length.out = 60))
est_mu <- Map(mu_est, s_grid, t_fail)
true_mu <- Map(mu_true, s_grid, t_fail)

col <- c("#6da7ec", "#2a78d6", "#104281")
par(mar = c(4, 4, 1, 1), las = 1)
plot(NA, xlim = c(0, max(t_fail)), ylim = range(unlist(c(est_mu, true_mu))),
     xlab = "Measurement time s (years)", ylab = "Baseline mean marker")
for (k in seq_along(t_fail)) {
  lines(s_grid[[k]], est_mu[[k]], col = col[k], lwd = 2)
  lines(s_grid[[k]], true_mu[[k]], col = col[k], lwd = 2, lty = 2)
}
legend("topleft", c("Estimated", "True"), lty = c(1, 2), lwd = 2, bty = "n")
legend("bottomright", paste("Failure at t =", t_fail), col = col, lwd = 2,
       bty = "n")
```

<img src="man/figures/README-trajectory-1.png" alt="Line chart of the baseline mean marker against measurement time s for failure times t = 8, 12 and 16, estimated (solid) and true (dashed)."  />

## Functions

| Quantity in the paper | Function |
|----|----|
| β<sub>j</sub>, θ<sub>j</sub> (cause-specific model) | `estimate_ensmallen_grad()` |
| μ<sub>j</sub>(s, t) = r<sub>j</sub>(s, t; θ<sub>j</sub>) g<sub>j</sub>(t) | `mu_hat()`, `mu_hat_fast()` |
| β (long-term event-free survivors) | `estimate_survivor_grad()` |
| μ<sub>0</sub>(s) | `mu_surv_hat()`, `mu_surv_hat_fast()` |
| r<sub>j</sub>(s, t; θ) and its derivatives in θ | `compute_r_vec()`, `compute_r_dr()` |
| Data from the simulation design | `simData2()` |

Each help page (for example `?estimate_ensmallen_grad`) gives the
estimator, its arguments and a runnable example.

The shape function r<sub>j</sub> is chosen by a numeric code. With s\* =
s/τ, t\* = t/τ and a centering constant c:

| Code | r(s, t; θ) | q | Used in the paper for |
|----|----|----|----|
| 2.1 | {1 + exp\[−θ<sub>1</sub>(s\* − t\*/2)\]}<sup>−1</sup> | 1 | Scenario II, cause 1 |
| 2.2 | exp{θ<sub>1</sub>(s\* − c)<sup>2</sup> + θ<sub>2</sub>(s\* − c)} | 2 | Scenario I, cause 1 |
| 1.1 | exp{θ<sub>1</sub>(s\* − c) + θ<sub>2</sub>(s\* − c)(t\* − c)} | 2 | Scenario II, cause 2; the data analysis |
| 1.2 | exp{θ<sub>1</sub>(t\* − s\* − c)<sup>2</sup> + θ<sub>2</sub>(t\* − s\* − c)} | 2 | Scenario I, cause 2 |

Here q is the number of shape parameters; the starting value `init` has
length p + q, where p is the number of covariates.

## Testing

The tests check the C++ estimators against independent R implementations
of the paper’s objective functions and kernel estimators, check the
simulated data against the simulation design, and compare fixed-seed
estimates with stored values. `R CMD check` runs on Linux, macOS and
Windows through GitHub Actions.

## Reference

The methods are described in the following paper:

Wang, Z., Yang, X., Zhao, Y., Wang, M.-C. and Sun, Y. (2026).
Semiparametric estimation of age- and event-time-indexed marker
trajectories under competing risks. Unpublished manuscript.

`citation("TrajecEstm")` gives citations for the paper and the package.

## License

GPL (\>= 3)
