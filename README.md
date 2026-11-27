# TrajecEstm

TrajecEstm estimates the mean trajectory of a longitudinal marker before a
failure event, as a function of the measurement time and of the time and cause
of failure. It handles left truncation, right censoring and competing risks,
and implements the estimators of the accompanying paper (see
[Citation](#citation)).

Two models are fitted to long-format data, with one row per visit:

- **Cause-specific model.** For subjects who fail from cause *j* at time *t*,
  the mean marker value at measurement time *s* is
  r<sub>j</sub>(s, t; θ<sub>j</sub>) g<sub>j</sub>(t) exp{β<sub>j</sub>ᵀX(s)},
  where r<sub>j</sub> is a parametric shape function and g<sub>j</sub> is an
  unspecified function of the failure time.
- **Long-term event-free survivor model.** For subjects who remain event-free
  beyond τ, the mean is μ<sub>0</sub>(s) exp{βᵀX(s)}, where μ<sub>0</sub> is
  an unspecified function of the measurement time.

The regression and shape parameters are estimated by maximizing
kernel-weighted objective functions with the L-BFGS algorithm
([RcppEnsmallen](https://CRAN.R-project.org/package=RcppEnsmallen)), and the
baseline means by kernel smoothing.

## Installation

```r
# install.packages("remotes")
remotes::install_github("iriswangziyi/TrajecEstm")
```

The package contains C++ code, so a compiler is needed: Rtools on Windows,
the Xcode command line tools on macOS.

## Functions

| Quantity in the paper | Function |
|---|---|
| β<sub>j</sub>, θ<sub>j</sub> (cause-specific model) | `estimate_ensmallen_grad()` |
| μ<sub>j</sub>(s, t) = r<sub>j</sub>(s, t; θ<sub>j</sub>) g<sub>j</sub>(t) | `mu_hat()`, `mu_hat_fast()` |
| β (long-term event-free survivors) | `estimate_survivor_grad()` |
| μ<sub>0</sub>(s) | `mu_surv_hat()`, `mu_surv_hat_fast()` |
| r<sub>j</sub>(s, t; θ) and its derivatives in θ | `compute_r_vec()`, `compute_r_dr()` |
| Data from the simulation design | `simData2()` |

## Shape functions

The shape function r<sub>j</sub> is chosen by a numeric code (`sce`). With
s\* = s/τ, t\* = t/τ and centering constant c:

| Code | r(s, t; θ) | Used in the paper for |
|---|---|---|
| 2.1 | {1 + exp[−θ<sub>1</sub>(s\* − t\*/2)]}<sup>−1</sup> | Scenario II, cause 1 |
| 2.2 | exp{θ<sub>1</sub>(s\* − c)<sup>2</sup> + θ<sub>2</sub>(s\* − c)} | Scenario I, cause 1 |
| 1.1 | exp{θ<sub>1</sub>(s\* − c) + θ<sub>2</sub>(s\* − c)(t\* − c)} | Scenario II, cause 2; the data analysis |
| 1.2 | exp{θ<sub>1</sub>(t\* − s\* − c)<sup>2</sup> + θ<sub>2</sub>(t\* − s\* − c)} | Scenario I, cause 2 |

## Example

```r
library(TrajecEstm)

set.seed(1)
df <- simData2(N = 300, scenario = 2, tau = 18)  # Scenario II of the paper
X <- rbind(df$X1, df$X2)                          # covariates, one column per visit

# Cause 2, shape code 1.1, with the bandwidth rule of the paper's simulations
h <- 4.142 * round(0.298 * 300)^(-1 / 3)
fit <- estimate_ensmallen_grad(j = 2, df_l = df, X_l = X, h1 = h,
                               tau0 = ceiling(h), tau1 = floor(18 - h),
                               tau_norm = 18, sce = 1.1,
                               init = rep(0, 4), center = 0.5)
as.numeric(fit)  # beta_21, beta_22, theta_21, theta_22

# Estimated mean marker at s = 2, 4, 6 for failure at t = 8
vapply(c(2, 4, 6), function(s) {
  mu_hat_fast(j = 2, t = 8, s = s, h = h, par = as.numeric(fit), X = X,
              Y = df$Y, deltaPi = df$delPi, S = df$S, Z = df$Z,
              scenario = 1.1, tau_norm = 18, center = 0.5)
}, numeric(1))

# Long-term event-free survivors
h0 <- 4.986 * round(0.164 * 300 * 6.17)^(-1 / 3)
beta_hat <- estimate_survivor_grad(df_s = df, X_s = X, h1 = h0, tau = 18,
                                   tau0 = ceiling(h0), tau1 = floor(18 - h0),
                                   init = c(0, 0))
mu_surv_hat(c(4, 8, 12), h = h0, beta = as.numeric(beta_hat), X = X,
            Y = df$Y, S = df$S, Z = df$Z, tau = 18)
```

The scripts that reproduce the paper's simulation results and data analysis
are not part of the package.

## Citation

```r
citation("TrajecEstm")
```

## License

GPL (>= 3).
