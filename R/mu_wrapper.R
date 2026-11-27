#' Estimate the cause-specific baseline mean
#'
#' Computes the kernel estimator of the baseline mean
#' \eqn{\mu_j(s, t) = r_j(s, t; \theta_j) g_j(t)} of the cause-specific model
#' (see [estimate_ensmallen_grad()]) at one measurement time \eqn{s} and one
#' failure time \eqn{t}:
#' \deqn{\hat\mu_j(s, t) = r_j(s, t; \hat\theta_j) \hat g_j(t), \quad
#'   \hat g_j(t) = \frac{\sum_i K_h(t - Z_i) Y_i}
#'   {\sum_i K_h(t - Z_i) \exp\{\hat\beta_j^\top X_i\} r_j(S_i, Z_i; \hat\theta_j)},}
#' where both sums run over the rows with `deltaPi == j` and `S >= 0`, and
#' \eqn{K_h} is the Epanechnikov kernel with bandwidth `h` (its normalizing
#' constant cancels). For \eqn{t < h} the estimator is evaluated at
#' \eqn{t = h}.
#'
#' `mu_hat_fast()` selects the rows of cause `j` in R before calling the C++
#' code and returns the same value; it is faster when called many times.
#'
#' @inheritSection compute_r_vec Shape codes
#'
#' @param j Cause of failure, 1 or 2.
#' @param t,s Failure time \eqn{t} and measurement time \eqn{s} (scalars). Use
#'   [vapply()] or [mapply()] for several points.
#' @param h Bandwidth of the kernel on the failure time.
#' @param par Estimates `c(beta_j, theta_j)`, as returned by
#'   [estimate_ensmallen_grad()].
#' @param X Covariate matrix with one column per row (p x n).
#' @param Y Marker values, one per row.
#' @param deltaPi 0 if censored, otherwise the cause of failure, one per row.
#' @param S Measurement times, one per row.
#' @param Z Observed failure or censoring times, one per row.
#' @param scenario Shape code of \eqn{r_j}, as `sce` in
#'   [estimate_ensmallen_grad()].
#' @param tau_norm Rescaling constant \eqn{\tau} of the shape function.
#' @param center Centering constant \eqn{c} of the shape function.
#'
#' @return A number: \eqn{\hat\mu_j(s, t)}, or `NA` if no row of cause `j`
#'   lies within `h` of `t`.
#'
#' @examples
#' set.seed(1)
#' df <- simData2(N = 300, scenario = 2, tau = 18)
#' X <- rbind(df$X1, df$X2)
#' # Bandwidths of the paper's simulation study: h for the parameters, h2 for
#' # the mean
#' h <- 4.142 * round(0.298 * 300)^(-1 / 3)
#' h2 <- 4.142 * round(0.298 * 300)^(-1 / 5)
#' fit <- estimate_ensmallen_grad(j = 2, df_l = df, X_l = X, h1 = h,
#'                                tau0 = ceiling(h), tau1 = floor(18 - h),
#'                                tau_norm = 18, sce = 1.1,
#'                                init = rep(0, 4), center = 0.5)
#'
#' # Estimated mean marker at s = 2, 4, 6 for failure at t = 8
#' vapply(c(2, 4, 6), function(s) {
#'   mu_hat_fast(j = 2, t = 8, s = s, h = h2, par = as.numeric(fit), X = X,
#'               Y = df$Y, deltaPi = df$delPi, S = df$S, Z = df$Z,
#'               scenario = 1.1, tau_norm = 18, center = 0.5)
#' }, numeric(1))
#' @export
mu_hat <- function(j, t, s, h, par, X, Y, deltaPi, S, Z, scenario, tau_norm,
                   center = 0) {
    keep <- which(S >= 0)
    mu_r(j = j, t = t, s = s, h = h, btj = par,
         X = X[, keep, drop = FALSE], Y = Y[keep], delPi = deltaPi[keep],
         S = S[keep], Z = Z[keep],
         sce = scenario, tau_norm = tau_norm, center = center)
}

#' @rdname mu_hat
#' @export
mu_hat_fast <- function(j, t, s, h, par, X, Y, deltaPi, S, Z, scenario, tau_norm,
                        center = 0) {
    keep <- which(deltaPi == j & S >= 0)
    mu_r_core(
        t = t, s = s, h = h,
        btj = par,
        X = X[, keep, drop = FALSE],
        Y = Y[keep],
        S = S[keep],
        Z = Z[keep],
        sce = scenario,
        tau_norm = tau_norm,
        center = center
    )
}
