#' Estimate the survivor baseline mean
#'
#' Computes the kernel estimator of the baseline mean \eqn{\mu_0(s)} of the
#' long-term event-free survivor model (see [estimate_survivor_grad()]):
#' \deqn{\hat\mu_0(s; \beta) =
#'   \frac{\sum_r K_h(s - S_r) I(Z_r \ge \tau) Y_r}
#'   {\sum_r K_h(s - S_r) I(Z_r \ge \tau) \exp\{\beta^\top X_r\}},}
#' where the sums run over the rows (visits) \eqn{r} of the long-format data,
#' and \eqn{K_h} is the Epanechnikov kernel with bandwidth `h` (its
#' normalizing constant cancels).
#'
#' `mu_surv_hat_fast()` selects the survivor rows in R before calling the C++
#' code and returns the same values; it is faster when called many times.
#'
#' @param s Measurement time(s) at which to evaluate the estimator.
#' @param h Bandwidth of the kernel on the measurement time.
#' @param beta Regression coefficients, of length p; usually the estimate from
#'   [estimate_survivor_grad()].
#' @param X Covariate matrix with one column per row (p x n).
#' @param Y Marker values, one per row.
#' @param S Measurement times, one per row.
#' @param Z Observed failure or censoring times, one per row.
#' @param tau Survivor threshold \eqn{\tau}.
#'
#' @return A numeric vector of the same length as `s`, with `NA` where no
#'   survivor row lies within `h` of `s`.
#'
#' @examples
#' set.seed(1)
#' df <- simData2(N = 300, scenario = 1, tau = 18)
#' X <- rbind(df$X1, df$X2)
#' # Bandwidths of the paper's simulation study: h for beta, h2 for the mean
#' n_eff <- round(0.164 * 300 * 6.17)
#' h <- 4.986 * n_eff^(-1 / 3)
#' h2 <- 4.986 * n_eff^(-1 / 5)
#' beta_hat <- estimate_survivor_grad(df_s = df, X_s = X, h1 = h,
#'                                    tau = 18, tau0 = ceiling(h),
#'                                    tau1 = floor(18 - h), init = c(0, 0))
#' mu_surv_hat(c(4, 8, 12), h = h2, beta = as.numeric(beta_hat), X = X,
#'             Y = df$Y, S = df$S, Z = df$Z, tau = 18)
#' @export
mu_surv_hat <- function(s, h, beta, X, Y, S, Z, tau) {
    vapply(
        s,
        function(si) mu_surv(si, h = h, beta = beta, X = X, Y = Y, S = S, Z = Z, tau = tau),
        numeric(1)
    )
}

#' @rdname mu_surv_hat
#' @export
mu_surv_hat_fast <- function(s, h, beta, X, Y, S, Z, tau) {
    keep <- (Z >= tau)
    if (!any(keep)) return(rep(NA_real_, length(s)))

    Xk <- X[, keep, drop = FALSE]
    Yk <- Y[keep]
    Sk <- S[keep]

    vapply(
        s,
        function(si) mu_surv_core(si, h = h, beta = beta, X = Xk, Y = Yk, S = Sk),
        numeric(1)
    )
}
