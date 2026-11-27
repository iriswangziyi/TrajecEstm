#' Fit the cause-specific mean model
#'
#' Estimates the regression parameters \eqn{\beta_j} and the shape parameters
#' \eqn{\theta_j} of the cause-specific model for the subjects who fail from cause
#' \eqn{j},
#' \deqn{E\{Y(s) \mid T = t, \Pi = j, X(s)\} =
#'   r_j(s, t; \theta_j) g_j(t) \exp\{\beta_j^\top X(s)\},}
#' where \eqn{s} is the measurement time, \eqn{t} the failure time,
#' \eqn{r_j} a parametric shape function chosen by `sce`, and \eqn{g_j} an
#' unspecified function of the failure time.
#'
#' The estimate maximizes the kernel-weighted objective function of the
#' paper's cause-specific estimator:
#' \deqn{\sum_i w_i \Big[\beta^\top X_i + \log r_j(S_i, Z_i; \theta)
#'   - \log \sum_k K_h(Z_i - Z_k) \exp\{\beta^\top X_k\} r_j(S_k, Z_k; \theta)\Big],}
#' with \eqn{w_i = I(\tau_0 \le Z_i \le \tau_1) Y_i}. Both sums run over the
#' rows (visits) of subjects with an observed failure from cause \eqn{j}
#' (`delPi == j`) whose measurement time is not before the reference age
#' (`S >= 0`). \eqn{K_h} is the second-order Epanechnikov kernel with
#' bandwidth `h1`, applied to the failure time. The objective is maximized
#' with the L-BFGS algorithm of the ensmallen library, using its analytic
#' gradient.
#'
#' @inheritSection compute_r_vec Shape codes
#'
#' @param j Cause of failure, 1 or 2 (the value of `delPi` for that cause).
#' @param df_l Long-format data frame with one row per visit and columns `Y`
#'   (marker value), `S` (measurement time, measured from the reference age),
#'   `Z` (observed failure or censoring time, repeated on every row of a
#'   subject) and `delPi` (0 if censored, otherwise the cause of failure).
#'   [simData2()] returns data in this form.
#' @param X_l Covariate matrix with one column per row of `df_l` (p x
#'   `nrow(df_l)`).
#' @param h1 Bandwidth of the kernel on the failure time. If `NULL`,
#'   \eqn{2 n_j^{-1/3}}, where \eqn{n_j} is the number of rows used.
#' @param use_sparse If `TRUE`, the kernel matrix is built element by element,
#'   which gives the same matrix; kept for comparison.
#' @param tau0,tau1 Failure-time window \eqn{[\tau_0, \tau_1]}: only rows with
#'   `tau0 <= Z <= tau1` carry weight in the objective. All rows used enter
#'   the kernel sums.
#' @param tau_norm Rescaling constant \eqn{\tau} of the shape function:
#'   \eqn{s^* = s/\tau} and \eqn{t^* = t/\tau}.
#' @param sce Shape code of \eqn{r_j}; see the section "Shape codes".
#' @param tol L-BFGS stops when the norm of the gradient falls below `tol`.
#' @param max_iter Maximum number of L-BFGS iterations.
#' @param init Starting value `c(beta, theta)`, of length p + q, where q is
#'   the number of shape parameters (1 for code 2.1, 2 otherwise).
#' @param center Centering constant \eqn{c} of the shape function (codes 2.2,
#'   1.1 and 1.2; ignored by code 2.1).
#'
#' @return A one-column numeric matrix with p + q rows: the estimates of
#'   \eqn{\beta_j} followed by those of \eqn{\theta_j}. Pass it, as a vector,
#'   to [mu_hat()] or [mu_hat_fast()] as `par`.
#'
#' @seealso [mu_hat()] for the baseline mean \eqn{\mu_j(s, t)};
#'   [estimate_survivor_grad()] for long-term event-free survivors.
#'
#' @examples
#' set.seed(1)
#' df <- simData2(N = 300, scenario = 2, tau = 18)
#' X <- rbind(df$X1, df$X2)
#' # Bandwidth rule of the paper's simulation study
#' h <- 4.142 * round(0.298 * 300)^(-1 / 3)
#'
#' # Scenario II, cause 2: shape code 1.1 centered at 0.5
#' fit <- estimate_ensmallen_grad(j = 2, df_l = df, X_l = X, h1 = h,
#'                                tau0 = ceiling(h), tau1 = floor(18 - h),
#'                                tau_norm = 18, sce = 1.1,
#'                                init = rep(0, 4), center = 0.5)
#' as.numeric(fit)  # beta_21, beta_22, theta_21, theta_22
#' @export
estimate_ensmallen_grad <- function(j, df_l, X_l, h1 = NULL,
                                    use_sparse = FALSE,
                                    tau0 = 0, tau1 = Inf, tau_norm,
                                    sce = 2.1,
                                    tol = 1e-8,
                                    max_iter = 1000,
                                    init,
                                    center = 0) {


    # Rows of type-j failures. Visits before the reference age (S < 0) are excluded: this is the
    # indicator I(0 <= A + V) in the paper's estimator (w_il, s-hat_jk, g-tilde_j).
    keep <- which(df_l$delPi == j & df_l$S >= 0)
    dfj_l <- df_l[keep, ]
    Xj_l <- X_l[, keep]
    n_j <- ncol(Xj_l)

    # Set default h1 if not supplied
    if (is.null(h1)) h1 <- 2 * n_j^(-1/3)

    # Precompute kernel matrix (dense or sparse)
    Kmat <- matK_dispatch(dfj_l$Z, h1, use_sparse)

    # Run optimization with gradient using RcppEnsmallen L_BFGS
    par_cpp <- estimate_beta_theta_lbfgs_V2(
        j     = j,
        X     = Xj_l,
        Y_S   = dfj_l$Y,
        S     = dfj_l$S,
        Z     = dfj_l$Z,
        Kmat  = Kmat,
        tau0  = tau0,
        tau1  = tau1,
        tau_norm = tau_norm,
        sce = sce,
        init  = init,
        tol   = tol,
        max_iter = max_iter,
        center = center
    )
    par_cpp
}
