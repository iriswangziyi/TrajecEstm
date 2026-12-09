#' Fit the long-term event-free survivor model
#'
#' Estimates the regression parameters \eqn{\beta} of the model for subjects
#' who remain event-free beyond \eqn{\tau},
#' \deqn{E\{Y(s) \mid T \ge \tau, X(s)\} = \mu_0(s) \exp\{\beta^\top X(s)\},}
#' where \eqn{\mu_0} is an unspecified function of the measurement time
#' \eqn{s}.
#'
#' The estimate maximizes the kernel-weighted objective function of the
#' paper's survivor estimator:
#' \deqn{\sum_i w_i \Big[\beta^\top X_i
#'   - \log \sum_k K_h(S_i - S_k) \exp\{\beta^\top X_k\}\Big],}
#' with \eqn{w_i = I(\tau_0 \le S_i \le \tau_1) Y_i}. Both sums run over the
#' rows (visits) of subjects with `Z >= tau`. \eqn{K_h} is the second-order
#' Epanechnikov kernel with bandwidth `h1`, applied to the measurement time.
#' The objective is maximized with the L-BFGS algorithm of the ensmallen
#' library, using its analytic gradient.
#'
#' @param df_s Long-format data frame with one row per visit and columns `Y`
#'   (marker value), `S` (measurement time) and `Z` (observed failure or
#'   censoring time, repeated on every row of a subject). [simData2()] returns
#'   data in this form.
#' @param X_s Covariate matrix with one column per row of `df_s` (p x
#'   `nrow(df_s)`).
#' @param h1 Bandwidth of the kernel on the measurement time. If `NULL`,
#'   \eqn{2 n^{-1/3}}, where \eqn{n} is the number of survivor rows, with a
#'   warning.
#' @param use_sparse If `TRUE`, the kernel matrix is built element by element,
#'   which gives the same matrix; kept for comparison.
#' @param tau Survivor threshold \eqn{\tau} (required): subjects with
#'   `Z >= tau` are long-term event-free survivors.
#' @param tau0,tau1 Measurement-time window \eqn{[\tau_0, \tau_1]}: only rows
#'   with `tau0 <= S <= tau1` carry weight in the objective. If either is
#'   `NULL`, it is set to 0 or `Inf`, with a warning.
#' @param tol L-BFGS stops when the norm of the gradient falls below `tol`.
#' @param max_iter Maximum number of L-BFGS iterations.
#' @param init Starting value of \eqn{\beta}, of length p.
#'
#' @return A one-column numeric matrix with p rows: the estimate of
#'   \eqn{\beta}. Pass it, as a vector, to [mu_surv_hat()] as `beta`.
#'
#' @seealso [mu_surv_hat()] for the baseline mean \eqn{\mu_0(s)};
#'   [estimate_ensmallen_grad()] for the cause-specific model.
#'
#' @examples
#' set.seed(1)
#' df <- simData2(N = 300, scenario = 1, tau = 18)
#' X <- rbind(df$X1, df$X2)
#' # Bandwidth rule of the paper's simulation study
#' h <- 4.986 * round(0.164 * 300 * 6.17)^(-1 / 3)
#' beta_hat <- estimate_survivor_grad(df_s = df, X_s = X, h1 = h,
#'                                    tau = 18, tau0 = ceiling(h),
#'                                    tau1 = floor(18 - h), init = c(0, 0))
#' as.numeric(beta_hat)
#' @export
estimate_survivor_grad <- function(df_s, X_s,
                                   h1         = NULL,
                                   use_sparse = FALSE,
                                   tau        = NULL,
                                   tau0       = NULL,
                                   tau1       = NULL,
                                   tol        = 1e-8,
                                   max_iter   = 1000,
                                   init) {
    # df_s columns assumed:
    #   Y : marker val
    #   S : measurement time (baseline case is fine)
    #   Z : event/censoring time
    # X_s: p × n matrix aligned with df_s columns (= subjects)

    # ---- Required: tau (for survivor filtering) ----
    if (is.null(tau)) {
        stop("`tau` is required for survivor model: it defines long survivors via Z >= tau.")
    }

    # ---- Optional: tau0/tau1 for boundary handling on S ----
    # Keep permissive fallback if missing, but warn loudly.
    if (is.null(tau0) || is.null(tau1)) {
        warning("`tau0`/`tau1` not provided. Using tau0=0 and tau1=Inf (no boundary restriction).")
        if (is.null(tau0)) tau0 <- 0
        if (is.null(tau1)) tau1 <- Inf
    }

    # sanity checks
    if (!is.finite(tau0) && tau0 != -Inf) stop("`tau0` must be finite (or -Inf).")
    if (tau1 != Inf && !is.finite(tau1)) stop("`tau1` must be finite (or Inf).")
    if (tau0 >= tau1) stop("Need tau0 < tau1.")

    # 1) Filter for long-term survivors: Z >= tau
    keep <- df_s$Z >= tau
    df_s2 <- df_s[keep, , drop = FALSE]
    X_s2  <- X_s[, keep, drop = FALSE]

    n2 <- ncol(X_s2)
    if (n2 == 0L) stop("No survivors after filtering Z >= tau. Check tau or sim settings.")

    # 2) Bandwidth h1 (kernel on S)
    if (is.null(h1)) {
        warning("`h1` not provided. Using fallback h1 = 2 * n^(-1/3) based on survivor sample size.")
        h1 <- 2 * n2^(-1/3)
    }

    # 3) Kernel matrix on S (after filtering)
    Kmat <- matK_dispatch(df_s2$S, h1, use_sparse)

    # 4) Call C++ optimizer
    par_cpp <- estimate_beta_survivor_lbfgs(
        X    = X_s2,
        Y    = df_s2$Y,
        S    = df_s2$S,     # <-- rename A -> S
        Kmat = Kmat,
        tau0 = tau0,
        tau1 = tau1,
        init = init,
        tol  = tol,
        max_iter = max_iter
    )

    par_cpp
}
