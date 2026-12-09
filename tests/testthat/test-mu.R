# Baseline mean estimators, checked against pure-R versions of the paper's kernel estimators.
#
# Survivor model:   mu0-hat(s; beta) = sum_r K_h(s - S_r) I(Z_r >= tau) Y_r
#                                      / sum_r K_h(s - S_r) I(Z_r >= tau) exp(beta'X_r)
# Cause-specific:   g-hat_j(t) = sum_r K_h(t - Z_r) I(type j, S_r >= 0) Y_r
#                                / sum_r K_h(t - Z_r) I(type j, S_r >= 0) exp{beta'X_r} r_j(S_r, Z_r)
#                   mu-hat_j(s, t) = r_j(s, t; theta) g-hat_j(t)
# The kernel's normalizing constant cancels in both ratios. For t < h, the package evaluates the
# cause-specific estimator at t = h.

mu_surv_ref <- function(s, h, beta, X, Y, S, Z, tau) {
  keep <- Z >= tau
  ex <- exp(drop(crossprod(X[, keep, drop = FALSE], beta)))
  vapply(s, function(si) {
    k <- epan_kernel(si - S[keep], h)
    if (sum(k) == 0) return(NA_real_)
    sum(k * Y[keep]) / sum(k * ex)
  }, numeric(1))
}

mu_cause_ref <- function(j, t, s, h, par, X, Y, deltaPi, S, Z, code, tau_norm, center) {
  p <- nrow(X)
  beta <- par[seq_len(p)]
  theta <- par[-seq_len(p)]
  keep <- deltaPi == j & S >= 0
  t_eval <- max(t, h)
  eta <- drop(crossprod(X[, keep, drop = FALSE], beta)) +
    log_r_shape(S[keep], Z[keep], theta, code, tau_norm, center)
  k <- epan_kernel(t_eval - Z[keep], h)
  g <- sum(k * Y[keep]) / sum(k * exp(eta))
  exp(log_r_shape(s, t_eval, theta, code, tau_norm, center)) * g
}

test_that("mu_surv_hat() and mu_surv_hat_fast() match the survivor kernel estimator", {
  for (scenario in 1:2) {
    df <- sim_long(scenario, TEST_N, TEST_SEEDS[scenario])
    X <- rbind(df$X1, df$X2)
    h <- surv_bandwidth(TEST_N)
    s <- c(1, 4, 7.5, 12, 16)
    for (beta in list(c(1, -1), c(0.3, 0.2))) {
      ref <- mu_surv_ref(s, h, beta, X, df$Y, df$S, df$Z, TEST_TAU)
      a <- mu_surv_hat(s, h, beta, X, df$Y, df$S, df$Z, TEST_TAU)
      b <- mu_surv_hat_fast(s, h, beta, X, df$Y, df$S, df$Z, TEST_TAU)
      expect_length(a, length(s))
      expect_equal(a, ref, tolerance = 1e-12)
      expect_equal(b, ref, tolerance = 1e-12)
    }
  }
})

test_that("mu_surv_hat() returns NA where the kernel has no survivor visits", {
  df <- sim_long(1, TEST_N, TEST_SEEDS[1])
  X <- rbind(df$X1, df$X2)
  out <- mu_surv_hat(c(8, 100), 1, c(1, -1), X, df$Y, df$S, df$Z, TEST_TAU)
  expect_false(is.na(out[1]))
  expect_true(is.na(out[2]))
  expect_true(all(is.na(mu_surv_hat_fast(c(8, 100), 1, c(1, -1), X, df$Y, df$S, df$Z, tau = 1e6))))
})

test_that("mu_surv_hat() at the true beta is close to the true mu0 for n = 2000", {
  mu0 <- list(function(s) 5 * exp(-log(10) / 30 * s), function(s) 0.5 * exp(log(6) / 30 * s))
  for (scenario in 1:2) {
    df <- sim_long(scenario, 2000, 21)
    X <- rbind(df$X1, df$X2)
    s <- c(4, 8, 12)
    est <- mu_surv_hat(s, surv_bandwidth(2000), c(1, -1), X, df$Y, df$S, df$Z, TEST_TAU)
    expect_lt(max(abs(est / mu0[[scenario]](s) - 1)), 0.1)
  }
})

test_that("mu_hat() and mu_hat_fast() match the cause-specific kernel estimator", {
  true_par <- list(c(1, -1, -1, -1), c(1, -1, 0.5, 1.0), c(1, -1, 2), c(1, -1, 0.5, 0.5))
  for (k in 1:4) {
    cc <- cause_cases[[k]]
    df <- sim_long(cc$scenario, TEST_N, TEST_SEEDS[cc$scenario])
    X <- rbind(df$X1, df$X2)
    h <- 2
    # t = 1 lies below h, where the estimator is evaluated at t = h.
    for (st in list(c(s = 5, t = 10), c(s = 3, t = 6), c(s = 0.5, t = 1))) {
      ref <- mu_cause_ref(cc$j, st[["t"]], st[["s"]], h, true_par[[k]], X, df$Y, df$delPi,
                          df$S, df$Z, cc$code, TEST_TAU, cc$center)
      a <- mu_hat(cc$j, st[["t"]], st[["s"]], h, true_par[[k]], X, df$Y, df$delPi, df$S, df$Z,
                  cc$code, TEST_TAU, cc$center)
      b <- mu_hat_fast(cc$j, st[["t"]], st[["s"]], h, true_par[[k]], X, df$Y, df$delPi, df$S,
                       df$Z, cc$code, TEST_TAU, cc$center)
      expect_equal(a, ref, tolerance = 1e-12, label = paste(cc$label, "mu_hat"))
      expect_equal(b, ref, tolerance = 1e-12, label = paste(cc$label, "mu_hat_fast"))
    }
  }
})
