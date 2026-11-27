# Fixed-seed regression values. Each fit below uses simData2() with set.seed(1), n = 250 and
# tau = 18, the bandwidths and boundary windows of helper-data.R, and the package defaults. The
# expected values were computed with version 0.0.0.9001 (commit ee3fb05), the version used for the
# results reported in the paper. A change to the estimators, the shape functions or the data
# generator that moves any of them fails this test.
#
# Cause-specific entries: (beta_1, beta_2, theta..., mu-hat(s = 5, t = 10) from mu_hat_fast(),
# mu-hat(s = 8, t = 12) from mu_hat()). Survivor entries: (beta_1, beta_2, mu0-hat(s) at
# s = 4, 8, 12 from mu_surv_hat(), then from mu_surv_hat_fast()).

regression_expected <- list(
  cause_sc1_j1 = c(0.849284892486, -1.1914658123, -1.9265060884, -0.938366454209,
                   2.18365772379, 2.21022123474),
  cause_sc1_j2 = c(1.02619080212, -0.488505892347, 0.770298911594, 1.25970146198,
                   0.326292065021, 0.317568263346),
  cause_sc2_j1 = c(0.838052427247, -1.14182533939, 2.33522518552, 2.37480640095,
                   2.65807866198),
  cause_sc2_j2 = c(1.02025503713, -0.590417460676, 0.899775136363, -2.09319116415,
                   1.69134589477, 1.82466398813),
  surv_sc1 = c(0.885910479385, -1.02619426511, 3.86049675921, 2.95474773205, 2.15060153546,
               3.86049675921, 2.95474773205, 2.15060153546),
  surv_sc2 = c(0.976589650894, -1.10259856074, 0.697574644766, 0.879703677563, 1.08060936471,
               0.697574644766, 0.879703677563, 1.08060936471)
)

regression_cases <- list(
  list(key = "cause_sc1_j1", scenario = 1, j = 1, code = 2.2, center = 0.5),
  list(key = "cause_sc1_j2", scenario = 1, j = 2, code = 1.2, center = 0.5),
  list(key = "cause_sc2_j1", scenario = 2, j = 1, code = 2.1, center = 0),
  list(key = "cause_sc2_j2", scenario = 2, j = 2, code = 1.1, center = 0.5)
)

for (cc in regression_cases) {
  test_that(paste0("fixed-seed regression values: ", cc$key), {
    df <- sim_long(cc$scenario, 250, 1)
    X <- rbind(df$X1, df$X2)
    h <- cause_bandwidth(250)
    est <- as.numeric(estimate_ensmallen_grad(
      j = cc$j, df_l = df, X_l = X, h1 = h, tau0 = ceiling(h), tau1 = floor(TEST_TAU - h),
      tau_norm = TEST_TAU, sce = cc$code, init = rep(0, 2 + n_theta(cc$code)),
      center = cc$center
    ))
    mu_a <- mu_hat_fast(cc$j, t = 10, s = 5, h = h, par = est, X = X, Y = df$Y,
                        deltaPi = df$delPi, S = df$S, Z = df$Z, scenario = cc$code,
                        tau_norm = TEST_TAU, center = cc$center)
    mu_b <- mu_hat(cc$j, t = 12, s = 8, h = h, par = est, X = X, Y = df$Y,
                   deltaPi = df$delPi, S = df$S, Z = df$Z, scenario = cc$code,
                   tau_norm = TEST_TAU, center = cc$center)
    expect_equal(c(est, mu_a, mu_b), regression_expected[[cc$key]], tolerance = 1e-6)
  })
}

for (scenario in 1:2) {
  key <- paste0("surv_sc", scenario)
  test_that(paste0("fixed-seed regression values: ", key), {
    df <- sim_long(scenario, 250, 1)
    X <- rbind(df$X1, df$X2)
    h <- surv_bandwidth(250)
    b <- as.numeric(estimate_survivor_grad(df_s = df, X_s = X, h1 = h, tau0 = ceiling(h),
                                           tau1 = floor(TEST_TAU - h), tau = TEST_TAU,
                                           init = c(0, 0)))
    s <- c(4, 8, 12)
    m <- mu_surv_hat(s, h = h, beta = b, X = X, Y = df$Y, S = df$S, Z = df$Z, tau = TEST_TAU)
    mf <- mu_surv_hat_fast(s, h = h, beta = b, X = X, Y = df$Y, S = df$S, Z = df$Z,
                           tau = TEST_TAU)
    expect_equal(c(b, m, mf), regression_expected[[key]], tolerance = 1e-6)
  })
}
