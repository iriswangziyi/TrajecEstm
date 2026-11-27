# estimate_ensmallen_grad() and estimate_survivor_grad() pass `tol` and `max_iter` to the L-BFGS
# optimizer. Up to version 0.0.0.9001, estimate_ensmallen_grad() ignored both arguments and always
# used their default values (tol = 1e-8, max_iter = 1000), so fits computed with the defaults are
# unchanged.

controls_cause <- function() {
  df <- sim_long(scenario = 2, n = TEST_N, seed = TEST_SEEDS[2])
  X <- rbind(df$X1, df$X2)
  h <- cause_bandwidth(TEST_N)
  args <- list(j = 2, df_l = df, X_l = X, h1 = h, tau0 = ceiling(h), tau1 = floor(TEST_TAU - h),
               tau_norm = TEST_TAU, sce = 1.1, init = rep(0, 4), center = 0.5)
  d <- cause_setup(df, X, 2, 1.1, 0.5, h, args$tau0, args$tau1, TEST_TAU)
  list(args = args, f = function(par) negloglik_cause(par, d))
}

controls_surv <- function() {
  df <- sim_long(scenario = 2, n = TEST_N, seed = TEST_SEEDS[2])
  X <- rbind(df$X1, df$X2)
  h <- surv_bandwidth(TEST_N)
  args <- list(df_s = df, X_s = X, h1 = h, tau0 = ceiling(h), tau1 = floor(TEST_TAU - h),
               tau = TEST_TAU, init = c(0, 0))
  d <- surv_setup(df, X, h, TEST_TAU, args$tau0, args$tau1)
  list(args = args, f = function(beta) negloglik_surv(beta, d))
}

fit_with <- function(fun, args, ...) as.numeric(do.call(fun, c(args, list(...))))

test_that("estimate_ensmallen_grad(): explicit default controls reproduce the default fit", {
  cc <- controls_cause()
  expect_identical(fit_with(estimate_ensmallen_grad, cc$args),
                   fit_with(estimate_ensmallen_grad, cc$args, tol = 1e-8, max_iter = 1000))
})

test_that("estimate_ensmallen_grad(): max_iter and tol reach the optimizer", {
  cc <- controls_cause()
  full <- fit_with(estimate_ensmallen_grad, cc$args)
  short <- fit_with(estimate_ensmallen_grad, cc$args, max_iter = 1)
  loose <- fit_with(estimate_ensmallen_grad, cc$args, tol = 10)
  expect_gt(max(abs(short - full)), 1e-3)
  expect_gt(max(abs(loose - full)), 1e-3)
  # Stopping early leaves the objective short of its minimum.
  expect_gt(cc$f(short), cc$f(full))
  expect_gt(cc$f(loose), cc$f(full))
})

test_that("estimate_survivor_grad(): max_iter and tol reach the optimizer", {
  cc <- controls_surv()
  full <- fit_with(estimate_survivor_grad, cc$args)
  expect_identical(full, fit_with(estimate_survivor_grad, cc$args, tol = 1e-8, max_iter = 1000))
  short <- fit_with(estimate_survivor_grad, cc$args, max_iter = 1)
  loose <- fit_with(estimate_survivor_grad, cc$args, tol = 10)
  expect_gt(max(abs(short - full)), 1e-3)
  expect_gt(max(abs(loose - full)), 1e-3)
  expect_gt(cc$f(short), cc$f(full))
})

test_that("the estimators return their estimates visibly", {
  cc <- controls_cause()
  expect_visible(do.call(estimate_ensmallen_grad, cc$args))
  cs <- controls_surv()
  expect_visible(do.call(estimate_survivor_grad, cs$args))
})
