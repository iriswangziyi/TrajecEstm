# simData2(): structure of the simulated long-format data, and the marker means of the paper's
# simulation design (Section 5), written here from the paper's formulas rather than from the
# package code.

sim_cols <- c("id", "T", "A", "S", "Z", "Pi", "delta", "delPi", "X1", "X2", "V", "Y")

test_that("simData2() returns long-format data with the documented columns", {
  for (scenario in 1:2) {
    df <- sim_long(scenario, TEST_N, TEST_SEEDS[scenario])
    expect_s3_class(df, "data.frame")
    expect_named(df, sim_cols)
    expect_length(unique(df$id), TEST_N)

    # Visits every two years from entry, observed up to the event or censoring time.
    expect_true(all(df$V %in% seq(0, 20, 2)))
    expect_equal(df$S, df$A + df$V)
    expect_true(all(df$S <= df$Z))
    # Left truncation: only subjects who enter before their event are sampled.
    expect_true(all(df$A < df$T))

    expect_true(all(df$Pi %in% 1:2))
    expect_true(all(df$delta %in% 0:1))
    expect_equal(df$delPi, df$delta * df$Pi)
    expect_true(all(df$Z[df$delta == 1] == df$T[df$delta == 1]))
    expect_true(all(df$Z[df$delta == 0] < df$T[df$delta == 0]))

    # Subject-level quantities are constant within subject; X1 switches on once and stays on.
    for (v in c("A", "T", "Z", "Pi", "delta", "X2")) {
      expect_true(all(tapply(df[[v]], df$id, function(x) length(unique(x))) == 1), label = v)
    }
    expect_true(all(df$X1 %in% 0:1))
    expect_true(all(tapply(df$X1, df$id, function(x) all(diff(x) >= 0))))
    expect_true(all(df$Y > 0))
  }
})

test_that("simData2() is reproducible, and the scenario changes only the marker values", {
  a <- sim_long(1, TEST_N, 7)
  expect_identical(a, sim_long(1, TEST_N, 7))
  b <- sim_long(2, TEST_N, 7)
  same <- setdiff(sim_cols, "Y")
  expect_identical(a[same], b[same])
  expect_false(isTRUE(all.equal(a$Y, b$Y)))
})

# Mean of Y given (S, T, Pi, X) in the paper's design, with s* = s / tau, t* = t / tau,
# beta = (1, -1) in every group, and multiplicative Gamma(10, 10) noise with mean 1.
paper_mean <- function(scenario, S, T, Pi, X1, X2, tau) {
  ss <- S / tau
  ts <- T / tau
  if (scenario == 1) {
    mu1 <- exp(-1 * (ss - 0.5)^2 - 1 * (ss - 0.5)) * (0.5 + 0.1 * T)
    mu2 <- exp(0.5 * (ts - ss - 0.5)^2 + 1.0 * (ts - ss - 0.5)) * 0.5
    mu0 <- 5 * exp(-log(10) / 30 * S)
  } else {
    mu1 <- 1 / (1 + exp(-2 * (ss - 0.5 * ts))) * 4
    mu2 <- exp(0.5 * (ss - 0.5) + 0.5 * (ss - 0.5) * (ts - 0.5)) * 4 * exp(-0.05 * T)
    mu0 <- 0.5 * exp(log(6) / 30 * S)
  }
  mu <- ifelse(T >= tau, mu0, ifelse(Pi == 1, mu1, mu2))
  mu * exp(X1 - X2)
}

test_that("simData2() marker means follow the paper's simulation design", {
  for (scenario in 1:2) {
    df <- sim_long(scenario, 2000, 11 + scenario)
    ratio <- df$Y / paper_mean(scenario, df$S, df$T, df$Pi, df$X1, df$X2, TEST_TAU)
    group <- ifelse(df$T >= TEST_TAU, "survivor", paste0("cause ", df$Pi))
    for (g in c("cause 1", "cause 2", "survivor")) {
      r <- ratio[group == g]
      expect_gt(length(r), 500)
      # Gamma(10, 10) noise: mean 1, variance 0.1.
      expect_lt(abs(mean(r) - 1), 0.05, label = paste("scenario", scenario, g, "mean ratio"))
      expect_lt(abs(stats::var(r) - 0.1), 0.03, label = paste("scenario", scenario, g, "var"))
    }
  }
})
