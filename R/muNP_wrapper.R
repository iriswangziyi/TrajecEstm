# Baseline mean estimator of the nonparametric model (see estNP_wrap.R). Not
# exported; kept for reference and callable as TrajecEstm:::muNP_hat().
muNP_hat <- function(j, t, s, h1,h2, par, X, Y, deltaPi, S, Z) {
    mu_NP(j = j, t = t, s = s, h1 = h1, h2 = h2, bj = par,
         X = X, Y = Y, delPi = deltaPi, S = S, Z = Z)
}

