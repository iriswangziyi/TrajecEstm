#' @keywords internal
#' @section Main functions:
#' * [estimate_ensmallen_grad()] and [mu_hat()]: cause-specific model.
#' * [estimate_survivor_grad()] and [mu_surv_hat()]: long-term event-free
#'   survivor model.
#' * [compute_r_vec()] and [compute_r_dr()]: shape functions.
#' * [simData2()]: data from the paper's simulation design.
"_PACKAGE"

## usethis namespace: start
#' @importFrom Rcpp sourceCpp
#' @importFrom stats rbinom rexp rgamma runif
#' @useDynLib TrajecEstm, .registration = TRUE
## usethis namespace: end
NULL
