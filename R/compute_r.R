#' Evaluate the shape function r(s, t; theta)
#'
#' Evaluates the parametric shape function \eqn{r(s, t; \theta)} of the
#' cause-specific model (see [estimate_ensmallen_grad()]) at pairs of
#' measurement and failure times.
#'
#' @section Shape codes:
#' The shape function is chosen by a numeric code (`sce`). With
#' \eqn{s^* = s/\tau} and \eqn{t^* = t/\tau}, where \eqn{\tau} is the
#' rescaling constant (`tau_norm`), and
#' \eqn{c} the centering constant (`center`):
#'
#' | Code | \eqn{r(s, t; \theta)} | q | Used in the paper for |
#' |---|---|---|---|
#' | 2.1 | \eqn{\{1 + \exp[-\theta_1(s^* - t^*/2)]\}^{-1}} | 1 | Scenario II, cause 1 |
#' | 2.2 | \eqn{\exp\{\theta_1(s^* - c)^2 + \theta_2(s^* - c)\}} | 2 | Scenario I, cause 1 |
#' | 1.1 | \eqn{\exp\{\theta_1(s^* - c) + \theta_2(s^* - c)(t^* - c)\}} | 2 | Scenario II, cause 2; the data analysis |
#' | 1.2 | \eqn{\exp\{\theta_1(t^* - s^* - c)^2 + \theta_2(t^* - s^* - c)\}} | 2 | Scenario I, cause 2 |
#'
#' Here q is the number of shape parameters. The paper uses \eqn{c = 0.5} for
#' codes 2.2, 1.1 and 1.2; code 2.1 has no centering constant. Other codes are
#' rejected with an error.
#'
#' @param s Measurement times.
#' @param t Failure times, of the same length as `s`.
#' @param theta Shape parameters, of length q (see "Shape codes").
#' @param sce Shape code (see "Shape codes").
#' @param tau_norm Rescaling constant \eqn{\tau} of the shape function, as
#'   in the estimators (not the survivor threshold).
#' @param center Centering constant \eqn{c}. Default 0 (no centering).
#'
#' @return A numeric vector of \eqn{r(s_i, t_i; \theta)}, of the same length as
#'   `s`.
#'
#' @seealso [compute_r_dr()] for the derivatives with respect to
#'   \eqn{\theta}.
#'
#' @examples
#' s <- seq(0, 10, length.out = 5)
#' t <- seq(2, 6, length.out = 5)
#' compute_r_vec(s, t, theta = c(-1, -1), sce = 2.2, tau_norm = 18, center = 0.5)
#' compute_r_vec(s, t, theta = 2, sce = 2.1, tau_norm = 18)
#'
#' @export
compute_r_vec <- function(s, t, theta, sce, tau_norm, center = 0) {
    stopifnot(is.numeric(s), is.numeric(t), is.numeric(theta),
              is.numeric(sce), length(sce) == 1L,
              is.numeric(tau_norm), length(tau_norm) == 1L,
              is.numeric(center), length(center) == 1L)

    if (length(s) != length(t)) {
        stop("`s` and `t` must have the same length.")
    }

    .Call(`_TrajecEstm_compute_r_vec`, s, t, theta, sce, tau_norm, center)
}


#' Compute r(s, t; theta) and its derivatives with respect to theta
#'
#' Returns the shape function \eqn{r(s, t; \theta)} and its Jacobian with
#' respect to \eqn{\theta}, as used by the analytic gradient of the
#' cause-specific objective.
#'
#' @inheritParams compute_r_vec
#' @inheritSection compute_r_vec Shape codes
#'
#' @return A list with
#'   * `r`: numeric vector of length n = `length(s)`;
#'   * `dr`: n x q matrix with `dr[i, k]` the derivative of `r[i]` with
#'     respect to `theta[k]`.
#'
#' @examples
#' s <- seq(0, 10, length.out = 5)
#' t <- seq(2, 6, length.out = 5)
#' out <- compute_r_dr(s, t, theta = c(1, -0.5), sce = 1.1, tau_norm = 18,
#'                     center = 0.5)
#' str(out)
#'
#' @export
compute_r_dr <- function(s, t, theta, sce, tau_norm, center = 0) {
    stopifnot(is.numeric(s), is.numeric(t), is.numeric(theta),
              is.numeric(sce), length(sce) == 1L,
              is.numeric(tau_norm), length(tau_norm) == 1L,
              is.numeric(center), length(center) == 1L)

    if (length(s) != length(t)) {
        stop("`s` and `t` must have the same length.")
    }

    .Call(`_TrajecEstm_compute_r_dr`, s, t, theta, sce, tau_norm, center)
}
