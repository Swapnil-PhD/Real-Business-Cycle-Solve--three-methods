import numpy as np
#from numba import njit, guvectorize


def markov_rouwenhorst(rho, sig_z, N):
    """Rouwenhorst method discretizing AR(1) s_t = rho*s_(t-1) + eps_t.

    Parameters
    ----------
    rho   : scalar, persistence
    sig_z: Standard Deviation of Productivity Shocks (i.e. sd of eps_t)
    sigma : scalar, unconditional sd of s_t
    N     : int, number of states in discretized Markov process

    Returns
    ----------
    y  : array (N), states proportional to exp(s) s.t. E[y] = 1
    pi : array (N), stationary distribution of discretized process
    Pi : array (N*N), Markov matrix for discretized process
    """
    sigm = sig_z / np.sqrt(1 - rho**2)
    # parametrize Rouwenhorst for n=2
    p = (1 + rho) / 2
    Pi = np.array([[p, 1 - p], [1 - p, p]])

    # implement recursion to build from n=3 to n=N
    for n in range(3, N + 1):
        P1, P2, P3, P4 = (np.zeros((n, n)) for _ in range(4))
        P1[:-1, :-1] = p * Pi
        P2[:-1, 1:] = (1 - p) * Pi
        P3[1:, :-1] = (1 - p) * Pi
        P4[1:, 1:] = p * Pi
        Pi = P1 + P2 + P3 + P4
        Pi[1:-1] /= 2

    # invariant distribution and scaling
    pi = stationary(Pi)
    s = np.linspace(-1, 1, N)
    s *= sigm / np.sqrt(variance(s, pi))
    y = np.exp(s) / np.sum(pi * np.exp(s))

    return y, pi, Pi



def stationary(Pi, tol=1e-11, maxit=10_000):
    """Find invariant distribution of a Markov chain by iteration."""
    pi = np.ones(Pi.shape[0]) / Pi.shape[0]
    for it in range(maxit):
        pi_new = pi @ Pi
        if np.max(np.abs(pi_new - pi)) < tol:
            break
        pi = pi_new
    else:
        raise ValueError(f"No convergence after {maxit} forward iterations!")
    pi = pi_new

    return pi


def variance(x, pi):
    """Variance of discretized random variable with support x and pmf pi."""
    return np.sum(pi * (x - np.sum(pi * x)) ** 2)
