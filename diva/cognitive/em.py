"""Hierarchical and common-process fitting shared by every cognitive-model family (paper Methods "Common process", "Hierarchical fit";
Huys et al. 2012, PLoS Comput Biol 8:e1002410).

Each participant has unconstrained parameters theta ~ N(m, diag(v)). The E-step finds each participant's MAP estimate under the current
prior (L-BFGS-B started at m) and a Laplace variance from the diagonal of the numerical Hessian; the M-step sets m and v to the mean and the
second moment of the participants' Laplace posteriors (v clipped to [1e-4, 10]). Held-out participants are scored by the Monte-Carlo
marginal likelihood under the fitted prior, so no parameter is fitted to the trials being scored. The common-process (CP) baseline fits one
theta to all training participants (maximum likelihood, 3 L-BFGS-B starts) and plugs it in for the held-out participants.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

__all__ = ["Model", "hessian_diag", "map_laplace", "run_em", "marginal_ll", "fit_cp"]

_OPT = dict(method="L-BFGS-B")


class Model:
    """A cognitive model on unconstrained parameters.

    Args:
        name (str): Short name.
        ll (callable): ll(theta, d) -> log-likelihood of one participant's data `d`; theta (n_params,).
        init_m (array-like): Initial prior mean (n_params,); also the first CP start.
        init_v (array-like): Initial prior variance (n_params,); scales the random CP starts.
        joint (callable, optional): joint(theta, data) -> summed log-likelihood of a list of participants for the CP fit.
            Defaults to a sequential sum of `ll`; a family may supply its own when its original code summed differently.
    """
    def __init__(self, name, ll, init_m, init_v, joint=None):
        self.name, self.ll, self.init_m, self.init_v = name, ll, np.asarray(init_m, float), np.asarray(init_v, float)
        self.joint = joint or (lambda theta, data: sum(ll(theta, d) for d in data))
    @property
    def n_params(self): return len(self.init_m)


def hessian_diag(f, x, eps=1e-4):
    """Central second differences of f along each coordinate (n,)."""
    x = np.asarray(x, float); f0 = f(x); h = np.zeros(len(x))
    for j in range(len(x)):
        xp = x.copy(); xp[j] += eps; xm = x.copy(); xm[j] -= eps
        h[j] = (f(xp) - 2 * f0 + f(xm)) / eps ** 2
    return h


def map_laplace(ll, m, v, maxiter=200):
    """MAP estimate of one participant under N(m, diag(v)) and its diagonal Laplace variance.

    Args:
        ll (callable): theta -> log-likelihood of the participant.
        m (np.ndarray): Prior mean (n_params,).
        v (np.ndarray): Prior variance (n_params,).

    Returns:
        tuple: theta_map (n_params,), posterior variance (n_params,) clipped to [1e-4, 10] (prior variance where the curvature is <= 1e-6).
    """
    obj = lambda th: -(ll(th) + np.sum(norm.logpdf(th, m, np.sqrt(v))))
    x = minimize(obj, m.copy(), options=dict(maxiter=maxiter, ftol=1e-6), **_OPT).x.copy()
    h = hessian_diag(obj, x)
    return x, np.clip(np.where(h > 1e-6, 1.0 / np.clip(h, 1e-6, None), v), 1e-4, 10.0)


def run_em(model, data, n_iter=20):
    """Fit the group prior by EM.

    Args:
        model (Model): Cognitive model.
        data (list): One data object per training participant (whatever `model.ll` takes).
        n_iter (int): EM iterations (fixed; no stopping rule).

    Returns:
        tuple: m (n_params,), v (n_params,), participant MAP estimates (P, n_params), participant Laplace variances (P, n_params).
    """
    m, v = model.init_m.copy(), model.init_v.copy()
    h, s2 = np.zeros((len(data), model.n_params)), np.zeros((len(data), model.n_params))
    for _ in range(n_iter):
        for i, d in enumerate(data): h[i], s2[i] = map_laplace(lambda th: model.ll(th, d), m, v)
        m = h.mean(0); v = np.clip((h ** 2 + s2).mean(0) - m ** 2, 1e-4, 10.0)
    return m, v, h, s2


def marginal_ll(model, m, v, d, n_samples=500, seed=0):
    """Monte-Carlo marginal log-likelihood log (1/S) sum_s p(d | theta_s), theta_s ~ N(m, diag(v)) drawn with default_rng(seed)."""
    samples = np.random.default_rng(seed).normal(m, np.sqrt(v), size=(n_samples, len(m)))
    return float(np.logaddexp.reduce(np.array([model.ll(s, d) for s in samples])) - np.log(n_samples))


def fit_cp(model, data, n_restarts=3, maxiter=500, seed=0):
    """Common-process fit: one theta maximising `model.joint` over all participants; start 0 is init_m, later starts are
    init_m + 0.5 sqrt(init_v) * N(0, 1) drawn from RandomState(seed). Returns theta (n_params,)."""
    rs = np.random.RandomState(seed); best = (np.inf, model.init_m.copy())
    for r in range(n_restarts):
        x0 = model.init_m if r == 0 else model.init_m + rs.randn(model.n_params) * np.sqrt(model.init_v) * 0.5
        res = minimize(lambda th: -model.joint(th, data), x0, options=dict(maxiter=maxiter, ftol=1e-6), **_OPT)
        if res.fun < best[0]: best = (res.fun, res.x.copy())
    return best[1]
