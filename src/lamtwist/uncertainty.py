"""Effect of small random ply-angle errors on the thermal twist of a laminate."""
import numpy as np
from .clt import thermal_twist


def ar1_correlation(n, rho):
    """Interply correlation rho**|i-j|, a modelling assumption, for 0 <= rho <= 1."""
    if not 0 <= rho <= 1:
        raise ValueError("rho must lie between 0 and 1")
    i = np.arange(n)
    return float(rho) ** np.abs(i[:, None] - i[None, :])


def twist_sensitivity(ply, angles, step=1e-3):
    """Gradient of the thermal twist with respect to each ply angle [1/(m K deg)]."""
    angles = np.asarray(angles, float)
    e = step * np.eye(len(angles))
    return np.array([(thermal_twist(ply, angles + d) - thermal_twist(ply, angles - d)) / (2 * step)
                     for d in e])


def twist_std(ply, angles, sigma, rho=0.0):
    """First-order standard deviation of the thermal twist; sigma in degrees."""
    g = twist_sensitivity(ply, angles)
    return sigma * np.sqrt(max(g @ ar1_correlation(len(g), rho) @ g, 0.0))


def twist_std_monte_carlo(ply, angles, sigma, rho=0.0, samples=5000, seed=0):
    """Monte Carlo estimate using the full CLT solution, for checking twist_std."""
    angles = np.asarray(angles, float)
    w, U = np.linalg.eigh(ar1_correlation(len(angles), rho))
    root = U * np.sqrt(np.clip(w, 0, None))
    errors = sigma * np.random.default_rng(seed).standard_normal((samples, len(angles))) @ root.T
    return float(np.std([thermal_twist(ply, angles + e) for e in errors], ddof=1))
