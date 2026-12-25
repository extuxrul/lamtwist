"""Classical lamination theory (CLT) with uniform thermal load. SI units, angles in degrees."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Ply:
    """Unidirectional ply: moduli [Pa], thermal expansion [1/K], thickness [m]."""
    E1: float
    E2: float
    G12: float
    nu12: float
    alpha1: float
    alpha2: float
    thickness: float

    def Q(self):
        """Reduced stiffness matrix in material axes (plane stress)."""
        nu21 = self.nu12 * self.E2 / self.E1
        d = 1 - self.nu12 * nu21
        q12 = self.nu12 * self.E2 / d
        return np.array([[self.E1 / d, q12, 0], [q12, self.E2 / d, 0], [0, 0, self.G12]])


def _strain_transform(angle):
    """Laminate-axis engineering strain -> material-axis engineering strain."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c*c, s*s, c*s], [s*s, c*c, -c*s], [-2*c*s, 2*c*s, c*c - s*s]])


def Qbar(ply, angle):
    """Reduced stiffness in laminate axes."""
    T = _strain_transform(angle)
    return T.T @ ply.Q() @ T


def alpha_bar(ply, angle):
    """Thermal expansion vector (ax, ay, axy) in laminate axes."""
    return np.linalg.solve(_strain_transform(angle), [ply.alpha1, ply.alpha2, 0.0])


def laminate(ply, angles):
    """Return A, B, D and the thermal force and moment per kelvin (N, M).

    Plies are listed from the lowest z to the highest z.
    """
    n, t = len(angles), ply.thickness
    if n == 0:
        raise ValueError("a laminate needs at least one ply")
    A, B, D = (np.zeros((3, 3)) for _ in range(3))
    N, M = np.zeros(3), np.zeros(3)
    for k, angle in enumerate(angles):
        z0, z1 = (k - n / 2) * t, (k + 1 - n / 2) * t
        q = Qbar(ply, angle)
        f = q @ alpha_bar(ply, angle)
        A += q * (z1 - z0)
        B += q * (z1**2 - z0**2) / 2
        D += q * (z1**3 - z0**3) / 3
        N += f * (z1 - z0)
        M += f * (z1**2 - z0**2) / 2
    return A, B, D, N, M


def thermal_response(ply, angles):
    """Free thermal response per kelvin: (mid-plane strain, curvature [1/m])."""
    A, B, D, N, M = laminate(ply, angles)
    x = np.linalg.solve(np.block([[A, B], [B, D]]), np.r_[N, M])
    return x[:3], x[3:]


def thermal_twist(ply, angles):
    """Twist curvature kappa_xy per kelvin [1/(m K)]."""
    return thermal_response(ply, angles)[1][2]
