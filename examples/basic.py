"""Thermal twist scatter of a quasi-isotropic laminate for several error correlations."""
from lamtwist import Ply, twist_std, twist_std_monte_carlo

# Representative carbon/epoxy values, not a specific certified material.
ply = Ply(E1=181e9, E2=10.3e9, G12=7.17e9, nu12=0.28,
          alpha1=0.02e-6, alpha2=22.5e-6, thickness=0.125e-3)
layup = [0, 45, -45, 90, 90, -45, 45, 0]

print("rho   first-order   Monte Carlo   [1/(m K)], sigma = 0.5 deg")
for rho in (0.0, 0.3, 0.6, 0.9):
    print(f"{rho:.1f}   {twist_std(ply, layup, 0.5, rho):.3e}     "
          f"{twist_std_monte_carlo(ply, layup, 0.5, rho):.3e}")
