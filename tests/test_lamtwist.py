import numpy as np
import pytest
from lamtwist import (Ply, Qbar, ar1_correlation, laminate, thermal_response, thermal_twist,
                      twist_std, twist_std_monte_carlo)

PLY = Ply(181e9, 10.3e9, 7.17e9, 0.28, 0.02e-6, 22.5e-6, 0.125e-3)
QUASI = [0, 45, -45, 90, 90, -45, 45, 0]


def test_reduced_stiffness_by_hand():
    d = 1 - 0.28**2 * 10.3 / 181
    q = PLY.Q() / 1e9
    assert np.allclose([q[0, 0], q[0, 1], q[1, 1], q[2, 2]],
                       [181 / d, 0.28 * 10.3 / d, 10.3 / d, 7.17])


def test_qbar_invariants():
    ref = PLY.Q()
    for a in (17, 45, 60, 90):
        q = Qbar(PLY, a)
        assert np.isclose(q[0, 0] + q[1, 1] + 2*q[0, 1], ref[0, 0] + ref[1, 1] + 2*ref[0, 1])
        assert np.isclose(q[2, 2] - q[0, 1], ref[2, 2] - ref[0, 1])


def test_90_degrees_swaps_axes():
    assert np.allclose(Qbar(PLY, 90), PLY.Q()[np.ix_([1, 0, 2], [1, 0, 2])], atol=1)


def test_symmetric_laminate_stays_flat():
    A, B, *_ = laminate(PLY, QUASI)
    assert np.abs(B).max() < 1e-9 * np.abs(A).max() * 1e-3
    assert np.abs(thermal_response(PLY, QUASI)[1]).max() < 1e-12


def test_quasi_isotropic_in_plane():
    A = laminate(PLY, QUASI)[0]
    assert np.isclose(A[0, 0], A[1, 1]) and np.isclose(A[2, 2], (A[0, 0] - A[0, 1]) / 2)


def test_antisymmetric_angle_ply_twists():
    assert np.isclose(thermal_twist(PLY, [30, -30]), -thermal_twist(PLY, [-30, 30]))
    assert abs(thermal_twist(PLY, [30, -30])) > 1e-4


def test_common_rotation_causes_no_twist():
    assert twist_std(PLY, QUASI, 1.0, rho=1.0) < 1e-6 * twist_std(PLY, QUASI, 1.0)


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_first_order_matches_monte_carlo(rho):
    assert np.isclose(twist_std(PLY, QUASI, 0.5, rho),
                      twist_std_monte_carlo(PLY, QUASI, 0.5, rho, samples=4000), rtol=0.05)


def test_rejects_invalid_correlation():
    with pytest.raises(ValueError):
        ar1_correlation(4, 1.5)
