"""Two-output MFMC should be invariant under a change of surrogate units."""
import numpy as np
import pytest

from mxmc import Optimizer, Estimator


def allocate(scale, rho, budget, weight=1.):
    cov = np.stack([[[weight, 0.5 * np.sqrt(weight)],
                     [0.5 * np.sqrt(weight), 1.]],
                    [[1., rho * scale], [rho * scale, scale**2]]], axis=2)
    assert all(np.linalg.eigvalsh(cov[:, :, j]).min() > 0 for j in [0, 1])
    r = Optimizer([10., 1.], cov).optimize("mfmc", budget)
    nh, nl = r.allocation.get_number_of_samples_per_model()
    assert 0 < nh < nl and nh * 10 + nl == r.cost <= budget
    closed_form = ((weight * .75 + 1 - rho**2) / nh
                   + (weight * .25 + rho**2) / nl)
    assert sum(r.variance) == pytest.approx(closed_form)
    for j in [0, 1]:
        check = Estimator(r.allocation, cov[:, :, j]).approximate_variance
        assert r.variance[j] == pytest.approx(check)
    return (nh, nl), closed_form


@pytest.mark.parametrize("rho", [.999, .999999, -.999999])
@pytest.mark.parametrize("weight", [1., 4.])
def test_scale_preserves_allocation(rho, weight):
    counts, variance = allocate(1., rho, 10000, weight)
    for scale in [1000., .001]:
        scaled, scaled_variance = allocate(scale, rho, 10000, weight)
        assert scaled == counts
        assert scaled_variance == pytest.approx(variance)


@pytest.mark.parametrize("scale", [1., 1000., .001])
def test_close_to_integer_optimum(scale):
    rho, budget = .999999, 10000
    _, observed = allocate(scale, rho, budget)
    # For each high-fidelity count the largest feasible low count is best.
    optimum = min((.75 + 1 - rho**2) / h + (.25 + rho**2) / (budget - 10*h)
                  for h in range(1, budget // 11 + 1))
    # Retain the package's continuous solution and integer flooring.
    assert observed <= 1.001 * optimum
