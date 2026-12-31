import numpy as np
import pytest

from mxmc.estimator import Estimator
from mxmc.optimizer import Optimizer
from mxmc.sample_allocations.mlmc_sample_allocation import MLMCSampleAllocation


def test_two_model_estimate():
    compressed_allocation = np.array([[1, 1, 1, 1],
                                      [5, 1, 1, 0],
                                      [10, 0, 0, 1]])
    allocation = MLMCSampleAllocation(compressed_allocation)
    model_outputs = [np.arange(1, 7), np.arange(1, 17)]
    covariance = np.array([[1, 0.5], [0.5, 1]])

    est = Estimator(allocation, covariance)

    expected_estimate = 10.545454545454547
    assert est.get_estimate(model_outputs) == pytest.approx(expected_estimate)


def test_two_model_approximate_variance():
    compressed_allocation = np.array([[3, 1, 1, 1],
                                      [57, 0, 0, 1]], dtype=int)
    allocation = MLMCSampleAllocation(compressed_allocation)
    covariance = np.array([[1, 0.5], [0.5, 1]])

    est = Estimator(allocation, covariance)

    assert est.approximate_variance == pytest.approx(1/3.)


@pytest.mark.filterwarnings("ignore:Allocation Warning")
def test_three_model_approximate_variance():
    compressed_allocation = np.array([[1, 1, 1, 1, 0, 0],
                                      [5, 0, 1, 1, 1, 1],
                                      [10, 0, 0, 0, 1, 1]])
    sample_allocation = MLMCSampleAllocation(compressed_allocation)
    covariance = np.array([[1, 0.5, 0.25], [0.5, 1, 0.5], [0.25, 0.5, 1]])
    est = Estimator(sample_allocation, covariance)

    assert est.approximate_variance == pytest.approx(1)


def test_nearly_constant_level_still_contributes_its_mean():
    # Shared unit noise makes the middle correction almost deterministic.
    # Its variance is only 0.0001, but its mean is 10.
    weights = np.triu(np.ones((3, 3))) * [1., 0.01, 1.]
    covariance = weights @ weights.T
    result = Optimizer([10., 2., 1.], covariance).optimize("mlmc", 120)
    allocation = result.allocation
    estimator = Estimator(allocation, covariance)
    outputs = [np.full(n, mean) for n, mean in zip(
        allocation.get_number_of_samples_per_model(), [100., 95., 85.])]
    assert estimator.get_estimate(outputs) == pytest.approx(100.)
    assert result.cost <= 120
    assert estimator.approximate_variance == pytest.approx(result.variance[0])
