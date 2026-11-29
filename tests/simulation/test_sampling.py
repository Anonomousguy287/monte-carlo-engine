import numpy as np

from montecarlo.simulation.sampling import box_muller


def test_box_muller_has_expected_shape_and_approximate_moments():
    values = box_muller(200_000, np.random.default_rng(123))
    assert values.shape == (200_000,)
    assert abs(float(values.mean())) < 0.02
    assert abs(float(values.std()) - 1.0) < 0.02


def test_box_muller_zero_samples():
    assert box_muller(0).size == 0
