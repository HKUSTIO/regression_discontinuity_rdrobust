import numpy as np
import pandas as pd

from src.regression_discontinuity import (
    estimate_fuzzy_rd,
    estimate_sharp_rd,
    local_linear_rdd,
)


def test_local_linear_rdd_recovers_known_jump():
    s = np.array([-0.8, -0.4, -0.2, 0.2, 0.4, 0.8])
    y = np.array([
        1.0 + 2.0 * -0.8,
        1.0 + 2.0 * -0.4,
        1.0 + 2.0 * -0.2,
        3.0 + 2.0 * 0.2,
        3.0 + 2.0 * 0.4,
        3.0 + 2.0 * 0.8,
    ])
    jump = local_linear_rdd(y=y, s=s, cutoff=0.0, bandwidth=1.0)
    assert np.isclose(jump, 2.0)


def test_estimate_sharp_rd_matches_known_values():
    data = pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4, 5, 6],
            "s": [-0.8, -0.4, -0.2, 0.2, 0.4, 0.8],
            "z": [0, 0, 0, 1, 1, 1],
            "y": [-0.6, 0.2, 0.6, 3.4, 3.8, 4.6],
        }
    )
    result = estimate_sharp_rd(data=data, cutoff=0.0, bandwidth=1.0, epsilon=1e-8)
    assert np.isclose(result["naive_difference_in_means"], 3.8666666666666663)
    assert np.isclose(result["local_linear_jump"], 2.0)


def test_estimate_fuzzy_rd_matches_known_values():
    data = pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4, 5, 6],
            "s": [-0.8, -0.4, -0.2, 0.2, 0.4, 0.8],
            "z": [0, 0, 0, 1, 1, 1],
            "d": [0.11, 0.13, 0.14, 0.76, 0.77, 0.79],
            "y": [-0.16, -0.08, -0.04, 0.28, 0.32, 0.40],
        }
    )
    result = estimate_fuzzy_rd(
        data=data,
        cutoff=0.0,
        bandwidth=1.0,
        base_probability_scale=0.3,
        jump_probability=0.6,
        epsilon=1e-8,
    )
    assert np.isclose(result["local_linear_itt_y"], 0.24)
    assert np.isclose(result["local_linear_first_stage"], 0.6)
    assert np.isclose(result["local_linear_late"], 0.4)
    assert np.isclose(result["true_late"], 0.4)
