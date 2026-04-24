from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd


def lee_mu_sharp(s: np.ndarray) -> np.ndarray:
    s_arr = np.asarray(s, dtype=float)
    left = 0.48 + 1.27 * s_arr + 7.18 * s_arr**2 + 20.21 * s_arr**3 + 21.54 * s_arr**4 + 7.33 * s_arr**5
    right = 0.52 + 0.84 * s_arr - 3.00 * s_arr**2 + 7.99 * s_arr**3 - 9.01 * s_arr**4 + 3.56 * s_arr**5
    return np.where(s_arr < 0.0, left, right)


def lee_mu_fuzzy(s: np.ndarray, d: np.ndarray) -> np.ndarray:
    s_arr = np.asarray(s, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    control = 0.48 + 1.27 * s_arr + 7.18 * s_arr**2 + 20.21 * s_arr**3 + 21.54 * s_arr**4 + 7.33 * s_arr**5
    treated = 0.72 + 0.84 * s_arr - 3.00 * s_arr**2 + 7.99 * s_arr**3 - 9.01 * s_arr**4 + 3.56 * s_arr**5
    return np.where(d_arr == 0.0, control, treated)


def generate_sharp_rd_data(config: dict) -> pd.DataFrame:
    """Return columns: unit_id, s, z, y."""
    rng = np.random.default_rng(int(config["seed_sharp"]))
    n_total = int(config["sharp"]["n_total"])
    s = 2.0 * rng.beta(float(config["score_beta_shape1"]), float(config["score_beta_shape2"]), size=n_total) - 1.0
    z = (s >= float(config["cutoff"])).astype(int)
    y = lee_mu_sharp(s) + rng.normal(loc=0.0, scale=float(config["outcome_noise_sd"]), size=n_total)
    return pd.DataFrame(
        {
            "unit_id": np.arange(1, n_total + 1, dtype=int),
            "s": s,
            "z": z,
            "y": y,
        }
    )


def _treatment_probability_fuzzy(s: np.ndarray, z: np.ndarray, base_probability_scale: float, jump_probability: float) -> np.ndarray:
    s_arr = np.asarray(s, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    return base_probability_scale * (0.5 + 0.5 * s_arr) + jump_probability * z_arr


def generate_fuzzy_rd_data(config: dict) -> pd.DataFrame:
    """Return columns: unit_id, s, z, d, y."""
    rng = np.random.default_rng(int(config["seed_fuzzy"]))
    n_total = int(config["fuzzy"]["n_total"])
    s = 2.0 * rng.beta(float(config["score_beta_shape1"]), float(config["score_beta_shape2"]), size=n_total) - 1.0
    z = (s >= float(config["cutoff"])).astype(int)
    probability = _treatment_probability_fuzzy(
        s=s,
        z=z,
        base_probability_scale=float(config["fuzzy"]["base_probability_scale"]),
        jump_probability=float(config["fuzzy"]["jump_probability"]),
    )
    latent_threshold = np.array([NormalDist().inv_cdf(float(p)) for p in probability], dtype=float)
    epsilon = rng.normal(loc=0.0, scale=1.0, size=n_total)
    d = (latent_threshold >= epsilon).astype(int)
    y = lee_mu_fuzzy(s, d) + rng.normal(loc=0.0, scale=float(config["outcome_noise_sd"]), size=n_total)
    return pd.DataFrame(
        {
            "unit_id": np.arange(1, n_total + 1, dtype=int),
            "s": s,
            "z": z,
            "d": d,
            "y": y,
        }
    )


def triangular_kernel(u: np.ndarray) -> np.ndarray:
    raise NotImplementedError("Implement triangular_kernel().")


def local_linear_rdd(y: pd.Series | np.ndarray, s: pd.Series | np.ndarray, cutoff: float, bandwidth: float) -> float:
    raise NotImplementedError("Implement local_linear_rdd().")


def estimate_sharp_rd(data: pd.DataFrame, cutoff: float, bandwidth: float, epsilon: float) -> dict[str, float]:
    raise NotImplementedError("Implement estimate_sharp_rd().")


def estimate_fuzzy_rd(
    data: pd.DataFrame,
    cutoff: float,
    bandwidth: float,
    base_probability_scale: float,
    jump_probability: float,
    epsilon: float,
) -> dict[str, float]:
    raise NotImplementedError("Implement estimate_fuzzy_rd().")
