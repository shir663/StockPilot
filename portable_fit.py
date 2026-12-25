"""Portable additive Prophet fit using SciPy when a local Stan runtime is unavailable."""

import numpy as np
from scipy.optimize import minimize


def fit_additive(model, history):
    """Use Prophet's preprocessing and prediction and fit the linear model in process.

    This variant supports additive regressors, linear growth and point forecasts only.
    It uses a smooth approximation to the Laplace penalty on slope changes.
    """
    inputs = model.preprocess(history)
    if model.growth != "linear" or np.any(inputs.s_m) or model.uncertainty_samples:
        raise ValueError("Only additive linear point forecasts are supported")
    t = np.asarray(inputs.t)
    y = np.asarray(inputs.y)
    hinges = np.maximum(t[:, None] - np.asarray(inputs.t_change)[None, :], 0)
    design = np.column_stack([t, np.ones(len(t)), hinges, inputs.X])
    end = 2 + hinges.shape[1]
    scales = np.asarray(inputs.sigmas)

    def loss(theta):
        w = theta[:-1]
        error = design @ w - y
        invvar = np.exp(-2 * theta[-1])
        delta = w[2:end]
        beta = w[end:]
        smooth = np.hypot(delta, 1e-5)
        value = (
            len(y) * theta[-1]
            + 0.5 * invvar * (error @ error)
            + 2 / invvar
            + 0.5 * (w[:2] @ w[:2]) / 25
            + smooth.sum() / inputs.tau
            + 0.5 * np.sum((beta / scales) ** 2)
        )
        grad = design.T @ error * invvar
        grad[:2] += w[:2] / 25
        grad[2:end] += delta / (inputs.tau * smooth)
        grad[end:] += beta / scales**2
        return value, np.r_[grad, len(y) - invvar * (error @ error) + 4 / invvar]

    initial = np.r_[np.linalg.lstsq(design, y, rcond=None)[0], np.log(0.1)]
    solution = minimize(
        loss,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * design.shape[1] + [(-12, 3)],
        options={"maxiter": 4000, "ftol": 1e-9},
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    w = solution.x
    model.params = {
        "k": w[0:1],
        "m": w[1:2],
        "delta": w[None, 2:end],
        "beta": w[None, end:-1],
        "sigma_obs": np.exp(w[-1:]),
    }
    return model
