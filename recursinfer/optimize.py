"""Gaussian-process posterior over measured action outcomes."""

import numpy as np


def kernel(x, y):
    return np.exp(-0.5 * ((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=-1))


def posterior(x, y, query, prior=None):
    """Gaussian process with shared covariance for one or more measured outcomes."""
    cov = kernel(x, x) + 0.02 * np.eye(len(x))
    cross = kernel(query, x)
    center = y.mean(axis=0) if prior is None else prior
    mean = center + cross @ np.linalg.solve(cov, y - center)
    variance = 1.0 - (cross * np.linalg.solve(cov, cross.T).T).sum(axis=1)
    return mean, np.sqrt(np.maximum(0.0, variance))
