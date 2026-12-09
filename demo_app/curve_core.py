"""NumPy-only curve primitives used by the benchmark and portable demo."""
import itertools
from functools import lru_cache

import numpy as np


@lru_cache
def design_matrix(observed, grid):
    centers = np.linspace(grid[0], grid[-1], 17)
    slope, midpoint = np.array(list(itertools.product((.5, 1., 2., 4.), centers))).T
    design = 1 / (1 + 10 ** (slope[:, None] * (midpoint[:, None] - np.asarray(grid)[list(observed)])))
    design = design.astype(np.float32)
    return design, np.square(design).sum(axis=1)[:, None], midpoint, slope


def fitted_curve(curves, observed, grid, constant=False):
    if constant and len(observed) <= 4:
        raise ValueError("The free-offset mean fit requires more than four concentrations")
    model, _, midpoint, slope = design_matrix(tuple(observed), tuple(grid))
    data = curves[:, observed, :].transpose(1, 0, 2).reshape(len(observed), -1)
    cap = 1.2 * (np.ptp(data, axis=0) if constant else np.abs(data).max(axis=0))
    if constant:
        data = data - data.mean(axis=0)
        model = model - model.mean(axis=1, keepdims=True)
    yy = np.square(data).sum(axis=0)
    xx = np.maximum(np.square(model).sum(axis=1)[:, None], 1e-12)
    xy = model @ data
    amplitudes = np.clip(xy / xx, -cap, cap)
    sse = yy - (2 * xy - amplitudes * xx) * amplitudes
    idx = np.argmin(sse, axis=0)
    j = np.arange(len(idx))
    n = len(observed)
    hit = n * np.log(np.maximum(sse[idx, j], 1e-12) / np.maximum(yy, 1e-12)) + 3*np.log(n) < 0
    return np.abs(amplitudes[idx, j]), midpoint[idx], slope[idx], hit


def crossings(fit, bmr, grid, shape, in_range=False):
    amplitude, midpoint, slope, hit = fit
    baseline = grid[0] if in_range else grid[0] - .5
    ceiling = grid[-1] if in_range else grid[-1] + .5
    benchmark = np.tile(bmr, shape[0])
    with np.errstate(invalid="ignore", divide="ignore"):
        crossing = midpoint - np.log10(amplitude/benchmark - 1)/slope
    eligible = hit & (amplitude > 1.001*benchmark) & (crossing >= baseline) & (crossing <= ceiling)
    return np.where(eligible, crossing, np.nan).reshape(shape)


def summarize(values, rank=None):
    out = np.full(len(values), np.nan)
    sizes = np.isfinite(values).sum(axis=1)
    for i in np.flatnonzero(sizes >= (rank or 5)):
        valid = values[i, np.isfinite(values[i])]
        out[i] = np.partition(valid, rank-1)[rank-1] if rank else np.percentile(valid, 5)
    return out
