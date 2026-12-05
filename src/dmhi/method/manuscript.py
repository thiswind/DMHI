"""Dense, single-sequence reference for frozen-manuscript Eqs. 4--38.

This is independent of the historical checkpoint pipeline. Defaults below are
explicit numerical choices, NOT recovered paper hyperparameters. Eq. 8 uses a
fixed-budget projected-gradient approximation, not a certified global minimizer.
Population variance (ddof=0), seeded Gaussian initialization, stable index-order
neighbor ties, and Dykstra projection are implementation conventions. Zero-degree
normalized Laplacians and zero kernel bandwidths are unsupported: the manuscript
does not specify their treatment. No seed retry or legacy fallback is performed.

Dense pairwise matrices and dense solves are intentional for small reference
cases. This implementation cannot substantiate the manuscript's complexity or
runtime claims, or reproduce its old experimental tables.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components

from .utils import time_stratified_landmarks


class UnsupportedCase(ValueError):
    """The frozen specification does not define a usable result for this input."""


@dataclass(frozen=True)
class ManuscriptSettings:
    latent_dim: int = 3
    landmark_fraction: float = 0.3
    landmark_epsilon: float = 1e-6
    seed: int = 0
    search_window: int = 10
    alpha: float = 1.0
    beta: float = 1.0
    k_extension: int = 4
    k_latent: int = 5
    k_restore: int = 4
    variance_weight: float = 1.0
    temporal_weight: float = 0.1
    temporal_threshold: float = 1.0
    radius: float = 2.0
    optimizer_iterations: int = 200
    learning_rate: float = 0.02
    initialization_scale: float = 0.1
    projection_iterations: int = 100
    ridge_trace: float = 0.01
    ridge_absolute: float = 1e-6
    smoothing: float = 0.02
    residual_tolerance: float = 1e-8

    def __post_init__(self):
        integer_positive = ('latent_dim', 'search_window', 'k_extension',
                            'k_latent', 'k_restore', 'optimizer_iterations',
                            'projection_iterations')
        for name in integer_positive:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        for name in ('landmark_epsilon', 'radius', 'learning_rate',
                     'initialization_scale', 'ridge_trace', 'ridge_absolute',
                     'smoothing', 'residual_tolerance'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('alpha', 'beta', 'variance_weight', 'temporal_weight',
                     'temporal_threshold'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not np.isfinite(self.landmark_fraction) or not 0 < self.landmark_fraction <= 1:
            raise ValueError('landmark_fraction must be in (0, 1]')


def masked_distances(x, mask, alpha):
    """Eq. 4, squared distances with infinity for zero overlap."""
    n = len(x)
    distances = np.full((n, n), np.inf)
    counts = np.zeros((n, n), dtype=int)
    for i in range(n):
        joint = mask[i] & mask
        c = joint.sum(axis=1)
        delta = np.where(joint, x[i] - x, 0.0)
        valid = c > 0
        distances[i, valid] = (delta[valid] ** 2).sum(axis=1) / c[valid] ** alpha
        counts[i] = c
    return distances, counts


def normalized_laplacian(adjacency):
    degree = adjacency.sum(axis=1)
    if np.any(degree <= 0) or not np.isfinite(degree).all():
        raise UnsupportedCase('zero/nonfinite degree: normalized Laplacian undefined by manuscript')
    return np.eye(len(degree)) - adjacency / np.sqrt(degree[:, None] * degree[None, :])


def landmark_objective_gradient(z, laplacian, settings):
    """Eqs. 8--9 with population variance and squared norm hinge."""
    centered = z - z.mean(axis=0)
    objective = np.sum(z * (laplacian @ z))
    objective -= settings.variance_weight * np.sum(centered ** 2) / len(z)
    gradient = 2 * laplacian @ z - 2 * settings.variance_weight * centered / len(z)
    delta = np.diff(z, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    hinge = np.maximum(lengths - settings.temporal_threshold, 0.0)
    objective += settings.temporal_weight * np.sum(hinge ** 2)
    factors = np.divide(2 * settings.temporal_weight * hinge, lengths,
                        out=np.zeros_like(lengths), where=lengths > 0)
    g = factors[:, None] * delta
    gradient[:-1] -= g
    gradient[1:] += g
    return float(objective), gradient


def project_feasible(z, settings):
    """Fixed Dykstra budget; final centering/global scaling ensures feasibility."""
    z = z.copy()
    p = np.zeros_like(z)
    q = np.zeros_like(z)
    for _ in range(settings.projection_iterations):
        y = z + p
        centered = y - y.mean(axis=0)
        p = y - centered
        y = centered + q
        scale = np.maximum(1.0, np.linalg.norm(y, axis=1) / settings.radius)
        z = y / scale[:, None]
        q = y - z
    z -= z.mean(axis=0)
    z /= max(1.0, np.linalg.norm(z, axis=1).max() / settings.radius)
    return z


def affine_weights(residuals, settings):
    gram = residuals @ residuals.T
    n = len(gram)
    gram += (settings.ridge_trace * np.trace(gram) / n + settings.ridge_absolute) * np.eye(n)
    try:
        w = cho_solve(cho_factor(gram), np.ones(n))
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise UnsupportedCase('affine Gram solve failed') from exc
    denominator = w.sum()
    if not np.isfinite(w).all() or denominator <= 0:
        raise UnsupportedCase('invalid affine normalization')
    return w / denominator


def finite_neighbors(distances, count):
    indices = np.flatnonzero(np.isfinite(distances))
    if len(indices) < count:
        raise UnsupportedCase(f'only {len(indices)} finite neighbors; requested {count}')
    return indices[np.argsort(distances[indices], kind='stable')[:count]]


def harmonic_recovery(z, reliability, settings):
    """Eqs. 15--18 and 23; return unlocked and locked solutions separately."""
    n = len(z)
    if settings.k_latent >= n:
        raise UnsupportedCase('k_latent must be less than sequence length')
    distances = ((z[:, None] - z[None, :]) ** 2).sum(axis=2)
    np.fill_diagonal(distances, np.inf)
    directed = np.zeros((n, n), dtype=bool)
    for i in range(n):
        directed[i, finite_neighbors(distances[i], settings.k_latent)] = True
    bandwidth = float(np.median(distances[directed]))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise UnsupportedCase('latent heat-kernel median bandwidth is zero/nonfinite')
    edges = directed | directed.T
    adjacency = np.zeros((n, n))
    adjacency[edges] = np.exp(-distances[edges] / (2 * bandwidth))
    laplacian = normalized_laplacian(adjacency)
    _, labels = connected_components(adjacency, directed=False)
    for label in np.unique(labels):
        if not np.any(reliability[labels == label] > 0):
            raise UnsupportedCase('SPD condition fails: latent component has no reliable row')
    operator = np.diag(reliability) + settings.smoothing * laplacian
    rhs = reliability[:, None] * z
    try:
        recovered = cho_solve(cho_factor(operator), rhs)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise UnsupportedCase('harmonic operator is not numerically SPD') from exc
    residual = np.linalg.norm(operator @ recovered - rhs) / max(1.0, np.linalg.norm(rhs))
    if not np.isfinite(residual) or residual > settings.residual_tolerance:
        raise UnsupportedCase('harmonic solve residual exceeds tolerance')
    locked = recovered.copy()
    locked[reliability == 1] = z[reliability == 1]
    return locked, {'solve_relative_residual': float(residual),
                    'latent_bandwidth_squared': bandwidth}, recovered, operator


def impute_manuscript(X, M, settings=None, *, return_diagnostics=False):
    """Impute one (T,D) sequence; hidden values never participate in computation."""
    s = ManuscriptSettings() if settings is None else settings
    x = np.asarray(X, dtype=np.float64)
    m = np.asarray(M)
    if x.ndim != 2 or x.shape != m.shape or min(x.shape) < 1 or len(x) < 2:
        raise ValueError('X and M must have matching (T,D) shape, T >= 2, D >= 1')
    if not np.all((m == 0) | (m == 1)):
        raise ValueError('M must be binary')
    m = m.astype(bool)
    if not np.isfinite(x[m]).all():
        raise ValueError('observed values must be finite')
    x = np.where(m, x, 0.0)
    if np.any(m.sum(axis=0) == 0):
        raise UnsupportedCase('entirely unobserved channel: Eq. 25 undefined')
    if s.latent_dim > x.shape[1]:
        raise UnsupportedCase('latent_dim exceeds observation dimension')
    reliability = m.mean(axis=1)
    landmarks = time_stratified_landmarks(len(x), s.landmark_fraction,
        scheme='reliability', seed=s.seed, M=m, epsilon=s.landmark_epsilon)
    valid_anchors = landmarks[reliability[landmarks] > 0]
    if not len(valid_anchors):
        raise UnsupportedCase('no valid observation-space anchor')
    if len(valid_anchors) < s.k_restore:
        raise UnsupportedCase('fewer valid anchors than k_restore')
    distances, counts = masked_distances(x, m, s.alpha)
    time_distance = np.abs(np.arange(len(x))[:, None] - np.arange(len(x))[None, :])
    edges = (time_distance > 0) & (time_distance <= s.search_window) & (counts > 0)
    if not np.any(edges):
        raise UnsupportedCase('no finite observation-graph candidate edges')
    bandwidth = float(np.median(distances[edges]))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise UnsupportedCase('observation heat-kernel median bandwidth is zero/nonfinite')
    adjacency = np.zeros_like(distances)
    adjacency[edges] = (counts[edges] / x.shape[1]) ** s.beta * np.exp(-distances[edges] / (2 * bandwidth))
    adjacency = (adjacency + adjacency.T) / 2
    laplacian = normalized_laplacian(adjacency[np.ix_(landmarks, landmarks)])
    zl = project_feasible(np.random.default_rng(s.seed).normal(
        scale=s.initialization_scale, size=(len(landmarks), s.latent_dim)), s)
    initial_objective = landmark_objective_gradient(zl, laplacian, s)[0]
    for _ in range(s.optimizer_iterations):
        _, gradient = landmark_objective_gradient(zl, laplacian, s)
        zl = project_feasible(zl - s.learning_rate * gradient, s)
    objective, gradient = landmark_objective_gradient(zl, laplacian, s)
    z = np.full((len(x), s.latent_dim), np.nan)
    z[landmarks] = zl
    for i in np.setdiff1d(np.flatnonzero(reliability > 0), landmarks):
        nn = landmarks[finite_neighbors(distances[i, landmarks], s.k_extension)]
        joint = m[i] & m[nn]
        residuals = np.where(joint, x[i] - x[nn], 0.0) / counts[i, nn, None] ** (s.alpha / 2)
        z[i] = affine_weights(residuals, s) @ z[nn]
    available = np.flatnonzero(np.isfinite(z).all(axis=1))
    if not len(available):
        raise UnsupportedCase('no available boundary anchor for latent interpolation')
    missing = np.flatnonzero(~np.isfinite(z).all(axis=1))
    for q in range(s.latent_dim):
        z[missing, q] = np.interp(missing, available, z[available, q])
    refined, harmonic_info, _, _ = harmonic_recovery(z, reliability, s)
    mean = x.sum(axis=0) / m.sum(axis=0)
    anchor_x = np.where(m[valid_anchors], x[valid_anchors], mean)
    centered = anchor_x - mean
    weights = reliability[valid_anchors]
    covariance = centered.T @ (weights[:, None] * centered) / weights.sum()
    _, eigenvectors = np.linalg.eigh(covariance)
    basis = eigenvectors[:, -s.latent_dim:]
    codes = centered @ basis
    restored = np.empty_like(x)
    for i in range(len(x)):
        dists = ((refined[valid_anchors] - refined[i]) ** 2).sum(axis=1)
        nn = finite_neighbors(dists, s.k_restore)
        w = affine_weights(refined[i] - refined[valid_anchors[nn]], s)
        restored[i] = mean + basis @ (w @ codes[nn])
    result = np.where(m, x, restored)
    if not np.isfinite(result).all():
        raise UnsupportedCase('nonfinite reconstructed result')
    diagnostics = {'settings': asdict(s), 'landmarks': landmarks.tolist(),
        'valid_anchors': valid_anchors.tolist(), 'observation_bandwidth_squared': bandwidth,
        'initial_objective': initial_objective, 'final_objective': objective,
        'landmark_mean_abs_max': float(np.abs(zl.mean(axis=0)).max()),
        'landmark_max_radius': float(np.linalg.norm(zl, axis=1).max()),
        'projected_gradient_norm': float(np.linalg.norm(zl - project_feasible(zl - s.learning_rate * gradient, s)) / s.learning_rate),
        'variance_ddof': 0, 'optimizer': 'fixed-budget projected gradient with Dykstra projection',
        'global_optimum_certified': False, **harmonic_info}
    return (result, diagnostics) if return_diagnostics else result
