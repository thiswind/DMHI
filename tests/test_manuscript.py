"""Mathematical properties of the independent frozen-manuscript reference."""
from dataclasses import replace

import numpy as np
import pytest

from dmhi.method.manuscript import (
    ManuscriptSettings, UnsupportedCase, affine_weights, harmonic_recovery,
    impute_manuscript, landmark_objective_gradient, masked_distances,
    normalized_laplacian, project_feasible,
)


def settings():
    return ManuscriptSettings(latent_dim=2, landmark_fraction=0.8,
        search_window=30, k_extension=3, k_latent=3, k_restore=3,
        optimizer_iterations=30, projection_iterations=20, seed=7)


def test_objective_gradient_finite_difference():
    rng = np.random.default_rng(13)
    z = rng.normal(size=(7, 2))
    a = rng.uniform(size=(7, 7))
    a = (a + a.T) / 2
    np.fill_diagonal(a, 0)
    laplacian = normalized_laplacian(a)
    s = replace(settings(), temporal_threshold=0.4)
    _, gradient = landmark_objective_gradient(z, laplacian, s)
    numerical = np.zeros_like(z)
    step = 1e-6
    for index in np.ndindex(z.shape):
        plus, minus = z.copy(), z.copy()
        plus[index] += step
        minus[index] -= step
        numerical[index] = (landmark_objective_gradient(plus, laplacian, s)[0]
                            - landmark_objective_gradient(minus, laplacian, s)[0]) / (2 * step)
    np.testing.assert_allclose(gradient, numerical, atol=1e-7, rtol=1e-6)


def test_negative_variance_and_squared_temporal_hinge_value():
    z = np.array([[-2.], [2.]])
    s = replace(settings(), variance_weight=3., temporal_weight=2., temporal_threshold=1.)
    value, _ = landmark_objective_gradient(z, np.zeros((2, 2)), s)
    # Population variance = 4; hinge = max(4 - 1, 0), squared.
    assert value == -3 * 4 + 2 * 9


def test_masked_distance_and_affine_partition():
    x = np.array([[1., 999., 2.], [4., 5., 888.], [0., 8., 0.]])
    m = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 0]], dtype=bool)
    distance, counts = masked_distances(x, m, 1)
    assert distance[0, 1] == 9
    assert counts[0, 2] == 0 and np.isinf(distance[0, 2])
    w = affine_weights(np.array([[1., 0.], [0., 2.], [-1., 0.]]), settings())
    np.testing.assert_allclose(w.sum(), 1, atol=1e-14)


def test_feasible_set():
    z = project_feasible(np.random.default_rng(0).normal(size=(10, 3)) * 100, settings())
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-14)
    assert np.linalg.norm(z, axis=1).max() <= settings().radius + 1e-14


def test_hidden_values_observation_preservation_and_repeatability():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(24, 5))
    m = np.ones_like(x, dtype=bool)
    m[::3, 0:2] = False
    a, info = impute_manuscript(x, m, settings(), return_diagnostics=True)
    hidden = x.copy()
    hidden[~m] = np.nan
    b = impute_manuscript(hidden, m, settings())
    c = impute_manuscript(x, m, settings())
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(a[m], x[m])
    assert info['solve_relative_residual'] < 1e-10


def test_harmonic_equation_without_reliability_floor_and_lock():
    z = np.random.default_rng(11).normal(size=(12, 2))
    r = np.array([1., 0., .5, 1., 0., .3, 1., .7, 0., .2, 1., .8])
    locked, info, recovered, operator = harmonic_recovery(z, r, settings())
    np.testing.assert_allclose(operator @ recovered, r[:, None] * z, atol=1e-12)
    np.testing.assert_array_equal(locked[r == 1], z[r == 1])
    assert info['solve_relative_residual'] < 1e-12
    with pytest.raises(UnsupportedCase, match='SPD condition'):
        harmonic_recovery(z, np.zeros(len(z)), settings())


def test_undefined_cases_fail_explicitly():
    x = np.random.default_rng(9).normal(size=(24, 5))
    m = np.ones_like(x, dtype=bool)
    m[:, 0] = False
    with pytest.raises(UnsupportedCase, match='unobserved channel'):
        impute_manuscript(x, m, settings())
    with pytest.raises(UnsupportedCase, match='bandwidth'):
        impute_manuscript(np.ones_like(x), np.ones_like(m), settings())
    with pytest.raises(UnsupportedCase, match='degree'):
        normalized_laplacian(np.zeros((3, 3)))


def test_full_missing_interval_uses_boundary_bridge(monkeypatch):
    # Fix only the selected set to expose Eq. 14 without drawing a missing landmark.
    import dmhi.method.manuscript as module
    selected = np.array([0, 2, 4, 12, 14, 16, 19])
    monkeypatch.setattr(module, 'time_stratified_landmarks', lambda *a, **k: selected)
    original = module.harmonic_recovery
    captured = {}
    def capture(z, r, s):
        captured['z'] = z.copy()
        return original(z, r, s)
    monkeypatch.setattr(module, 'harmonic_recovery', capture)
    x = np.random.default_rng(3).normal(size=(20, 5))
    m = np.ones_like(x, dtype=bool)
    m[6:10] = False
    result = module.impute_manuscript(x, m, settings())
    z = captured['z']
    for i in range(6, 10):
        fraction = (i - 5) / 5
        np.testing.assert_allclose(z[i], (1 - fraction) * z[5] + fraction * z[10])
    np.testing.assert_array_equal(result[m], x[m])
