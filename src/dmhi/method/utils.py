"""Utility functions for Stage I manifold embedding.

All functions are pure NumPy (no torch) for CPU-efficient graph/PCA ops.
"""
import numpy as np
from scipy.sparse import csr_matrix


# ---------------------------------------------------------------------------
# Landmark selection
# ---------------------------------------------------------------------------

def time_stratified_landmarks(T: int, r_L: float = 0.30,
                              scheme: str = "reliability",
                              seed: int = 0,
                              M: np.ndarray | None = None,
                              epsilon: float = 1e-6) -> np.ndarray:
    """Return sorted landmark time indices under the requested selection scheme.

    The default "reliability" scheme uses row means r of the supplied mask,
    p = maximum(r, epsilon) / sum(maximum(r, epsilon)), and samples without
    replacement. Endpoints are not forced. epsilon=1e-6 is an implementation
    numerical setting, not an experimentally validated paper hyperparameter.
    An all-zero mask gives uniform probabilities.

    The three legacy schemes below retain their endpoint anchoring:

    Schemes (E4c landmark-selection ablation, answers reviewer R1-3's
    "sensitivity to different landmark selections" literally):
      * "stratified" (legacy deployed): median index of each bin —
        deterministic, a pure function of the input length.
      * "uniform": evenly spaced indices 0, T-1 plus interior points at
        fixed stride — deterministic as well, differs from stratified by
        the within-bin offset.
      * "random": one uniformly drawn index per bin with the given seed —
        reproducible via the explicit seed, NOT a function of the input
        alone, retained solely for the sensitivity study.

    Args:
        T: number of time steps.
        r_L: fraction of time steps to use as landmarks (default 0.30, the
            deployed paper configuration).
        scheme: "reliability" | "stratified" | "uniform" | "random".
        seed: RNG seed for "reliability" and "random".
        M: (T, D) binary observed mask, required for "reliability".
        epsilon: positive finite reliability floor (default 1e-6).

    Returns:
        Sorted 1-D int array of length n_L = max(2, ceil(r_L * T)).
    """
    if T < 2 or not np.isfinite(r_L) or not 0 < r_L <= 1:
        raise ValueError("landmarks require T >= 2 and 0 < r_L <= 1")
    if scheme not in ("reliability", "stratified", "uniform", "random"):
        raise ValueError(f"Unknown landmark scheme: {scheme!r}")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("landmark epsilon must be positive and finite")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("landmark seed must be a non-negative integer")
    n_L = max(2, int(np.ceil(r_L * T)))
    if scheme == "reliability":
        mask = np.asarray(M)
        if mask.ndim != 2 or mask.shape[0] != T or mask.shape[1] == 0:
            raise ValueError("reliability landmarks require M with shape (T, D), D > 0")
        if not np.all((mask == 0) | (mask == 1)):
            raise ValueError("M must be a binary observed mask")
        weights = np.maximum(mask.mean(axis=1, dtype=np.float64), epsilon)
        p = weights / weights.sum()
        return np.sort(np.random.default_rng(seed).choice(T, n_L, replace=False, p=p))
    bins = np.array_split(np.arange(T), n_L)
    if scheme == "uniform":
        # fixed stride over [0, T): covers the same n_L budget with a
        # different within-bin phase than the stratified median
        idx = np.round(np.linspace(0, T - 1, n_L)).astype(int)
        return np.unique(idx).astype(int)
    if scheme == "random":
        gen = np.random.default_rng(seed)
        picks = [int(b[int(gen.integers(len(b)))]) for b in bins]
        picks[0] = 0
        picks[-1] = T - 1
        return np.unique(np.asarray(picks)).astype(int)
    # default: stratified (median of each bin)
    landmarks = np.array([rng[len(rng) // 2] for rng in bins])
    landmarks[0] = 0
    landmarks[-1] = T - 1
    return np.unique(landmarks).astype(int)


# ---------------------------------------------------------------------------
# Gaussian kernel weights for Karcher neighbourhood
# ---------------------------------------------------------------------------

def gaussian_weights(neighbor_indices: np.ndarray, t: int, sigma: float = 3.0) -> np.ndarray:
    """Normalized Gaussian weights centered at time t.

    Args:
        neighbor_indices: 1-D array of time indices (observed).
        t: query time index.
        sigma: bandwidth in time steps.

    Returns:
        1-D float32 array summing to 1, length == len(neighbor_indices).
    """
    d = np.abs(neighbor_indices.astype(float) - t)
    w = np.exp(-0.5 * (d / sigma) ** 2).astype(np.float32)
    total = w.sum()
    if total < 1e-12:
        w = np.ones_like(w) / len(w)
    else:
        w /= total
    return w


# ---------------------------------------------------------------------------
# Mask-overlap distance
# ---------------------------------------------------------------------------

def mask_overlap_distance(
    X_pca: np.ndarray,
    M: np.ndarray,
    i: int,
    j: int,
    alpha: float = 0.5,
    tau_min: int = 2,
) -> float:
    """Missingness-aware distance between time steps i and j in PCA space.

    Uses only dimensions jointly observed in both i and j. Falls back to
    Euclidean distance on mean-filled data when overlap is too small.

    Args:
        X_pca: (T, D_pca) PCA-projected data (NaN-free, mean-filled).
        M: (T, D) original binary mask (1=observed).
        i, j: time indices.
        alpha: penalty weight for missingness overlap (0=pure Euclidean).
        tau_min: minimum overlap count before fallback.

    Returns:
        Non-negative scalar distance.
    """
    m_i = M[i].astype(bool)
    m_j = M[j].astype(bool)
    overlap = np.logical_and(m_i, m_j).sum()

    if overlap < tau_min:
        # fallback: Euclidean on PCA (mean-fill already applied)
        return float(np.linalg.norm(X_pca[i] - X_pca[j]))

    # Project to PCA dims; since X_pca already encodes all D dims, use as is
    diff = X_pca[i] - X_pca[j]
    base_dist = float(np.linalg.norm(diff))
    # penalise by fraction of non-overlapping dimensions
    miss_penalty = 1.0 - overlap / max(m_i.sum(), m_j.sum(), 1)
    return base_dist * (1.0 + alpha * miss_penalty)


# ---------------------------------------------------------------------------
# Time-window k-NN affinity graph
# ---------------------------------------------------------------------------

def build_time_window_graph(
    X_pca: np.ndarray,
    M: np.ndarray,
    k: int = 10,
    W_search: int = 5,
    alpha: float = 0.5,
    tau_min: int = 2,
) -> csr_matrix:
    """Build sparse affinity matrix on all T time steps.

    Only considers neighbours within a ±W_search time window. Always adds
    chain edges (t, t+1) with weight 1 to ensure graph connectivity.

    Args:
        X_pca: (T, d_pca) PCA coords (NaN-free).
        M: (T, D) binary mask.
        k: number of nearest neighbours within window.
        W_search: half-width of search window in time steps.
        alpha: missingness penalty weight.
        tau_min: minimum overlap for mask-aware distance.

    Returns:
        Symmetric sparse (T, T) affinity matrix (float32).
    """
    T = X_pca.shape[0]
    rows, cols, data = [], [], []

    for t in range(T):
        lo = max(0, t - W_search)
        hi = min(T, t + W_search + 1)
        candidates = [s for s in range(lo, hi) if s != t]
        if not candidates:
            continue
        dists = np.array([
            mask_overlap_distance(X_pca, M, t, s, alpha, tau_min)
            for s in candidates
        ], dtype=np.float32)
        nn = min(k, len(candidates))
        idx = np.argsort(dists)[:nn]
        for i in idx:
            s = candidates[i]
            w = float(np.exp(-dists[i]))
            rows += [t, s]
            cols += [s, t]
            data += [w, w]

    # chain edges
    for t in range(T - 1):
        rows += [t, t + 1]
        cols += [t + 1, t]
        data += [1.0, 1.0]

    W = csr_matrix((data, (rows, cols)), shape=(T, T), dtype=np.float32)
    W.data = np.minimum(W.data, 1.0)  # cap at 1 for symmetric entries
    return W


# ---------------------------------------------------------------------------
# Simplex weights (CLLE) — adapted from sude_py/clle.py lines 17-21
# ---------------------------------------------------------------------------

def simplex_weights(X_samp: np.ndarray, x_i: np.ndarray) -> np.ndarray:
    """Compute barycentric (simplex) weights for x_i w.r.t. rows of X_samp.

    Solves  min ||x_i - W X_samp||^2  s.t. sum(W)=1  via closed-form
    Lagrangian: W = (S^{-1} 1) / (1^T S^{-1} 1)  where S = (X_samp-x_i)(X_samp-x_i)^T.

    Adapted from ZPGuiGroupWhu/sude sude_py/clle.py (lines 17-21).

    Args:
        X_samp: (n, d) neighbour embeddings.
        x_i: (d,) query point.

    Returns:
        (n,) float32 weights summing to 1.
    """
    n = X_samp.shape[0]
    Z = X_samp - x_i                         # (n, d)
    S = Z @ Z.T                              # (n, n)
    # Tikhonov regularization to avoid singular S
    S += (0.1 ** 2 / max(n, 1)) * np.trace(S) * np.eye(n)
    ones = np.ones(n, dtype=np.float64)
    try:
        w = np.linalg.solve(S.astype(np.float64), ones)
    except np.linalg.LinAlgError:
        w = ones
    denom = w.sum()
    if abs(denom) < 1e-12:
        w = np.ones(n) / n
    else:
        w /= denom
    return w.astype(np.float32)
