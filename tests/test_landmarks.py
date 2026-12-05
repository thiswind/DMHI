"""Reliability sampling and historical checkpoint provenance contracts."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from dmhi.method.embed import MaskedManifoldEmbedder
from dmhi.method.pipeline import RiemannianImputer
from dmhi.method.utils import time_stratified_landmarks


def test_probability_weights_and_sampling_contract(monkeypatch):
    mask = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])

    class RecordingRng:
        def choice(self, population, size, replace, p):
            assert population == 4 and size == 2 and replace is False
            np.testing.assert_allclose(p, np.array([0.1, 0.5, 1, 0.5]) / 2.1)
            return np.array([2, 1])

    def rng(seed):
        assert seed == 17
        return RecordingRng()

    monkeypatch.setattr(np.random, "default_rng", rng)
    np.testing.assert_array_equal(
        time_stratified_landmarks(4, 0.5, M=mask, seed=17, epsilon=0.1), [1, 2])


def test_unique_sorted_reproducible_and_no_forced_endpoints():
    mask = np.ones((100, 3), dtype=np.int8)
    first = time_stratified_landmarks(100, M=mask, seed=0)
    np.testing.assert_array_equal(first, time_stratified_landmarks(100, M=mask, seed=0))
    assert len(first) == 30 and np.all(np.diff(first) > 0)
    assert not np.array_equal(first, time_stratified_landmarks(100, M=mask, seed=1))
    samples = [time_stratified_landmarks(100, M=mask, seed=s) for s in range(20)]
    assert any(0 not in indices and 99 not in indices for indices in samples)


def test_all_zero_mask_is_uniform():
    expected = np.sort(np.random.default_rng(13).choice(20, 6, replace=False, p=np.full(20, 0.05)))
    np.testing.assert_array_equal(
        time_stratified_landmarks(20, M=np.zeros((20, 4)), seed=13), expected)


def test_build_uses_supplied_mask():
    X = np.random.default_rng(5).normal(size=(20, 3)).astype(np.float32)
    mask = np.ones_like(X, dtype=np.int8)
    mask[:10] = 0
    emb = MaskedManifoldEmbedder(d=2, max_epochs=0, landmark_seed=4).build(X, mask)
    expected = time_stratified_landmarks(20, M=mask, seed=4)
    np.testing.assert_array_equal(emb.id_L, expected)
    assert np.all(emb.id_L >= 10)


@pytest.mark.parametrize("scheme", ["stratified", "uniform", "random"])
def test_legacy_schemes_keep_endpoints(scheme):
    indices = time_stratified_landmarks(20, scheme=scheme, seed=0)
    assert indices[0] == 0 and indices[-1] == 19 and len(indices) == 6
    if scheme == "stratified":
        np.testing.assert_array_equal(indices, [0, 6, 9, 12, 15, 19])


@pytest.mark.parametrize("kwargs", [
    {"landmark_epsilon": 0}, {"landmark_epsilon": float("nan")},
    {"landmark_epsilon": float("inf")}, {"landmark_seed": -1},
    {"landmark_seed": None}, {"r_L": 1.1},
])
def test_pipeline_rejects_invalid_sampling_settings(kwargs):
    with pytest.raises(ValueError):
        RiemannianImputer(**kwargs)


def test_reliability_requires_binary_mask():
    for mask in (None, np.ones((4, 0)), np.ones((3, 2)), np.full((4, 2), 0.5)):
        with pytest.raises(ValueError):
            time_stratified_landmarks(4, M=mask)


def test_checkpoint_metadata_roundtrip_and_legacy(tmp_path):
    imp = RiemannianImputer(landmark_seed=19, landmark_epsilon=2e-6)
    path = tmp_path / "checkpoint.pkl"
    imp.save(str(path))
    loaded = RiemannianImputer.load(str(path))
    assert (loaded.landmark_scheme, loaded.landmark_seed, loaded.landmark_epsilon) == (
        "reliability", 19, 2e-6)
    assert loaded.landmark_metadata_complete
    for field in ("landmark_scheme", "landmark_seed", "landmark_epsilon", "landmark_metadata_complete"):
        delattr(imp, field)
    imp.save(str(path))
    loaded = RiemannianImputer.load(str(path))
    assert loaded.landmark_scheme == "stratified"
    assert not loaded.landmark_metadata_complete
    loaded.save(str(path))
    assert not RiemannianImputer.load(str(path)).landmark_metadata_complete


def test_incomplete_reliability_checkpoint_rejected(tmp_path):
    imp = RiemannianImputer()
    del imp.landmark_epsilon
    path = tmp_path / "checkpoint.pkl"
    imp.save(str(path))
    with pytest.raises(ValueError, match="lacks recorded"):
        RiemannianImputer.load(str(path))


def test_build_cli_serializes_sampling_settings(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/build_checkpoint.py"
    spec = importlib.util.spec_from_file_location("build_checkpoint", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = tmp_path / "data/processed/tiny"
    data.mkdir(parents=True)
    X = np.random.default_rng(3).normal(size=(2, 20, 3)).astype(np.float32)
    for split in ("train", "val"):
        np.save(data / f"X_{split}.npy", X)
        np.save(data / f"M_{split}.npy", np.ones_like(X, dtype=np.int8))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--dataset", "tiny", "--d", "2",
                                     "--embed_epochs", "0", "--landmark_seed", "11",
                                     "--landmark_epsilon", "0.0002"])
    module.main()
    run = tmp_path / "checkpoints/dmhi/tiny_seed7"
    config = json.loads((run / "config.json").read_text())
    loaded = RiemannianImputer.load(str(run / "checkpoint.pkl"))
    for field in ("landmark_scheme", "landmark_seed", "landmark_epsilon", "landmark_metadata_complete"):
        assert config[field] == getattr(loaded, field)
    assert config["landmark_scheme"] == "reliability"
    assert config["landmark_seed"] == 11 and config["landmark_epsilon"] == 0.0002
