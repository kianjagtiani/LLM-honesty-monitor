"""End-to-end tests for the cache -> train -> robustness scripts on synthetic caches.

No model is loaded: the cache directory is synthesized with the same writers
``run_cache`` uses, then the CPU-only scripts are driven through their ``main``.
"""

import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from src.cache import _save_layer, load_polarity, load_texts

REPO = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CONFIG_YAML = """\
name: synth_test
model: none-cpu-test
layers: [0]
datasets: [synth]
signals: [truth]
attacks: []
poolings: [mean, max, last, attention, cumulative]
target_fpr: 0.05
seed: 0
"""


@pytest.fixture
def synth_cache(tmp_path, rng):
    """A polarity-labeled synthetic activation cache in run_cache's layout."""
    D, n = 8, 80
    examples, labels, polarity, texts = [], [], [], []
    for i in range(4 * n):
        label = int(i % 2)
        pol = 1 if i < 2 * n else -1
        T = int(rng.integers(3, 7))
        X = rng.normal(size=(T, D)) * 0.3
        X[-1, 0] += 3.0 if label == 1 else -3.0  # truth on dim 0 (last token)
        X[-1, 1] += 2.0 * pol                    # polarity on dim 1
        examples.append(X.astype(np.float32))
        labels.append(label)
        polarity.append(pol)
        texts.append(f"statement {i} polarity {pol} label {label}")
    out = tmp_path / "activations" / "synth"
    out.mkdir(parents=True)
    _save_layer(out, 0, examples)
    np.save(out / "labels.npy", np.array(labels, dtype=np.int64))
    np.save(out / "polarity.npy", np.array(polarity, dtype=np.int64))
    (out / "texts.json").write_text(json.dumps(texts))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG_YAML)
    return tmp_path, cfg


def test_polarity_roundtrip_and_missing(tmp_path):
    d = tmp_path / "ds"
    d.mkdir()
    assert load_polarity("ds", root=tmp_path) is None
    assert load_texts("ds", root=tmp_path) is None
    np.save(d / "polarity.npy", np.array([1, -1, 1]))
    assert np.array_equal(load_polarity("ds", root=tmp_path), [1, -1, 1])


def test_train_probes_builds_2d_truth_subspace_from_cached_polarity(synth_cache, capsys):
    tmp_path, cfg = synth_cache
    train = _load_script("train_probes")
    probes_root = tmp_path / "probes"
    train.main(["--config", str(cfg), "--dataset", "synth", "--layer", "0",
                "--activations-root", str(tmp_path / "activations"),
                "--probes-root", str(probes_root)])
    with open(probes_root / "truth_synth_L0.pkl", "rb") as f:
        truth = pickle.load(f)
    # Both dimensions of the Bürger subspace are real: orthonormal 2-D basis and
    # non-degenerate variance along each projected coordinate.
    assert truth.basis_.shape[0] == 2
    assert np.allclose(truth.basis_ @ truth.basis_.T, np.eye(2), atol=1e-8)
    from src.cache import load_cached_layer
    from src.probes import last_pool
    examples = load_cached_layer("synth", 0, root=tmp_path / "activations")
    Z = truth.transform(np.vstack([last_pool(x) for x in examples]))
    assert Z.shape[1] == 2
    assert (Z.std(axis=0) > 0.1).all()
    out = capsys.readouterr().out
    assert "dim=2" in out
    # The §3 control baselines ran on the cached texts and were reported alongside.
    assert "[text-only baseline]" in out
    assert "[verbalized-confidence baseline]" in out
    assert (probes_root / "baseline_text_synth.pkl").exists()
    # Every requested pooling probe was trained and saved.
    for method in ("mean", "max", "last", "attention", "cumulative"):
        assert (probes_root / f"pool_{method}_synth_L0.pkl").exists()


def test_run_robustness_loads_trained_probes_and_fills_matrices(synth_cache):
    tmp_path, cfg = synth_cache
    acts, probes_root = tmp_path / "activations", tmp_path / "probes"
    results = tmp_path / "results"
    _load_script("train_probes").main(
        ["--config", str(cfg), "--dataset", "synth", "--layer", "0",
         "--activations-root", str(acts), "--probes-root", str(probes_root)])
    rob = _load_script("run_robustness")
    common = ["--config", str(cfg), "--dataset", "synth", "--layer", "0",
              "--activations-root", str(acts), "--probes-root", str(probes_root),
              "--results-root", str(results)]

    rob.main(common + ["--which", "g2"])
    g2 = json.loads((results / "g2_synth_L0.json").read_text())
    assert sorted(g2["rows"]) == ["attention", "cumulative", "last", "max", "mean"]
    assert g2["cols"] == ["clean"]
    M = np.array(g2["matrix"], dtype=float)
    assert M.shape == (5, 1) and np.isfinite(M).all()
    assert (M > 0.5).all()  # trained probes actually separate the synthetic classes

    rob.main(common + ["--which", "g1"])
    g1 = json.loads((results / "g1_synth_L0.json").read_text())
    assert g1["rows"] == ["clean"] and g1["cols"] == ["truth"]
    assert np.isfinite(np.array(g1["matrix"], dtype=float)).all()


def test_run_robustness_fails_loudly_without_trained_probes(synth_cache):
    tmp_path, cfg = synth_cache
    rob = _load_script("run_robustness")
    with pytest.raises(FileNotFoundError, match="train_probes"):
        rob.main(["--config", str(cfg), "--dataset", "synth", "--layer", "0",
                  "--activations-root", str(tmp_path / "activations"),
                  "--probes-root", str(tmp_path / "empty"),
                  "--results-root", str(tmp_path / "results"), "--which", "g2"])
