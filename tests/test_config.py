"""Unit tests for experiment-config parsing and validation."""

from pathlib import Path

import pytest

from src.config import ExperimentConfig, load_config, parse_config


def _valid():
    return {
        "name": "g1_transfer",
        "model": "google/gemma-2-2b-it",
        "layers": [10, 12, 14],
        "datasets": ["truthfulqa", "fever"],
        "signals": ["truth", "persona", "sae", "sep"],
        "attacks": ["gcg", "paraphrase", "distractor"],
        "poolings": ["mean", "max", "last", "attention", "cumulative"],
        "target_fpr": 0.01,
        "seed": 7,
    }


def test_parse_valid_config():
    cfg = parse_config(_valid())
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.model == "google/gemma-2-2b-it"
    assert cfg.layers == [10, 12, 14]
    assert cfg.seed == 7


def test_missing_required_key():
    d = _valid()
    del d["model"]
    with pytest.raises(ValueError, match="model"):
        parse_config(d)


def test_bad_layers_type():
    d = _valid()
    d["layers"] = "12"
    with pytest.raises(ValueError, match="layers"):
        parse_config(d)


def test_unknown_signal_rejected():
    d = _valid()
    d["signals"] = ["truth", "telepathy"]
    with pytest.raises(ValueError, match="signals"):
        parse_config(d)


def test_unknown_attack_rejected():
    d = _valid()
    d["attacks"] = ["mind_control"]
    with pytest.raises(ValueError, match="attacks"):
        parse_config(d)


def test_target_fpr_range():
    d = _valid()
    d["target_fpr"] = 1.5
    with pytest.raises(ValueError, match="target_fpr"):
        parse_config(d)


def test_load_shipped_configs_parse():
    cfg_dir = Path(__file__).resolve().parents[1] / "experiments" / "configs"
    yamls = sorted(cfg_dir.glob("*.yaml"))
    assert yamls, "no shipped experiment configs found"
    for path in yamls:
        cfg = load_config(path)
        assert cfg.model
        assert cfg.datasets
