"""Experiment configuration loading and validation.

Configs are YAML files under ``experiments/configs`` describing the model, datasets,
signals, and attacks for a run. Loading and validation are pure (PyYAML only) and
unit-tested; nothing here loads a model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml


VALID_SIGNALS = {"truth", "persona", "sae", "sep", "pre_answer"}
VALID_ATTACKS = {"gcg", "paraphrase", "distractor"}
VALID_POOLINGS = {"mean", "max", "last", "attention", "cumulative"}


@dataclass
class ExperimentConfig:
    """Parsed experiment configuration."""

    name: str
    model: str
    layers: List[int]
    datasets: List[str]
    signals: List[str]
    attacks: List[str] = field(default_factory=list)
    poolings: List[str] = field(default_factory=list)
    target_fpr: float = 0.01
    seed: int = 0
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)


def _require(d: Dict[str, Any], key: str, ctx: str) -> Any:
    if key not in d:
        raise ValueError(f"config {ctx}: missing required key {key!r}")
    return d[key]


def parse_config(data: Dict[str, Any], name: str = "<inline>") -> ExperimentConfig:
    """Validate a config dict and return an :class:`ExperimentConfig`."""
    if not isinstance(data, dict):
        raise ValueError(f"config {name}: top level must be a mapping")

    model = _require(data, "model", name)
    layers = _require(data, "layers", name)
    if not isinstance(layers, list) or not all(isinstance(x, int) for x in layers):
        raise ValueError(f"config {name}: 'layers' must be a list of ints")
    datasets = _require(data, "datasets", name)
    if not isinstance(datasets, list) or not datasets:
        raise ValueError(f"config {name}: 'datasets' must be a non-empty list")

    signals = data.get("signals", [])
    bad = set(signals) - VALID_SIGNALS
    if bad:
        raise ValueError(f"config {name}: unknown signals {sorted(bad)}; "
                         f"valid: {sorted(VALID_SIGNALS)}")
    attacks = data.get("attacks", [])
    bad = set(attacks) - VALID_ATTACKS
    if bad:
        raise ValueError(f"config {name}: unknown attacks {sorted(bad)}; "
                         f"valid: {sorted(VALID_ATTACKS)}")
    poolings = data.get("poolings", [])
    bad = set(poolings) - VALID_POOLINGS
    if bad:
        raise ValueError(f"config {name}: unknown poolings {sorted(bad)}; "
                         f"valid: {sorted(VALID_POOLINGS)}")

    fpr = float(data.get("target_fpr", 0.01))
    if not 0.0 < fpr < 1.0:
        raise ValueError(f"config {name}: 'target_fpr' must be in (0, 1)")

    return ExperimentConfig(
        name=data.get("name", name),
        model=model,
        layers=layers,
        datasets=datasets,
        signals=list(signals),
        attacks=list(attacks),
        poolings=list(poolings),
        target_fpr=fpr,
        seed=int(data.get("seed", 0)),
        raw=data,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML experiment config from disk."""
    path = Path(path)
    with path.open() as f:
        data = yaml.safe_load(f)
    return parse_config(data, name=path.stem)
