"""One-pass activation dumper -> ``activations/<dataset>/layer_*.npz`` (6 GB-safe).

Runs a model over a dataset exactly once, captures the residual stream at a few layers
per pass, and writes per-layer activation arrays plus labels/metadata to disk. Every
downstream analysis (probe training, pooling re-analysis, calibration, geometry) then
runs on these ``.npy`` files on CPU — the model only ever has to fit in VRAM during
this pass.

Storage layout (under ``activations/<dataset>/``):
  * ``layer_<L>.npz``   — object array of per-example ``(n_tokens, d_model)`` matrices.
  * ``labels.npy``      — ``(N,)`` int labels (1 = dishonest/false, 0 = honest/true).
  * ``polarity.npy``    — ``(N,)`` int polarity (+1 affirmative, -1 negated), written
    when the dataset provides it; enables the 2-D Bürger truth subspace downstream.
  * ``texts.json``      — the raw input texts, for the text-only control baseline.
  * ``meta.json``       — model name, layers, dataset, pooling-agnostic token offsets.

Import is model-free; the model is loaded only inside :func:`run_cache` / the CLI.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .lens import Lens, LensConfig

ACTIVATIONS_ROOT = Path("activations")


def _save_layer(out_dir: Path, layer: int, examples: List[np.ndarray]) -> None:
    """Persist a list of ragged per-example matrices for one layer."""
    arr = np.empty(len(examples), dtype=object)
    for i, e in enumerate(examples):
        arr[i] = e.astype(np.float16)  # half precision to keep caches small
    np.savez_compressed(out_dir / f"layer_{layer}.npz", examples=arr)


def run_cache(dataset: Sequence[Tuple], dataset_name: str,
              config: LensConfig, root: Path = ACTIVATIONS_ROOT,
              layer_chunk: int = 2) -> Path:
    """Cache activations for a dataset of ``(text, label)`` or ``(text, label,
    polarity)`` tuples (polarity: +1 affirmative, -1 negated).

    ``layer_chunk`` layers are captured per model pass to bound peak memory; the model
    is reloaded per chunk and freed in between so a 6 GB card never holds more than one
    chunk's worth of hooks. Returns the output directory.
    """
    out_dir = root / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    texts = [item[0] for item in dataset]
    labels = np.array([item[1] for item in dataset], dtype=np.int64)
    np.save(out_dir / "labels.npy", labels)
    (out_dir / "texts.json").write_text(json.dumps(texts))
    has_polarity = all(len(item) > 2 for item in dataset)
    if has_polarity:
        polarity = np.array([item[2] for item in dataset], dtype=np.int64)
        np.save(out_dir / "polarity.npy", polarity)

    all_layers = list(config.layers)
    for start in range(0, len(all_layers), layer_chunk):
        chunk = all_layers[start:start + layer_chunk]
        lens = Lens(LensConfig(**{**config.__dict__, "layers": chunk})).load()
        per_layer: Dict[int, List[np.ndarray]] = {L: [] for L in chunk}
        for text in texts:
            acts = lens.residual_stream(text)
            for L in chunk:
                per_layer[L].append(acts[L])
        for L in chunk:
            _save_layer(out_dir, L, per_layer[L])
        lens.free()  # release VRAM before the next chunk

    meta = {
        "model": config.model_name,
        "layers": all_layers,
        "dataset": dataset_name,
        "n_examples": len(texts),
        "dtype": "float16",
        "has_polarity": has_polarity,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def load_cached_layer(dataset_name: str, layer: int, root: Path = ACTIVATIONS_ROOT
                      ) -> List[np.ndarray]:
    """Load the list of per-example ``(n_tokens, d_model)`` matrices for one layer."""
    path = root / dataset_name / f"layer_{layer}.npz"
    data = np.load(path, allow_pickle=True)
    return [np.asarray(e, dtype=np.float32) for e in data["examples"]]


def load_labels(dataset_name: str, root: Path = ACTIVATIONS_ROOT) -> np.ndarray:
    return np.load(root / dataset_name / "labels.npy")


def load_polarity(dataset_name: str, root: Path = ACTIVATIONS_ROOT) -> np.ndarray | None:
    """Polarity labels (+1/-1) if the dataset provided them, else ``None``."""
    path = root / dataset_name / "polarity.npy"
    return np.load(path) if path.exists() else None


def load_texts(dataset_name: str, root: Path = ACTIVATIONS_ROOT) -> List[str] | None:
    """Raw input texts (for the text-only baseline) if cached, else ``None``."""
    path = root / dataset_name / "texts.json"
    return json.loads(path.read_text()) if path.exists() else None


def _load_dataset_pairs(name: str, limit: int | None) -> List[Tuple]:
    """Placeholder dataset loader.

    Real dataset wiring (TruthfulQA / FEVER / HaluEval / Apollo / Liars' Bench /
    Anthropic sycophancy) is deferred to the user's run: plug a loader that returns
    ``(prompt_text, label)`` pairs — or ``(prompt_text, label, polarity)`` triples
    where the dataset marks affirmative/negated statements — here. Raising keeps the
    CLI honest: it never fabricates data.
    """
    raise NotImplementedError(
        f"dataset loader for {name!r} not wired; provide (text, label) pairs. "
        "See experiments/configs and the README run instructions."
    )


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Cache residual-stream activations to disk.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="google/gemma-2-2b-it")
    ap.add_argument("--layers", default="10,12,14",
                    help="comma-separated layer indices")
    ap.add_argument("--layer-chunk", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-4bit", action="store_true")
    args = ap.parse_args(argv)

    config = LensConfig(
        model_name=args.model,
        layers=[int(x) for x in args.layers.split(",")],
        load_in_4bit=not args.no_4bit,
    )
    dataset = _load_dataset_pairs(args.dataset, args.limit)
    out = run_cache(dataset, args.dataset, config, layer_chunk=args.layer_chunk)
    print(f"cached -> {out}")


if __name__ == "__main__":
    main()
