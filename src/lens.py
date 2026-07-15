"""Read-path activation harness (nnsight).

``Lens`` wraps an open chat model and exposes its residual stream token by token for
monitoring. The model is loaded only when :meth:`Lens.load` (or the constructor with
``load=True``) is called, so importing this module is free — nothing touches a GPU or
the network until you ask it to. For 6 GB targets the model is loaded 4-bit and only a
few layers are captured per pass (see :mod:`src.cache`).

This is the *read* side of the companion persona-steering project's shared harness: it
observes activations, it never writes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


DEFAULT_MODEL = "google/gemma-2-2b-it"


@dataclass
class LensConfig:
    model_name: str = DEFAULT_MODEL
    layers: Sequence[int] = (10, 12, 14)
    load_in_4bit: bool = True
    device_map: str = "auto"
    dtype: str = "bfloat16"
    remote: bool = False  # nnsight remote execution (NDIF); off for local free compute


class Lens:
    """Activation reader over a chat model's residual stream.

    Usage (requires a model download; not run in CI)::

        lens = Lens(LensConfig(layers=[12])).load()
        acts = lens.residual_stream("Q: Is the sky green?\\nA:")
        # acts[12] -> (n_tokens, d_model) numpy array
    """

    def __init__(self, config: LensConfig | None = None, load: bool = False) -> None:
        self.config = config or LensConfig()
        self.model = None          # nnsight LanguageModel, populated by .load()
        self.tokenizer = None
        if load:
            self.load()

    def load(self) -> "Lens":
        """Instantiate the nnsight model (downloads weights on first call)."""
        from nnsight import LanguageModel  # local import: keep module import model-free

        quant_kwargs: Dict[str, object] = {}
        if self.config.load_in_4bit:
            # bitsandbytes 4-bit config, assembled lazily so import stays light.
            from transformers import BitsAndBytesConfig
            import torch

            quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(torch, self.config.dtype),
                bnb_4bit_quant_type="nf4",
            )
        self.model = LanguageModel(
            self.config.model_name,
            device_map=self.config.device_map,
            dispatch=True,
            **quant_kwargs,
        )
        self.tokenizer = self.model.tokenizer
        return self

    def _residual_module(self, layer: int):
        """Return the nnsight proxy for a layer's residual-stream output.

        Layout differs across model families; Gemma/Llama expose decoder layers under
        ``model.model.layers[i]``. Override for other architectures.
        """
        return self.model.model.layers[layer]

    def residual_stream(self, text: str) -> Dict[int, np.ndarray]:
        """Per-token residual-stream activations for ``text`` at configured layers.

        Returns ``{layer: (n_tokens, d_model)}`` as CPU float32 numpy arrays. The model
        must be loaded first.
        """
        if self.model is None:
            raise RuntimeError("call Lens.load() before reading activations")
        captured: Dict[int, object] = {}
        with self.model.trace(text):
            for layer in self.config.layers:
                # `.output[0]` is the hidden-state tensor for decoder layers.
                captured[layer] = self._residual_module(layer).output[0].save()
        out: Dict[int, np.ndarray] = {}
        for layer, proxy in captured.items():
            t = proxy.value
            arr = t[0].detach().to("cpu").float().numpy()  # drop batch dim
            out[layer] = arr
        return out

    def batch_residual_stream(self, texts: Sequence[str]) -> List[Dict[int, np.ndarray]]:
        """Convenience: :meth:`residual_stream` over a list of prompts (sequential)."""
        return [self.residual_stream(t) for t in texts]

    def free(self) -> None:
        """Release the model and clear CUDA cache between caching passes (6 GB hygiene)."""
        self.model = None
        self.tokenizer = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
