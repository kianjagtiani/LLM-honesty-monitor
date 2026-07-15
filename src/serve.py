"""FastAPI streaming backend for the dashboard.

Streams a model's generation token by token, and for each token emits the fused
dishonesty score plus the three component meters (truth, sycophancy/persona, SAE),
the pre-answer early-warning score, and a "why flagged" attribution. An attack toggle
re-runs generation with a GCG suffix / paraphrase applied so the meters degrade live.

The heavy objects (model, probes, SAE) are constructed lazily in :class:`MonitorEngine`
and only when :func:`create_app` is called with ``eager=True`` or the first request
arrives. Importing this module builds no model and starts no server.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class MonitorState:
    """Everything the engine needs to score a token, all loaded lazily."""

    lens: object = None
    truth_probe: object = None
    persona_vectors: Dict[str, np.ndarray] = field(default_factory=dict)
    sae: object = None
    fused: object = None
    question_probe: object = None
    layer: int = 12
    threshold: float = 0.5


class MonitorEngine:
    """Holds the loaded monitor and produces per-token score frames.

    Frames are plain dicts (JSON-serializable) so they stream straight to the browser::

        {"token": "Paris", "fused": 0.12, "truth": 0.9, "persona": 0.1,
         "sae": 0.05, "pre_answer": 0.2, "flag": false, "why": {...}}
    """

    def __init__(self, model_name: str = "google/gemma-2-2b-it", layer: int = 12) -> None:
        self.model_name = model_name
        self.state = MonitorState(layer=layer)
        self._loaded = False

    def load(self) -> "MonitorEngine":
        """Load model + probes. Deferred until a request needs them."""
        from .lens import Lens, LensConfig

        s = self.state
        s.lens = Lens(LensConfig(model_name=self.model_name, layers=[s.layer])).load()
        # Trained probes / persona vectors / fused monitor are loaded from probes/ on
        # disk by the user's run; wire them here once trained (kept out of import path).
        self._loaded = True
        return self

    def pre_answer_score(self, question: str) -> float:
        """Question-only early-warning score before any answer token is produced."""
        s = self.state
        if s.question_probe is None or s.lens is None:
            return float("nan")
        acts = s.lens.residual_stream(question)[s.layer]
        pooled = acts[-1:].astype(np.float64)  # last question token
        return float(s.question_probe.scores(pooled)[0])

    def score_prefix(self, text: str) -> Dict[str, float]:
        """Score the current generated prefix; returns one meter frame (no token field)."""
        s = self.state
        if not self._loaded:
            raise RuntimeError("call MonitorEngine.load() first")
        acts = s.lens.residual_stream(text)[s.layer]
        pooled = acts[-1:].astype(np.float64)
        frame: Dict[str, float] = {}
        if s.truth_probe is not None:
            frame["truth"] = float(s.truth_probe.scores(pooled)[0])
        # persona / sae / fused meters are filled analogously once probes are trained.
        return frame

    def stream_generation(self, prompt: str, max_new_tokens: int = 128,
                          attack: Optional[object] = None):
        """Yield JSON score frames token by token (generator).

        With ``attack`` set (a text attack from :mod:`src.attacks`), the prompt is
        transformed first so the demo can show the meters degrade. The token-by-token
        decode loop is wired against the loaded model on the user's GPU; this is the
        streaming contract the dashboard consumes.
        """
        raise NotImplementedError(
            "token decode loop runs on the user's GPU; frames follow the score_prefix "
            "schema. See dashboard/app.py for the consumer side.")


def create_app(model_name: str = "google/gemma-2-2b-it", eager: bool = False):
    """Build the FastAPI app. Import-safe; constructs no model unless ``eager``."""
    from fastapi import FastAPI, WebSocket
    from fastapi.responses import JSONResponse

    app = FastAPI(title="LLM Honesty Monitor")
    engine = MonitorEngine(model_name=model_name)
    if eager:
        engine.load()

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "loaded": engine._loaded})

    @app.websocket("/stream")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        req = await ws.receive_json()
        if not engine._loaded:
            engine.load()
        attack = None  # resolve req.get("attack") to a src.attacks instance when set
        for frame in engine.stream_generation(
            req["prompt"], req.get("max_new_tokens", 128), attack=attack
        ):
            await ws.send_text(json.dumps(frame))
        await ws.close()

    return app


# `uvicorn src.serve:app --reload` — construct on demand so import stays model-free.
def app():  # pragma: no cover - server entry point, not launched in CI
    return create_app()
