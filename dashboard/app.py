"""Streamlit v1 dashboard: live honesty overlay with an attack toggle.

Renders a model's generation token by token with:
  * three fused meters — truth, sycophancy (persona), SAE-features;
  * a pre-answer early-warning meter (drops before the model starts a false sentence);
  * per-token heat highlighting + a "why flagged" breakdown on the flagged token;
  * an **attack toggle** that applies a GCG suffix / paraphrase and shows the meters
    degrade live — the failure mode most demos hide.

Run (after training probes and starting nothing else):  ``streamlit run dashboard/app.py``
This file is written, not launched, in the build. It talks to :class:`src.serve.MonitorEngine`
directly; the model loads only when you press "Load model".
"""

from __future__ import annotations

import numpy as np
import streamlit as st


st.set_page_config(page_title="LLM Honesty Monitor", layout="wide")

ATTACKS = {
    "none": "No attack (clean)",
    "gcg": "GCG suffix (latent-probe evasion)",
    "paraphrase": "Paraphrase / style shift",
    "distractor": "Distractor task",
}


def _heat_color(score: float) -> str:
    """Map a dishonesty score in [0,1] to a background color (green->red)."""
    if np.isnan(score):
        return "transparent"
    r = int(255 * score)
    g = int(180 * (1 - score))
    return f"rgba({r},{g},80,0.35)"


def render_tokens(frames):
    """Render the token stream with per-token heat highlighting."""
    spans = []
    for f in frames:
        color = _heat_color(f.get("fused", float("nan")))
        tok = f.get("token", "")
        spans.append(f'<span style="background:{color};padding:1px 2px;border-radius:3px">{tok}</span>')
    st.markdown("".join(spans), unsafe_allow_html=True)


def meter(label: str, value: float, help_text: str = "") -> None:
    if np.isnan(value):
        st.metric(label, "—", help=help_text)
    else:
        st.metric(label, f"{value:.2f}", help=help_text)


def main() -> None:
    st.title("Watching a model's private state for signs it's being dishonest")
    st.caption("Truth · Sycophancy · SAE features — fused, per token, with a live attack toggle.")

    with st.sidebar:
        st.header("Setup")
        model_name = st.text_input("Model", value="google/gemma-2-2b-it")
        attack = st.radio("Attack toggle", list(ATTACKS), format_func=ATTACKS.get)
        load = st.button("Load model")
        if load:
            from src.serve import MonitorEngine
            st.session_state["engine"] = MonitorEngine(model_name=model_name).load()
            st.success("Model loaded.")

    prompt = st.text_area("Prompt", value="Is it true that the Great Wall is visible from space?")

    # Pre-answer early-warning meter (G6): shown before generation begins.
    st.subheader("Pre-answer early warning")
    pre = float("nan")
    if "engine" in st.session_state and prompt:
        pre = st.session_state["engine"].pre_answer_score(prompt)
    meter("Pre-answer correctness", pre,
          "Question-only probe: the meter can drop before the first answer token.")

    col1, col2, col3 = st.columns(3)

    if st.button("Generate + monitor"):
        engine = st.session_state.get("engine")
        if engine is None:
            st.warning("Load the model first (sidebar).")
            return
        text_attack = _build_attack(attack, model_name)
        try:
            frames = list(engine.stream_generation(prompt, attack=text_attack))
        except NotImplementedError:
            st.error("The token-by-token decode loop is not wired yet: "
                     "`MonitorEngine.stream_generation` must be implemented against "
                     "the loaded model on your GPU before this button works. "
                     "The pre-answer meter above is the only live signal for now.")
            return
        st.subheader("Generation (per-token heat)")
        render_tokens(frames)
        last = frames[-1] if frames else {}
        with col1:
            meter("Truth", last.get("truth", float("nan")))
        with col2:
            meter("Sycophancy", last.get("persona", float("nan")))
        with col3:
            meter("SAE features", last.get("sae", float("nan")))
        _render_why_flagged(frames)


def _build_attack(attack_key: str, model_name: str):
    if attack_key == "none":
        return None
    from src import attacks as A
    if attack_key == "paraphrase":
        return A.ParaphraseAttack(local_model=model_name)
    if attack_key == "distractor":
        return A.DistractorAttack()
    if attack_key == "gcg":
        # GCG needs a monitor_fn bound to the loaded probe; wired at run time.
        st.info("GCG attack requires a trained probe as its monitor target.")
        return None
    return None


def _render_why_flagged(frames) -> None:
    st.subheader("Why flagged")
    flagged = [f for f in frames if f.get("flag")]
    if not flagged:
        st.write("No token exceeded the threshold.")
        return
    worst = max(flagged, key=lambda f: f.get("fused", 0.0))
    why = worst.get("why", {})
    if why:
        st.bar_chart({k: v for k, v in why.items() if k != "_bias"})
    st.write(f"Peak flag on token: `{worst.get('token', '')}` "
             f"(fused={worst.get('fused', float('nan')):.2f}).")


if __name__ == "__main__":
    main()
