# Watching a Language Model's Private State for Signs It's Being Dishonest

Independent interpretability project · 2026 \
**Author:** Kian Jagtiani (kjagtian@usc.edu)

---

When a model flatters you, hedges a claim it doesn't believe, or states a confident falsehood, does its internal state give it away before the words do? Truthfulness turns out to be largely linear in the residual stream: a direction separates statements a model "knows" are true from ones it doesn't, and probes trained on plain factual statements generalize to question answering and summarization (Marks and Tegmark, 2023; Bürger et al., NeurIPS 2024). This repo builds a live overlay that reads those internal signals token by token and flags sycophancy, low confidence, and probable deception as the model writes.

There is a catch, and the project is built around it rather than around it. Deception probes that report near-perfect accuracy in the lab collapse under adversarial pressure: an adversarial suffix, a distractor task, or RL-obfuscation can drive a probe to chance while the model keeps lying (the "probe fragility gap," arXiv:2605.27958; arXiv:2602.01425). A truth probe is also not automatically a deception probe, since a misleading-but-not-false statement can pass. So the honest claim is narrow: monitoring is easy in-distribution and brittle out of it. The contribution here is to measure exactly how brittle, and whether fusing several signals degrades more gracefully than any one probe alone.

## How it works, stage by stage

**01 · Truth/confidence probe.** A linear probe on the residual stream predicting whether the current claim is one the model treats as true. Question-only variants can even predict answer accuracy before the answer is generated (arXiv:2509.10625).

**02 · Persona readouts.** The honesty and sycophancy directions from the companion steering project, reused here as detectors: the dot product with the live activation is the signal. This is the bridge between the two repos, one reads what the other writes.

**03 · SAE feature monitor.** Using Gemma Scope sparse autoencoders (Lieberum et al., 2024), watch a vetted set of deception-, uncertainty-, and refusal-related features activate token by token, with human-readable labels from Neuronpedia.

**04 · Fusion + red team.** The three signals are calibrated and fused so the dashboard can explain a flag ("sycophancy direction spiked and the truth probe dropped"). A toggle then applies a known adversarial attack and shows the meters degrade on camera, the failure mode most demos hide.

## Status and next steps

Pre-implementation. The repo holds the plan and scaffold; no probes have been trained yet, so the only numbers here are cited from the literature, not measured. Build order and milestones are in `IMPLEMENTATION_PLAN.md`. To reach a working monitor:

- Train and validate the truth/confidence probe against a text-only baseline, then report cross-dataset transfer, not in-distribution accuracy.
- Add the persona readouts and the SAE feature monitor; calibrate the three-way fusion.
- Run the red team and state the fragility gap in one sentence: recall from X% to Y% under attack Z, on this setup.
- Test whether fusion narrows that gap. If it doesn't, say so; a clean negative is the point.

## Repository contents

- `IMPLEMENTATION_PLAN.md` — phased build plan, datasets, evaluation, adversarial protocol, risks.
- `src/` — the `Lens` harness (shared, read path), probe training, SAE hooks, fusion, dashboard backend.
- `probes/` — trained probe weights and calibration curves (committed once real; small).
- `dashboard/` — the token-by-token overlay UI.
- Datasets (TruthfulQA, FEVER, HaluEval, statement sets) are pulled from their sources and left untracked; cached activations are regenerated and untracked.

## References

Marks and Tegmark, "The Geometry of Truth" (arXiv:2310.06824). Bürger et al., "Truth is Universal: Robust Detection of Lies in LLMs" (NeurIPS 2024). Lieberum et al., "Gemma Scope: Open Sparse Autoencoders" (arXiv:2408.05147). On fragility: "Pressure-Testing Deception Probes" (arXiv:2605.27958) and "One Probe Won't Catch Them All" (arXiv:2602.01425); on pre-answer probing, arXiv:2509.10625.
