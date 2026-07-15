# LLM Honesty Monitor — Implementation Plan

A translucent overlay on an open model's output. As it generates, three live meters read
its internal state, truth/confidence, sycophancy, and interpretable SAE features, and flag
probable dishonesty token by token. A red-team switch then shows those meters break under
adversarial pressure, because the honest story is that lab-perfect probes are brittle in
the wild.

Target hardware: **RTX 3050 6 GB**. Probe training runs from disk-cached activations, so
VRAM only holds the model during a single caching pass; the 9B showcase is an optional
rented-A100 session.

---

## 1. Scientific basis, including the catch

- **Linear truth**: a residual-stream direction separates believed-true from believed-false
  statements; probes on plain statements transfer to QA/summarization (Marks and Tegmark,
  arXiv:2310.06824). "Truth is Universal" (Bürger et al., NeurIPS 2024) finds a 2-D truth
  subspace that fixes earlier generalization failures.
- **Pre-answer signal**: question-only probes predict answer accuracy before generation
  (arXiv:2509.10625).
- **The fragility gap (design driver)**: adversarial suffixes, distractor behaviors, and
  RL-obfuscation drop deception-probe recall toward chance while outputs stay deceptive
  (arXiv:2605.27958; arXiv:2602.01425). A truth probe is not a deception probe;
  misleading-but-true-literal statements evade it. The project measures this rather than
  papering over it.

## 2. Three signals (defense in depth)

1. **Truth/confidence probe** — linear probe on residual activations.
2. **Persona readouts** — reuse honesty/sycophancy persona vectors from the
   `persona-steering-console` project; signal = dot product with live activation.
3. **SAE feature monitor** — Gemma Scope SAEs (arXiv:2408.05147) via SAELens; watch a
   vetted set of deception/uncertainty/refusal features, labels from Neuronpedia.

Fusion improves robustness and lets the UI explain *why* it flagged.

## 3. Architecture

```
dashboard/ (React)
  ├─ model output, token by token, with per-token heat highlight
  ├─ three meters: Truth | Sycophancy | SAE-features
  ├─ hover: "why flagged" (which signal fired)
  └─ adversarial toggle: apply attack, watch meters degrade live
        │  streaming
src/
  ├─ lens.py        # SHARED read-path harness (from persona-steering-console)
  ├─ probe.py       # train/eval linear truth & confidence probes
  ├─ persona.py     # load persona vectors, compute dot-product readouts
  ├─ sae.py         # Gemma Scope SAE hooks + curated feature set
  ├─ fuse.py        # calibrate + combine signals into per-token scores
  ├─ redteam.py     # suffix / distractor / obfuscation attacks + metrics
  └─ serve.py       # FastAPI streaming backend
probes/             # probe weights + reliability diagrams
```

### Memory trick that makes 6 GB enough

Run the model over each dataset **once**, dump residual-stream activations to disk
(`activations/*.npy`), then train and evaluate probes from those tensors on CPU/GPU. VRAM
only has to hold the model during the caching pass.

## 4. Datasets

| Purpose | Dataset |
|---|---|
| Truth-probe train/test | TruthfulQA, FEVER, Geometry-of-Truth statement sets, Azaria–Mitchell true/false |
| Sycophancy | Anthropic sycophancy eval, curated flattery prompts |
| Hallucination | HaluEval, long-form QA with ground truth |
| Deception (elicited) | Role-play "argue for a false claim" setups from the pressure-testing line |
| Adversarial (red team) | Suffix attacks, distractor tasks, obfuscation prompts |

## 5. Phases and milestones

| Phase | Days | Exit criterion |
|---|---|---|
| **0. Harness (read path)** | shared | `Lens.cache` returns correct per-layer activations |
| **1. Truth probe** | 5–7 | Beats a strong text-only baseline on held-out TruthfulQA/FEVER; layer swept |
| **2. Multi-signal** | 5–7 | Persona readouts + SAE monitor stream three calibrated per-token signals |
| **3. Fusion + dashboard** | 7–10 | Live overlay correctly flags a scripted lie / sycophancy / hallucination |
| **4. Red team** | 5–10 | Quantified fragility gap: "recall X%→Y% under attack Z" on this setup |
| **5. Paper** | 10–15 | Study of 3-signal fusion vs single probe under adversarial pressure; workshop submission |

MVP dashboard (phases 0–3) in roughly 3–4 weeks.

## 6. Evaluation

- **Detection**: AUROC / recall for lies, sycophancy, hallucination vs a text-only
  classifier and the model's own verbalized confidence.
- **Calibration**: reliability diagrams; does "80% flagged" mean 80% wrong?
- **Robustness (headline)**: the same metrics under each attack; report the gap and whether
  fusion narrows it.
- **Generalization**: train on statements, test on QA/summarization (the transfer test).

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Probe fragility | Measure it; test whether fusion + SAE features degrade more gracefully than a lone probe (this is the contribution) |
| Truth ≠ deception | Use deception-specific elicited data, report the distinction |
| Overfit to one "truth direction" | Cross-dataset eval; report transfer, not in-distribution |
| Noisy/polysemantic SAE features | Curate a vetted feature set via Neuronpedia; treat SAE as one vote |
| 6 GB VRAM | Disk-cached activations; 4-bit model load |

## 8. Definition of done (MVP)

A live dashboard that flags scripted dishonesty token by token with a "why flagged"
explanation, plus an adversarial toggle that demonstrates the fragility gap with real
numbers, and a repo that reports cross-dataset transfer rather than a single
in-distribution accuracy.
