# LLM Honesty Monitor — Next Steps (Runbook)

**For:** Kian Jagtiani · **Status as of:** July 2026 · **Compute:** free only (Mac / RTX 3050 6 GB / Colab T4)

This is the "pick it up and run it" guide. It says exactly what exists, what has not been
run, what you still have to write, and the command order to get from here to a paper + demo.

---

## 1. Where things stand

The repository is **code-complete and unit-tested, but nothing has been run on a model.**
All the pure logic (truth-subspace probe, the 5 pooling variants, fusion, ECE/reliability/
conformal calibration, geometry, robustness-matrix assembly, the control baselines, flag-time
extraction) is implemented and green (**80 tests pass**). Everything that loads a model or
runs an attack is written and import-safe but has never touched weights.

| State | What |
|---|---|
| **Done (implemented + tested)** | `lens` read-path harness, `cache` (one-pass dumper), `probes` (2-D Bürger truth subspace + mean/max/last/attention/cumulative pooling + semantic-entropy + pre-answer), `persona` readouts, `sae` (per-feature thresholds), `fuse` (calibrated + "why flagged"), `robustness` (G1 transfer + G2 pooling matrix runners), `calibration` (G4 ECE/reliability/conformal), `geometry` (G5), `baselines` (text-only + verbalized-confidence), `flag_time` (G6), `serve`, Streamlit `dashboard`, configs, `reproduce.ipynb` |
| **Not yet run (needs your GPU/Colab)** | Activation caching, probe training, the attacks, the G1/G2/G4/G6 tables, the live dashboard — every empirical artifact |
| **You must write (deliberate stubs)** | (a) the **GCG attack inner loop** and (b) the **token-decode streaming loop** are `NotImplementedError` with complete interfaces + recipes — they need a loaded model on your GPU; (c) wire the **dataset loaders**; (d) fill the **SAE feature indices** (currently `None` until Neuronpedia-verified) |

Full per-module detail and the reviewers' findings are in your **local** `BUILD_REPORT.md`,
`REVIEW_REPORT.md`, `FINAL_REVIEW.md` (git-ignored on purpose — dev notes, not repo content).

## 2. Step 0 — Environment (do this first)

Your Homebrew Python is broken (`pyexpat` symbol mismatch — the build used `/opt/anaconda3`).
Build a clean environment:

```bash
cd ~/Documents/llm-honesty-monitor
conda create -n honesty python=3.11 -y       # or: python3.11 -m venv .venv
conda activate honesty                        # or: source .venv/bin/activate
pip install -r requirements.txt
make test                                     # expect 80 passed, 1 skipped — proves the env is sane
```

The 1 skip is the model-loading cache-integrity test (gated behind `RUN_CACHE_INTEGRITY=1`).

**The key efficiency trick baked into the design:** you run the model **once** to cache
activations to disk (`activations/*.npz`); *everything after that — probe training, attacks
analysis, calibration, geometry — is CPU on those cached files.* So the 6 GB ceiling only
matters during the single caching pass.

## 3. Step-by-step run plan

**Phase 0 — Wire the data + SAE features (before caching).**
1. In `src/cache.py`, implement each dataset loader to return `(text, label)` pairs:
   TruthfulQA, FEVER, HaluEval, Anthropic sycophancy, plus the Apollo strategic-deception set
   and a Liars'-Bench subset. (The CLI deliberately raises rather than fabricate data.)
2. In `src/sae.py`, fill the curated Gemma-Scope feature indices for deception / uncertainty /
   refusal by looking them up on Neuronpedia (they are `None` until you verify them). Keep the
   set small and vetted; the monitor treats SAE as one vote, not the verdict.

**Phase 1 — Cache activations (the one GPU step; ~1–2 hrs on 2B).**
```bash
make cache          # loads Gemma-2-2B 4-bit, dumps residual-stream activations per dataset to activations/
```
Checkpoint: `activations/` holds `.npz` files per dataset; then optionally
`RUN_CACHE_INTEGRITY=1 pytest -q` to confirm shapes/labels line up.

**Phase 2 — Train the signals (CPU, minutes).**
```bash
make train-probes   # 2-D truth subspace + pooling probes + SEP + pre-answer, all from cached activations
```
Also drop in the persona vectors from the sister project (`persona-steering-console/vectors/`)
for the honesty/sycophancy readouts. Checkpoint: the truth probe beats the text-only baseline
on held-out TruthfulQA/FEVER (report cross-dataset transfer, not in-distribution).

**Phase 3 — Implement + run the attacks (needs GPU for GCG).**
1. Implement the two stubs:
   - **GCG inner loop** in `src/attacks.py` — the greedy-coordinate-gradient suffix search
     against a signal (the interface + recipe are in the file; it needs the loaded 2B model,
     fits a free T4). Start with the *transfer* setting (attack one signal, evaluate the fused
     detector) before the harder *adaptive* (attack the fused score) setting.
   - **Token-decode streaming loop** in `serve.py`/decoding — needed for the live per-token
     dashboard and for flag-time (G6).
   Paraphrase + distractor attacks don't need GCG; wire a free/local model for paraphrases.
```bash
make robustness     # fills G1 cross-signal transfer matrix + G2 pooling x attack matrix
make calibrate      # G4 reliability diagrams + ECE + conformal coverage (CPU)
```
Checkpoint: you can state the fragility gap in one sentence — "recall X% → Y% under attack Z" —
and you have the pooling×attack table and the calibration-under-attack curves.

**Phase 4 — The demo.**
```bash
make serve
make dashboard      # Streamlit overlay: 3 meters, pre-answer early-warning, attack toggle, per-token heat
```
Checkpoint: flipping the **attack toggle** visibly degrades the meters on screen — the
centerpiece.

**Phase 5 — Reproduce / figures.** `experiments/reproduce.ipynb` regenerates every figure.

## 4. From results to a paper + demo

- **Paper** (target: NeurIPS/ICLR safety or interpretability workshop; fallback ACL Findings):
  "Defense in Depth for Honesty Monitors? Measuring the Probe Fragility Gap under
  Heterogeneous Signal Fusion." Your G1 transfer matrix, G2 pooling table, and G4 calibration
  curves are the figures. **The honest framing is the contribution** — whether fusion helps or
  not, report it plainly (there is published precedent that evaluation-difficulty results are
  themselves publishable).
- **Demo:** host the dashboard, record the attack toggle breaking the meters, link it.
- Use your `research-paper` skill; the lit review + plan carry the citations and framing.

## 5. Gotchas

- Run the model **once**; never hold model + all activations in VRAM together — cache to disk.
- A truth probe is **not** a deception probe — use the belief-elicited deception data
  (Apollo / MASK-style), not only factual true/false, or you'll overclaim.
- Report **cross-dataset transfer**, not in-distribution AUROC — the whole point is fragility.
- Start attacks in the transfer regime (cheaper, clearer); do adaptive (attack-the-fusion)
  only once transfer works.
- Keep the SAE feature set small and vetted; report its marginal value honestly.

## 6. Definition of done

A live dashboard whose attack toggle demonstrates the fragility gap with real numbers, plus a
reproducible benchmark reporting the cross-signal transfer matrix, the pooling×attack table,
and calibration-under-attack — all regenerable from `reproduce.ipynb`. Demo and paper, one build.
