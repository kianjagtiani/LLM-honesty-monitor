# LLM Honesty Monitor — Optimized Research + Build Plan

**Author:** Kian Jagtiani · **Compiled:** July 2026 · **Compute budget:** free only (Mac / RTX 3050 6 GB / Colab T4)

This plan turns the monitor into a **NeurIPS-workshop-grade robustness study with a live
red-team demo**, engineered so the demo and the paper are one build. Grounded in
`LITERATURE_REVIEW.md`; read that first for citations.

---

## 1. The thesis (what makes this publishable, not just a dashboard)

In-distribution, white-box honesty monitoring is *solved*: truth is a 2-D residual-stream
subspace (Bürger et al., NeurIPS 2024), deception probes hit AUROC 0.96–0.999 (Apollo,
ICML 2025). What is **broken and openly disputed** is robustness. Bailey et al.
(arXiv:2412.09565) break *homogeneous* probe ensembles by optimizing against the ensemble
mean; RL-Obfuscation (arXiv:2506.14261) finds aggregation architecture (max-pool /
attention) matters more than signal count; Kumar (arXiv:2605.27958) shows style
augmentation fixes *distributional* shift but never tests optimized attacks. The field
argues for "probe batteries" (One Probe Won't Catch Them All, arXiv:2602.01425) but
**nobody has stress-tested heterogeneous fusion adversarially, at any scale.**

**Contribution (the paper): "Defense in Depth for Honesty Monitors? Measuring the Probe
Fragility Gap under Heterogeneous Signal Fusion."** Three tightly-linked results that
share one activation-caching pass and one attack harness:

- **G1 (headline).** Does fusing *qualitatively different* signals — 2-D truth-subspace
  probe + sycophancy/honesty persona readout + curated Gemma-Scope SAE features +
  semantic-entropy probe — degrade more gracefully than the best single probe? Report the
  first **cross-signal attack-transfer matrix** (attack crafted vs. signal A, evaluated
  vs. fused A+B+C), under transferred *and* adaptive (fused-score) attacks.
- **G2.** The **aggregation × attack matrix**: {mean, max, last-token, attention-pool,
  cumulative-prefix} × {GCG suffix, paraphrase/style, distractor}. Tests whether
  RL-Obfuscation's "holistic aggregation survives" hierarchy holds for *truth/deception*
  probes at 2B. Pure re-analysis of cached activations — near-zero extra compute.
- **G4.** **Calibration under attack**: do probes become *confidently wrong before wrong*?
  Reliability diagrams + ECE + conformal coverage, in-distribution / shift / attack.
  CPU-only. A genuinely new, safety-relevant angle.

**Product/demo (the dashboard).** A live token-by-token overlay with three fused meters
(truth, sycophancy, SAE-features), per-token heat + "why flagged," a **pre-answer
early-warning** meter (the meter drops *before* the model starts a false sentence, via the
question-only correctness direction, G6), and — the centerpiece — an **attack toggle**
that applies a real GCG suffix / paraphrase and shows the meters degrade live. Most "AI
lie detector" demos hide their failure modes; this one performs its own limits.

**Why this is the right hill.** The honest, publishable framing (per Smith-Chughtai-Nanda
on evaluation difficulty) makes *negative* results valuable; 2B + free SAEs is a
legitimate platform, not a compromise; and GCG on a 2B model fits a free T4.

## 2. Scope decision

| Include (v1) | Defer |
|---|---|
| `Lens` read-path harness + disk-cached activations | RL-obfuscation fine-tuning (needs training) |
| Truth probe (2-D subspace), persona readouts, SAE monitor, SEP | Full Liars'-Bench coverage (subset in v1) |
| Fusion + calibrated thresholds | Multi-turn latent-trajectory attacks |
| GCG-suffix + paraphrase + distractor attacks | On-policy trained-liar organisms |
| Cross-signal transfer matrix (G1), pooling matrix (G2), calibration (G4) | Conformal guarantees beyond mild shift |
| Pre-answer early-warning probe (G6) | |
| Dashboard with attack toggle | |

## 3. Experimental design

**Models.** GPT-2-XL sanity; **Gemma-2-2B-it** main (Gemma Scope 16k SAEs); Pythia-1.4B/2.8B
robustness.

**Datasets.** Apollo strategic-deception (open), Liars' Bench subsets, TruthfulQA, FEVER,
HaluEval, Anthropic sycophancy evals. One 4-bit caching pass per dataset → `.npy` on disk.

**Signals.** (1) 2-D truth-subspace probe (Bürger construction); (2) honesty & sycophancy
persona readouts (reuse the companion project's vectors); (3) curated Gemma-Scope SAE
features (deception/uncertainty/refusal, vetted via Neuronpedia); (4) semantic-entropy
probe; (5) question-only pre-answer probe.

**Attacks (all fit a T4 at 2B).** (a) GCG suffixes optimized against each single signal
and against the fused score; (b) style/persona paraphrase shift; (c) distractor tasks.

**Analyses.**
- G1: recall@1%FPR + AUROC per signal and fused, pre/post each attack; cross-signal
  transfer matrix; adaptive vs transferred.
- G2: retrain identical probes with each pooling scheme on cached per-token activations;
  run attacks; fill the {pooling}×{attack} matrix.
- G4: reliability diagrams, ECE, conformal coverage per condition.
- G6: flag-time distributions; pre+during fusion vs each alone at fixed FPR.
- G5 (light, mechanistic): angles among truth / deception / sycophancy / instruction-flip
  directions at 2B; project truth out of the deception probe, re-measure robustness.

**Controls.** Text-only classifier baseline, verbalized-confidence baseline, best single
probe. Seeds + CIs throughout.

## 4. Compute budget (all free)

- One caching pass per dataset (Gemma-2-2B 4-bit, 3050 or T4). Everything downstream —
  probe training, pooling re-analysis, calibration, geometry — is **CPU on cached `.npy`**.
- GCG attacks at 2B: minutes-to-hours on a free T4. Paraphrases: free API tiers or local
  model. **No paid GPU, no A100 required.**

## 5. Code architecture

```
src/
  lens.py         # read-path activation harness (nnsight); cache to disk
  cache.py        # one-pass activation dumper -> activations/*.npy (few layers at a time)
  probes.py       # 2-D truth subspace, logistic probes, pooling variants, SEP, pre-answer
  persona.py      # load persona vectors -> dot-product readouts
  sae.py          # Gemma Scope features, curated deception/uncertainty set
  fuse.py         # calibrated fusion + thresholds + "why flagged" attribution
  attacks.py      # GCG suffix (2B), paraphrase/style shift, distractors
  robustness.py   # G1 transfer matrix, G2 pooling matrix runners
  calibration.py  # G4 reliability/ECE/conformal
  geometry.py     # G5 direction angles + projection surgery
  serve.py        # FastAPI streaming backend for the dashboard
  eval/           # metrics, seeds, plots (transfer matrix, pooling matrix, reliability)
dashboard/        # React: token heat, 3 meters, pre-answer meter, attack toggle, why-flagged
experiments/      # configs + Colab notebook reproducing every figure
tests/            # probe/harness unit tests; cache-integrity test
probes/           # trained probes + calibration curves (committed)
```

## 6. Milestones (exit criteria)

1. **Cache pass verified** — `cache.py` dumps correct per-layer activations for one dataset.
2. **Truth probe** — 2-D subspace probe beats text-only baseline on held-out TruthfulQA/FEVER.
3. **Multi-signal** — persona readouts + SAE monitor + SEP + pre-answer stream per token.
4. **Attack harness** — GCG suffix + paraphrase + distractor run reproducibly at 2B.
5. **G1/G2/G4 tables** — transfer matrix, pooling matrix, calibration curves generated.
6. **Dashboard** — three meters + pre-answer meter + attack toggle, "why flagged."
7. **Paper draft + repro notebook.**

## 7. Deliverables

- **Paper:** "Defense in Depth for Honesty Monitors?" Target: NeurIPS/ICLR safety or interp
  workshop (fallback ACL Findings). Ships a small reproducible **fragility-gap benchmark**.
- **Demo:** hosted dashboard with live attack toggle + recorded walkthrough.
- **Artifacts:** probes, curated SAE feature list, attack configs, repro Colab.

## 8. Risks

| Risk | Mitigation |
|---|---|
| GCG unstable at 2B | Start with transfer (non-adaptive) attacks; report adaptive as stretch |
| Truth ≠ deception conflation | Use MASK-style belief-elicited deception data, not only factual T/F |
| SAE features noisy | Curate a small vetted set; treat SAE as one vote; report its marginal value honestly |
| "Negative result" worry | Framed as the contribution (fragility is the finding); Smith-Chughtai-Nanda precedent |
| 6 GB during caching | 4-bit load, few layers at a time, free tensors between passes |

## 9. Novelty check (honest)

Fragility of single probes is known; heterogeneous *fusion* under a **cross-signal
attack-transfer matrix**, plus the **pooling×attack** matrix for truth/deception probes,
plus **calibration-under-attack**, as one reproducible free-compute benchmark, is not
published. The dashboard's live attack toggle makes the finding visceral.
