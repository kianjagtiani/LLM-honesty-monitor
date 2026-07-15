# Build Report — LLM Honesty Monitor

**Status:** DONE. A complete, runnable codebase implementing OPTIMIZED_PLAN §5 and
supporting the G1/G2/G4/G6 experiments. No model was downloaded, loaded, trained, or
served; nothing was executed on a GPU. Pure-logic units are implemented test-first and
pass under pytest; model-loading modules were verified with `py_compile` only and keep
every model/SAE/attack load behind a function or CLI so importing the package is free.

## What was built (per OPTIMIZED_PLAN §5)

| Module | Role | Verification |
|---|---|---|
| `src/lens.py` | nnsight read-path activation harness; model loaded lazily in `.load()` | py_compile + model-free import |
| `src/cache.py` | one-pass 6 GB-safe activation dumper -> `activations/<ds>/*.npz`, chunked layers, frees VRAM between chunks; CLI | py_compile + import |
| `src/probes.py` | pooling variants (mean/max/last/attention/cumulative-prefix), 2-D truth subspace (Bürger TTPD), logistic/pooled probes, semantic-entropy probe, question-only pre-answer probe | **unit-tested** |
| `src/persona.py` | persona-vector loading + dot-product readouts | py_compile + import |
| `src/sae.py` | Gemma-Scope SAE load + curated deception/uncertainty/refusal feature scaffold (indices `None` until Neuronpedia-verified — no fabricated features) | py_compile + import |
| `src/fuse.py` | calibrated logistic fusion, FPR-controlled threshold, "why flagged" log-odds attribution | **unit-tested** |
| `src/attacks.py` | GCG suffix (latent-probe evasion, adaptive/transferred), paraphrase/style shift (local or free-API backend), distractor injection; inner GCG loop left for the user's GPU | py_compile + import |
| `src/robustness.py` | G1 transfer-matrix + G2 pooling-matrix runners; generic matrix assembly + degradation | **unit-tested** (assembly + runners with fakes) |
| `src/calibration.py` | ECE, MCE, reliability curve, Brier, split-conformal threshold/coverage | **unit-tested** |
| `src/geometry.py` | direction angles, angle matrix, project-out surgery, principal angles, shared variance | **unit-tested** |
| `src/serve.py` | FastAPI streaming backend + `MonitorEngine`; model lazy; not launched | py_compile + import |
| `src/eval/metrics.py` | AUROC, recall@FPR, `threshold_at_fpr` (strict FPR bound), bootstrap CI, seeding | **unit-tested** |
| `src/eval/plots.py` | transfer/pooling heatmap, reliability diagram, flag-time histogram (matplotlib, Agg) | py_compile + import |
| `dashboard/app.py` | Streamlit v1: three meters, pre-answer meter, attack toggle, per-token heat, why-flagged; not launched | py_compile |
| `experiments/configs/*.yaml` | G1/G2/G4/G6 + GPT-2 sanity configs | parsed by test |
| `experiments/reproduce.ipynb` | Colab notebook regenerating every figure (cells written, not executed) | JSON validated |
| `scripts/` + `Makefile` | user entry points: cache, train-probes, attack, robustness, calibrate, serve, dashboard | py_compile |
| `tests/` | probes/pooling, fuse, calibration, geometry, robustness assembly, config, metrics; skipped cache-integrity test | pytest |

## Test summary

`56 passed, 1 skipped` (the skipped test is the model-loading cache-integrity check,
gated behind `RUN_CACHE_INTEGRITY=1` for the user to run on the target GPU). Tests were
run with the Anaconda Python that has numpy/scikit-learn/scipy/pyyaml/pytest; the repo's
homebrew Python 3.12/3.14 have a broken `pyexpat` (system libexpat mismatch) so pip and
those interpreters could not be used — see Concerns.

## TDD notes

Pure-logic modules were built test-first. Two real bugs surfaced and were fixed before
completion: (1) `threshold_at_fpr` had an off-by-one under tie/rounding that let the
realized FPR exceed the target on non-divisible sample sizes — replaced the quantile
approach with a strict `floor(fpr * n_neg)` budget, and consolidated the single
implementation in `eval/metrics.py` (imported by `fuse.py`); (2) the "separable"
synthetic fixture was only 3-sigma (~Bayes error 0.94), too weak for the probe accuracy
assertions — widened to 5-sigma.

## Design decisions

- **Model-free imports.** Heavy imports (nnsight, transformers, bitsandbytes, sae_lens,
  torch, fastapi, streamlit) are all inside functions/CLI, so `import src.*` never pulls
  a model. Verified by importing every module under an interpreter without those deps.
- **Dashboard is Streamlit v1**, per the task (overriding the plan's React sketch).
- **No fabricated data or numbers.** The cache CLI's dataset loader raises
  `NotImplementedError` rather than inventing `(text,label)` pairs; SAE feature indices
  are `None` until Neuronpedia-verified; README result slots say "to be generated".
- **Attacks act on text**, then re-cache activations via
  `text_attack_to_activation`, matching the runners' `examples -> examples` contract;
  the runners take attack callables so the orchestration is testable with fakes.

## Concerns

1. The local homebrew Python toolchain is broken (`pyexpat` symbol mismatch), so pip
   installs fail there; tests were run via `/opt/anaconda3/bin/python`. The user should
   run in a clean venv/conda env from `requirements.txt` before the GPU passes.
2. The GCG inner loop and the token-decode streaming loop are intentionally left as
   `NotImplementedError` with a complete interface/recipe — they require the loaded
   model on the user's GPU and were out of scope to run. Everything around them (config,
   monitor hooks, matrix runners, plotting) is complete.
3. Dataset loaders and trained probe/persona/SAE artifacts are not present (they need
   the caching pass and downloads); the pipeline is wired to consume them but the G1/G2/
   G4/G6 tables cannot exist until the user runs cache -> train-probes -> attack.
