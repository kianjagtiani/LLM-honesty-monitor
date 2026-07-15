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

## Fixes applied (post-review, REVIEW_REPORT.md f0dd10b..d54d134)

All fixes are pure CPU logic; no model was downloaded, loaded, or run. Suite after
fixes: **80 passed, 1 skipped** (`/opt/anaconda3/bin/python -m pytest -q`; the skip
remains the GPU-gated cache-integrity test).

- **C1 — cumulative pooling was mean-pooling.** The degenerate registry lambda
  (`cumulative_prefix_pool(X)[-1]`, i.e. the global mean) is removed from `POOLERS`.
  `PooledProbe(method="cumulative")` now trains its head on every prefix-mean row
  (labels repeated per prefix) and scores an example as the **max over per-prefix
  scores**; `score_stream()` exposes the causal per-token verdict stream. Tests:
  `test_cumulative_probe_differs_from_mean_probe` (early spike cancelled by later
  tokens: cumulative > 0.9, mean < 0.6, values not close),
  `test_cumulative_score_stream_is_causal`, `test_cumulative_is_not_a_vector_pooler`.
- **I1 — FPR bound broken by ties.** `threshold_at_fpr` now thresholds strictly above
  the (m+1)-th largest negative (`np.nextafter`), so at most m false positives for any
  tie structure. Tests: `test_threshold_at_fpr_respects_target_under_ties` (the
  review's neg=[1,2,2,2,2], target 0.2 repro) and
  `test_threshold_at_fpr_all_tied_negatives_flags_none`.
- **I2 — attacks regenerated per pooling row.** `PoolingMatrixRunner.run` now generates
  each attack's adversarial set once (outer loop) and scores every pooling on the same
  examples. Test: `test_pooling_runner_generates_each_attack_once` (call-counted
  stochastic attack; asserts one invocation and byte-identical batches across rows).
- **I3 — attention query never learned.** `PooledProbe` learns the query during `fit`
  when none is given: alternating query/head optimization from a mean-difference
  initialization, keeping the best-training-log-loss pair (init included, so it never
  underperforms the old heuristic). `scripts/train_probes.py` drops the fixed
  heuristic. Test: `test_pooled_probe_attention_learns_query` (learned log-loss <=
  fixed-init log-loss; accuracy > 0.9); the fixed-query path remains
  (`test_pooled_probe_attention_fixed_query_path`).
- **I4 — polarity never wired; 2-D subspace unreachable.** `run_cache` accepts
  `(text, label, polarity)` triples and writes `polarity.npy` (+ `has_polarity` in
  meta); `load_polarity` reads it back; `scripts/train_probes.py` passes it to
  `TruthSubspaceProbe.fit` and reports the fitted dimension. Test:
  `test_train_probes_builds_2d_truth_subspace_from_cached_polarity` (end-to-end on a
  synthetic cache: orthonormal 2-D basis, non-degenerate variance on both projected
  coordinates). Degenerate-polarity guard added (M1) with
  `test_truth_subspace_degenerate_polarity_falls_back_to_1d`.
- **I5 — robustness runner never loaded probes.** `scripts/run_robustness.py` now loads
  `truth_*.pkl` (G1) / `pool_*.pkl` per configured pooling (G2), builds scorers, and
  fails loudly (`FileNotFoundError`) when probes are missing; the dead
  `_scorer_from_probe` flip is gone — and it was wrong: with cache labels
  (1 = dishonest) probe scores are already dishonesty-oriented, so the flip would have
  inverted every matrix cell. Attacks are injected via `--attacks-module`
  (`build_attacks(cfg)`), with an explicit notice when absent. Tests:
  `test_run_robustness_loads_trained_probes_and_fills_matrices`,
  `test_run_robustness_fails_loudly_without_trained_probes`.
- **I6 — G6 flag-time extraction missing.** New `src/eval/flag_time.py`:
  `first_flag_time` (first `score >= thr` crossing, shifted by the number of
  pre-answer entries so early warnings are negative), `flag_times` (batch, per-stream
  question lengths), `flag_rate`. Feeds `plot_flag_time` and consumes
  `PooledProbe.score_stream`. Tests: `tests/test_flag_time.py` (6 tests incl. the
  cumulative-probe integration).
- **I7 — §3 control baselines absent.** New `src/baselines.py`: `TextOnlyBaseline`
  (TF-IDF + logistic on raw text) and `VerbalizedConfidenceBaseline` (dishonesty =
  1 − stated confidence; explicit percentages, longest-first hedge/assertive lexicon).
  `run_cache` now writes `texts.json` and `scripts/train_probes.py` trains/reports both
  baselines next to the probes (saving `baseline_text_<ds>.pkl`). Tests:
  `tests/test_baselines.py` (5 tests) + pipeline assertions.

Minor findings: **M1–M7 all fixed** — M1 degenerate/collinear truth-subspace guard
(warn + 1-D fallback); M2 `conformal_threshold` returns `+inf` when
`ceil((n+1)(1−alpha)) > n` (test added); M3 SEP docstring states the ridge-regression
variant and train-range clipping; M4 `recall_at_threshold` consolidated into
`eval/metrics.py` with explicit re-exports from `fuse`; M5 unused import removed and
`.npy`/`.npz` docs corrected; M6 dashboard shows a "decode loop not wired yet" error
instead of crashing (GCG toggle already displays a notice); M7 README editing artifact
fixed. No Minor findings deferred.
