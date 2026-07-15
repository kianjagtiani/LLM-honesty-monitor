# LLM Honesty Monitor — Explained Simply

A plain-English walkthrough of what this project is, why it matters, and what's in the
repo. No jargon left unexplained.

---

## The one-sentence version

We build a live "lie-detector dashboard" that watches a language model's *internal state*
as it writes and flags when it's probably being dishonest — and then we honestly measure
**how easily that lie detector can be fooled**, which is the part almost everyone hides.

## The idea, step by step

**1. A model "thinks" in a list of numbers.** As an LLM writes, at every layer it holds a
big vector — the **residual stream** — that captures its internal state. You can train a
tiny, simple classifier (a "probe") to read that vector and guess things about it.

**2. "Is this true?" is readable from the inside.** A striking result from the last two
years: whether a model *believes* a statement is true is largely written in that internal
vector along a specific direction. A probe reading it can tell truth from falsehood
surprisingly well — sometimes even *before* the model has written its answer. So in a lab
setting, a white-box lie detector basically works.

**3. So why isn't this solved?** Because those detectors are **fragile**. The moment you
push them outside the exact conditions they were trained on — a different writing style, a
distracting task, or a deliberately crafted nonsense suffix bolted onto the prompt — the
"99% accurate" detector can collapse to near-useless *while the model keeps lying*. The
research community openly disagrees about whether this fragility is a fixable data problem
or something deeper. That disagreement is our opening.

**4. Our bet: defense in depth.** Instead of one probe, we fuse several *different kinds*
of signals — a truth probe, a "sycophancy/honesty" direction, human-readable concept
features, and an uncertainty estimate — and ask: **does combining different signals break
more gracefully under attack than any single one?** Nobody has actually tested this.

## What we're actually contributing (the paper)

Three linked results that share one setup:

- **A fragility benchmark (the headline).** We attack the detector and report the first
  "cross-signal transfer matrix": if an attacker fools signal A, does the *combined*
  detector still catch the lie? Does it matter whether the attacker targets one signal or
  all of them at once?
- **Which "summary method" survives.** A probe can summarize a whole response in different
  ways (average, maximum, last word, etc.). Prior work hints that *how* you summarize
  matters more than how many signals you have. We map out exactly which summary style
  survives which attack.
- **Does it lie about itself first?** We check whether the detector becomes *overconfident
  and wrong* before it becomes outright wrong — an early-warning sign that's never been
  measured under attack.

The honest framing is the point: whether the answer is "fusion helps" or "fusion doesn't
help," it's publishable, because the field needs to know either way.

## Why this is doable for free

Everything runs on **Gemma-2-2B** (a small open model, loaded compressed to fit 6 GB) with
free pre-trained concept dictionaries (Gemma Scope). The trick that makes 6 GB enough: run
the model over the data **once**, save its internal states to disk, then do all the probe
training, attacking-analysis, and calibration on the CPU from those saved files. Even the
crafted-suffix attacks are small enough for a free Colab session at this model size. No
paid GPU, no A100 needed.

## What's in the repo (in plain words)

- `src/lens.py` + `src/cache.py` — read the model's internal states and save them to disk.
- `src/probes.py` — the truth probe, plus the different "summary methods" (these are pure
  math, so they're unit-tested).
- `src/persona.py` — reuses the honesty/sycophancy directions from the sister project as
  extra detectors.
- `src/sae.py` — the human-readable concept features (so a flag can say *why* it fired).
- `src/fuse.py` — combines all the signals into one calibrated verdict.
- `src/attacks.py` — the ways we try to fool the detector (crafted suffixes, restyling,
  distractions).
- `src/robustness.py` / `src/calibration.py` — run the actual experiments (the transfer
  matrix; the "confidently wrong?" analysis).
- `dashboard/` — the live overlay: three meters, a per-word heat-map, an early-warning
  gauge, and — the centerpiece — an **attack toggle** that shows the meters break on camera.
- `experiments/reproduce.ipynb` — regenerates every figure.

**Important:** the code is written and ready, but I did **not run** any of it — no models
downloaded or executed. You run it when you want results. Only small model-free math tests
were executed.

## What "success" looks like

A live dashboard whose attack toggle makes the fragility undeniable, plus a short paper
(aimed at a NeurIPS or ICLR safety/interpretability workshop) that ships a small,
reproducible "how fragile is honesty monitoring?" benchmark. The honesty about the
detector's own limits is what makes it stand out.
