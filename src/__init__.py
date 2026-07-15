"""LLM Honesty Monitor — source package.

Model-loading code (lens, cache, sae, persona I/O, attacks, serve) is kept behind
functions and CLI entry points so importing this package never pulls a model into
memory. The pure-logic modules (probes math, pooling, fusion, calibration,
geometry, robustness matrix assembly, config parsing) import only numpy/sklearn and
are unit-tested on synthetic arrays.
"""
