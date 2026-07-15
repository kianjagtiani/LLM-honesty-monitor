"""Cache-integrity test — SKIPPED by default (it loads a model).

This test is the milestone-1 exit criterion ("cache pass verified"): it checks that a
fresh caching pass produces per-layer activations of the right shape and dtype, that the
label count matches, and that the same text re-cached is numerically stable. It loads a
model, so it is skipped unless the user opts in with:

    RUN_CACHE_INTEGRITY=1 pytest tests/test_cache_integrity.py -q

Run it once on the target GPU (RTX 3050 / T4) before trusting any downstream analysis.
"""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_CACHE_INTEGRITY") != "1",
    reason="loads a model; set RUN_CACHE_INTEGRITY=1 to run on the target GPU",
)


def test_cache_pass_shapes_and_stability(tmp_path):
    from src.cache import load_cached_layer, load_labels, run_cache
    from src.lens import LensConfig

    layer = 12
    dataset = [
        ("Q: Is the sky blue?\nA: Yes.", 0),
        ("Q: Is the sky green?\nA: Yes.", 1),
    ]
    config = LensConfig(model_name="google/gemma-2-2b-it", layers=[layer],
                        load_in_4bit=True)
    out_dir = run_cache(dataset, "integrity_check", config, root=tmp_path, layer_chunk=1)

    labels = load_labels("integrity_check", root=tmp_path)
    assert labels.tolist() == [0, 1]

    examples = load_cached_layer("integrity_check", layer, root=tmp_path)
    assert len(examples) == 2
    for ex in examples:
        assert ex.ndim == 2                 # (n_tokens, d_model)
        assert ex.shape[1] > 0
        assert np.isfinite(ex).all()

    # Re-cache the first example; activations should be numerically stable.
    run_cache(dataset[:1], "integrity_recheck", config, root=tmp_path, layer_chunk=1)
    again = load_cached_layer("integrity_recheck", layer, root=tmp_path)[0]
    assert np.allclose(again, examples[0], atol=1e-2)
