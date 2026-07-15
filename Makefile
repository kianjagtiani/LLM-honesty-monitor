# LLM Honesty Monitor — entry points the USER runs.
# The cache/attack/serve targets download or run a model; test/lint do not.

PY ?= python
DATASET ?= truthfulqa
LAYER ?= 12
CONFIG ?= experiments/configs/g1_transfer.yaml
LAYERS ?= 10,12,14

.PHONY: help test cache train-probes attack robustness calibrate serve dashboard lint

help:
	@echo "targets:"
	@echo "  test         run the pure-logic unit tests (no model)"
	@echo "  cache        one-pass activation dump to activations/ (loads model)"
	@echo "  train-probes train probes from cached activations (CPU, no model)"
	@echo "  attack       run adversarial attacks (loads model)"
	@echo "  robustness   fill the G1/G2 matrices from cached acts + probes"
	@echo "  calibrate    G4 reliability/ECE/conformal (CPU, no model)"
	@echo "  serve        launch the FastAPI backend (loads model)"
	@echo "  dashboard    launch the Streamlit dashboard (loads model)"

test:
	pytest -q

cache:
	$(PY) -m src.cache --dataset $(DATASET) --layers $(LAYERS)

train-probes:
	$(PY) scripts/train_probes.py --config $(CONFIG) --dataset $(DATASET) --layer $(LAYER)

attack:
	@echo "Attacks load a model; see scripts/run_robustness.py for wiring."
	$(PY) scripts/run_robustness.py --config $(CONFIG) --dataset $(DATASET) --layer $(LAYER) --which g1

robustness:
	$(PY) scripts/run_robustness.py --config $(CONFIG) --dataset $(DATASET) --layer $(LAYER) --which g1
	$(PY) scripts/run_robustness.py --config experiments/configs/g2_pooling.yaml --dataset $(DATASET) --layer $(LAYER) --which g2

calibrate:
	$(PY) scripts/run_calibration.py --config experiments/configs/g4_calibration.yaml --dataset $(DATASET) --layer $(LAYER)

serve:
	uvicorn src.serve:app --factory --reload

dashboard:
	streamlit run dashboard/app.py
