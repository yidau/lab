SHELL := /bin/bash
.DEFAULT_GOAL := all
PYTHON ?= .venv/bin/python
N ?= 3
SEED ?= 20261202
INFERENCE_MODELS ?= qwen3.8-omni-flash,qwen3.5-omni-flash
EVAL_MODELS ?= qwen3.8-flash
EVAL_SELECT ?= all
.PHONY: init run report all verify
init:
	python3 scripts/bootstrap.py
run:
	$(PYTHON) -m lab.cli run --repeat $(N) --seed $(SEED) --inference-models "$(INFERENCE_MODELS)" --eval-models "$(EVAL_MODELS)" --eval-select "$(EVAL_SELECT)"
report:
	$(PYTHON) -m lab.cli report
all: run report
verify:
	$(PYTHON) -m lab.cli verify --models "$(INFERENCE_MODELS),$(EVAL_MODELS)"
