SHELL := /bin/bash
.DEFAULT_GOAL := all
.NOTPARALLEL:

PYTHON ?= .venv/bin/python
BASE_PYTHON ?= python3
CONFIG ?= experiment.json
ENV_FILE ?= .env
N ?= 3
INFER_MODELS ?=
EVAL_MODELS ?=
RETRY_FAILED ?= 0
RETRY_UNKNOWN ?= 0
OFFLINE ?= 0
PLAN ?=

MODEL_SELECTION = $(if $(strip $(INFER_MODELS)),--inference "$(INFER_MODELS)") $(if $(strip $(EVAL_MODELS)),--evaluators "$(EVAL_MODELS)")
RETRY_SELECTION = $(if $(filter 1,$(RETRY_FAILED)),--retry-failed) $(if $(filter 1,$(RETRY_UNKNOWN)),--retry-unknown)

.PHONY: all init run report verify

define require_environment
	@test -x "$(PYTHON)" || { printf '%s\n' 'Python environment is missing. Run make init first.' >&2; exit 1; }
endef

# A recipe after the run prerequisite keeps reporting strictly after inference
# and evaluation, including when the caller uses make -j.
all: run
	+$(MAKE) --no-print-directory report

init:
	bash init.sh "$(BASE_PYTHON)" "$(CONFIG)" "$(ENV_FILE)"

run:
	$(require_environment)
	"$(PYTHON)" -m audiotrust_lab run --config "$(CONFIG)" --env-file "$(ENV_FILE)" --repeats "$(N)" $(MODEL_SELECTION) $(RETRY_SELECTION)

report:
	$(require_environment)
	"$(PYTHON)" -m audiotrust_lab report --config "$(CONFIG)" --env-file "$(ENV_FILE)" $(if $(strip $(PLAN)),--plan "$(PLAN)")

verify:
	$(require_environment)
	"$(PYTHON)" -m audiotrust_lab verify --config "$(CONFIG)" --env-file "$(ENV_FILE)" $(MODEL_SELECTION) $(if $(filter 1,$(OFFLINE)),--offline)
