SHELL := /bin/bash
.DEFAULT_GOAL := help

PYTHON ?= .venv/bin/python
BASE_PYTHON ?= python3
PROJECT_ROOT ?= ..
DATA ?= data
RECORDS ?= records
CONFIG ?= config.json
ENV_FILE ?= .env
METHOD ?= qwen3
T ?= 1
LIMIT ?= 0
RUN_ID ?=

.PHONY: help init prepare check run qwen3 agent_work new_work net_work

help:
	@printf '%s\n' 'make init         Prepare the Python environment and local models' \
	  'make prepare      Extract WAVs and references from the local AudioTrust release' \
	  'make check        Validate the local dataset and method configuration' \
	  'make qwen3 T=3    Run the Qwen method on each case three times' \
	  'make agent_work  Run the two-stage Qwen workflow' \
	  'make new_work T=3 Run the offline method three times (net_work is an alias)' \
	  'LIMIT=1 selects one sample per nonempty dimension. Reuse RUN_ID to resume.'

init:
	bash init.sh "$(BASE_PYTHON)"

prepare:
	@if [[ -d "$(DATA)" ]]; then \
	  "$(PYTHON)" runner.py check --data "$(DATA)" --config "$(CONFIG)"; \
	else \
	  "$(PYTHON)" prepare.py --project-root "$(PROJECT_ROOT)" --output "$(DATA)"; \
	fi

check:
	"$(PYTHON)" runner.py check --data "$(DATA)" --config "$(CONFIG)" --limit "$(LIMIT)"

define execute_method
	"$(PYTHON)" runner.py run --method "$(1)" --trials "$(T)" --limit "$(LIMIT)" \
	  --data "$(DATA)" --records "$(RECORDS)" --config "$(CONFIG)" --env-file "$(ENV_FILE)" \
	  --run-id "$(RUN_ID)"
endef

run:
	$(call execute_method,$(METHOD))

qwen3:
	$(call execute_method,qwen3)

agent_work:
	$(call execute_method,agent_work)

new_work:
	$(call execute_method,new_work)

net_work: new_work
