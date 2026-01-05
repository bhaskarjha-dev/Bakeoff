.PHONY: setup check test data demo run sweep finetune eval evidence clean

PYTHON := uv run python
SPLIT ?= test
ARM ?= all

setup:
	uv sync --all-groups

test:
	$(PYTHON) -m bakeoff.tasks test

check:
	$(PYTHON) -m bakeoff.tasks check

data:
	$(PYTHON) -m bakeoff.tasks data

demo:
	$(PYTHON) -m bakeoff.tasks demo

run:
	$(PYTHON) -m bakeoff.tasks run --arm $(ARM) --split $(SPLIT)

sweep:
	$(PYTHON) -m bakeoff.tasks sweep

finetune:
	$(PYTHON) -m bakeoff.tasks finetune

eval:
	$(PYTHON) -m bakeoff.tasks eval --split $(SPLIT)

evidence:
	$(PYTHON) -m bakeoff.tasks evidence

clean:
	$(PYTHON) -m bakeoff.tasks clean
