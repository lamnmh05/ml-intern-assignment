.PHONY: install train test clean help
PYTHON ?= python
ifeq ($(OS),Windows_NT)
VENV_PYTHON := .venv/Scripts/python.exe
else
VENV_PYTHON := .venv/bin/python
endif
.DEFAULT_GOAL := help
help:
	@echo "Targets: install train test clean"
install:
	$(PYTHON) -m venv .venv
	$(VENV_PYTHON) -m pip install -r requirements.txt
	$(VENV_PYTHON) -m pip check
train:
	$(VENV_PYTHON) -m src.training.train
test:
	$(VENV_PYTHON) -m pytest tests/ -v --cov=src --cov-report=term-missing
clean:
	$(VENV_PYTHON) -m src.training.clean
