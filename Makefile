.PHONY: install train test stream verify-stream docker-stream docker-test docker-verify clean help
PYTHON ?= python
ifeq ($(OS),Windows_NT)
VENV_PYTHON := .venv/Scripts/python.exe
else
VENV_PYTHON := .venv/bin/python
endif
.DEFAULT_GOAL := help
help:
	@echo "Targets: install train test stream verify-stream docker-stream docker-test docker-verify clean"
install:
	$(PYTHON) -m src.check_runtime
	$(PYTHON) -m venv .venv
	$(VENV_PYTHON) -m pip install -r requirements.txt
	$(VENV_PYTHON) -m pip check
train:
	$(VENV_PYTHON) -m src.training.train
test:
	$(VENV_PYTHON) -m pytest tests/ -v --cov=src --cov-report=term-missing
stream:
	$(VENV_PYTHON) -m src.streaming
verify-stream:
	$(VENV_PYTHON) -m src.streaming.verify
docker-stream:
	docker compose run --build --rm stream
docker-test:
	docker compose run --build --rm stream python -m pytest tests/ -v --cov=src --cov-report=term-missing
docker-verify:
	docker compose run --build --rm stream python -m src.streaming.verify
clean:
	$(VENV_PYTHON) -m src.training.clean
