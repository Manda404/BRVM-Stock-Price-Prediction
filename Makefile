POETRY ?= poetry

.PHONY: format lint test check

format:
	$(POETRY) run ruff check brvm_forecasting tests --select I --fix
	$(POETRY) run black brvm_forecasting tests

lint:
	$(POETRY) run ruff check brvm_forecasting tests
	$(POETRY) run black --check brvm_forecasting tests

test:
	$(POETRY) run python -m unittest discover -s tests

check: lint test
	$(POETRY) check --lock
