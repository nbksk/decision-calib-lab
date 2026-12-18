PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
SOURCES := src scripts tests
RADON := $(PYTHON) -m radon cc --show-closures

.PHONY: check fmt format-check lint types complexity semgrep docstring-check test

check: format-check lint types complexity semgrep docstring-check test

fmt:
	$(PYTHON) -m ruff format $(SOURCES)

format-check:
	$(PYTHON) -m ruff format --check $(SOURCES)

lint:
	$(PYTHON) -m ruff check $(SOURCES)

types:
	$(PYTHON) -m mypy --strict
	$(PYTHON) -m pyright --pythonpath "$(PYTHON)"

complexity:
	$(RADON) -s -a $(SOURCES)
	@violations="$$($(RADON) -s --min B $(SOURCES))" || exit 1; \
	if [ -n "$$violations" ]; then printf '%s\n' "$$violations" >&2; exit 1; fi

semgrep:
	semgrep scan --config .semgrep/ --error --strict --metrics=off --disable-version-check $(SOURCES)

docstring-check:
	$(PYTHON) scripts/check_docstring_length.py $(SOURCES)

test:
	$(PYTHON) -m pytest -q
