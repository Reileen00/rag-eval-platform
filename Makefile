.PHONY: install test lint bench report gate site serve docker
install:   ## install with dev tools
	pip install -e ".[dev]"
lint:
	ruff check rageval tests && ruff format --check rageval tests && mypy rageval
test:
	pytest -q
bench:     ## full benchmark on SQuAD dev (~5 min)
	python -m rageval run configs/experiments.yaml && python -m rageval analyze && python -m rageval report
gate:      ## CI regression gate (~1 min)
	python -m rageval gate configs/ci.yaml --baseline eval/baseline.json
site:      ## refresh dashboard data
	python -m rageval export-site
serve:
	python -m rageval serve
docker:
	docker compose up --build
