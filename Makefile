# Multi-modal cancer survival prediction
# Order of operations for a fresh clone:
#   make setup && make data && make train && make figures && make dashboard

PYTHON := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: setup data train train-fast figures dashboard api test lint typecheck predict clean

setup:            ## venv, dependencies, and the macOS OpenMP relink
	python3.10 -m venv .venv || python3 -m venv .venv
	$(PIP) install --upgrade pip wheel
	$(PIP) install -r requirements.txt
	$(PYTHON) scripts/fix_macos_openmp.py

data:             ## generate the 5,000-patient synthetic cohort
	$(PYTHON) -m src.main generate --patients 5000 --seed 42

train:            ## full pipeline: features, BioBERT, three models, ensemble
	$(PYTHON) -m src.main train

train-fast:       ## smoke pipeline: no NLP, no tuning (about a minute)
	$(PYTHON) -m src.main train --skip-nlp --no-tune

figures:          ## render every report figure from the trained artifacts
	$(PYTHON) -m src.viz.figures

dashboard:        ## Streamlit app on :8501
	.venv/bin/streamlit run src/dashboard/app.py --server.port 8501

api:              ## FastAPI on :8000 (docs at /docs)
	.venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000

predict:          ## batch-score a CSV: make predict IN=patients.csv OUT=scored.csv
	$(PYTHON) -m src.main predict --input $(IN) --output $(OUT)

test:             ## unit tests
	$(PYTHON) -m pytest tests/unit -q

lint:             ## ruff
	.venv/bin/ruff check src tests

typecheck:        ## mypy (advisory)
	.venv/bin/mypy src --ignore-missing-imports --no-strict-optional || true

clean:
	rm -rf models/cache models/*.log .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
