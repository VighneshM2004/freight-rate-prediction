.PHONY: setup test evaluate train predict score experiments eda all clean

PY ?= python

setup:            ## install pinned deps + package (editable)
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e .

test:             ## unit + submission tests
	$(PY) -m pytest -q

evaluate:         ## validation suite -> reports/metrics.json
	$(PY) -m freight_rate evaluate

train:            ## final model -> artifacts/model.pkl
	$(PY) -m freight_rate train

predict:          ## validation_predictions.csv + data/december_chart_inputs.csv
	$(PY) -m freight_rate predict

score:            ## official scorer -> scorer_results/candidate_december.png
	$(PY) score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

experiments:      ## model-selection table -> reports/experiments.csv
	$(PY) scripts/experiments.py

eda:              ## EDA figures -> reports/figures/
	$(PY) scripts/eda.py

all: evaluate train predict score test

clean:
	rm -rf artifacts scorer_results .pytest_cache
