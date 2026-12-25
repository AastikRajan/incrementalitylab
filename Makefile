.PHONY: install all clean test run

install:
	pip install -r requirements.txt

run: data/sample.csv
	mkdir -p reports
	PYTHONPATH=. python3 src/pipeline.py
	python3 src/update_readme.py

all: install data/sample.csv run test

data/sample.csv:
	python3 src/download.py

test: data/sample.csv
	PYTHONPATH=. python3 -m pytest tests/ -q

clean:
	rm -rf data/*.csv reports/*
