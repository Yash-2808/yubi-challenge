.PHONY: run test benchmark docker-build docker-run clean

PYTHON ?= python

run:
	$(PYTHON) -m src.main --clients 50 --days 504 --seed 42 --out-dir outputs

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

benchmark:
	$(PYTHON) -m src.main --clients 50 --days 504 --seed 42 --adversarial --out-dir outputs/adversarial

docker-build:
	docker build -t yubi-pms:latest .

docker-run: docker-build
	docker run --rm -v $(PWD)/outputs:/app/outputs yubi-pms:latest

clean:
	rm -rf outputs __pycache__ .pytest_cache src/__pycache__ tests/__pycache__
