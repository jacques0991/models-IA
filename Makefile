.PHONY: install train test api docker-build docker-run clean

install:
	pip install -r requirements.txt

train:
	python -m src.models.train

test:
	python -m pytest tests/ -v

api:
	uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker build -t fashion-classifier .

docker-run:
	docker run -p 8000:8000 fashion-classifier

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf models/*.h5 results/*.json logs/*.log

format:
	black src/ tests/ --line-length 88
	isort src/ tests/
