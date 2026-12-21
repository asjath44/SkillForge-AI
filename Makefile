setup:
	pip install -r requirements-dev.txt
	download:
	python scripts/download_data.py
train:
	python scripts/train.py
test:
	pytest -q
demo:
	python scripts/demo.py
api:
	uvicorn api.main:app --reload
ui:
	streamlit run app/streamlit_app.py
