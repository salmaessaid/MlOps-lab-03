FROM python:3.12-slim AS base
WORKDIR /app
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS lab5
COPY requirements-lab5.txt requirements.txt
RUN grep -v '^dvc==' requirements.txt > /tmp/api.txt && pip install --no-cache-dir -r /tmp/api.txt
COPY src/ src/
COPY models/ models/
COPY registry/ registry/

FROM base AS lab6
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY data/processed.csv data/
COPY src/train.py src/evaluate.py src/register.py src/pipeline_utils.py src/
RUN python src/train.py && python src/evaluate.py && python src/register.py
COPY src/ src/
