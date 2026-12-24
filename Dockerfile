FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN grep -v '^dvc==' requirements.txt > /tmp/api.txt && pip install --no-cache-dir -r /tmp/api.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
