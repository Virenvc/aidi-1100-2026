FROM python:3.12-slim
WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt
COPY app.py serving.py features.py address_lookup.py ./
COPY artifacts/model.joblib artifacts/metadata.json ./artifacts/
ENV PLUTO_LOTS=/app/data/serving/lots.csv
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
