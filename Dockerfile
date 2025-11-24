FROM python:3.10-slim

WORKDIR /app

# Copier les requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code et les modèles
COPY src/api/app_api.py .
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "app_api:app", "--host", "0.0.0.0", "--port", "7860"]