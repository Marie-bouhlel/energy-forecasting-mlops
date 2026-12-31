FROM python:3.11-slim
WORKDIR /app

# Les bibliothèques d'abord : cette couche reste en cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Puis le code et le modèle exporté
COPY api/ api/

ENV MODEL_URI=api/model
EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]