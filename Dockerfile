# Image unique du projet : collecte, API, surveillance, réentraînement et interface MLflow (docker-compose.yml).
# git n'est pas installé dans l'image : GIT_PYTHON_REFRESH=quiet évite l'avertissement de MLflow.
# Les données, la base MLflow et les modèles ne sont pas dans l'image : ils sont montés depuis le poste.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    DVC_NO_ANALYTICS=1 \
    GIT_PYTHON_REFRESH=quiet

# libgomp1 : nécessaire à LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY references ./references
COPY params.yaml ./

# utilisateur sans droits d'administration
RUN useradd --create-home --uid 1000 velib && chown -R velib /app
USER velib

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
