FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    MLFLOW_DISABLE_AGENT_HINT=1

# Même UID que l'utilisateur hôte : les fichiers créés par la boucle 6.2
# (DVC, datasets, modèles) restent modifiables depuis l'hôte.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY requirements-monitoring.txt requirements-demo.txt ./
RUN pip install --default-timeout=100 --retries 5 -r requirements-demo.txt

COPY --chown=app:app . .

USER app

EXPOSE 8501
CMD ["streamlit", "run", "demo_app/app.py", \
     "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
