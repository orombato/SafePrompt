FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_TRACKING_URI=file:///app/mlruns \
    MLFLOW_ALLOW_FILE_STORE=true \
    SAFEPROMPT_MLFLOW_LITE=1 \
    SAFEPROMPT_LITE_PIPELINE=1 \
    GIT_PYTHON_REFRESH=quiet \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# Même UID que l'utilisateur hôte : les fichiers créés par la boucle 6.2
# (DVC, datasets, modèles) restent modifiables depuis l'hôte.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY requirements-monitoring.txt requirements-demo.txt ./
RUN pip install --default-timeout=100 --retries 5 -r requirements-demo.txt

COPY --chown=app:app . .
RUN chown app:app /app

USER app

# L'image Docker n'embarque pas .git : DVC doit fonctionner sans dépôt Git
# pour régénérer les artefacts (dvc repro) lors de la boucle 6.2.
RUN python -m dvc config core.no_scm true

EXPOSE 8501
CMD ["streamlit", "run", "demo_app/app.py", \
     "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
