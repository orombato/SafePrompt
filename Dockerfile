FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# Dépendances : torch CPU d'abord (évite plusieurs Go de CUDA), puis le reste
# torch dans sa propre couche : modifier requirements.txt ne le retélécharge pas.
# Délai et reprises élargis : une coupure réseau ne doit pas faire échouer le build.
RUN pip install --default-timeout=100 --retries 5 torch==2.14.1 \
    --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --default-timeout=100 --retries 5 -r requirements.txt

USER app

# Le modèle NER est téléchargé UNE FOIS, au build : le container démarre sans réseau
RUN python -c "from transformers import pipeline; pipeline('token-classification', model='Jean-Baptiste/camembert-ner', aggregation_strategy='simple')"
ENV HF_HUB_OFFLINE=1

COPY --chown=app:app src ./src
COPY --chown=app:app api ./api
COPY --chown=app:app models ./models

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'), timeout=3).status == 200 else 1)"

# La clé API n'est PAS dans l'image : elle est passée au démarrage (--env-file ou -e)
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
