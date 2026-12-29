FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

COPY requirements-monitoring.txt requirements-demo.txt ./
RUN pip install --default-timeout=100 --retries 5 -r requirements-demo.txt

COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "demo_app/app.py", \
     "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
