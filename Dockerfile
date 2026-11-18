# Network IDS: FastAPI backend (port 8000) + Streamlit dashboard (port 8501) in one image.
#
# Build (from the project root):
#   docker build -t network-ids .
#
# Train the model first (reads data/raw/*.csv, writes models/ and reports/ on YOUR disk):
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" -v "$PWD/reports:/app/reports" \
#       network-ids python -m training.train
#
# Run the app (API + dashboard). The model is loaded at start-up, so train BEFORE starting:
#   docker run --rm -p 8501:8501 -p 8000:8000 \
#       -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" -v "$PWD/reports:/app/reports" network-ids
#   -> dashboard http://localhost:8501   API docs http://localhost:8000/docs
#
# Other one-off commands use the same pattern, e.g. `python -m training.check_dataset`,
# `python -m training.make_demo_file`, `python -m pytest -q`.
# Files written to the mounted folders belong to uid 1000; add --user "$(id -u):$(id -g)" if yours differs.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    NUMBA_CACHE_DIR=/tmp/numba

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Code only. Datasets, models and reports are mounted at run time (see above).
COPY backend ./backend
COPY frontend ./frontend
COPY training ./training
COPY tests ./tests
COPY pytest.ini .
COPY .streamlit ./.streamlit

RUN mkdir -p data/raw data/demo data/synthetic models reports && chown -R 1000:1000 /app
USER 1000:1000

VOLUME ["/app/data", "/app/models", "/app/reports"]
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# The dashboard talks to the API on 127.0.0.1 inside the container (IDS_API_URL default).
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port 8000 & exec streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501 --browser.serverAddress localhost"]
