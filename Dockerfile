# CPU-only image for the API (default) or the Gradio demo. Models download on first start into /models.
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/models
WORKDIR /app

COPY pyproject.toml README.md ./
COPY grounded_rag ./grounded_rag
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install ".[app]"

COPY configs ./configs
COPY docs ./docs
COPY app.py ./

RUN useradd --create-home app && mkdir -p /models && chown -R app /app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["grk", "serve", "--host", "0.0.0.0", "--port", "8000"]
