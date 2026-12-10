# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 RAGEVAL_DATA=/app/data/raw
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY rageval ./rageval
RUN pip install .

COPY models ./models
COPY results/experiments.json ./results/experiments.json
# bake the (checksum-verified) SQuAD dev split into the image so startup needs no network
RUN python -m rageval download dev

RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["uvicorn", "rageval.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
