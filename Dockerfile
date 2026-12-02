# Local dashboard and CLI. Model servers stay outside this image.
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

COPY pyproject.toml README.md LICENSE cli.py ./
COPY chameleon ./chameleon
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir ".[all,ui,providers]" \
    && mkdir -p /app/Projects

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=4 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).read()"

CMD ["python", "-m", "streamlit", "run", "/app/chameleon/ui.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--browser.gatherUsageStats", "false", "--", "--projects-dir", "/app/Projects"]

LABEL org.opencontainers.image.title="Chameleon" \
    org.opencontainers.image.description="Local dashboard for LLM robustness benchmarks" \
    org.opencontainers.image.url="https://github.com/stevesolun/Chameleon" \
    org.opencontainers.image.source="https://github.com/stevesolun/Chameleon" \
    org.opencontainers.image.authors="Steve Solun"
