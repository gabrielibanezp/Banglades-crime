# ========= Base =========
FROM python:3.11-slim AS base

# Avoid prompts & optimize pip
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# OS deps (runtime libs + curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libatlas3-base curl \
 && rm -rf /var/lib/apt/lists/*

# ========= Builder (dependency layer) =========
FROM base AS builder

WORKDIR /wheels

# Copy only requirements first for better cache
COPY requirements.txt /wheels/requirements.txt
RUN pip install --upgrade pip \
 && pip wheel --wheel-dir=/wheels -r requirements.txt

# ========= Final =========
FROM base AS app

# Create non-root user
RUN useradd -ms /bin/bash appuser
WORKDIR /app

# Copy installed wheels and install
COPY --from=builder /wheels /wheels
RUN pip install --no-index --find-links=/wheels /wheels/*

# Copy source code
COPY app/ /app/app/
COPY src/ /app/src/
COPY .streamlit/ /app/.streamlit/
# (optional) copy pre-trained model & sample data; kalau tidak ada, app tetap jalan pakai Upload CSV
COPY models/ /app/models/
COPY data/ /app/data/

# Ownership to non-root
RUN chown -R appuser:appuser /app
USER appuser

# Streamlit port
ENV PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ENABLE_CORS=false \
    STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    OMP_NUM_THREADS=1 \
    NUMEXPR_MAX_THREADS=4

EXPOSE 8501

# Healthcheck hits Streamlit health endpoint once app is up
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=5 \
  CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Run app
ENTRYPOINT ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
