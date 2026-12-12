# 3-Agent Dev Squad: Streamlit UI + sandboxed pytest runner
FROM python:3.11-slim

# uv for fast, locked installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Dependencies first (cached layer), exactly as locked in uv.lock
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project

# App code and tests
COPY src ./src
COPY tests ./tests
ENV PATH="/app/.venv/bin:$PATH"

# Run as a non-root user so generated code can't modify system files
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
CMD ["streamlit", "run", "src/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
