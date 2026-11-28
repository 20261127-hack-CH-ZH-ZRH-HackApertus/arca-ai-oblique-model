FROM ghcr.io/astral-sh/uv:0.13.10 AS uv
FROM python:3.12-slim AS runtime
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project && groupadd -g 10001 oblique && useradd -u 10001 -g oblique oblique
COPY --chown=oblique:oblique *.py ./
COPY --chown=oblique:oblique native/ ./native/
ENV PATH="/app/.venv/bin:/usr/local/bin:/usr/bin:/bin" PYTHONDONTWRITEBYTECODE=1
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8080","--no-access-log"]

FROM runtime AS native-runtime
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY native-requirements.txt ./
RUN uv pip install --python /app/.venv/bin/python -r native-requirements.txt
USER oblique

FROM runtime AS gateway
USER oblique
